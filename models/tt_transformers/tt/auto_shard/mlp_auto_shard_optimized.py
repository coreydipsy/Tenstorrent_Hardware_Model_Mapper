# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Fused auto-sharded MLP for a 2D mesh.

Same mesh placements and collectives as mlp_auto_shard.MLP -- it is driven by the identical
Sharding descriptor (sharding.select_sharding) -- but with two fusions layered on top:

    gate+up weight fusion   w1 and w3 become one column-parallel weight [dim, 2*hidden_dim], so the
                            two FF1/FF3 matmuls collapse into one.
    matmul + reduce_scatter Both the gate_up matmul and the w2 (down) matmul are issued as the fused
                            matmul_reduce_scatter op, which overlaps the matmul with the reduce over
                            the collective's axis.

The matmul_reduce_scatter fusion is itself gated (AUTO_SHARD_FUSE_RS=1, 1D ring, prefill only); see
ccl_auto_shard.matmul_reduce_scatter. When it does not apply, that helper falls back to the same
linear + all_reduce the unfused module runs, so the numerics match either way.

One code path runs decode and prefill on any mesh; there is no galaxy / prefetcher special-casing.
"""

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.tt_transformers.tt.auto_shard.ccl_auto_shard import (
    core_grid_program_config,
    log_default_grid,
    matmul_reduce_scatter,
)
from models.tt_transformers.tt.common import Mode, pad_to_size
from models.tt_transformers.tt.model_config import OpGroup, TensorGroup
from models.tt_transformers.tt.auto_shard.cost_model.sharding import MLPShapes, batch_from_config, cache_tag, select_sharding, workload_from_config, context_workload_from_config
from models.tt_transformers.tt.auto_shard.act_layout import (
    activation_memory_config,
    ensure_activation_residency,
    execution_phase,
    residency_from_config,
)


class MLP(LightweightModule):
    def __init__(
        self,
        mesh_device,
        tt_ccl,
        args,
        state_dict,
        weight_cache_path,
        layer_num,
        dtype,
        model_config,
        state_dict_prefix=None,
        prefetcher=None,
    ):
        print("Auto Sharding MLP (optimized)")
        super().__init__()

        self.mesh_device = mesh_device
        self.tt_ccl = tt_ccl
        self.args = args
        self.residency = residency_from_config(args)
        self.dim = args.dim
        self.hidden_dim = args.hidden_dim
        self.model_config = model_config
        self.layer_num = layer_num
        self.ccl_dtype = args.ccl_dtype
        self.ccl_topology = args.ccl_topology()

        # One sharding descriptor fixes the w1/w3/w2 mesh placements and the two all-reduce axes.
        # Rank for the real run's workload (same source as attention), params.py fallback otherwise.
        shapes = MLPShapes(self.dim, self.hidden_dim)
        prefill_len, decode_steps = workload_from_config(args)
        self.sharding = select_sharding(
            mesh_device,
            shapes,
            tuple(args.cluster_shape),
            prefill_len=prefill_len,
            decode_steps=decode_steps,
            batch_size=batch_from_config(args),
            workload=context_workload_from_config(args),
            forced_placement=(
                args.auto_shard_joint_plan.mlp
                if getattr(args, "auto_shard_joint_plan", None) is not None
                else None
            ),
        )

        layer = max(layer_num, 0)  # cross_block uses the configuration of the first decoder
        decoders_optimizations = args.decoders_optimizations
        ff1_3_dtype = decoders_optimizations.get_tensor_dtype(decoder_id=layer, tensor=TensorGroup.FF1_FF3)
        ff2_dtype = decoders_optimizations.get_tensor_dtype(decoder_id=layer, tensor=TensorGroup.FF2)
        self.activation_dtype = decoders_optimizations.get_tensor_dtype(decoder_id=layer, tensor=TensorGroup.ACTIVATION)
        self.li_ff1_3_compute_kernel_cfg = decoders_optimizations.get_math_fidelity(
            decoder_id=layer, op=OpGroup.LI_FF1_FF3, configuration=args
        )
        self.li_ff2_compute_kernel_cfg = decoders_optimizations.get_math_fidelity(
            decoder_id=layer, op=OpGroup.LI_FF2, configuration=args
        )

        state_dict_prefix = state_dict_prefix or args.get_state_dict_prefix(self.__class__.__name__, layer_num)

        # Tagged with the mesh shape AND the placement (see sharding.cache_tag): col_dims/row_dims
        # vary per placement, so the on-device bytes are placement-specific and a mesh-only tag would
        # let two layouts collide on one filename. The fused gate_up interleave is additionally built
        # around num_intermediate_shards, which the tag also covers. Without a cache every layer
        # redoes the transpose/pad/interleave plus the tilize+quantize+shard on every run.
        tag = cache_tag(self.sharding, args.cluster_shape)
        if args.dummy_weights or (weight_cache_path is None):
            cache_name = lambda _: None
        else:
            cache_name = lambda name: weight_cache_path / (f"{state_dict_prefix}.{name}_{tag}")

        # --- fused gate+up weight ---
        # w1 (gate) and w3 (up) are fused into one column-parallel weight [dim, 2*hidden_dim].
        # The mesh splits the hidden axis into S = num_intermediate_shards chunks, so we interleave
        # per shard -> [gate_0|up_0 | gate_1|up_1 | ...] and device i receives a contiguous
        # [gate_i | up_i]. That lets forward() recover the two halves with one mid-point split.
        def load_col_weight(name):
            # stored [out=hidden, in=dim]; transpose to [dim, hidden] then pad the hidden axis.
            w = state_dict[f"{state_dict_prefix}.{name}.weight"].transpose(-2, -1)
            return pad_to_size(w, dim=-1, size=args.hidden_dim)

        S = self.sharding.num_intermediate_shards
        w1 = load_col_weight("w1")
        w3 = load_col_weight("w3")
        gate_up = torch.cat(
            [torch.cat([torch.chunk(w1, S, dim=-1)[i], torch.chunk(w3, S, dim=-1)[i]], dim=-1) for i in range(S)],
            dim=-1,
        )
        gate_up = gate_up.unsqueeze(0).unsqueeze(0)  # [1, 1, dim, 2*hidden_dim]
        self.w1_w3 = ttnn.as_tensor(
            gate_up,
            dtype=ff1_3_dtype,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=self.sharding.col_dims, mesh_shape=args.cluster_shape),
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=cache_name("w1_w3_fused"),
        )

        # w2 (down) is row-parallel (row_dims). hidden_dim is the second-to-last axis
        # ([hidden_dim, dim] -> pad -2).
        w2 = state_dict[f"{state_dict_prefix}.w2.weight"].transpose(-2, -1)
        w2 = pad_to_size(w2, dim=-2, size=args.hidden_dim).unsqueeze(0).unsqueeze(0)
        self.w2 = ttnn.as_tensor(
            w2,
            dtype=ff2_dtype,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=self.sharding.row_dims, mesh_shape=args.cluster_shape),
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=cache_name("w2_sharded"),
        )

        self.activation_type = (
            args.mlp_activation_type if hasattr(args, "mlp_activation_type") else ttnn.UnaryOpType.SILU
        )

    def forward(self, x: ttnn.Tensor, mode: Mode) -> ttnn.Tensor:
        """
        w1 -> gate_proj, w3 -> up_proj, w2 -> down_proj
        HF reference: self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        """
        mode = Mode(execution_phase(mode))
        if mode == Mode.DECODE and self.residency.mlp_layout == "width_sharded":
            from models.tt_transformers.tt.auto_shard.mlp_local_layout import execute
            return execute(self, x, optimized=True)
        x = ensure_activation_residency(x, mode, self.residency, "mlp")
        seq_len = x.shape[-2]
        act_mem = activation_memory_config(mode, self.residency, "mlp")

        # Reshape long prefill sequences to fit on device and parallelize the matmul.
        if mode == Mode.PREFILL and seq_len >= self.args.prefill_len_cutoff:
            x = ttnn.reshape(x, [1, seq_len // self.args.prefill_len_cutoff, self.args.prefill_len_cutoff, -1])

        # gate+up: one matmul against the fused [dim, 2*hidden_dim] weight, reduced over the hidden
        # axis. replicate=True (every chip needs its full intermediate slice for the elementwise
        # product and w2) means only the reduce_scatter half fuses with the matmul; the helper still
        # appends a serialized all_gather.
        # MLP_FF13_CORES=<n> pins the FF1/FF3 (gate_up) width-sharded matmul grid; unset = ttnn default.
        log_default_grid(x, self.w1_w3, "MLP gate_up")
        ff13_pc = core_grid_program_config(
            self.args, "MLP_FF13_CORES", x.shape[-2], x.shape[-1], self.w1_w3.shape[-1], "MLP gate_up"
        )
        gate_up = matmul_reduce_scatter(
            x,
            self.w1_w3,
            self.mesh_device,
            self.tt_ccl,
            axis=self.sharding.reduce_col_over,
            replicate=True,
            dtype=self.ccl_dtype,
            compute_kernel_config=self.li_ff1_3_compute_kernel_cfg,
            program_config=ff13_pc,
            topology=self.ccl_topology,
            memory_config=act_mem,
            label=f"MLP gate_up [{mode}]",
        )
        ttnn.deallocate(x)

        # Each device holds a contiguous [gate_i | up_i]; slice down the middle to recover both.
        # (ttnn.split's two-chunk kernel is currently broken to build, so use two slices.)
        shape = list(gate_up.shape)
        half = shape[-1] // 2
        ends_gate = shape[:-1] + [half]
        begins_up = [0] * (len(shape) - 1) + [half]
        w1_out = ttnn.slice(gate_up, [0] * len(shape), ends_gate)
        w3_out = ttnn.slice(gate_up, begins_up, shape)
        ttnn.deallocate(gate_up)

        # SILU(w1) * w3
        w2_in = ttnn.mul(
            w1_out,
            w3_out,
            input_tensor_a_activations=[self.activation_type],
            dtype=self.activation_dtype or ttnn.bfloat8_b,
            memory_config=w1_out.memory_config(),
        )
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)

        # w2 (down): row-parallel, matmul + reduce_scatter overlapped over the head axis.
        # replicate=False -> no trailing all_gather; on a line the output stays split along the head
        # axis, which is exactly the fractured residual the decoder expects.
        # MLP_FF2_CORES=<n> forces the FF2 (down) matmul core grid; unset = ttnn default.
        log_default_grid(w2_in, self.w2, "MLP down")
        ff2_pc = core_grid_program_config(
            self.args, "MLP_FF2_CORES", w2_in.shape[-2], w2_in.shape[-1], self.w2.shape[-1], "MLP down"
        )
        w2_out = matmul_reduce_scatter(
            w2_in,
            self.w2,
            self.mesh_device,
            self.tt_ccl,
            axis=self.sharding.reduce_row_over,
            replicate=False,
            dtype=self.ccl_dtype,
            compute_kernel_config=self.li_ff2_compute_kernel_cfg,
            program_config=ff2_pc,
            topology=self.ccl_topology,
            memory_config=act_mem,
            label=f"MLP down [{mode}]",
        )
        ttnn.deallocate(w2_in)

        # Collapse the prefill parallelism dims back to [1, 1, seq, dim].
        s = w2_out.shape
        return ttnn.reshape(w2_out, (1, 1, s[-4] * s[-3] * s[-2], s[-1]))
