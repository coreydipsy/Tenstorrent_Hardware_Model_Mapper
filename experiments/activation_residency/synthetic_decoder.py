#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-chip synthetic attention/decoder checks with independent CPU math.

Uses production ModelArgs, RoPE, attention/decoder constructors and external
paged KV caches. No checkpoints, tokenizer, fabric or cost-model changes.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from experiments.activation_residency.synthetic_hardware import idle_lock, correlation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("attention", "decoder"), required=True)
    parser.add_argument("--implementation", choices=("reference", "optimized"), default="reference")
    parser.add_argument("--memory", choices=("dram", "l1"), required=True)
    parser.add_argument("--residual-memory", choices=("dram", "l1"))
    parser.add_argument("--attention-memory", choices=("dram", "l1"))
    parser.add_argument("--mlp-memory", choices=("dram", "l1"))
    parser.add_argument(
        "--residual-layout",
        default="interleaved",
        choices=("interleaved", "width_sharded", "height_sharded", "block_sharded"),
    )
    parser.add_argument("--residual-core-grid")
    parser.add_argument("--mlp-layout", default="interleaved", choices=("interleaved", "width_sharded"))
    parser.add_argument("--mlp-core-grid")
    parser.add_argument("--mlp-l1-tensor-budget-bytes", type=int, default=262144)
    parser.add_argument("--attention-layout", default="interleaved", choices=("interleaved", "width_sharded"))
    parser.add_argument("--attention-core-grid")
    parser.add_argument("--attention-l1-tensor-budget-bytes", type=int, default=262144)
    parser.add_argument("--attention-qkv-block-w", type=int, default=1)
    parser.add_argument("--attention-output-block-w", type=int, default=1)
    parser.add_argument("--attention-out-subblock-w", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--profile", choices=("bf16_hf", "default_performance"), default="bf16_hf")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-comparison", choices=("memory", "compute"), default="memory")
    opts = parser.parse_args()
    if not 1 <= opts.steps <= 256:
        parser.error("--steps must be within the configured KV capacity, 1..256")
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    if opts.output.exists():
        raise FileExistsError(f"Preserve existing evidence: choose a new output path, {opts.output} exists")
    os.environ.update(
        HF_MODEL="meta-llama/Llama-3.2-1B-Instruct",
        AUTO_SHARD_OBJECTIVE="memory_first",
        AUTO_SHARD_OPTIMIZED="1" if opts.implementation == "optimized" else "0",
    )
    report = dict(
        status="running",
        component=opts.component,
        implementation=opts.implementation,
        memory=opts.memory,
        profile=opts.profile,
        requested_steps=opts.steps,
        eager=[],
        trace=[],
        observed=[],
    )
    lock = None
    mesh = None

    def save():
        opts.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        lock = idle_lock()
        import torch
        import ttnn
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency, ensure_activation_residency
        from models.tt_transformers.tt.auto_shard.local_layout import residual_memory_config
        from models.tt_transformers.tt.auto_shard.attention_auto_shard import Attention
        from models.tt_transformers.tt.auto_shard.attention_auto_shard_optimized import Attention as AttentionOptimized
        from models.tt_transformers.tt.auto_shard.decoder_auto_shard import TransformerBlock
        from models.tt_transformers.tt.common import Mode, PagedAttentionConfig, precompute_freqs
        from models.tt_transformers.tt.model_config import (
            ModelArgs,
            ModelOptimizations,
            DecodersPrecision,
            TensorGroup,
            PrecisionSetting,
            OpGroup,
            MathFidelitySetting,
        )
        from models.tt_transformers.tt.rope import HfRotarySetup, RotarySetup

        report.update(
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            torch_version=torch.__version__,
            runtime_module=ttnn.__file__,
            objective="memory_first",
        )
        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0], trace_region_size=4000000
        )
        mesh.enable_program_cache()
        report["device_ids"] = list(mesh.get_device_ids())
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        precision = ModelOptimizations(
            {
                "TensorPrecision": {group: PrecisionSetting.BF16 for group in TensorGroup},
                "OpFidelity": {op: MathFidelitySetting.HIFI4 for op in OpGroup if op != OpGroup.ACCURACY},
            }
        )
        args = ModelArgs(
            mesh,
            instruct=True,
            dummy_weights=True,
            max_batch_size=1,
            max_seq_len=256,
            max_generated_tokens=opts.steps,
            use_hf_rope=opts.profile == "bf16_hf",
            optimizations=(
                (lambda conf: DecodersPrecision(1, conf.model_name, precision))
                if opts.profile == "bf16_hf"
                else (lambda conf: DecodersPrecision.performance(1, conf.model_name))
            ),
        )
        args.n_layers = 1
        if opts.profile == "bf16_hf":
            args.ccl_dtype = ttnn.bfloat16
        report["execution_profile"] = dict(
            use_hf_rope=args.use_hf_rope,
            use_qk_fused=args.use_qk_fused,
            ccl_dtype=str(args.ccl_dtype),
            tensor_dtypes={
                group.name: str(args.decoders_optimizations.get_tensor_dtype(0, group)) for group in TensorGroup
            },
        )
        args.auto_shard_residency = ActivationResidency(
            opts.memory,
            residual=opts.residual_memory,
            attention=opts.attention_memory,
            mlp=opts.mlp_memory,
            residual_layout=opts.residual_layout,
            residual_core_grid=opts.residual_core_grid,
            mlp_layout=opts.mlp_layout,
            mlp_core_grid=opts.mlp_core_grid,
            mlp_l1_tensor_budget_bytes=opts.mlp_l1_tensor_budget_bytes,
            attention_layout=opts.attention_layout,
            attention_core_grid=opts.attention_core_grid,
            attention_l1_tensor_budget_bytes=opts.attention_l1_tensor_budget_bytes,
            attention_qkv_block_w=opts.attention_qkv_block_w,
            attention_output_block_w=opts.attention_output_block_w,
            attention_out_subblock_w=opts.attention_out_subblock_w,
        )
        policy = args.auto_shard_residency
        report["policy"] = policy.as_dict()
        report["local_layout"] = dict(
            residual_layout=policy.residual_layout, residual_core_grid=policy.residual_core_grid
        )
        report["mlp_layout"] = dict(
            layout=policy.mlp_layout,
            core_grid=policy.mlp_core_grid,
            tensor_budget_bytes=policy.mlp_l1_tensor_budget_bytes,
        )
        report["attention_layout"] = dict(
            layout=policy.attention_layout,
            core_grid=policy.attention_core_grid,
            tensor_budget_bytes=policy.attention_l1_tensor_budget_bytes,
        )
        args.auto_shard_workload = (0, opts.steps)
        dim, hidden, heads, kv_heads, head_dim = args.dim, args.hidden_dim, args.n_heads, args.n_kv_heads, args.head_dim
        report["shape"] = dict(dim=dim, hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=head_dim)
        torch.manual_seed(20261029)
        state = {}
        prefix = args.get_state_dict_prefix("Attention", 0)
        for name, rows in (
            ("wq", heads * head_dim),
            ("wk", kv_heads * head_dim),
            ("wv", kv_heads * head_dim),
            ("wo", dim),
        ):
            state[f"{prefix}.{name}.weight"] = (torch.randn(rows, dim) / math.sqrt(dim)).bfloat16()
        if opts.component == "decoder":
            prefix_mlp = args.get_state_dict_prefix("MLP", 0)
            for name, shape in (("w1", (hidden, dim)), ("w3", (hidden, dim)), ("w2", (dim, hidden))):
                state[f"{prefix_mlp}.{name}.weight"] = (torch.randn(shape) / math.sqrt(shape[1])).bfloat16()
            prefix_block = args.get_state_dict_prefix("", 0)
            for name in ("attention_norm", "ffn_norm"):
                state[f"{prefix_block}{name}.weight"] = (1 + 0.05 * torch.randn(dim)).bfloat16()
        rope_class = HfRotarySetup if args.use_hf_rope else RotarySetup
        rope = rope_class(mesh, 1, head_dim, args.max_seq_len, args.rope_theta, args.rope_scaling, args.use_qk_fused)
        page_config = PagedAttentionConfig(block_size=32, max_num_blocks=8)
        kwargs = dict(
            mesh_device=mesh,
            tt_ccl=None,
            args=args,
            state_dict=state,
            weight_cache_path=None,
            layer_num=0,
            dtype=ttnn.bfloat16,
            transformation_mats=rope.get_both_trans_mats(),
            paged_attention_config=page_config,
            use_paged_kv_cache=True,
        )
        if opts.component == "attention":
            module = (AttentionOptimized if opts.implementation == "optimized" else Attention)(
                configuration=args, **kwargs
            )
            attention = module
        else:
            module = TransformerBlock(**kwargs)
            attention = module.attention
        assert attention.wqkv.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        assert attention.wo.memory_config() == ttnn.DRAM_MEMORY_CONFIG

        def upload(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh):
            return ttnn.from_torch(
                value,
                device=device,
                dtype=dtype,
                layout=layout,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if device is not None else None,
                mesh_mapper=mapper,
            )

        def download(value):
            return ttnn.to_torch(ttnn.get_device_tensors(value)[0]).float()

        cache_shape = (8, kv_heads, 32, head_dim)
        zero_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
        kv_dtype = args.decoders_optimizations.get_tensor_dtype(0, TensorGroup.KV_CACHE) or ttnn.bfloat16
        eager_cache = [upload(zero_cache, kv_dtype), upload(zero_cache, kv_dtype)]
        trace_cache = [upload(zero_cache, kv_dtype), upload(zero_cache, kv_dtype)]
        page_table = upload(torch.arange(8, dtype=torch.int32).reshape(1, 8), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        target = policy.memory_config(Mode.DECODE, "attention" if opts.component == "attention" else "residual")
        active_role = []
        cos, sin = precompute_freqs(
            head_dim,
            512,
            args.rope_theta,
            args.rope_scaling.factor if args.rope_scaling else None,
            args.rope_scaling.original_max_position_embeddings if args.rope_scaling else None,
            args.rope_scaling.rope_type.value if args.rope_scaling else "llama3",
        )
        if args.use_hf_rope:
            cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
        else:
            cos, sin = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
        cpu_k, cpu_v = [], []

        def rms(x, name):
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + args.norm_eps) * state[name].float()

        def reference(x, position):
            source = x.float().reshape(1, dim)
            a = rms(source, f"{prefix_block}attention_norm.weight") if opts.component == "decoder" else source
            q = (a @ state[f"{prefix}.wq.weight"].float().T).reshape(heads, head_dim)
            k = (a @ state[f"{prefix}.wk.weight"].float().T).reshape(kv_heads, head_dim)
            v = (a @ state[f"{prefix}.wv.weight"].float().T).reshape(kv_heads, head_dim)

            def rotate(t):
                if args.use_hf_rope:
                    first, second = t.chunk(2, -1)
                    rotated = torch.cat((-second, first), -1)
                else:
                    pairs = t.reshape(*t.shape[:-1], head_dim // 2, 2)
                    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).flatten(-2)
                return t * cos[position] + rotated * sin[position]

            q, k = rotate(q), rotate(k)
            cpu_k.append(k)
            cpu_v.append(v)
            keys = torch.stack(cpu_k, dim=1).repeat_interleave(heads // kv_heads, dim=0)
            values = torch.stack(cpu_v, dim=1).repeat_interleave(heads // kv_heads, dim=0)
            probs = torch.softmax(torch.einsum("hd,htd->ht", q, keys) / math.sqrt(head_dim), -1)
            attended = torch.einsum("ht,htd->hd", probs, values).reshape(1, dim)
            result = attended @ state[f"{prefix}.wo.weight"].float().T
            if opts.component == "decoder":
                residual = source + result
                f = rms(residual, f"{prefix_block}ffn_norm.weight")
                gated = torch.nn.functional.silu(f @ state[f"{prefix_mlp}.w1.weight"].float().T)
                up = f @ state[f"{prefix_mlp}.w3.weight"].float().T
                result = residual + (gated * up) @ state[f"{prefix_mlp}.w2.weight"].float().T
            return result.reshape(1, 1, 1, dim)

        def run(x, position, rot_idxs, caches):
            # Attention consumes its input. Clone persistent input for trace reuse.
            owned = ttnn.clone(x)
            rotations = rope.get_rot_mats(rot_idxs)
            if opts.component == "attention":
                owned = ensure_activation_residency(owned, Mode.DECODE, policy, "attention")
                return module(
                    owned, position, rot_mats=rotations, mode=Mode.DECODE, page_table=page_table, kv_cache=caches
                )
            return module(
                owned, position, rot_mats_global=rotations, mode=Mode.DECODE, page_table=page_table, kv_cache=caches
            )

        def inspect_module(role, original):
            def wrapped(x, *a, **kw):
                wanted = policy.memory_config(Mode.DECODE, role)
                assert x.memory_config() == wanted, f"{role} consumer input ignored residency"
                active_role.append(role)
                try:
                    result = original(x, *a, **kw)
                    assert result.memory_config() == wanted, f"{role} module output ignored residency"
                    report["observed"].append(
                        dict(
                            operation="module_boundary",
                            role=role,
                            input_memory=str(wanted),
                            memory=str(result.memory_config()),
                        )
                    )
                    return result
                finally:
                    active_role.pop()

            return wrapped

        def inspect(name, original):
            def wrapped(*a, **kw):
                if name == "rms_norm" and opts.component == "decoder":
                    weight = kw.get("weight")
                    if weight is module.attention_norm.weight:
                        role = "attention"
                    elif weight is module.ff_norm.weight:
                        role = "mlp"
                    else:
                        raise AssertionError("Unknown decoder norm in role instrumentation")
                else:
                    role = active_role[-1] if active_role else "residual"
                wanted = (
                    residual_memory_config(a[0], Mode.DECODE, policy, mesh)
                    if name == "add" and role == "residual"
                    else policy.memory_config(Mode.DECODE, role)
                )
                sharded_role = (
                    role == "mlp" and name in ("linear", "mul") and policy.mlp_layout == "width_sharded"
                ) or (role == "attention" and name == "linear" and policy.attention_layout == "width_sharded")
                if sharded_role:
                    from models.tt_transformers.tt.auto_shard.mlp_local_layout import local_shape, width_config

                    input_wanted = width_config(local_shape(a[0]), getattr(policy, f"{role}_core_grid"))
                    assert a[0].memory_config() == input_wanted, f"{role} input is not on planned core shards"
                    wanted = kw["memory_config"]
                    assert wanted.is_sharded(), f"{role} compute output must be core-sharded"
                else:
                    input_wanted = wanted
                input_memory = str(a[0].memory_config())
                if name in ("linear", "mul", "add"):
                    assert a[0].memory_config() == input_wanted, f"{name} left/input tensor role mismatch"
                if name in ("mul", "add"):
                    assert a[1].memory_config() == wanted, f"{name} right operand role mismatch"
                result = original(*a, **kw)
                assert result.memory_config() == wanted, f"{name} output ignored {role} residency"
                report["observed"].append(
                    dict(operation=name, role=role, input_memory=input_memory, memory=str(result.memory_config()))
                )
                return result

            return wrapped

        def nrmse(got, want):
            return float(
                (got.float() - want.float()).square().mean().sqrt()
                / want.float().square().mean().sqrt().clamp_min(1e-12)
            )

        def cache_values(caches):
            return [download(t).permute(1, 0, 2, 3).reshape(kv_heads, 256, head_dim) for t in caches]

        inputs, expected, actuals, expected_caches = [], [], [], []
        for step in range(opts.steps):
            torch.manual_seed(9000 + step)
            host = torch.randn(1, 1, 1, dim).bfloat16()
            inputs.append(host)
            expected.append(reference(host, step))
            position_host = torch.tensor([step], dtype=torch.int32)
            rotation_host = torch.zeros(1, 32, dtype=torch.int64)
            rotation_host[0, : 2 if args.use_qk_fused else 1] = step
            x = upload(host)
            pos = upload(position_host, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            rot = upload(rotation_host, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            with ExitStack() as stack:
                stack.enter_context(patch.object(attention, "forward", inspect_module("attention", attention.forward)))
                if opts.component == "decoder":
                    stack.enter_context(
                        patch.object(module.feed_forward, "forward", inspect_module("mlp", module.feed_forward.forward))
                    )
                for op in ("linear", "mul", "rms_norm", "add"):
                    stack.enter_context(patch.object(ttnn, op, inspect(op, getattr(ttnn, op))))
                output = run(x, pos, rot, eager_cache)
            if opts.component == "decoder":
                target = residual_memory_config(output, Mode.DECODE, policy, mesh)
            assert output.memory_config() == target
            actual = download(output).reshape(1, 1, -1, dim)[:, :, :1]
            actuals.append(actual)
            pcc = correlation(actual, expected[-1])
            assert pcc >= 0.99, f"CPU-reference output PCC {pcc}"
            got_caches = cache_values(eager_cache)
            expected_caches.append([torch.stack(cpu_k, dim=1).clone(), torch.stack(cpu_v, dim=1).clone()])
            cache_pcc = []
            for got, want in zip(got_caches, expected_caches[-1]):
                cpcc = correlation(got[:, : step + 1], want)
                assert cpcc >= 0.99, f"KV cache PCC {cpcc}"
                assert not torch.count_nonzero(got[:, step + 1 :]), "Unexpected KV cache write position"
                cache_pcc.append(cpcc)
            row = dict(
                position=step,
                output_cpu_pcc=pcc,
                output_cpu_nrmse=nrmse(actual, expected[-1]),
                kv_cpu_pcc=cache_pcc,
                output_memory=str(output.memory_config()),
            )
            if opts.component == "decoder" and hasattr(module.feed_forward, "local_layout_plan"):
                report["mlp_plan"] = module.feed_forward.local_layout_plan.as_dict()
            if hasattr(attention, "attention_local_layout_plan"):
                report["attention_plan"] = attention.attention_local_layout_plan.as_dict()
            report["eager"].append(row)
            save()
            print("EAGER", json.dumps(row), flush=True)
            for tensor in (output, x, pos, rot):
                ttnn.deallocate(tensor)

        # Separate trace cache starts from the same zero state as eager. Reset it
        # again after warmup/capture so both trajectories have identical history.
        persistent_x = upload(inputs[0])
        persistent_pos = upload(torch.tensor([0], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        initial_rot = torch.zeros(1, 32, dtype=torch.int64)
        persistent_rot = upload(initial_rot, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        warm = run(persistent_x, persistent_pos, persistent_rot, trace_cache)
        ttnn.deallocate(warm)
        trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
        traced = run(persistent_x, persistent_pos, persistent_rot, trace_cache)
        ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
        for cache in trace_cache:
            ttnn.copy_host_to_device_tensor(upload(zero_cache, kv_dtype, device=None), cache)
        for step, host in enumerate(inputs):
            position_host = torch.tensor([step], dtype=torch.int32)
            rotation_host = initial_rot.clone()
            rotation_host[0, : 2 if args.use_qk_fused else 1] = step
            for h, d in (
                (upload(host, device=None), persistent_x),
                (upload(position_host, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, device=None), persistent_pos),
                (upload(rotation_host, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device=None), persistent_rot),
            ):
                ttnn.copy_host_to_device_tensor(h, d)
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
            got = download(traced).reshape(1, 1, -1, dim)[:, :, :1]
            torch.testing.assert_close(got, actuals[step], rtol=0, atol=0)
            for cache, want in zip(cache_values(trace_cache), expected_caches[step]):
                assert correlation(cache[:, : step + 1], want) >= 0.99
                assert not torch.count_nonzero(cache[:, step + 1 :])
            report["trace"].append(dict(position=step, exact_eager_match=True))
            save()
            print("TRACE position", step, "exact eager match", flush=True)
        ttnn.release_trace(mesh, trace_id)
        # Preserve tensors even when a later baseline comparison fails.
        tensor_path = opts.output.with_suffix(".pt")
        torch.save(
            dict(
                outputs=actuals,
                expected=expected,
                profile=opts.profile,
                policy=policy.as_dict(),
                implementation=opts.implementation,
                component=opts.component,
                mlp_layout=report["mlp_layout"],
                attention_layout=report["attention_layout"],
            ),
            tensor_path,
        )
        report["output_tensors"] = str(tensor_path)
        if opts.baseline:
            baseline = torch.load(opts.baseline, weights_only=True)
            if len(actuals) != len(baseline["outputs"]):
                raise ValueError("Baseline must have the same number of decode steps")
            if baseline.get("profile", opts.profile) != opts.profile:
                raise ValueError("Baseline must use the same execution profile")
            report["baseline_policy"] = baseline.get("policy")
            report["baseline_mlp_layout"] = baseline.get("mlp_layout")
            report["baseline_comparison"] = opts.baseline_comparison
            report["baseline_metrics"] = []
            if opts.baseline_comparison == "compute":
                if baseline.get("implementation") != opts.implementation or baseline.get("component") != opts.component:
                    raise ValueError("Compute comparison requires matching implementation/component")
                if "expected" not in baseline:
                    raise ValueError("Compute comparison requires a fresh baseline with CPU reference vectors")
            for step, (got, want) in enumerate(zip(actuals, baseline["outputs"])):
                row = dict(
                    position=step,
                    pcc=correlation(got, want),
                    nrmse=nrmse(got, want),
                    max_abs_diff=float((got - want).abs().max()),
                    baseline_cpu_nrmse=nrmse(want, expected[step]),
                    candidate_cpu_nrmse=nrmse(got, expected[step]),
                )
                row["cpu_nrmse_delta"] = row["candidate_cpu_nrmse"] - row["baseline_cpu_nrmse"]
                report["baseline_metrics"].append(row)
                save()
                if opts.baseline_comparison == "compute":
                    torch.testing.assert_close(baseline["expected"][step], expected[step], rtol=0, atol=0)
                    assert row["pcc"] >= 0.999, f"Compute baseline PCC {row}"
                    assert row["nrmse"] <= 0.05, f"Compute baseline NRMSE {row}"
                    assert row["cpu_nrmse_delta"] <= 0.01, f"CPU accuracy degradation {row}"
                else:
                    torch.testing.assert_close(got, want, rtol=0.05, atol=0.03)
            report["dram_l1_max_abs_diff"] = max(row["max_abs_diff"] for row in report["baseline_metrics"])
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if mesh is not None:
            import ttnn

            ttnn.close_mesh_device(mesh)
        if lock is not None:
            lock.close()
        save()


if __name__ == "__main__":
    main()
