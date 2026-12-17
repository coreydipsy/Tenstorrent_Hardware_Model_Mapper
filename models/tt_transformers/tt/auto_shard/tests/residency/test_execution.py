# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Execute production forward methods with recording operators and no accelerator.

These checks verify requested residency and dispatch, not kernel compatibility,
capacity, numerical correctness or trace behavior.
"""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import DRAM, L1, SHARDED, Mode, ModuleLoader, Tensor


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        loader = ModuleLoader()
        self.addCleanup(loader.__exit__, None, None, None)
        self.loader = loader.__enter__()
        self.runtime = loader.runtime
        self.modules = loader.loaded
        # Multi-chip operators record requested configs, without simulating values.
        for name in ("all_gather", "reduce_scatter", "mesh_partition"):
            setattr(self.runtime, name, lambda x, _name=name, **kw: self.runtime.output(_name, x, **kw))

    def args(self):
        return SimpleNamespace(
            decoders_optimizations=SimpleNamespace(get_tensor_dtype=lambda **kw: "bf16"),
            get_lm_head_input_mem_config=lambda *a: SHARDED,
            prefill_len_cutoff=1024,
        )

    def norm(self, x, **kwargs):
        return self.runtime.output("block_norm", x, **kwargs)

    def make_block(self, memory, path, mesh=(1, 1), gemma=False):
        name = "decoder_gemma_auto_shard" if gemma else "decoder_auto_shard"
        cls = self.modules[name].GemmaTransformerBlock if gemma else self.modules[name].TransformerBlock
        block = cls.__new__(cls)
        block.args = self.args()
        block.residency = ActivationResidency(memory)
        block.mesh_device = SimpleNamespace(shape=mesh)
        block.ccl_topology = "linear"
        block.layer_num = 0
        block.stack_fractured = path == "stack"
        block.fuse_residual = path == "fused"
        block._fuse_axis = 1 if path != "replicated" else None
        block._output_axis = lambda sharding: None
        sharding = SimpleNamespace(reduce_col_over=None)

        def module_forward(x, *a, **kwargs):
            mode = a[3] if len(a) > 3 else a[0]
            expected = block.residency.memory_config(mode)
            self.assertEqual(x.memory_config(), expected)
            return Tensor(expected, x.shape, x.dtype)

        block.attention = SimpleNamespace(sharding=sharding, is_sliding=False, forward=module_forward)
        block.feed_forward = SimpleNamespace(sharding=sharding, forward=module_forward)
        block.attention_norm = block.ff_norm = self.norm
        if gemma:
            block.pre_ff_norm = block.post_ff_norm = self.norm
        return block

    def test_decoder_paths_follow_policy_after_environment_changes(self):
        for memory, target in (("dram", DRAM), ("l1", L1)):
            for path, mesh in (("replicated", (1, 1)), ("replicated", (2, 2)),
                               ("fused", (1, 2)), ("stack", (1, 2))):
                with self.subTest(memory=memory, path=path, mesh=mesh):
                    self.runtime.calls.clear()
                    block = self.make_block(memory, path, mesh)
                    os.environ["AUTO_SHARD_ACT_MEM"] = "invalid-after-construction"
                    output = block.forward(Tensor(SHARDED), None, mode="decode")
                    self.assertEqual(output.memory_config(), target)
                    relevant = [kw for op, _, kw in self.runtime.calls if op in ("add", "block_norm")]
                    self.assertEqual(len(relevant), 4)
                    self.assertTrue(all(kw.get("memory_config") == target for kw in relevant))

    def test_gemma_override_follows_policy(self):
        for memory, target in (("dram", DRAM), ("l1", L1)):
            for mesh in ((1, 1), (2, 2)):
                with self.subTest(memory=memory, mesh=mesh):
                    block = self.make_block(memory, "replicated", mesh, gemma=True)
                    self.assertEqual(block.forward(Tensor(SHARDED), None).memory_config(), target)

    def test_prefill_does_not_override_norm_add_or_input_lifetime(self):
        for gemma in (False, True):
            block = self.make_block("l1", "replicated", gemma=gemma)
            self.runtime.calls.clear()
            source = Tensor(DRAM)
            block.forward(source, None, mode=Mode.PREFILL)
            for op, _, kwargs in self.runtime.calls:
                if op in ("block_norm", "add"):
                    self.assertNotIn("memory_config", kwargs)
            self.assertFalse(source.freed)

    def test_noop_collective_itself_does_not_guarantee_residency(self):
        ccl = self.modules["ccl_auto_shard"]
        source = Tensor(SHARDED)
        for axis in (None, 1):
            self.assertIs(ccl.all_gather(source, SimpleNamespace(shape=(1, 1)), axis, memory_config=L1), source)
            self.assertIs(ccl.partition(source, SimpleNamespace(shape=(1, 1)), axis, memory_config=L1), source)

    def test_stack_entry_and_final_head_handoff(self):
        cls = self.modules["model_auto_shard"].Transformer
        for memory, target in (("dram", DRAM), ("l1", L1)):
            for fractured_axis, mesh in ((None, (1, 1)), (None, (2, 2)), (1, (1, 2))):
                with self.subTest(memory=memory, axis=fractured_axis, mesh=mesh):
                    model = cls.__new__(cls)
                    model.args = self.args()
                    model.residency = ActivationResidency("l1" if memory == "dram" else "dram", residual=memory)
                    model.mesh_device = SimpleNamespace(shape=mesh)
                    model._hidden_axis = 1 if mesh != (1, 1) else None
                    model._fractured_axis = fractured_axis
                    model._ccl_topology = "linear"
                    seen = []

                    def layer(x, *a, **kw):
                        seen.append(x.memory_config())
                        return Tensor(target)

                    def final_norm(x):
                        self.assertEqual(x.memory_config(), DRAM)
                        return x

                    def lm_head(x):
                        self.assertEqual(x.memory_config(), SHARDED)
                        return x

                    model.layers = [layer]
                    model.norm = final_norm
                    model.lm_head = lm_head
                    model.forward(Tensor(SHARDED), None)
                    self.assertEqual(seen, [target])

    def test_model_freezes_policy_before_base_builds_layers(self):
        module = self.modules["model_auto_shard"]
        module._AutoShardRMSNorm = lambda **kw: None
        args = SimpleNamespace(
            ccl_topology=lambda: "linear", dim=64, norm_eps=1e-5,
            rms_norm_add_unit_offset=False, get_state_dict_prefix=lambda *a: "",
        )
        os.environ["AUTO_SHARD_ACT_MEM"] = "l1"
        model = module.Transformer(args=args, state_dict={}, mesh_device=SimpleNamespace(shape=(1, 1)))
        self.assertIs(model.policy_seen_by_base, model.residency)
        self.assertEqual(model.residency.memory, "l1")

    def test_local_and_distributed_norm_outputs(self):
        cls = self.modules["rmsnorm_auto_shard"].RMSNorm
        for axis in (None, 1):
            for target in (DRAM, L1):
                norm = cls.__new__(cls)
                norm.axis = axis
                norm.eps = 1e-5
                norm.weight = Tensor(DRAM)
                norm.compute_kernel_config = None
                norm.mesh_device = SimpleNamespace(shape=(1, 1))
                self.assertEqual(norm.forward(Tensor(L1), memory_config=target).memory_config(), target)
                self.assertEqual(norm.forward(Tensor(L1)).memory_config(), L1)

    def test_reference_and_optimized_mlp_forward(self):
        for name in ("mlp_auto_shard", "mlp_auto_shard_optimized"):
            for memory, target in (("dram", DRAM), ("l1", L1)):
                with self.subTest(module=name, memory=memory):
                    cls = self.modules[name].MLP
                    mlp = cls.__new__(cls)
                    mlp.residency = ActivationResidency("l1" if memory == "dram" else "dram", mlp=memory)
                    mlp.args = self.args()
                    mlp.mesh_device = SimpleNamespace(shape=(1, 1))
                    mlp.tt_ccl = None
                    mlp.sharding = SimpleNamespace(reduce_col_over=None, reduce_row_over=None)
                    mlp.ccl_dtype = "bf8"
                    mlp.ccl_topology = "linear"
                    mlp.activation_dtype = "bf8"
                    mlp.activation_type = "silu"
                    mlp.li_ff1_3_compute_kernel_cfg = mlp.li_ff2_compute_kernel_cfg = None
                    mlp.w1 = mlp.w3 = Tensor(DRAM, shape=(1, 1, 64, 128))
                    mlp.w1_w3 = Tensor(DRAM, shape=(1, 1, 64, 256))
                    mlp.w2 = Tensor(DRAM, shape=(1, 1, 128, 64))
                    self.runtime.calls.clear()
                    output = mlp.forward(Tensor(SHARDED), "decode")
                    self.assertEqual(output.memory_config(), target)
                    for op, source, kwargs in self.runtime.calls:
                        if op in ("linear", "mul"):
                            self.assertEqual(source, target)
                            self.assertEqual(kwargs["memory_config"], target)

    def test_reference_and_optimized_attention_decode_preserve_staging(self):
        self.runtime.MatmulMultiCoreReuseMultiCastProgramConfig = lambda **kw: SimpleNamespace(**kw)
        for name in ("attention_auto_shard", "attention_auto_shard_optimized"):
            for memory, target in (("dram", DRAM), ("l1", L1)):
                with self.subTest(module=name, memory=memory):
                    cls = self.modules[name].Attention
                    attn = cls.__new__(cls)
                    attn.residency = ActivationResidency("l1" if memory == "dram" else "dram", attention=memory)
                    attn.args = SimpleNamespace(
                        get_attn_create_head_output_mem_config=lambda *a: SHARDED,
                        get_norm_config=lambda *a: None,
                        get_attn_sdpa_decode_program_config=lambda *a: None,
                        get_attn_sdpa_output_mem_config=lambda *a: SHARDED,
                    )
                    attn.mesh_device = SimpleNamespace(
                        shape=(1, 1),
                        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
                    )
                    attn.tt_ccl = None
                    attn.sharding = SimpleNamespace(reduce_col_over=None, reduce_row_over=None)
                    attn.ccl_dtype = "bf8"
                    attn.ccl_topology = "linear"
                    attn.wqkv_bias_decode = None
                    attn.wqkv = Tensor(DRAM, shape=(1, 1, 64, 192))
                    attn.wo = Tensor(DRAM, shape=(1, 1, 64, 64))
                    attn.li_qkv_decode_compute_kernel_cfg = attn.li_o_decode_compute_kernel_cfg = None
                    attn.sdpa_decode_compute_kernel_cfg = None
                    attn.batch_size_per_device_group = 1
                    attn.n_local_heads = attn.n_local_kv_heads = 1
                    attn.q_norm = attn.k_norm = lambda x, **kw: x
                    attn.rotary_embedding_decode = lambda q, k, *a: (q, k)
                    attn.layer_past = [Tensor(DRAM), Tensor(DRAM)]
                    attn.use_qk_fused = False
                    attn.scale = 1
                    attn.sliding_window = None
                    self.runtime.calls.clear()
                    output = attn.forward(Tensor(SHARDED), None, mode="decode")
                    self.assertEqual(output.memory_config(), target)
                    linear = [kw for op, _, kw in self.runtime.calls if op == "linear"]
                    self.assertEqual([kw["memory_config"] for kw in linear], [target, target])
                    sdpa = [kw for op, _, kw in self.runtime.calls if op == "sdpa"]
                    self.assertEqual(sdpa[0]["memory_config"], DRAM)
