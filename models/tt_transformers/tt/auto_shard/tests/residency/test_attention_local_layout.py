import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency, resolve_activation_residency
from models.tt_transformers.tt.auto_shard.attention_local_layout import (
    plan_attention,
    projection,
    select_attention_plan,
    validate_scope,
)
from models.tt_transformers.tt.auto_shard.cost_model.block_execution import manual_requested
from models.tt_transformers.tt.auto_shard.tests.residency import test_mlp_local_layout as mlp_tests
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import DRAM, L1, SHARDED, Tensor


class AttentionLayoutTests(unittest.TestCase):
    setUp = mlp_tests.MLPLocalTests.setUp
    setup_runtime = mlp_tests.MLPLocalTests.setup_runtime

    def plan(self, dim=2048, heads=16, kv=4, head_dim=128, grid=(8, 1), **overrides):
        kw = dict(
            input_shape=(1, 1, 32, dim),
            qkv_shape=(1, 1, dim, (heads + 2 * kv) * head_dim),
            output_shape=(1, 1, heads * head_dim, dim),
            grid=grid,
            input_dtype="bf16",
            projection_dtype="bf8",
            num_heads=heads,
            num_kv_heads=kv,
            head_dim=head_dim,
            budget=262144,
        )
        kw.update(overrides)
        return plan_attention(**kw)

    def test_geometry_is_independent_of_model_name(self):
        for dim, heads, kv, hd in [
            (2048, 16, 4, 128),
            (4096, 32, 8, 128),
            (1536, 12, 2, 128),
            (1024, 16, 16, 64),
            (2048, 8, 4, 256),
        ]:
            for grid in ((4, 1), (8, 1)):
                with self.subTest(shape=(dim, heads, kv, hd), grid=grid):
                    plan = self.plan(dim, heads, kv, hd, grid)
                    self.assertEqual(plan.head_width, heads * hd)
                    self.assertLessEqual(plan.tensor_peak_bytes_per_core, plan.tensor_budget_bytes)
        for kw in [
            dict(grid=(3, 1)),
            dict(grid=(True, 1)),
            dict(num_kv_heads=3),
            dict(head_dim=65),
            dict(qkv_shape=(1, 1, 2048, 2048)),
            dict(input_shape=(1, 1, 64, 2048)),
            dict(budget=1),
            dict(qkv_block_w=3),
            dict(out_subblock_w=9),
            dict(input_dtype="invalid"),
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.plan(**kw)

    def test_select_attention_plan_ranks_feasible_grids_by_analytical_cost(self):
        plan = select_attention_plan(
            (1, 1, 32, 256), (1, 1, 256, 512), (1, 1, 256, 256),
            hardware_grid=(8, 8), input_dtype="bf16", projection_dtype="bf8",
            num_heads=2, num_kv_heads=1, head_dim=128, budget=262144,
            capacity=1499136,
        )
        self.assertEqual(plan.grid, (2, 2))
        self.assertLessEqual(plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes, 1499136)

    def test_policy_manual_precedence_and_rejections(self):
        os.environ.update(
            AUTO_SHARD_ATTENTION_MEM="l1",
            AUTO_SHARD_ATTENTION_LAYOUT="width_sharded",
            AUTO_SHARD_ATTENTION_CORE_GRID="4x1",
        )
        p = resolve_activation_residency()
        self.assertEqual(p.attention_core_grid, (4, 1))
        self.assertIn("attention_layout=width_sharded", p.describe())
        self.assertTrue(manual_requested())
        with patch.dict(os.environ, {"AUTO_SHARD_ATTENTION_QKV_DTYPE": "bfloat16"}, clear=True):
            self.assertEqual(resolve_activation_residency().attention_qkv_dtype, "bfloat16")
        with patch.dict(os.environ, {"AUTO_SHARD_ATTENTION_LAYOUT": "interleaved"}, clear=True):
            self.assertTrue(manual_requested())
        self.assertEqual(resolve_activation_residency("dram").attention_layout, "interleaved")
        for kw in [
            dict(attention_layout="height_sharded"),
            dict(attention_core_grid=(4, 1)),
            dict(attention_layout="width_sharded"),
            dict(attention_l1_tensor_budget_bytes=True),
            dict(attention_qkv_block_w=2),
            dict(attention_qkv_dtype="bf8"),
            dict(attention_qkv_memory="l1"),
            dict(attention="l1", attention_layout="width_sharded", attention_core_grid="4x0"),
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                ActivationResidency(**kw)

    def module(self, bias=False):
        cls = self.modules["attention_auto_shard"].Attention
        m = cls.__new__(cls)
        m.residency = ActivationResidency(
            "dram", attention="l1", attention_layout="width_sharded", attention_core_grid=(2, 1)
        )
        m.mesh_device = SimpleNamespace(shape=(1, 1), compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8))
        m.args = SimpleNamespace(
            get_attn_create_head_output_mem_config=lambda *a: SHARDED,
            get_norm_config=lambda *a: None,
            get_attn_sdpa_decode_program_config=lambda *a: None,
            get_attn_sdpa_output_mem_config=lambda *a: SHARDED,
        )
        m.wqkv = Tensor(DRAM, (1, 1, 64, 192))
        m.wo = Tensor(DRAM, (1, 1, 64, 64))
        m.wqkv_bias_decode = [Tensor(DRAM, (1, 1, 32, 192))] if bias else None
        m.tile_size = 32
        m.ccl_dtype = "bf8"
        m.ccl_topology = "linear"
        m.tt_ccl = None
        m.sharding = SimpleNamespace(reduce_col_over=None, reduce_row_over=None)
        m.li_qkv_decode_compute_kernel_cfg = m.li_o_decode_compute_kernel_cfg = None
        m.sdpa_decode_compute_kernel_cfg = None
        m.batch_size_per_device_group = 1
        m.n_local_heads = m.n_local_kv_heads = 1
        m.head_dim = 64
        m.q_norm = m.k_norm = lambda x, **kw: x
        m.rotary_embedding_decode = lambda q, k, *a: (q, k)
        m.layer_past = [Tensor(DRAM), Tensor(DRAM)]
        m.use_qk_fused = False
        m.scale = 1
        m.sliding_window = None
        return m

    def test_real_attention_dispatch_shards_both_projections_and_preserves_bias(self):
        self.setup_runtime()
        for bias in (False, True):
            self.runtime.calls.clear()
            m = self.module(bias)
            result = m.forward_decode(Tensor(L1), None)
            self.assertEqual(result.memory_config(), L1)
            linears = [(source, kw) for op, source, kw in self.runtime.calls if op == "linear"]
            self.assertEqual(len(linears), 2)
            for source, kw in linears:
                self.assertTrue(source.is_sharded())
                self.assertTrue(kw["memory_config"].is_sharded())
                self.assertEqual(kw["program_config"].compute_with_storage_grid_size, (2, 1))
            self.assertIs(linears[0][1]["bias"], m.wqkv_bias_decode[0] if bias else None)
            self.assertEqual(m.attention_local_layout_plan.qkv_width, 192)
            self.assertEqual([kw["memory_config"] for op, _, kw in self.runtime.calls if op == "sdpa"], [DRAM])

    def test_auto_grid_is_selected_and_pinned_for_both_projections(self):
        self.setup_runtime()
        m = self.module()
        m.residency = ActivationResidency(
            "dram", attention="l1", attention_layout="width_sharded", attention_core_grid="auto"
        )
        m.forward_decode(Tensor(L1), None)
        self.assertEqual(m.attention_local_layout_plan.grid, (1, 1))
        linears = [kw for op, _, kw in self.runtime.calls if op == "linear"]
        self.assertEqual(len(linears), 2)
        self.assertTrue(all(kw["program_config"].compute_with_storage_grid_size == (1, 1) for kw in linears))

    def test_bfloat16_qkv_policy_covers_projection_and_collective(self):
        self.setup_runtime()
        m = self.module()
        m.residency = ActivationResidency(
            "dram",
            attention="l1",
            attention_layout="width_sharded",
            attention_core_grid=(2, 1),
            attention_qkv_dtype="bfloat16",
        )
        m.forward_decode(Tensor(L1), None)
        linears = [kw for op, _, kw in self.runtime.calls if op == "linear"]
        self.assertEqual(linears[0]["dtype"], "bf16")
        self.assertEqual(linears[1]["dtype"], "bf8")

    def test_interleaved_direct_l1_qkv_pins_program_without_changing_dram(self):
        self.setup_runtime()
        self.runtime.MatmulMultiCoreReuseMultiCastProgramConfig = lambda **kw: SimpleNamespace(**kw)
        m = self.module()
        m.residency = ActivationResidency("dram", attention="l1")
        m.forward_decode(Tensor(L1), None)
        qkv = [kw for op, _, kw in self.runtime.calls if op == "linear"][0]
        self.assertEqual(qkv["memory_config"], L1)
        self.assertEqual(qkv["program_config"].compute_with_storage_grid_size, (8, 8))
        self.assertEqual(qkv["program_config"].per_core_M, 1)
        self.assertEqual(qkv["program_config"].per_core_N, 1)
        self.runtime.calls.clear()
        m = self.module()
        m.residency = ActivationResidency()
        m.forward_decode(Tensor(DRAM), None)
        qkv = [kw for op, _, kw in self.runtime.calls if op == "linear"][0]
        self.assertNotIn("program_config", qkv)

    def test_scope_capacity_and_borrowed_input(self):
        self.setup_runtime()
        m = self.module()
        x = Tensor(L1)
        projection(m, x, m.wqkv, None)
        self.assertFalse(x.freed)
        self.runtime.get_max_worker_l1_unreserved_size = lambda: 1024
        with self.assertRaisesRegex(ValueError, "unreserved L1"):
            projection(m, x, m.wqkv, None)
        m.residency = ActivationResidency(
            "l1", attention_layout="width_sharded", attention_core_grid=(2, 1), attention_out_subblock_w=8
        )
        with self.assertRaisesRegex(ValueError, "FP32"):
            projection(m, x, m.wqkv, SimpleNamespace(fp32_dest_acc_en=True))
        with self.assertRaisesRegex(ValueError, "reference backend"):
            validate_scope(m, optimized=True)
        m.args.max_batch_size = 2
        with self.assertRaisesRegex(ValueError, "batch 1"):
            validate_scope(m)
        m.args.max_batch_size = 1
        m.mesh_device.shape = (1, 2)
        validate_scope(m)
        m.mesh_device.shape = (1, 1)
        m.residency = ActivationResidency("l1", attention_layout="width_sharded", attention_core_grid=(9, 1))
        with self.assertRaisesRegex(ValueError, "physical grid"):
            validate_scope(m)

    def test_distinct_blocks_reach_each_projection_program(self):
        self.setup_runtime()
        m = self.module()
        m.wqkv = Tensor(DRAM, (1, 1, 256, 768))
        m.wo = Tensor(DRAM, (1, 1, 256, 256))
        m.n_local_heads = m.n_local_kv_heads = 4
        m.residency = ActivationResidency(
            "l1",
            attention_layout="width_sharded",
            attention_core_grid=(2, 1),
            attention_qkv_block_w=2,
            attention_output_block_w=4,
            attention_out_subblock_w=2,
        )
        x = Tensor(L1, (1, 1, 32, 256))
        projection(m, x, m.wqkv, None)
        projection(m, x, m.wo, None, output=True)
        programs = [kw["program_config"] for op, _, kw in self.runtime.calls if op == "linear"]
        self.assertEqual([pc.in0_block_w for pc in programs], [2, 4])
        self.assertEqual([pc.out_subblock_w for pc in programs], [2, 2])

    def test_static_l1_overlap_retries_with_ttnn_program_selection(self):
        self.setup_runtime()
        original_linear = self.runtime.linear
        attempts = []

        def linear(x, w, **kw):
            attempts.append(kw.get("program_config"))
            if kw.get("program_config") is not None:
                raise RuntimeError("Statically allocated circular buffers clash with L1 buffers")
            return original_linear(x, w, **kw)

        self.runtime.linear = linear
        m = self.module()
        output = projection(m, Tensor(L1), m.wqkv, None)
        self.assertEqual(output.memory_config(), L1)
        self.assertEqual(len(attempts), 2)
        self.assertIsNotNone(attempts[0])
        self.assertIsNone(attempts[1])


if __name__ == "__main__":
    unittest.main()
