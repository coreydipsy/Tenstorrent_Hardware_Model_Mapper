# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency, resolve_activation_residency
from models.tt_transformers.tt.auto_shard.mlp_local_layout import plan_mlp, select_mlp_plan
from models.tt_transformers.tt.auto_shard.tests.residency import test_execution as execution
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import Tensor, Memory, DRAM, L1


class MLPLocalTests(unittest.TestCase):
    setUp = execution.ExecutionTests.setUp

    def test_policy_and_environment_contract(self):
        os.environ.update(
            AUTO_SHARD_MLP_MEM="l1", AUTO_SHARD_MLP_LAYOUT="width_sharded", AUTO_SHARD_MLP_CORE_GRID="8x1"
        )
        p = resolve_activation_residency()
        self.assertEqual(p.mlp_core_grid, (8, 1))
        self.assertIn("mlp_layout=width_sharded", p.describe())
        self.assertEqual(resolve_activation_residency("dram").mlp_layout, "interleaved")
        os.environ["MLP_FF2_CORES"] = "4"
        with self.assertRaises(ValueError):
            resolve_activation_residency()
        self.assertIs(resolve_activation_residency(p), p)
        for kw in [
            dict(mlp_layout="block_sharded"),
            dict(mlp_layout="width_sharded"),
            dict(mlp_core_grid=(8, 1)),
            dict(mlp="l1", mlp_layout="width_sharded", mlp_core_grid="8x0"),
            dict(mlp_l1_tensor_budget_bytes=True),
            dict(mlp_l1_tensor_budget_bytes=0),
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                ActivationResidency(**kw)
        grid = [8, 1]
        p = ActivationResidency("l1", mlp_layout="width_sharded", mlp_core_grid=grid)
        grid[0] = 4
        self.assertEqual(p.mlp_core_grid, (8, 1))

    def plan(self, **overrides):
        kw = dict(
            input_shape=(1, 1, 32, 2048),
            col_shape=(1, 1, 2048, 8192),
            row_shape=(1, 1, 8192, 2048),
            grid=(8, 1),
            input_dtype="bf16",
            projection_dtype="bf8",
            product_dtype="bf8",
            budget=262144,
        )
        kw.update(overrides)
        return plan_mlp(**kw)

    def test_pure_geometry_and_capacity(self):
        p = self.plan()
        self.assertEqual(p.tensor_peak_bytes_per_core, 139264)
        self.assertEqual(dict(p.stages)["product"], 104448)
        p = self.plan(col_shape=(1, 1, 2048, 16384), optimized=True)
        self.assertEqual(p.tensor_peak_bytes_per_core, 208896)
        for kw in [
            dict(input_shape=(1, 1, 64, 2048)),
            dict(grid=(3, 1)),
            dict(col_shape=(1, 1, 1024, 8192)),
            dict(row_shape=(1, 1, 4096, 2048)),
            dict(row_reduce_factor=3),
            dict(budget=100),
            dict(input_dtype="unknown"),
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.plan(**kw)

    def test_select_mlp_plan_ranks_feasible_grids_by_analytical_cost(self):
        plan = select_mlp_plan(
            (1, 1, 32, 256), (1, 1, 256, 1024), (1, 1, 1024, 256),
            hardware_grid=(8, 8), input_dtype="bf16", projection_dtype="bf8",
            product_dtype="bf8", budget=262144, capacity=1499136,
        )
        self.assertEqual(plan.grid, (2, 4))
        self.assertLessEqual(plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes, 1499136)

    def setup_runtime(self):
        r = self.runtime
        r.get_device_tensors = lambda x: [SimpleNamespace(padded_shape=x.shape)]
        r.CoreGrid = lambda **kw: SimpleNamespace(**kw)
        r.ShardStrategy = SimpleNamespace(WIDTH="width")
        r.ShardOrientation = SimpleNamespace(ROW_MAJOR="row")
        r.create_sharded_memory_config = lambda shape, core_grid, **kw: Memory(
            f"l1-sharded-{core_grid.x}x{core_grid.y}-{tuple(shape)}"
        )
        r.MatmulMultiCoreReuseMultiCast1DProgramConfig = lambda **kw: SimpleNamespace(**kw)
        r.get_max_worker_l1_unreserved_size = lambda: 1499136
        self.reductions = []

        def reduce(x, mesh, axis, replicate, **kw):
            if axis is None or mesh.shape[axis] == 1:
                return x
            self.assertEqual(x.memory_config(), L1)
            self.reductions.append((axis, replicate))
            shape = list(x.shape)
            if not replicate:
                shape[-1] //= mesh.shape[axis]
            return Tensor(L1, tuple(shape), x.dtype)

        self.ccl_patch = patch.object(self.modules["ccl_auto_shard"], "all_reduce", reduce)
        self.ccl_patch.start()
        self.addCleanup(self.ccl_patch.stop)

    def module(self, optimized=False, mesh=(1, 1)):
        name = "mlp_auto_shard_optimized" if optimized else "mlp_auto_shard"
        m = self.modules[name].MLP.__new__(self.modules[name].MLP)
        m.residency = ActivationResidency("l1", mlp_layout="width_sharded", mlp_core_grid=(2, 1))
        m.mesh_device = SimpleNamespace(shape=mesh, compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8))
        m.w1 = m.w3 = Tensor(DRAM, (1, 1, 256, 1024))
        m.w1_w3 = Tensor(DRAM, (1, 1, 256, 2048))
        m.w2 = Tensor(DRAM, (1, 1, 1024, 256))
        m.activation_dtype = None
        m.ccl_dtype = "bf8"
        m.activation_type = "silu"
        m.li_ff1_3_compute_kernel_cfg = m.li_ff2_compute_kernel_cfg = None
        m.ccl_topology = "linear"
        m.args = SimpleNamespace(prefill_len_cutoff=1024)
        m.tt_ccl = None
        m.sharding = SimpleNamespace(
            reduce_col_over=1 if mesh[1] > 1 else None, reduce_row_over=1 if mesh[1] > 1 else None
        )
        return m

    def test_actual_modules_shard_compute_and_stage_collectives(self):
        self.setup_runtime()
        original_mul = self.runtime.mul

        def mul(a, b, **kw):
            self.assertTrue(a.is_sharded())
            self.assertEqual(a.memory_config(), b.memory_config())
            return original_mul(a, b, **kw)

        self.runtime.mul = mul
        for optimized in (False, True):
            for mesh in ((1, 1), (1, 2)):
                with self.subTest(optimized=optimized, mesh=mesh):
                    self.runtime.calls.clear()
                    self.reductions.clear()
                    m = self.module(optimized, mesh)
                    x = Tensor(L1, (1, 1, 32, 256))
                    output = m.forward(x, "decode")
                    self.assertEqual(output.memory_config(), L1)
                    self.assertTrue(x.freed)
                    self.assertEqual(output.shape[-1], 256 if mesh == (1, 1) else 128)
                    linears = [kw for op, _, kw in self.runtime.calls if op == "linear"]
                    self.assertEqual(len(linears), 2 if optimized else 3)
                    for kw in linears:
                        self.assertTrue(kw["memory_config"].is_sharded())
                        pc = kw["program_config"]
                        self.assertEqual(pc.compute_with_storage_grid_size, (2, 1))
                        self.assertEqual(pc.in0_block_w, 1)
                    self.assertEqual(len(self.reductions), (2 if optimized else 3) if mesh == (1, 2) else 0)

    def test_distinct_projection_blocks_reach_actual_programs(self):
        self.setup_runtime()
        for optimized in (False, True):
            self.runtime.calls.clear()
            m = self.module(optimized)
            m.residency = ActivationResidency(
                "l1", mlp_layout="width_sharded", mlp_core_grid=(2, 1),
                mlp_gate_block_w=2, mlp_down_block_w=4, mlp_out_subblock_w=2,
            )
            m.forward(Tensor(L1, (1, 1, 32, 256)), "decode")
            programs = [kw["program_config"] for op, _, kw in self.runtime.calls if op == "linear"]
            self.assertEqual([pc.in0_block_w for pc in programs], [2, 4] if optimized else [2, 2, 4])
            self.assertTrue(all(pc.out_subblock_w == 2 for pc in programs))

    def test_auto_grid_is_selected_and_pinned_for_all_projections(self):
        self.setup_runtime()
        m = self.module()
        m.residency = ActivationResidency("l1", mlp_layout="width_sharded", mlp_core_grid="auto")
        m.forward(Tensor(L1, (1, 1, 32, 256)), "decode")
        self.assertEqual(m.local_layout_plan.grid, (2, 4))
        programs = [kw["program_config"] for op, _, kw in self.runtime.calls if op == "linear"]
        self.assertTrue(programs)
        self.assertTrue(all(pc.compute_with_storage_grid_size == (2, 4) for pc in programs))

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
        output = self.module().forward(Tensor(L1, (1, 1, 32, 256)), "decode")
        self.assertEqual(output.memory_config(), L1)
        self.assertEqual(len(attempts), 6)
        self.assertTrue(all(attempts[i] is not None and attempts[i + 1] is None for i in range(0, 6, 2)))

    def test_invalid_plan_fails_before_mlp_allocates(self):
        self.setup_runtime()
        m = self.module()
        m.residency = ActivationResidency(
            "l1", mlp_layout="width_sharded", mlp_core_grid=(2, 1), mlp_l1_tensor_budget_bytes=1
        )
        x = Tensor(DRAM, (1, 1, 32, 256))
        with self.assertRaises(ValueError):
            m.forward(x, "decode")
        self.assertEqual(self.runtime.calls, [])
        self.assertFalse(x.freed)
        m = self.module()
        self.runtime.get_max_worker_l1_unreserved_size = lambda: 1024
        with self.assertRaises(ValueError):
            m.forward(x, "decode")
        self.assertEqual(self.runtime.calls, [])

    def test_prefill_and_borrowed_input(self):
        self.setup_runtime()
        from models.tt_transformers.tt.auto_shard import mlp_local_layout

        for optimized in (False, True):
            m = self.module(optimized)
            x = Tensor(DRAM, (1, 1, 32, 256))
            m.forward(x, "decode")
            self.assertFalse(x.freed)
            self.runtime.calls.clear()
            with patch.object(mlp_local_layout, "execute", side_effect=AssertionError("Prefill used decode candidate")):
                output = m.forward(Tensor(DRAM, (1, 1, 32, 256)), "prefill")
            self.assertEqual(output.memory_config(), DRAM)
            for op, _, kw in self.runtime.calls:
                if op == "linear":
                    self.assertEqual(kw["memory_config"], DRAM)

    def test_input_lifetime_matches_capacity_envelope(self):
        self.setup_runtime()
        p = self.plan(
            input_shape=(1, 1, 32, 4096),
            col_shape=(1, 1, 4096, 1024),
            row_shape=(1, 1, 1024, 4096),
            grid=(4, 1),
            input_dtype="bf16",
            projection_dtype="bf16",
            product_dtype="bf16",
        )
        self.assertEqual(dict(p.stages)["input_conversion"], 131072)
        self.assertGreaterEqual(p.tensor_peak_bytes_per_core, 131072)
        original_linear = self.runtime.linear
        for optimized in (False, True):
            m = self.module(optimized)
            original = Tensor(L1, (1, 1, 32, 256))
            projected_inputs = []

            def linear(x, w, **kw):
                self.assertTrue(original.freed, "Owned interleaved input must be released after conversion")
                self.assertFalse(x.freed)
                if x.shape[-1] == 256:
                    projected_inputs.append(x)
                return original_linear(x, w, **kw)

            def mul(a, b, **kw):
                self.assertTrue(all(x.freed for x in projected_inputs))
                return self.runtime.output("mul", a, **kw)

            with patch.object(self.runtime, "linear", linear), patch.object(self.runtime, "mul", mul):
                m.forward(original, "decode")
