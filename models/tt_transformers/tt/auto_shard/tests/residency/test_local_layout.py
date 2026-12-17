# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency, resolve_activation_residency
from models.tt_transformers.tt.auto_shard.local_layout import (
    ensure_residual_layout,
    legal_residual_core_grids,
    residual_l1_bytes,
    residual_memory_config,
    select_residual_core_grid,
    shard_geometry,
)
from models.tt_transformers.tt.auto_shard.width_shard_cost import residual_grid_cost
from models.tt_transformers.tt.auto_shard.tests.residency import test_execution as execution
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import L1, DRAM, Memory, Tensor


class LocalLayoutTests(unittest.TestCase):
    setUp = execution.ExecutionTests.setUp
    args = execution.ExecutionTests.args
    norm = execution.ExecutionTests.norm
    make_block = execution.ExecutionTests.make_block

    def configure(self):
        r = self.runtime
        r.get_device_tensors = lambda x: [SimpleNamespace(padded_shape=x.shape)]
        r.CoreGrid = lambda **kw: SimpleNamespace(**kw)
        r.ShardStrategy = SimpleNamespace(WIDTH="width", HEIGHT="height", BLOCK="block")
        r.ShardOrientation = SimpleNamespace(ROW_MAJOR="row")
        r.create_sharded_memory_config = lambda shape, core_grid, strategy, **kw: Memory(
            f"l1-sharded-{strategy}-{core_grid.x}x{core_grid.y}-{tuple(shape)}"
        )
        return SimpleNamespace(shape=(1, 1), compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8))

    def test_policy_validation_and_precedence(self):
        os.environ.update(
            AUTO_SHARD_RESIDUAL_MEM="l1",
            AUTO_SHARD_RESIDUAL_LAYOUT="width_sharded",
            AUTO_SHARD_RESIDUAL_CORE_GRID="4x1",
        )
        p = resolve_activation_residency()
        self.assertEqual(p.residual_core_grid, (4, 1))
        self.assertIn("width_sharded", p.describe())
        self.assertEqual(resolve_activation_residency("dram").residual_layout, "interleaved")
        self.assertEqual(resolve_activation_residency({"memory": "l1"}).residual_layout, "interleaved")
        for kw in [
            dict(residual_layout="bad"),
            dict(residual_layout="width_sharded"),
            dict(residual_core_grid=(4, 1)),
            dict(memory="l1", residual_layout="width_sharded", residual_core_grid="0x1"),
            dict(memory="l1", residual_layout="width_sharded", residual_core_grid=[True, 1]),
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                ActivationResidency(**kw)
        grid = [4, 1]
        p = ActivationResidency("l1", residual_layout="width_sharded", residual_core_grid=grid)
        grid[0] = 8
        self.assertEqual(p.residual_core_grid, (4, 1))

    def test_exact_geometry(self):
        self.assertEqual(shard_geometry((1, 1, 32, 2048), "width_sharded", (4, 1)), (32, 512))
        self.assertEqual(shard_geometry((1, 1, 128, 2048), "height_sharded", (2, 2)), (32, 2048))
        self.assertEqual(shard_geometry((1, 1, 64, 2048), "block_sharded", (2, 2)), (32, 1024))
        for shape, layout, grid in [
            ((1, 1, 32, 2048), "height_sharded", (4, 1)),
            ((1, 1, 32, 2048), "block_sharded", (2, 2)),
            ((1, 1, 32, 96), "width_sharded", (4, 1)),
        ]:
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                shard_geometry(shape, layout, grid)

    def test_shape_driven_residual_grids_are_capacity_aware(self):
        shape = (1, 1, 32, 2048)
        grids = legal_residual_core_grids(shape, hardware_grid=(8, 8), l1_capacity=131072)
        self.assertEqual(grids[0], (8, 8))
        self.assertIn((2, 1), grids)
        self.assertNotIn((1, 1), grids)
        selected = select_residual_core_grid(shape, "width_sharded", (8, 8), 131072)
        self.assertEqual(
            selected,
            min(grids, key=lambda grid: (residual_grid_cost(shape, grid).predicted_seconds, grid)),
        )
        self.assertGreater(
            residual_l1_bytes(shape, "width_sharded", (1, 1)),
            residual_l1_bytes(shape, "width_sharded", (8, 8)),
        )
        self.assertEqual(legal_residual_core_grids(shape, hardware_grid=(8, 8), l1_capacity=1), ())
        with self.assertRaises(ValueError):
            select_residual_core_grid(shape, "width_sharded", (8, 8), 1)

    def test_config_uses_local_shape_and_checks_bounds(self):
        mesh = self.configure()
        p = ActivationResidency("l1", residual_layout="width_sharded", residual_core_grid=(4, 1))
        x = Tensor(L1, (1, 1, 32, 2048))
        self.runtime.get_device_tensors = lambda _: [SimpleNamespace(padded_shape=(1, 1, 32, 1024))] * 2
        config = residual_memory_config(x, "decode", p, mesh)
        self.assertIn("(32, 256)", config)
        self.runtime.get_device_tensors = lambda _: [
            SimpleNamespace(padded_shape=(1, 1, 32, 1024)),
            SimpleNamespace(padded_shape=(1, 1, 32, 2048)),
        ]
        with self.assertRaises(ValueError):
            residual_memory_config(x, "decode", p, mesh)
        p = ActivationResidency("l1", residual_layout="width_sharded", residual_core_grid=(9, 1))
        with self.assertRaises(ValueError):
            residual_memory_config(x, "decode", p, mesh)

    def test_auto_grid_uses_padded_local_shape_and_capacity(self):
        mesh = self.configure()
        self.runtime.get_max_worker_l1_unreserved_size = lambda: 32768
        p = ActivationResidency("l1", residual_layout="width_sharded", residual_core_grid="auto")
        x = Tensor(L1, (1, 1, 32, 2048))
        self.runtime.get_device_tensors = lambda _: [SimpleNamespace(padded_shape=(1, 1, 32, 2048))]
        config = residual_memory_config(x, "decode", p, mesh)
        self.assertEqual(config, "l1-sharded-width-8x8-(32, 32)")

    def test_noop_alias_dtype_and_prefill(self):
        mesh = self.configure()
        p = ActivationResidency("l1", residual_layout="width_sharded", residual_core_grid=(2, 1))
        x = Tensor(L1, dtype="bf8")
        y = ensure_residual_layout(x, "decode", p, mesh)
        self.assertFalse(x.freed)
        self.assertEqual(y.dtype, "bf8")
        self.assertIs(ensure_residual_layout(y, "decode", p, mesh), y)
        self.assertIs(ensure_residual_layout(x, "prefill", p, mesh), x)

    def test_decoder_paths_and_gemma_norms_stay_interleaved(self):
        mesh = self.configure()
        original = self.runtime.add

        def add(x, y, **kw):
            self.assertTrue(x.is_sharded())
            self.assertEqual(x.memory_config(), y.memory_config())
            self.assertEqual(kw["memory_config"], x.memory_config())
            return original(x, y, **kw)

        self.runtime.add = add
        for layout in ("width_sharded", "height_sharded", "block_sharded"):
            for path, gemma in [("replicated", False), ("fused", False), ("stack", False), ("replicated", True)]:
                for optional in (False, True):
                    with self.subTest(layout=layout, path=path, gemma=gemma, optional=optional):
                        block = self.make_block("l1", path, gemma=gemma)
                        block.mesh_device = mesh
                        block.residency = ActivationResidency("l1", residual_layout=layout, residual_core_grid=(2, 2))
                        if gemma and not optional:
                            block.pre_ff_norm = block.post_ff_norm = None

                        def norm(x, **kw):
                            self.assertEqual(x.memory_config(), L1)
                            self.assertEqual(kw.get("memory_config"), L1)
                            return self.norm(x, **kw)

                        block.attention_norm = block.ff_norm = norm
                        if gemma and optional:
                            block.pre_ff_norm = block.post_ff_norm = norm
                        output = block.forward(Tensor(DRAM, (1, 1, 128, 256)), None, mode="decode")
                        self.assertTrue(output.is_sharded())

    def test_mixed_memory_roles_and_sharded_prefill_unchanged(self):
        mesh = self.configure()
        for gemma in (False, True):
            block = self.make_block("l1", "replicated", gemma=gemma)
            block.mesh_device = mesh
            block.residency = ActivationResidency(
                "dram", residual="l1", residual_layout="width_sharded", residual_core_grid=(2, 1)
            )

            def module(x, *a, **kw):
                self.assertEqual(x.memory_config(), DRAM)
                return Tensor(DRAM, x.shape)

            block.attention.forward = block.feed_forward.forward = module
            result = block.forward(Tensor(DRAM), None, mode="decode")
            self.assertTrue(result.is_sharded())
            # A valid decode-only layout must not request shards or output configs in prefill.
            self.runtime.calls.clear()
            result = block.forward(Tensor(DRAM), None, mode="prefill")
            for op, _, kw in self.runtime.calls:
                if op in ("add", "block_norm"):
                    self.assertNotIn("memory_config", kw)

    def test_model_normalizes_shards_before_final_gather_and_slice(self):
        cls = self.modules["model_auto_shard"].Transformer
        module = self.modules["model_auto_shard"]
        model = cls.__new__(cls)
        model.args = self.args()
        model.residency = ActivationResidency("l1", residual_layout="width_sharded", residual_core_grid=(2, 1))
        model.mesh_device = SimpleNamespace(shape=(1, 2))
        model._hidden_axis = model._fractured_axis = 1
        model._ccl_topology = "linear"
        model.layers = [lambda *a, **kw: Tensor(Memory("l1-sharded-width"))]
        seen = []

        def gather(x, *a, **kw):
            self.assertEqual(x.memory_config(), L1)
            seen.append("gather")
            return x

        original_slice = self.runtime.slice

        def sliced(x, *a):
            self.assertFalse(x.is_sharded())
            seen.append("slice")
            return original_slice(x, *a)

        def norm(x):
            self.assertEqual(x.memory_config(), DRAM)
            return x

        model.norm = norm
        model.lm_head = lambda x: x
        with patch.object(module, "all_gather", gather), patch.object(self.runtime, "slice", sliced):
            model.forward(Tensor(L1), None, get_last_token=0)
        self.assertEqual(seen, ["gather", "slice"])
