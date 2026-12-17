# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

from models.tt_transformers.tt.auto_shard.width_shard_cost import (
    DEFAULT_RATES,
    _layout_exchange,
    _mcast_input,
    attention_grid_cost,
    mlp_grid_cost,
    residual_grid_cost,
    record_program_execution,
)


class WidthShardCostTests(unittest.TestCase):
    def test_multicast_cost_counts_remote_shards_and_shared_links(self):
        remote, link_bytes, max_link_bytes, hops = _mcast_input(1000, (2, 1))
        self.assertEqual(remote, 500)
        self.assertEqual(link_bytes, 1000)
        self.assertEqual(max_link_bytes, 1000)
        self.assertEqual(hops, 1)

    def test_redistribution_is_not_mistaken_for_multicast_replication(self):
        remote, link_bytes, max_link_bytes, hops = _layout_exchange(1000, (2, 1))
        self.assertEqual(remote, 500)
        self.assertEqual(link_bytes, 500)
        self.assertEqual(max_link_bytes, 500)
        self.assertEqual(hops, 1)

    def test_rectangular_geometry_changes_route_cost(self):
        line = residual_grid_cost((1, 1, 32, 2048), (1, 4))
        rectangle = residual_grid_cost((1, 1, 32, 2048), (2, 2))
        self.assertEqual(line.active_cores, rectangle.active_cores)
        self.assertNotEqual(line.mean_route_hops, rectangle.mean_route_hops)
        self.assertGreater(line.layout_link_bytes, 0)
        self.assertGreater(rectangle.layout_link_bytes, 0)

    def test_each_role_exposes_cost_breakdown_and_per_core_work(self):
        mlp = mlp_grid_cost(
            (1, 1, 32, 1536),
            (1, 1, 1536, 8960),
            (1, 1, 8960, 1536),
            (8, 1),
        )
        attention = attention_grid_cost(
            (1, 1, 32, 1536),
            (1, 1, 1536, 2048),
            (1, 1, 1536, 1536),
            (4, 1),
        )
        residual = residual_grid_cost((1, 1, 32, 1536), (2, 2))
        for cost in (mlp, attention, residual):
            self.assertGreater(cost.predicted_seconds, 0)
            self.assertEqual(cost.active_cores, cost.available_cores)
            self.assertEqual(cost.utilization, 1.0)
            self.assertGreater(cost.per_core_tile_work, 0)
            self.assertGreaterEqual(cost.dram_bytes, 0)
            self.assertGreaterEqual(cost.local_l1_bytes, 0)
            self.assertGreaterEqual(cost.remote_l1_bytes, 0)
            self.assertGreaterEqual(cost.multicast_link_bytes, 0)
            self.assertGreaterEqual(cost.layout_link_bytes, 0)
        self.assertGreater(mlp.dram_bytes, 0)  # projections still read DRAM weights
        self.assertGreater(mlp.multicast_link_bytes, 0)  # sharded K activation reaches workers
        self.assertGreater(attention.layout_link_bytes, 0)  # QKV/Wo boundaries redistribute
        self.assertEqual(residual.dram_bytes, 0)  # steady-state residual activation stays in L1

    def test_rates_are_validated(self):
        self.assertGreater(DEFAULT_RATES.matmul_flops_per_core_s, 0)

    def test_noc_affine_term_reproduces_installed_estimator_points(self):
        transfer = lambda n: DEFAULT_RATES.noc_startup_s + n / DEFAULT_RATES.noc_effective_payload_bytes_per_s
        self.assertAlmostEqual(transfer(64), 450e-9, delta=1e-12)
        self.assertAlmostEqual(transfer(4096), 616e-9, delta=1e-12)

    def test_program_observation_distinguishes_explicit_mapping_from_fallback(self):
        module = SimpleNamespace()
        config = SimpleNamespace(
            compute_with_storage_grid_size=(2, 4),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=2,
            per_core_M=1,
            per_core_N=3,
            mcast_in0=True,
            gather_in0=False,
        )
        record_program_execution(
            module, stage="gate", requested_grid=(2, 4), program_config=config,
            output_width_tiles=12,
        )
        row = module.width_shard_program_observations["gate"]
        self.assertEqual(row["actual_compute_grid"], [2, 4])
        self.assertEqual(row["actual_mapping"], "explicit_program_config")
        self.assertEqual(row["explicit_program_count"], 1)
        self.assertEqual(row["storage_core_count"], 8)
        self.assertEqual(row["active_compute_cores"], 4)

        record_program_execution(
            module,
            stage="gate",
            requested_grid=(2, 4),
            program_config=config,
            output_width_tiles=12,
            fallback=True,
            error=RuntimeError("static circular buffer clash with L1 buffers"),
        )
        self.assertEqual(row["fallback_count"], 1)
        self.assertIsNone(row["actual_compute_grid"])
        self.assertEqual(row["actual_mapping"], "ttnn_default_unobserved")
        self.assertIn("static circular buffer", row["fallback_reasons"][0])


if __name__ == "__main__":
    unittest.main()
