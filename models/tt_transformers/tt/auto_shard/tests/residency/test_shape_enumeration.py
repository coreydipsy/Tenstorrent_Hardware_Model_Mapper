import unittest

from models.tt_transformers.tt.auto_shard.attention_local_layout import (
    enumerate_attention_plans,
    legal_attention_core_grids,
)
from models.tt_transformers.tt.auto_shard.mlp_local_layout import (
    enumerate_mlp_plans,
    legal_core_grids,
)


class ShapeEnumerationTests(unittest.TestCase):
    def test_mlp_grids_use_local_widths_and_physical_bounds(self):
        grids = legal_core_grids((3584, 18944, 3584), (8, 8))
        self.assertIn((8, 1), grids)
        self.assertIn((2, 4), grids)
        self.assertNotIn((9, 1), grids)
        self.assertTrue(all(x <= 8 and y <= 8 for x, y in grids))

    def test_mlp_enumerator_finds_non_registry_block_factors(self):
        plans = enumerate_mlp_plans(
            (1, 1, 32, 3584),
            (1, 1, 3584, 18944),
            (1, 1, 18944, 3584),
            hardware_grid=(8, 8),
            budget=524288,
            capacity=1499136,
        )
        self.assertTrue(plans)
        self.assertTrue(any(plan.grid == (2, 4) for plan in plans))
        self.assertGreater(len(plans), 3)

    def test_attention_grid_enumerator_respects_head_and_tile_geometry(self):
        grids = legal_attention_core_grids((3584, 4608, 3584, 3584), (8, 8))
        self.assertIn((4, 1), grids)
        self.assertNotIn((9, 1), grids)
        plans = enumerate_attention_plans(
            (1, 1, 32, 3584),
            (1, 1, 3584, 4608),
            (1, 1, 3584, 3584),
            hardware_grid=(8, 8),
            num_heads=28,
            num_kv_heads=4,
            head_dim=128,
            budget=262144,
            capacity=1499136,
        )
        self.assertTrue(plans)
        self.assertTrue(any(plan.grid == (4, 1) for plan in plans))


if __name__ == "__main__":
    unittest.main()
