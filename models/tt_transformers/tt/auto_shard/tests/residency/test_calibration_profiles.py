"""Check shipped model-specific calibrations keep independent execution domains."""

import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model


class CalibrationProfileTests(unittest.TestCase):
    def profiles(self):
        directory = Path(model.__file__).parent / "calibration"
        return [
            model.load_calibration(str(path), path.stat().st_mtime_ns)
            for path in (
                directory / "mlp_execution_wormhole_v2.json",
                directory / "mlp_execution_wormhole_v2_qwen15.json",
            )
        ]

    def test_models_share_coefficients_but_cannot_share_scope(self):
        large, small = self.profiles()
        self.assertEqual(large["coefficients"], small["coefficients"])
        for profile, other in ((large, small), (small, large)):
            # Historical calibration remains bound to its measured sources.
            self.assertEqual(
                model.compatible(profile, profile["validated_domain"]),
                profile["execution_sources"] == model.execution_sources(),
            )
            with patch.object(model, "execution_sources", return_value=profile["execution_sources"]):
                self.assertTrue(model.compatible(profile, profile["validated_domain"]))
                self.assertFalse(model.compatible(profile, other["validated_domain"]))
            self.assertFalse(model.compatible(profile, other["validated_domain"]))
        for key, value in (("batch", 2), ("mesh", [1, 2]), ("runtime_sha256", "other")):
            context = copy.deepcopy(small["validated_domain"])
            context[key] = value
            self.assertFalse(model.compatible(small, context))

    def test_small_model_allows_only_validated_feasible_candidates(self):
        _, small = self.profiles()
        self.assertEqual(small["eligible_qwen_candidates"], ["dram", "l1", "sharded_4_b2"])
        self.assertTrue(small["real_model_evaluation"]["passed"])
        context = small["validated_domain"]
        selected = model.choose(
            small["coefficients"], small["eligible_qwen_candidates"], context["dim"], context["hidden"], 1465568
        )
        self.assertEqual(selected.name, "l1")
        feasible = [candidate.name for candidate in model.CANDIDATES if candidate.feasible(1536, 8960, 1465568)]
        self.assertEqual(feasible, small["eligible_qwen_candidates"])


if __name__ == "__main__":
    unittest.main()
