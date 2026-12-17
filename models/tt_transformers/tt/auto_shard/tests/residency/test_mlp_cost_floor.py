import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model


class MLPCostFloorTests(unittest.TestCase):
    def test_shipped_profiles_select_validated_policy_and_keep_separate_domains(self):
        directory = Path(model.__file__).parent / "calibration"
        profiles = []
        for name in ("mlp_execution_wormhole_v3.json", "mlp_execution_wormhole_v3_qwen15.json"):
            path = directory / name
            profile = model.load_calibration(str(path), path.stat().st_mtime_ns)
            context = profile["validated_domain"]
            self.assertEqual(
                model.compatible(profile, context), profile["execution_sources"] == model.execution_sources()
            )
            with patch.object(model, "execution_sources", return_value=profile["execution_sources"]):
                self.assertTrue(model.compatible(profile, context))
            selected = model.choose(
                profile["coefficients"], profile["eligible_qwen_candidates"], context["dim"], context["hidden"], 1465568
            )
            self.assertEqual(selected.name, "l1")
            profiles.append(profile)
        self.assertEqual(profiles[0]["coefficients"], profiles[1]["coefficients"])
        self.assertFalse(model.compatible(profiles[0], profiles[1]["validated_domain"]))
        self.assertFalse(model.compatible(profiles[1], profiles[0]["validated_domain"]))

    def profile(self):
        coefficients = dict(
            dram=dict(intercept_ms=0.16, ms_per_mb=0.004),
            l1=dict(intercept_ms=0.16, ms_per_mb=0.004),
            sharded=dict(
                intercept_ms_by_cores={str(n): 0.1 for n in (2, 4, 8)},
                ms_per_mb=0.07,
                floor_ms_by_cores={str(n): 0.18 for n in (2, 4, 8)},
            ),
            prediction_bounds=dict(min_dim=512, max_dim=4096, min_hidden=2048, max_hidden=18944),
        )
        return dict(schema=3, coefficients=coefficients)

    def load(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(data))
            return model.load_calibration(str(path), path.stat().st_mtime_ns)

    def test_floor_applies_at_small_sizes_and_affine_at_large_sizes(self):
        data = self.load(self.profile())
        c = data["coefficients"]
        sharded = model.CANDIDATES[-1]
        self.assertEqual(model.estimate(sharded, 512, 2048, c), 0.18)
        self.assertGreater(model.estimate(sharded, 3584, 18944, c), 0.18)
        for dim, hidden in ((384, 1536), (512, 1024), (8192, 32768)):
            for candidate in model.CANDIDATES:
                with self.assertRaisesRegex(ValueError, "Outside"):
                    model.estimate(candidate, dim, hidden, c)

    def test_new_fields_require_new_schema(self):
        for schema in (1, 2):
            data = self.profile()
            data["schema"] = schema
            with self.assertRaises(ValueError):
                self.load(data)
        data = self.profile()
        del data["coefficients"]["sharded"]["floor_ms_by_cores"]
        with self.assertRaises(ValueError):
            self.load(data)

    def test_invalid_floors_and_bounds_fail_clearly(self):
        for value in (-1.0, float("nan"), float("inf"), True):
            data = self.profile()
            data["coefficients"]["sharded"]["floor_ms_by_cores"]["8"] = value
            with self.assertRaises(ValueError):
                self.load(data)
        for value in ({}, None, dict(min_dim=4096, max_dim=512, min_hidden=2048, max_hidden=18944)):
            data = self.profile()
            data["coefficients"]["prediction_bounds"] = value
            with self.assertRaises(ValueError):
                self.load(data)

    def test_legacy_predictions_are_unchanged(self):
        directory = Path(model.__file__).parent / "calibration"
        for name in ("mlp_execution_wormhole_v1.json", "mlp_execution_wormhole_v2.json"):
            path = directory / name
            data = model.load_calibration(str(path), path.stat().st_mtime_ns)
            for candidate in model.CANDIDATES:
                terms = data["coefficients"][candidate.family]
                intercept = terms.get(
                    "intercept_ms",
                    terms.get("intercept_ms_by_cores", {}).get(str(candidate.grid[0]) if candidate.grid else ""),
                )
                expected = intercept + terms["ms_per_mb"] * model.feature(candidate, 3584, 18944)
                self.assertEqual(model.estimate(candidate, 3584, 18944, data["coefficients"]), expected)


if __name__ == "__main__":
    unittest.main()
