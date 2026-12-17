import copy
import unittest

from experiments.placement_throughput import validate_unseen_shapes as study


class UnseenShapeStudyTests(unittest.TestCase):
    shapes = (("example", 1280, 5120, "unseen_v2"),)
    candidates = study.model.CANDIDATES[:2]

    def rows(self):
        return [
            dict(
                shape="example",
                dim=1280,
                hidden=5120,
                split="unseen_v2",
                candidate=candidate.name,
                sample=seed,
                status="passed",
                pcc=1.0,
                nrmse=0.0,
                cpu_nrmse_increase=0.0,
                trace_eager_exact=True,
                trace_ms=[1.0] * 5,
                median_ms=1.0,
            )
            for candidate in self.candidates
            for seed in sorted(study.SEEDS)
        ]

    def test_overlap_and_duplicate_geometries_are_rejected(self):
        with self.assertRaises(ValueError):
            study.verify_unseen(self.shapes, {(1280, 5120)})
        with self.assertRaises(ValueError):
            study.verify_unseen(self.shapes * 2, set())
        study.verify_unseen(self.shapes, {(1024, 4096)})

    def test_missing_or_duplicate_seed_cannot_enter_evaluation(self):
        rows = self.rows()
        for invalid in (rows[:-1], rows + [copy.deepcopy(rows[0])]):
            with self.assertRaises(ValueError):
                study.aggregate(invalid, self.shapes, self.candidates)

    def test_one_numerical_failure_excludes_candidate_and_fails_completeness(self):
        rows = self.rows()
        rows[-1]["status"] = "rejected_numerical"
        accepted, _ = study.aggregate(rows, self.shapes, self.candidates)
        self.assertEqual([r["candidate"] for r in accepted], ["dram"])
        coefficients = {family: dict(intercept_ms=1.0, ms_per_mb=0.0) for family in ("dram", "l1")}
        self.assertFalse(study.evaluate(accepted, self.shapes, coefficients)["passed"])

    def test_bad_timing_and_numerical_pass_claims_are_rejected(self):
        for key, value in (("pcc", 0.5), ("trace_eager_exact", False), ("median_ms", 2.0)):
            rows = self.rows()
            rows[0][key] = value
            with self.assertRaises(AssertionError):
                study.aggregate(rows, self.shapes, self.candidates)

    def test_wrong_winner_can_fail_regret_even_with_small_latency_errors(self):
        accepted, _ = study.aggregate(self.rows(), self.shapes, self.candidates)
        accepted[0].update(measured_ms=1.02, seed_ms={seed: 1.02 for seed in study.SEEDS})
        coefficients = dict(dram=dict(intercept_ms=1.0, ms_per_mb=0.0), l1=dict(intercept_ms=1.01, ms_per_mb=0.0))
        result = study.evaluate(accepted, self.shapes, coefficients)
        self.assertLess(result["max_relative_error"], 0.2)
        self.assertGreater(result["max_selection_regret"], 0.01)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
