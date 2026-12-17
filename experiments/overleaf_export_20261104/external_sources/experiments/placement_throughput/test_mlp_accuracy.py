import unittest

from experiments.placement_throughput import refine_mlp_accuracy as study


class MLPAccuracyTests(unittest.TestCase):
    def test_floor_limits_only_small_sharded_predictions(self):
        coefficients = dict(
            dram=dict(intercept_ms=0.1, ms_per_mb=0.01),
            l1=dict(intercept_ms=0.1, ms_per_mb=0.01),
            sharded=dict(
                intercept_ms_by_cores={str(n): 0.05 for n in (2, 4, 8)},
                ms_per_mb=0.1,
                floor_ms_by_cores={str(n): 0.2 for n in (2, 4, 8)},
            ),
        )
        sharded = study.REGISTRY["sharded_8_b2"]
        self.assertEqual(study.predict(sharded, 256, 1024, coefficients), 0.2)
        self.assertGreater(study.predict(sharded, 4096, 16384, coefficients), 0.2)
        self.assertEqual(
            study.predict(study.REGISTRY["dram"], 256, 1024, coefficients),
            study.model.estimate(study.REGISTRY["dram"], 256, 1024, coefficients),
        )

    def test_constrained_fit_recovers_synthetic_floor_predictions(self):
        coefficients = dict(
            dram=dict(intercept_ms=0.16, ms_per_mb=0.004),
            l1=dict(intercept_ms=0.15, ms_per_mb=0.004),
            sharded=dict(
                intercept_ms_by_cores={"2": 0.1, "4": 0.08, "8": 0.07},
                ms_per_mb=0.07,
                floor_ms_by_cores={"2": 0.18, "4": 0.16, "8": 0.17},
            ),
        )
        rows = [
            dict(
                shape=f"{d}_{4*d}",
                dim=d,
                hidden=4 * d,
                candidate=c.name,
                measured_ms=study.predict(c, d, 4 * d, coefficients),
            )
            for d in (64, 128, 256, 512, 1024, 2048, 4096)
            for c in study.model.CANDIDATES
        ]
        fitted = study.fit(rows, "floor")
        for row in rows:
            predicted = study.predict(study.REGISTRY[row["candidate"]], row["dim"], row["hidden"], fitted)
            self.assertAlmostEqual(predicted, row["measured_ms"], places=5)

    def test_failed_seed_excludes_candidate_from_fit(self):
        rows = [
            dict(dim=512, hidden=2048, candidate="l1", status=status, median_ms=0.2)
            for status in ("passed", "rejected_numerical")
        ]
        self.assertEqual(study.aggregate(rows), [])


if __name__ == "__main__":
    unittest.main()
