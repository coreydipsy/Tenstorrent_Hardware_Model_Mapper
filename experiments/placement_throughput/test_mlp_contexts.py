import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

from experiments.placement_throughput import mlp_context_model as model
from experiments.placement_throughput import collect_mlp_contexts as collector
from experiments.placement_throughput import calibrate_mlp_contexts as study


class MLPContextTests(unittest.TestCase):
    def test_fit_rejects_nonfinite_and_negative_latencies(self):
        rows = [
            dict(dim=d, hidden=h, candidate=c.name, context=context, median_ms=0.2)
            for d, h in collector.DEV
            for c in model.production.CANDIDATES
            for context in model.CONTEXTS
        ]
        for value in (float("inf"), float("nan"), -1.0):
            invalid = copy.deepcopy(rows)
            invalid[0]["median_ms"] = value
            with self.assertRaisesRegex(ValueError, "finite and positive"):
                model.fit(invalid, "geometry")

    def coefficients(self):
        return {
            context: {family: [0.1] * (4 if family != "sharded" else 5) for family in ("dram", "l1", "sharded")}
            for context in model.CONTEXTS
        }

    def profile(self):
        calibration = Path(model.production.__file__).parent / "calibration/mlp_execution_wormhole_v3.json"
        domain = json.loads(calibration.read_text())["validated_domain"]
        identity = {k: copy.deepcopy(v) for k, v in domain.items() if k not in ("model", "dim", "hidden")}
        identity.update(
            product_dtype="DataType.BFLOAT8_B",
            execution_sources=model.production.execution_sources(),
            candidate_registry=json.loads(json.dumps([asdict(c) for c in model.production.CANDIDATES])),
            phase="decode",
            padded_height=32,
        )
        return dict(
            schema=model.SCHEMA,
            kind="geometry",
            identity=identity,
            prediction_bounds=model.BOUNDS,
            coefficients=self.coefficients(),
            evaluation={context: dict(passed=True) for context in model.CONTEXTS},
        )

    def test_geometry_distinguishes_equal_weight_bytes_and_has_defined_units(self):
        candidate = model.production.CANDIDATES[0]
        first = model.features(candidate, 512, 4096, "geometry")
        second = model.features(candidate, 1024, 2048, "geometry")
        self.assertEqual(model.features(candidate, 512, 4096, "bytes"), model.features(candidate, 1024, 2048, "bytes"))
        self.assertNotEqual(first, second)
        sharded = model.features(model.production.CANDIDATES[-1], 512, 2048, "geometry")
        self.assertEqual(sharded[:3], [0.0, 0.0, 1.0])
        self.assertEqual(sharded[-1], 8.0)

    def test_nonnegative_fit_recovers_known_context_specific_predictions(self):
        coefficients = self.coefficients()
        coefficients["packed10_trace_50"]["dram"] = [0.2, 0.3, 0.4, 0.5]
        rows = [
            dict(
                dim=d,
                hidden=h,
                candidate=c.name,
                context=context,
                median_ms=model.predict(coefficients, context, c, d, h, "geometry"),
            )
            for d, h in collector.DEV
            for c in model.production.CANDIDATES
            for context in model.CONTEXTS
        ]
        fitted = model.fit(rows, "geometry")
        for row in rows:
            candidate = next(c for c in model.production.CANDIDATES if c.name == row["candidate"])
            self.assertAlmostEqual(
                model.predict(fitted, row["context"], candidate, row["dim"], row["hidden"], "geometry"),
                row["median_ms"],
                places=7,
            )

    def test_api_rejects_unknown_failed_and_stale_context(self):
        profile = self.profile()
        estimator = model.Estimator(profile, copy.deepcopy(profile["identity"]))
        self.assertGreater(estimator.estimate("single_trace_50", model.production.CANDIDATES[0], 512, 2048), 0)
        for context in ("unknown", "decoder_trace"):
            with self.assertRaises(ValueError):
                estimator.estimate(context, model.production.CANDIDATES[0], 512, 2048)
        stale = copy.deepcopy(profile["identity"])
        stale["runtime_sha256"] = "changed"
        with self.assertRaises(ValueError):
            model.Estimator(profile, stale)
        profile["evaluation"]["single_trace_50"]["passed"] = False
        with self.assertRaises(ValueError):
            model.Estimator(profile, profile["identity"]).estimate(
                "single_trace_50", model.production.CANDIDATES[0], 512, 2048
            )

    def test_malformed_coefficients_and_unsupported_shapes_are_rejected(self):
        for values in ([1.0], [-1.0] * 4, [float("nan")] * 4):
            coefficients = self.coefficients()
            coefficients["single_trace_50"]["dram"] = values
            with self.assertRaises(ValueError):
                model.predict(coefficients, "single_trace_50", model.production.CANDIDATES[0], 512, 2048, "geometry")
        for pair in ((384, 1536), (8192, 32768), (513, 2048)):
            with self.assertRaises(ValueError):
                model.features(model.production.CANDIDATES[0], *pair, "geometry")

    def test_experimental_format_cannot_load_in_production(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            path.write_text(json.dumps(self.profile()))
            with self.assertRaises(ValueError):
                model.production.load_calibration(str(path), path.stat().st_mtime_ns)

    def test_missing_session_or_failed_seed_cannot_enter_fit(self):
        reports = [
            dict(
                session=i,
                rows=[
                    dict(
                        dim=512,
                        hidden=2048,
                        candidate="dram",
                        context="single_trace_50",
                        seed=s,
                        status="passed",
                        median_ms=0.1,
                    )
                    for s in (3101, 3102)
                ],
            )
            for i in (0, 1)
        ]
        self.assertEqual(len(study.aggregate(reports)), 1)
        reports[1]["rows"][0]["status"] = "rejected_numerical"
        self.assertEqual(study.aggregate(reports), [])
        with self.assertRaises(ValueError):
            study.aggregate(reports[:1])

    def test_fresh_pairs_really_are_unseen(self):
        previous = study.known_pairs()
        self.assertEqual(len(previous), 47)
        self.assertFalse(set(collector.FRESH) & (previous | set(collector.DEV)))


if __name__ == "__main__":
    unittest.main()
