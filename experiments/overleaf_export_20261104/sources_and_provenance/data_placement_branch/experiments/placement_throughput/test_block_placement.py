"""Artificial-data workflow checks; no hardware or measured profiles are produced."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.placement_throughput import block_placement as study
from experiments.placement_throughput import block_placement_model as fitting
from experiments.placement_throughput import block_placement_python as worker
from models.tt_transformers.tt.auto_shard.cost_model import block_execution as model
from models.tt_transformers.tt.auto_shard.tests.residency.test_block_execution import artificial_profile, workload


class BlockStudyTests(unittest.TestCase):
    def test_study_mesh_pins_device_without_changing_other_parameters(self):
        from unittest.mock import Mock

        original = Mock(return_value="mesh")
        self.assertEqual(worker.open_study_mesh(original, 0, mesh_shape="1x1", trace_region_size=42), "mesh")
        original.assert_called_once_with(mesh_shape="1x1", trace_region_size=42, physical_device_ids=[0])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            worker.open_study_mesh(original, 0, physical_device_ids=[1])

    def test_nonnegative_fitting_on_artificial_data(self):
        points = [(x, 2 + 0.3 * x) for x in (1, 3, 5, 8)]
        terms, diagnostics = fitting.fit_candidate(points)
        self.assertEqual(diagnostics["formula"], "affine")
        for x, y in points:
            self.assertAlmostEqual(fitting.predict(terms, x), y)
        terms, diagnostics = fitting.fit_candidate([(x, 3) for x in (1, 3, 5, 8)])
        self.assertEqual(diagnostics["formula"], "constant")
        self.assertAlmostEqual(terms["intercept_ms"], 3)
        for points in ([(1, float("nan")), (2, 3)], [(1, -2), (2, 3)]):
            with self.assertRaises(ValueError):
                fitting.fit_candidate(points)

    def test_full_candidate_comparison_requires_all_samples_and_handles_noise(self):
        profile = dict(
            coefficients={"dram": dict(intercept_ms=2, ms_per_mb=0), "l1": dict(intercept_ms=1, ms_per_mb=0)}
        )
        rows = [
            dict(
                candidate=name,
                prompt_length=256,
                feature_mb=10,
                tpot_ms=value,
                repetition=rep,
                decision=dict(candidate="l1"),
            )
            for name, value in (("dram", 2), ("l1", 1), ("automatic", 1))
            for rep in range(3)
        ]
        self.assertTrue(fitting.comparison(profile, rows, (256,))["passed"])
        with self.assertRaises(ValueError):
            fitting.comparison(profile, rows[:-1], (256,))
        with self.assertRaisesRegex(ValueError, "contexts"):
            fitting.comparison(profile, rows, (256, 768))
        rows[-1]["tpot_ms"] = 1.2
        self.assertTrue(fitting.comparison(profile, rows, (256,))["workloads"][0]["inconclusive"])

    def test_plan_help_and_commands_do_not_import_hardware(self):
        with redirect_stdout(io.StringIO()) as output:
            study.main(["plan", "--directory", "/unused"])
        self.assertEqual(json.loads(output.getvalue())["candidate_count"], 8)
        manifest = dict(config=dict(python="/python"))
        self.assertEqual(study.command(manifest, dict(mode="probe"))[-1], "--probe")
        command = study.command(manifest, dict(mode="timing", prompt="/prompt.json"))
        self.assertIn("4096", command)
        self.assertIn("--enable_trace", command)
        self.assertIn("performance and batch-1 and not ci", command)

    def test_atomic_state_resume_checks_identity_and_result_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest, spec = dict(test="artificial"), dict(mode="probe")
            run_id = model.digest(dict(manifest=model.digest(manifest), spec=spec))[:24]
            run_dir = directory / "runs" / run_id
            study.save(run_dir / "result.json", dict(status="passed"))
            state = dict(
                status="passed",
                spec=spec,
                result=dict(status="passed"),
                result_sha256=model.file_sha(run_dir / "result.json"),
            )
            study.save(run_dir / "state.json", state)
            self.assertEqual(study.run_child(directory, manifest, spec), state)
            study.save(run_dir / "result.json", dict(status="rejected"))
            with self.assertRaises(ValueError):
                study.run_child(directory, manifest, spec)

    def test_checkpoint_identity_hashes_weights_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            (checkpoint / "config.json").write_text("{}")
            weights = checkpoint / "model.safetensors"
            weights.write_bytes(b"artificial")
            old = model.checkpoint_identity(checkpoint)
            weights.write_bytes(b"changed-test-data")
            self.assertNotEqual(old, model.checkpoint_identity(checkpoint))

    def test_fit_freeze_from_artificial_artifacts_is_repeatable_and_not_production_ready(self):
        # Artifact fitting only: no TT kernels, numerical data, or measured timings.
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            template = artificial_profile()
            names = list(template["coefficients"])
            manifest = dict(
                config=dict(include_shards=False),
                candidates=template["candidate_registry"],
                measurement_sources={"artificial-unit-test": "not-hardware"},
            )
            study.save(directory / "manifest.json", manifest)
            study.save(directory / "probe.json", dict(identity=template["identity"]))
            study.save(directory / "admission.json", dict(complete=True, eligible=names, identity=template["identity"]))
            for i, name in enumerate(names):
                for length in study.DEV:
                    feature = model.history_feature(workload(length), 4, 128)
                    for repetition in range(3):
                        run_id = f"artificial-{i}-{length}-{repetition}"
                        run_dir = directory / "runs" / run_id
                        spec = dict(mode="timing", candidate=name, prompt_length=length, repetition=repetition)
                        result = dict(
                            status="passed",
                            identity=template["identity"],
                            feature_mb=feature,
                            tpot_ms=(2 if i == 0 else 1) + 0.1 * feature,
                        )
                        study.save(run_dir / "result.json", result)
                        study.save(
                            run_dir / "state.json",
                            dict(
                                status="passed",
                                spec=spec,
                                result=result,
                                run_id=run_id,
                                result_sha256=model.file_sha(run_dir / "result.json"),
                            ),
                        )
            with redirect_stdout(io.StringIO()):
                study.fit(directory, manifest)
                first_hash = model.file_sha(directory / "profile-provisional.json")
                study.fit(directory, manifest)
            self.assertEqual(first_hash, model.file_sha(directory / "profile-provisional.json"))
            self.assertEqual(study.read(directory / "freeze.json")["profile_sha256"], first_hash)
            with self.assertRaisesRegex(ValueError, "held-out"):
                model.load_profile(directory / "profile-provisional.json")
            changed = study.read(directory / "profile-provisional.json")
            changed["coefficients"][names[0]]["intercept_ms"] += 0.1
            study.save(directory / "profile-provisional.json", changed)
            with self.assertRaisesRegex(ValueError, "Frozen"):
                study.fit(directory, manifest)

    def test_manifest_preserves_virtualenv_interpreter_and_rejects_resume_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            interpreter = directory / "virtualenv-python"
            interpreter.symlink_to("/usr/bin/python3")
            opts = SimpleNamespace(
                stage="probe",
                directory=directory,
                checkpoint=directory / "checkpoint",
                python=str(interpreter),
                runtime_root=None,
                cache_dir=None,
                device=0,
                seed=4821,
                include_shards=False,
                timeout=1800,
            )
            manifest = study.manifest_for(opts)
            self.assertEqual(manifest["config"]["python"], str(interpreter))
            opts.include_shards = True
            with self.assertRaisesRegex(ValueError, "add shards"):
                study.manifest_for(opts)
            opts.include_shards = False
            opts.checkpoint = directory / "another-checkpoint"
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                study.manifest_for(opts)

    def test_failure_classification_preserves_device_and_unknown_failures(self):
        self.assertEqual(worker.failure_kind(worker.Rejected("numerical gate")), "rejected")
        self.assertEqual(worker.failure_kind(RuntimeError("out of memory")), "rejected")
        self.assertEqual(worker.failure_kind(RuntimeError("watchdog timeout")), "failed")
        self.assertEqual(worker.failure_kind(AttributeError("wrong API")), "failed")

    def test_trace_snapshot_uses_conversion_for_shards_and_clone_for_dram(self):
        moved, cloned = object(), object()
        runtime = SimpleNamespace(
            DRAM_MEMORY_CONFIG="dram", to_memory_config=lambda tensor, target: moved, clone=lambda tensor, **kw: cloned
        )
        shard = SimpleNamespace(memory_config=lambda: "width-sharded-l1")
        interleaved = SimpleNamespace(memory_config=lambda: "dram")
        self.assertIs(worker.snapshot_copy(shard, runtime), moved)
        self.assertIs(worker.snapshot_copy(interleaved, runtime), cloned)


if __name__ == "__main__":
    unittest.main()
