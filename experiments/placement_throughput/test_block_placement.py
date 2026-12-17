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
    def test_runtime_root_and_writable_home_are_separate(self):
        manifest = {"config": {
            "checkpoint": "/checkpoint", "cache_dir": "/cache",
            "runtime_root": "/installed/tt-metal", "mesh_device": "N150",
            "objective": "analytical",
        }}
        env = study.environment(manifest)
        self.assertEqual(env["TT_METAL_HOME"], str(study.ROOT))
        self.assertEqual(env["TT_METAL_RUNTIME_ROOT"], "/installed/tt-metal")

    def test_capability_timing_keeps_execution_passes_separate_from_admission(self):
        admission = {
            "eligible": ["r_dram__a_dram__m_dram"],
            "execution_passed": [
                "r_dram__a_dram__m_dram",
                "r_dram__a_auto__m_dram",
            ],
        }
        capability_manifest = {"config": {"capability_study": True}}
        production_manifest = {"config": {"capability_study": False}}
        self.assertEqual(study.timing_candidates(admission, capability_manifest), admission["execution_passed"])
        self.assertEqual(study.timing_candidates(admission, production_manifest), admission["eligible"])

    def test_quality_tolerance_keeps_strict_metrics_without_rejecting_candidate(self):
        import torch

        reference = {"logits": torch.tensor([1.0, 2.0, 3.0, 4.0])}
        candidate = {"logits": torch.tensor([4.0, 3.0, 2.0, 1.0])}
        with self.assertRaisesRegex(worker.Rejected, "Numerical/trace gate failed"):
            worker.compare_snapshots(candidate, reference)
        metrics = worker.compare_snapshots(candidate, reference, experimental=True)["logits"]
        self.assertFalse(metrics["strict_passed"])
        self.assertLess(metrics["pcc"], 0.999)
        self.assertGreater(metrics["nrmse"], 0.05)

    def test_matrix_sweep_records_numerical_and_trace_differences_without_rejecting(self):
        import torch

        reference = {"logits": torch.tensor([1.0, 2.0, 3.0, 4.0])}
        changed = {"logits": torch.tensor([4.0, 3.0, 2.0, 1.0])}
        numerical = worker.compare_snapshots(changed, reference, enforce_quality=False)["logits"]
        self.assertFalse(numerical["strict_passed"])
        self.assertLess(numerical["pcc"], 0.999)
        self.assertGreater(numerical["nrmse"], 0.05)
        trace = worker.compare_snapshots(
            changed, reference, exact=True, enforce_quality=False, enforce_exact=False
        )["logits"]
        self.assertFalse(trace["strict_passed"])
        self.assertFalse(trace["exact"])
        with self.assertRaisesRegex(worker.Rejected, "Numerical/trace gate failed"):
            worker.compare_snapshots(changed, reference, exact=True)

    def test_experimental_study_opts_in_automatic_and_smoke_selection(self):
        manifest = {"config": {"seed": 1, "device": 0, "mesh_shape": [1, 4],
                               "checkpoint": "/checkpoint", "experimental_candidates": True}}
        for mode in ("automatic", "smoke"):
            spec = study.spec_for(Path("/diagnostic"), manifest, mode)
            self.assertTrue(spec["experimental_quality_tolerance"])
        self.assertNotIn("experimental_quality_tolerance", study.spec_for(Path("/diagnostic"), manifest, "timing"))
        manifest["config"]["experimental_candidates"] = False
        self.assertNotIn("experimental_quality_tolerance", study.spec_for(Path("/diagnostic"), manifest, "automatic"))

    def test_experimental_opt_in_reaches_profile_and_manual_workers(self):
        from dataclasses import asdict
        from experiments.activation_residency import synthetic_hardware

        policy = asdict(model.registry(True)["r_dram__a_l1w2__m_dram"].policy)
        with tempfile.TemporaryDirectory() as temporary:
            seen = []

            def fake_run(command, **kwargs):
                env = kwargs["env"]
                seen.append(env.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY"))
                Path(env["BLOCK_STUDY_RESULT"]).write_text('{"status":"passed"}')
                return SimpleNamespace(returncode=0)

            specs = (
                dict(mode="probe", profile="/frozen-profile", experimental_quality_tolerance=True),
                dict(mode="probe", manual_policy=policy, experimental_quality_tolerance=True),
            )
            with patch.object(study, "environment", return_value={}), patch.object(study, "command", return_value=["worker"]), \
                 patch.object(study.subprocess, "run", side_effect=fake_run), \
                 patch.object(synthetic_hardware, "idle_lock", return_value=SimpleNamespace(close=lambda: None)):
                for spec in specs:
                    self.assertEqual(study.run_child(Path(temporary), {"config": {"timeout": 30}}, spec)["status"], "passed")
            self.assertEqual(seen, ["1", "1"])

    def test_interrupted_noise_resolution_finishes_five_repetitions(self):
        rows = [dict(prompt_length=1536, candidate=name, repetition=rep)
                for name in ("dram", "l1", "automatic") for rep in range(3)]
        rows.append(dict(prompt_length=1536, candidate="dram", repetition=3))
        launched = []

        def fake_spec(directory, manifest, mode, name, length, repetition, **extra):
            return dict(mode=mode, candidate=name, prompt_length=length, repetition=repetition)

        def fake_run(directory, manifest, spec):
            name = spec["candidate"] or "automatic"
            launched.append((spec["repetition"], name))
            rows.append(dict(prompt_length=1536, candidate=name, repetition=spec["repetition"]))
            return {"status": "passed"}

        with patch.object(study, "spec_for", side_effect=fake_spec), patch.object(study, "run_child", side_effect=fake_run):
            study.complete_interrupted_noise_runs(Path("/diagnostic"), {},
                                                  {"coefficients": {"dram": {}, "l1": {}}}, "frozen", lambda: rows)
        self.assertEqual(launched, [(3, "l1"), (3, "automatic"), (4, "dram"), (4, "l1"), (4, "automatic")])

    def test_focused_direct_l1_study_keeps_dram_control(self):
        chosen = study.selected_candidates(
            False, False, True, ("r_dram__a_l1__m_dram", "r_dram__a_l1_qkv_l1__m_dram")
        )
        self.assertEqual(chosen, (
            "r_dram__a_dram__m_dram",
            "r_dram__a_l1__m_dram",
            "r_dram__a_l1_qkv_l1__m_dram",
        ))
        with self.assertRaisesRegex(ValueError, "Unknown or disabled"):
            study.selected_candidates(False, False, False, ("r_dram__a_l1_qkv_l1__m_dram",))
        manifest = {"config": {"seed": 1, "device": 0, "mesh_shape": [1, 4],
                               "checkpoint": "/checkpoint", "direct_l1_candidates": True}}
        direct = study.spec_for(
            Path("/diagnostic"), manifest, "eager", "r_dram__a_l1_qkv_l1__m_dram"
        )
        self.assertTrue(direct["experimental_quality_tolerance"])
        self.assertEqual(direct["quality_tolerant_candidates"], ["r_dram__a_l1_qkv_l1__m_dram"])

    def test_study_mesh_pins_device_without_changing_other_parameters(self):
        from unittest.mock import Mock

        original = Mock(return_value="mesh")
        self.assertEqual(worker.open_study_mesh(original, [0], mesh_shape="1x1", trace_region_size=42), "mesh")
        original.assert_called_once_with(mesh_shape="1x1", trace_region_size=42, physical_device_ids=[0])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            worker.open_study_mesh(original, [0], physical_device_ids=[1])
        original.reset_mock()
        self.assertEqual(worker.open_study_mesh(original, [0, 1, 2, 3], mesh_shape="2x2"), "mesh")
        original.assert_called_once_with(mesh_shape="2x2", physical_device_ids=[0, 1, 2, 3])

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

    def test_four_chip_environment_uses_the_thin_edge_descriptor(self):
        manifest = {
            "config": {
                "checkpoint": "/checkpoint",
                "cache_dir": "/cache",
                "runtime_cache": None,
                "runtime_root": "/runtime",
                "mesh_device": "N150x4",
            }
        }
        env = study.environment(manifest)
        self.assertEqual(env["MESH_DEVICE"], "N150x4")
        self.assertEqual(
            env["TT_MESH_GRAPH_DESC_PATH"],
            "/runtime/tt_metal/fabric/mesh_graph_descriptors/n300_2x2_count2_mesh_graph_descriptor.textproto",
        )
        manifest["config"]["mesh_device"] = "N300x1x4"
        self.assertEqual(study.environment(manifest)["MESH_DEVICE"], "N300x1x4")
        self.assertTrue(study.environment(manifest)["TT_MESH_GRAPH_DESC_PATH"].endswith("count2_mesh_graph_descriptor.textproto"))
        manifest["config"]["objective"] = "analytical"
        self.assertEqual(study.environment(manifest)["AUTO_SHARD_OBJECTIVE"], "analytical")

    def test_wide_auto_shard_norm_disables_l1_heavy_fp32_accumulation(self):
        from models.tt_transformers.tt.auto_shard.rmsnorm_auto_shard import fp32_norm_accumulation

        self.assertTrue(fp32_norm_accumulation(4096))
        self.assertFalse(fp32_norm_accumulation(5120))
        self.assertTrue(fp32_norm_accumulation(5120, requested=True))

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
        result = fitting.comparison(profile, rows, (256,))["workloads"][0]
        self.assertTrue(result["inconclusive"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["selection_status"], "accepted_close")

    def test_capability_comparison_handles_execution_passes_without_profile(self):
        rows = [
            dict(candidate=name, prompt_length=context, repetition=rep, tpot_ms=value)
            for context, values in (
                (128, {"dram": 10.0, "l1": 10.1}),
                (2048, {"dram": 12.0, "l1": 11.9}),
            )
            for name, value in values.items()
            for rep in range(3)
        ]
        result = fitting.capability_comparison(
            rows,
            {"dram": 0.0, "l1": 1.0},
            (128, 2048),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["workloads"][0]["predicted_choice"], "dram")
        self.assertEqual(result["workloads"][0]["measured_best"], "dram")
        self.assertEqual(result["workloads"][1]["measured_best"], "l1")
        self.assertAlmostEqual(result["workloads"][1]["regret"], 12 / 11.9 - 1)
        with self.assertRaisesRegex(ValueError, "predictions"):
            fitting.capability_comparison(rows, {"dram": 0.0}, (128, 2048))

    def test_plan_help_and_commands_do_not_import_hardware(self):
        with redirect_stdout(io.StringIO()) as output:
            study.main(["plan", "--directory", "/unused"])
        self.assertEqual(json.loads(output.getvalue())["candidate_count"], 8)
        manifest = dict(config=dict(python="/python"))
        self.assertEqual(study.command(manifest, dict(mode="probe"))[-1], "--probe")
        command = study.command(manifest, dict(mode="timing", prompt="/prompt.json"))
        self.assertIn("4096", command)
        self.assertIn("--enable_trace", command)
        self.assertIn(f"--rootdir={study.ROOT}", command)
        self.assertIn(f"--confcutdir={study.ROOT}", command)
        self.assertEqual(command[command.index("-c") + 1], str(study.ROOT / "pytest.ini"))
        self.assertIn("--input_prompts=/prompt.json", command)
        self.assertNotIn("/prompt.json", command)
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
                            weight_placements={"attention": {"intermediate_axis": None, "model_axis": None},
                                               "mlp": {"intermediate_axis": None, "model_axis": None}},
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
            self.assertIn("weight_placements", study.read(directory / "profile-provisional.json"))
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
                mesh_device="N150",
                seed=4821,
                include_shards=False,
                include_experimental=False,
                timeout=1800,
            )
            manifest = study.manifest_for(opts)
            self.assertEqual(manifest["config"]["python"], str(interpreter))
            self.assertEqual(manifest["config"]["objective"], "memory_first")
            opts.objective = "analytical"
            with self.assertRaisesRegex(ValueError, "objective"):
                study.manifest_for(opts)
            opts.objective = None
            opts.include_shards = True
            with self.assertRaisesRegex(ValueError, "add shards"):
                study.manifest_for(opts)
            opts.include_shards = False
            opts.checkpoint = directory / "another-checkpoint"
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                study.manifest_for(opts)

    def test_fit_marks_experimental_registry_for_profile_loader(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            identity = artificial_profile()["identity"]
            names = ("r_dram__a_dram__m_dram", "r_dram__a_l1w2__m_dram")
            manifest = dict(
                config=dict(include_shards=False, experimental_candidates=True),
                candidates=[candidate.as_dict() for candidate in model.candidates(False, True)],
                measurement_sources={"artificial-unit-test": "not-hardware"},
            )
            study.save(directory / "manifest.json", manifest)
            study.save(directory / "probe.json", dict(identity=identity))
            study.save(directory / "admission.json", dict(complete=True, eligible=names, identity=identity))
            for name in names:
                for length in study.DEV:
                    feature = model.history_feature(workload(length), 4, 128)
                    for repetition in range(3):
                        run_dir = directory / "runs" / f"{name}-{length}-{repetition}"
                        spec = dict(mode="timing", candidate=name, prompt_length=length, repetition=repetition)
                        result = dict(status="passed", identity=identity, feature_mb=feature,
                                      weight_placements={"attention": {"intermediate_axis": None, "model_axis": None},
                                                         "mlp": {"intermediate_axis": None, "model_axis": None}},
                                      tpot_ms=(2 if name == names[0] else 1) + 0.1 * feature)
                        study.save(run_dir / "result.json", result)
                        study.save(run_dir / "state.json", dict(status="passed", spec=spec, result=result,
                                   run_id=run_dir.name, result_sha256=model.file_sha(run_dir / "result.json")))
            with redirect_stdout(io.StringIO()):
                study.fit(directory, manifest)
            profile = model.load_profile(directory / "profile-provisional.json", require_validated=False)
            self.assertTrue(profile["experimental_candidates"])
            self.assertEqual(set(profile["coefficients"]), set(names))

    def test_failure_classification_preserves_device_and_unknown_failures(self):
        self.assertEqual(worker.failure_kind(worker.Rejected("numerical gate")), "rejected")
        self.assertEqual(worker.failure_kind(RuntimeError("out of memory")), "rejected")
        self.assertEqual(
            worker.failure_kind(RuntimeError(
                "Statically allocated circular buffers in program 342 clash with L1 buffers on core range [0-0]"
            )),
            "rejected",
        )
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

    def test_trace_cache_restoration_preserves_each_device_shard(self):
        from unittest.mock import Mock

        target = SimpleNamespace(dtype="bf8")
        device_shards = [object(), object()]
        sources = [object(), object()]
        runtime = SimpleNamespace(
            TILE_LAYOUT="tile",
            get_device_tensors=lambda tensor: device_shards,
            from_torch=Mock(side_effect=sources),
            copy_host_to_device_tensor=Mock(),
        )
        worker.restore_device_shards(target, ["host0", "host1"], runtime)
        self.assertEqual(runtime.from_torch.call_count, 2)
        runtime.copy_host_to_device_tensor.assert_any_call(sources[0], device_shards[0])
        runtime.copy_host_to_device_tensor.assert_any_call(sources[1], device_shards[1])

    def test_single_device_head_layout_does_not_use_multi_device_restore(self):
        self.assertFalse(worker.heads_sharded_across_mesh(1, 1, 1))
        self.assertTrue(worker.heads_sharded_across_mesh(4, 1, 4))

    def test_trace_cache_restoration_copies_head_shards_through_parent_mesh(self):
        from unittest.mock import Mock
        import torch

        # TTNN reports the local shape, so this cannot identify head sharding.
        target = SimpleNamespace(dtype="bf8", shape=(1, 1, 32, 32))
        shards = [object() for _ in range(4)]
        hosts = [torch.full((1, 1, 32, 32), i) for i in range(4)]
        source = object()
        mapper = object()
        runtime = SimpleNamespace(
            TILE_LAYOUT="tile",
            get_device_tensors=lambda tensor: shards,
            ShardTensorToMesh=Mock(return_value=mapper),
            from_torch=Mock(return_value=source),
            copy_host_to_device_tensor=Mock(),
        )
        retained = worker.restore_device_shards(target, hosts, runtime, "mesh", all_devices_shard_heads=True)
        self.assertEqual(retained, [source])
        runtime.ShardTensorToMesh.assert_called_once_with("mesh", dim=1)
        self.assertTrue(torch.equal(runtime.from_torch.call_args.args[0], torch.cat(hosts, dim=1)))
        runtime.copy_host_to_device_tensor.assert_called_once_with(source, target)

    def test_trace_cache_restoration_keeps_replicated_cache_on_existing_path(self):
        from unittest.mock import Mock
        import torch

        target = SimpleNamespace(dtype="bf8", shape=(1, 2, 32, 32))
        shards = [object() for _ in range(4)]
        hosts = [torch.zeros((1, 2, 32, 32)) for _ in range(4)]
        runtime = SimpleNamespace(
            TILE_LAYOUT="tile", get_device_tensors=lambda tensor: shards,
            ShardTensorToMesh=Mock(), from_torch=Mock(side_effect=[object() for _ in shards]),
            copy_host_to_device_tensor=Mock(),
        )
        retained = worker.restore_device_shards(target, hosts, runtime, "mesh")
        self.assertEqual(len(retained), 4)
        runtime.ShardTensorToMesh.assert_not_called()
        self.assertEqual(runtime.copy_host_to_device_tensor.call_count, 4)

    def test_trace_cache_restoration_uses_2d_mesh_mapper_for_2x2(self):
        from unittest.mock import Mock
        import torch

        target = SimpleNamespace(dtype="bf8", shape=(2, 1, 32, 32))
        shards = [object() for _ in range(4)]
        hosts = [torch.full((2, 1, 32, 32), i) for i in range(4)]
        source = object()
        mapper = object()
        mesh = SimpleNamespace(shape=(2, 2))
        runtime = SimpleNamespace(
            TILE_LAYOUT="tile",
            get_device_tensors=lambda tensor: shards,
            ShardTensor2dMesh=Mock(return_value=mapper),
            from_torch=Mock(return_value=source),
            copy_host_to_device_tensor=Mock(),
        )
        retained = worker.restore_device_shards(target, hosts, runtime, mesh)
        self.assertEqual(retained, [source])
        runtime.ShardTensor2dMesh.assert_called_once_with(mesh, dims=(0, 1), mesh_shape=(2, 2))
        expected = torch.cat([torch.cat(hosts[0:2], dim=1), torch.cat(hosts[2:4], dim=1)], dim=0)
        self.assertTrue(torch.equal(runtime.from_torch.call_args.args[0], expected))
        runtime.copy_host_to_device_tensor.assert_called_once_with(source, target)


    def test_capability_study_option_sets_worker_escape_without_promoting_profiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "study"
            checkpoint = Path(temporary) / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(json.dumps({"max_position_embeddings": 2048}))
            opts = SimpleNamespace(
                stage="probe",
                directory=directory,
                checkpoint=checkpoint,
                python="/usr/bin/python3",
                runtime_root=None,
                cache_dir=None,
                device=0,
                mesh_device="N150x4",
                seed=4821,
                include_shards=False,
                include_experimental=False,
                include_direct_l1=False,
                candidate=["r_dram__a_dram__m_l1", "r_dram__a_wo_w4__m_dram"],
                capability_study=True,
                admission_lengths=None,
                timeout=1800,
            )
            manifest = study.manifest_for(opts)
            self.assertTrue(manifest["config"]["capability_study"])
            self.assertEqual(manifest["config"]["max_seq_len"], 2048)
            self.assertEqual(manifest["config"]["admission_lengths"], [128, 1024])
            self.assertEqual(
                manifest["config"]["selected_candidates"],
                ["r_dram__a_dram__m_dram", "r_dram__a_dram__m_l1", "r_dram__a_wo_w4__m_dram"],
            )
            self.assertTrue(study.spec_for(directory, manifest, "probe")["manual_capability_study"])
            self.assertTrue(study.spec_for(directory, manifest, "eager", "r_dram__a_dram__m_l1")["manual_capability_study"])
            self.assertTrue(study.spec_for(directory, manifest, "eager", "r_dram__a_dram__m_l1")["matrix_sweep"])
            self.assertFalse(study.spec_for(directory, manifest, "eager", "r_dram__a_dram__m_dram").get("matrix_sweep", False))
            self.assertNotIn("manual_capability_study", study.spec_for(directory, manifest, "automatic"))
            with self.assertRaisesRegex(ValueError, "Unknown or disabled"):
                study.selected_candidates(False, False, False, ("r_dram__a_wo_w4__m_dram",), capability_study=False)
            with self.assertRaisesRegex(ValueError, "Capability studies"):
                study.main(["fit", "--directory", str(directory)])


if __name__ == "__main__":
    unittest.main()
