"""Small planner/configuration tests; these do not simulate TT execution."""

import json
import os
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
from models.tt_transformers.tt.auto_shard.cost_model import block_execution as model
from models.tt_transformers.tt.auto_shard.cost_model.workload import AttentionLayer, SequenceWorkload, Workload
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import ModuleLoader
from models.tt_transformers.tt.auto_shard.tests.residency.test_host_preparation import DEMO, load_function


def workload(start=128):
    return Workload(((SequenceWorkload(start, start, start),),), 128, attention_layers=(AttentionLayer(),) * 28)


def artificial_profile():
    """Artificial values for unit tests only, never written into shipped calibration."""
    return dict(
        schema=model.SCHEMA,
        identity=dict(
            dim=3584,
            hidden=18944,
            worker_grid=[8, 8],
            l1_capacity=1465568,
            n_kv_heads=4,
            head_dim=128,
            use_hf_rope=False,
            use_qk_fused=True,
            mapping_objective="memory_first",
            n_layers=28,
            n_heads=28,
            precision=[{}] * 28,
            attention_layers=[asdict(AttentionLayer()) for _ in range(28)],
            model="Qwen2.5-7B",
            checkpoint={"artificial-test": "not-hardware"},
            mesh=[1, 1],
            device_ids=[0],
            host="artificial-test-host",
            arch="wormhole_b0",
            runtime_sha256="artificial-unit-test",
            max_seq_len=4096,
            batch=1,
            backend="reference",
            page_size=64,
            pages=64,
            host_sampling=True,
            trace=True,
            timer=model.TIMER,
            execution_sources={},
        ),
        include_shards=False,
        candidate_registry=[c.as_dict() for c in model.candidates()],
        coefficients={
            "r_dram__a_dram__m_dram": dict(intercept_ms=2.0, ms_per_mb=0.1),
            "r_l1__a_l1__m_l1": dict(intercept_ms=1.0, ms_per_mb=0.1),
        },
        history_bounds=[130, 2176],
        timer=model.TIMER,
        admission_passed=True,
        evaluation=dict(passed=True),
        synthetic=False,
    )


class BlockExecutionTests(unittest.TestCase):
    def test_joint_opt_out_does_not_disable_independent_local_selector(self):
        with patch.dict(os.environ, {"AUTO_SHARD_JOINT_SELECTION": "0"}, clear=True):
            self.assertEqual(model.unvalidated_overrides(), [])

    def test_local_cost_profile_is_a_supported_selector_setting(self):
        with patch.dict(
            os.environ, {"AUTO_SHARD_LOCAL_COST_PROFILE": "/tmp/validated-local-cost.json"}, clear=True
        ):
            self.assertEqual(model.unvalidated_overrides(), [])

    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_registry_unique_complete_and_geometry_pruning(self):
        self.assertEqual(len(model.candidates()), 8)
        self.assertEqual(len(model.registry()), len(model.candidates(True)) + 5)
        for candidate in model.candidates(True):
            restored = ActivationResidency(**candidate.as_dict()["policy"])
            self.assertEqual(restored, candidate.policy)
            self.assertEqual(set(candidate.as_dict()["policy"]), set(asdict(candidate.policy)))
        for dim, hidden, sharded in ((3584, 18944, "sharded_8_b2"), (1536, 8960, "sharded_4_b2")):
            valid = [c for c in model.candidates(True) if not c.rejection(dim, hidden, (8, 8), 1465568)]
            self.assertEqual(len(valid), 30)
            self.assertEqual({c.name.split("__m_")[1] for c in valid}, {"dram", "l1", sharded})

    def test_shape_driven_residual_candidates_are_additive(self):
        legacy = model.candidates(True)
        derived = model.candidates(True, residual_shape=(1, 1, 32, 2048), residual_l1_capacity=32768)
        names = {candidate.name for candidate in derived}
        self.assertTrue({candidate.name for candidate in legacy}.issubset(names))
        self.assertIn("r_w8x8__a_dram__m_dram", names)
        self.assertTrue(all(candidate.policy.residual_core_grid is not None for candidate in derived if candidate.name.startswith("r_w8")))

    def test_core_mlp_uses_local_weight_width_and_collective_factor(self):
        placement = dict(intermediate_axis=1, model_axis=None)
        for dim, hidden, legal, illegal in (
            (3584, 20480, "sharded_4_b2", "sharded_8_b2"),
            (1536, 8960, "sharded_2_b1", "sharded_4_b2"),
        ):
            identity = dict(dim=dim, hidden=hidden, mesh=[1, 4], worker_grid=[8, 8], l1_capacity=1465568)
            candidate = model.registry()[f"r_dram__a_dram__m_{legal}"]
            self.assertIsNone(candidate.rejection_for_identity(identity))
            self.assertIsNone(candidate.rejection_for_weight_placement(identity, placement))
            rejected = model.registry()[f"r_dram__a_dram__m_{illegal}"]
            self.assertIsNotNone(rejected.rejection_for_weight_placement(identity, placement))

    def test_selector_excludes_shard_infeasible_for_recorded_weight_placement(self):
        profile = artificial_profile()
        profile["identity"]["hidden"] = 20480
        profile["identity"]["mesh"] = [1, 4]
        profile["weight_placements"] = dict(
            attention=dict(intermediate_axis=1, model_axis=None),
            mlp=dict(intermediate_axis=1, model_axis=None),
        )
        profile["coefficients"] = {
            "r_dram__a_dram__m_dram": dict(intercept_ms=3.0, ms_per_mb=0.0),
            "r_dram__a_dram__m_sharded_8_b2": dict(intercept_ms=1.0, ms_per_mb=0.0),
            "r_dram__a_dram__m_sharded_4_b2": dict(intercept_ms=2.0, ms_per_mb=0.0),
        }
        winner, _ = model.choose(profile, deepcopy(profile["identity"]), workload())
        self.assertEqual(winner.name, "r_dram__a_dram__m_sharded_4_b2")

    def test_exact_timed_history_and_tile_feature(self):
        histories = model.timed_histories(workload())
        self.assertEqual((len(histories), min(histories), max(histories)), (127, 130, 256))
        expected = 28 * sum(2 * 4 * 128 * ((h + 31) // 32 * 32) * 1.0625 for h in histories) / 127 / 1e6
        self.assertAlmostEqual(model.history_feature(workload(), 4, 128), expected)
        for unsupported in (None, (128, 128), Workload(((SequenceWorkload(128, 128, 128),),), 1)):
            with self.assertRaises(ValueError):
                model.timed_histories(unsupported)

    def test_choice_and_identity_are_deterministic_and_bounded(self):
        profile = artificial_profile()
        winner, decision = model.choose(profile, deepcopy(profile["identity"]), workload())
        self.assertEqual(winner.name, "r_l1__a_l1__m_l1")
        self.assertGreater(decision["estimated_tpot_ms"], 0)
        stale = deepcopy(profile["identity"])
        stale["worker_grid"] = [7, 8]
        self.assertIsNone(model.choose(profile, stale, workload())[0])
        for key in ("use_hf_rope", "use_qk_fused"):
            changed = deepcopy(profile["identity"])
            changed[key] = not changed[key]
            self.assertIsNone(model.choose(profile, changed, workload())[0])
        self.assertIsNone(model.choose(profile, profile["identity"], workload(4096))[0])
        profile["coefficients"]["r_l1__a_l1__m_l1"]["intercept_ms"] = 2.0
        self.assertEqual(model.choose(profile, profile["identity"], workload())[0].name, "r_dram__a_dram__m_dram")

    def test_width_sharded_attention_requires_quality_opt_in(self):
        profile = artificial_profile()
        profile["experimental_candidates"] = True
        profile["candidate_registry"] = [c.as_dict() for c in model.candidates(False, True)]
        profile["coefficients"]["r_dram__a_l1w2__m_dram"] = dict(intercept_ms=0.1, ms_per_mb=0.1)
        winner, _ = model.choose(profile, profile["identity"], workload())
        self.assertNotEqual(winner.name, "r_dram__a_l1w2__m_dram")
        os.environ["AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY"] = "1"
        winner, _ = model.choose(profile, profile["identity"], workload())
        self.assertEqual(winner.name, "r_dram__a_l1w2__m_dram")

    def test_direct_l1_qkv_is_distinct_and_requires_admitted_profile(self):
        name = "r_dram__a_l1_qkv_l1__m_dram"
        direct = model.registry()[name]
        safe = model.registry()["r_dram__a_l1__m_dram"]
        self.assertEqual(direct.policy.attention_qkv_memory, "attention")
        self.assertEqual(safe.policy.attention_qkv_memory, "dram")
        self.assertNotIn(name, {c.name for c in model.candidates()})
        self.assertIn(name, {c.name for c in model.candidates(include_direct_l1=True)})
        profile = artificial_profile()
        self.assertNotEqual(model.choose(profile, profile["identity"], workload())[0].name, name)
        profile["direct_l1_candidates"] = True
        profile["candidate_registry"] = [c.as_dict() for c in model.candidates(include_direct_l1=True)]
        profile["coefficients"][name] = dict(intercept_ms=0.1, ms_per_mb=0)
        # Direct QKV-in-L1 is an experimental quality-tolerant candidate.  A
        # profile admission flag alone must not silently enable it at runtime;
        # selection and validation both require the explicit opt-in.
        with patch.dict(os.environ, {"AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY": "1"}):
            self.assertEqual(model.choose(profile, profile["identity"], workload())[0].name, name)
            self.assertEqual(model.validate_selected(profile, profile["identity"], workload(), name), direct)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps(profile))
            self.assertEqual(model.load_profile(path), profile)
            profile["direct_l1_candidates"] = False
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "registry differs"):
                model.load_profile(path)

    def test_quality_tolerant_direct_qkv_requires_explicit_runtime_opt_in(self):
        name = "r_dram__a_l1_qkv_l1__m_dram"
        profile = artificial_profile()
        profile["direct_l1_candidates"] = True
        profile["candidate_registry"] = [c.as_dict() for c in model.candidates(include_direct_l1=True)]
        profile["coefficients"][name] = dict(intercept_ms=0.1, ms_per_mb=0)
        profile["quality_tolerant_candidates"] = [name]
        with patch.dict(os.environ, {}, clear=True):
            winner, _ = model.choose(profile, profile["identity"], workload())
            self.assertNotEqual(winner.name, name)
            with self.assertRaisesRegex(ValueError, "explicit quality opt-in"):
                model.validate_selected(profile, profile["identity"], workload(), name)
        with patch.dict(os.environ, {"AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY": "1"}):
            winner, _ = model.choose(profile, profile["identity"], workload())
            self.assertEqual(winner.name, name)
            self.assertEqual(model.validate_selected(profile, profile["identity"], workload(), name).name, name)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps(profile))
            self.assertEqual(model.load_profile(path), profile)

    def test_direct_l1_qkv_geometry_and_capacity_are_conservative(self):
        direct = model.registry()["r_dram__a_l1_qkv_l1__m_dram"]
        self.assertIsNone(direct.rejection(1536, 8960, (8, 8), 1465568, 12, 2, 128))
        self.assertIn("geometry", direct.rejection(1500, 8960, (8, 8), 1465568, 12, 2, 128))
        self.assertIn("envelope", direct.rejection(1536, 8960, (8, 8), 100000, 12, 2, 128))
        self.assertIn("geometry", direct.rejection(1536, 8960, (8, 8), 1465568))
        profile = artificial_profile()
        self.assertIsNone(direct.rejection_for_identity(profile["identity"]))

    def test_profile_rejects_unvalidated_synthetic_and_malformed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artificial-unit-test.json"
            profile = artificial_profile()
            path.write_text(json.dumps(profile))
            self.assertEqual(model.load_profile(path), profile)
            for change in (
                dict(evaluation=dict(passed=False)),
                dict(synthetic=True),
                dict(admission_passed=False),
                dict(timer="kernel_ms"),
                dict(history_bounds=[2176, 130]),
            ):
                path.write_text(json.dumps(profile | change))
                with self.assertRaises(ValueError):
                    model.load_profile(path)
            invalid = deepcopy(profile)
            invalid["coefficients"]["r_dram__a_dram__m_dram"]["ms_per_mb"] = float("nan")
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                model.load_profile(path)

    def test_profiles_cannot_add_undeclared_shards_or_incomplete_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artificial-unit-test.json"
            profile = artificial_profile()
            profile["coefficients"]["r_dram__a_dram__m_sharded_8_b2"] = dict(intercept_ms=0.1, ms_per_mb=0)
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "eligible candidates"):
                model.load_profile(path)
            profile = artificial_profile()
            profile["identity"].pop("precision")
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "identity fields"):
                model.load_profile(path)

    def test_wrong_layer_or_kv_metadata_cannot_be_scored(self):
        profile = artificial_profile()
        for metadata in ((AttentionLayer(),), (AttentionLayer(kv_bytes=2),) * 28):
            wrong = Workload(((SequenceWorkload(128, 128, 128),),), 128, attention_layers=metadata)
            chosen, reason = model.choose(profile, profile["identity"], wrong)
            self.assertIsNone(chosen)
            self.assertIn("metadata", reason)

    def test_unsupported_scope_does_not_inspect_runtime_or_checkpoint(self):
        args = SimpleNamespace(
            auto_shard_residency=None,
            auto_shard_residency_explicit=False,
            auto_shard_workload=workload(),
            base_model_name="unsupported",
        )
        with patch.dict(os.environ, {"AUTO_SHARD_BLOCK_COST_MODEL": "/artificial"}), patch.object(
            model, "load_profile", return_value=artificial_profile()
        ), patch.object(model, "runtime_context", side_effect=AssertionError("Must not inspect runtime")):
            model.maybe_select(args, SimpleNamespace(shape=(1, 1)), None)
        self.assertIn("scope", args.block_execution_decision["reason"])

    def test_validated_profile_selects_and_freezes_policy_before_any_execution(self):
        profile = artificial_profile()
        args = SimpleNamespace(
            auto_shard_residency=ActivationResidency(),
            auto_shard_residency_explicit=False,
            auto_shard_workload=workload(),
            max_batch_size=1,
            base_model_name="Qwen2.5-7B",
            max_seq_len=4096,
            n_layers=28,
            _enable_program_trace=True,
            prefetcher=None,
            use_hf_rope=False,
            use_qk_fused=True,
        )
        env = dict(
            AUTO_SHARD_BLOCK_COST_MODEL="/artificial-test", FORCE_HOST_SAMPLING="1", AUTO_SHARD_OBJECTIVE="memory_first"
        )
        with patch.dict(os.environ, env), patch.object(model, "load_profile", return_value=profile), patch.object(
            model, "runtime_context", return_value=profile["identity"]
        ):
            model.maybe_select(args, SimpleNamespace(shape=(1, 1)), SimpleNamespace(block_size=64, max_num_blocks=64))
            self.assertEqual(args.auto_shard_residency, model.registry()["r_l1__a_l1__m_l1"].policy)
            self.assertEqual(args.block_execution_decision["candidate"], "r_l1__a_l1__m_l1")
            with self.assertRaisesRegex(ValueError, "frozen"):
                model.maybe_select(args, None, None)

    def test_validated_profile_can_select_only_on_its_recorded_multichip_mesh(self):
        profile = artificial_profile()
        profile["identity"]["mesh"] = [1, 4]
        profile["identity"]["device_ids"] = [0, 1, 2, 3]
        args = SimpleNamespace(
            auto_shard_residency=ActivationResidency(),
            auto_shard_residency_explicit=False,
            auto_shard_workload=workload(),
            max_batch_size=1,
            base_model_name="Qwen2.5-7B",
            max_seq_len=4096,
            n_layers=28,
            _enable_program_trace=True,
            prefetcher=None,
            use_hf_rope=False,
            use_qk_fused=True,
        )
        env = dict(
            AUTO_SHARD_BLOCK_COST_MODEL="/artificial-test",
            FORCE_HOST_SAMPLING="1",
            AUTO_SHARD_OBJECTIVE="memory_first",
        )
        with patch.dict(os.environ, env), patch.object(model, "load_profile", return_value=profile), patch.object(
            model, "runtime_context", return_value=profile["identity"]
        ):
            model.maybe_select(args, SimpleNamespace(shape=(1, 4)), SimpleNamespace(block_size=64, max_num_blocks=64))
        self.assertIn("candidate", args.block_execution_decision)

    def test_disabled_selector_leaves_args_untouched(self):
        args = SimpleNamespace()
        with patch.object(model, "load_profile", side_effect=AssertionError("Must not load profiles")):
            model.maybe_select(args, None, None)
        self.assertEqual(vars(args), {})

    def test_manual_provenance_including_explicit_dram_and_partial_mapping(self):
        self.assertFalse(model.manual_requested())
        self.assertTrue(model.manual_requested("dram"))
        self.assertTrue(model.manual_requested({"attention": "l1"}))
        self.assertFalse(model.manual_requested(ActivationResidency(), False))
        os.environ["AUTO_SHARD_MLP_MEM"] = "dram"
        self.assertTrue(model.manual_requested(None, False))
        os.environ.pop("AUTO_SHARD_MLP_MEM")
        os.environ["AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY"] = "1"
        self.assertFalse(model.manual_requested(None, False))

    def test_automatic_conflict_manual_bypass_and_unsupported_workload(self):
        args = SimpleNamespace(auto_shard_residency=ActivationResidency(), auto_shard_residency_explicit=False)
        os.environ.update(AUTO_SHARD_BLOCK_COST_MODEL="/missing", AUTO_SHARD_MLP_COST_MODEL="/also-missing")
        with self.assertRaisesRegex(ValueError, "not both"):
            model.maybe_select(args, None, None)
        os.environ.pop("AUTO_SHARD_MLP_COST_MODEL")
        args.auto_shard_residency_explicit = True
        model.maybe_select(args, None, None)
        self.assertEqual(args.block_execution_decision["reason"], "explicit manual placement")
        with self.assertRaisesRegex(ValueError, "frozen"):
            model.maybe_select(args, None, None)
        args = SimpleNamespace(auto_shard_residency=None, auto_shard_residency_explicit=False)
        with patch.object(model, "load_profile", return_value=artificial_profile()):
            model.maybe_select(args, None, None)
        self.assertIn("structured", args.block_execution_decision["reason"])

    def test_constructor_hook_runs_before_base_and_preserves_shared_policy(self):
        with ModuleLoader() as loader:
            cls = loader.loaded["model_auto_shard"].Transformer
            args = SimpleNamespace(
                dim=64,
                norm_eps=1e-5,
                rms_norm_add_unit_offset=False,
                get_state_dict_prefix=lambda *a: "",
                ccl_topology=lambda: "linear",
            )
            target = ActivationResidency(residual="l1", attention="dram", mlp="l1")
            events = []

            def select(config, mesh, pages):
                events.append("select")
                config.auto_shard_residency = target

            def base(self, **kw):
                events.append("base")
                self.assertion = kw["args"].auto_shard_residency
                self.args = kw["args"]
                self.mesh_device = kw["mesh_device"]
                self.layers = []

            cls._stack_fractured_axis = lambda self: None
            loader.loaded["model_auto_shard"]._AutoShardRMSNorm = lambda **kw: None
            with patch.object(model, "maybe_select", side_effect=select), patch.object(
                cls.__mro__[1], "__init__", base
            ), patch.dict(os.environ, {"AUTO_SHARD_BLOCK_COST_MODEL": "/fake"}):
                instance = cls(args=args, state_dict={}, mesh_device=SimpleNamespace(shape=(1, 1)))
            self.assertEqual(events, ["select", "base"])
            self.assertIs(instance.residency, target)
            self.assertIs(instance.assertion, target)

    def test_factory_carries_unspecified_provenance_through_default_policy(self):
        with ModuleLoader() as loader:
            policies = []

            def create(mesh, **kw):
                policies.append(kw)
                return SimpleNamespace(tokenizer=None, processor=None), None, None, {}

            namespace = dict(
                ttnn=loader.runtime,
                create_submeshes=lambda *a: ["mesh"],
                get_local_submesh_indices=lambda _: [0],
                create_tt_model=create,
                create_tt_page_table=lambda **kw: None,
                Workload=Workload,
            )
            prepare = load_function(DEMO, "prepare_generator_args", namespace)
            prepare(
                1,
                1,
                None,
                False,
                1,
                None,
                4096,
                {},
                False,
                None,
                False,
                False,
                auto_shard_residency=ActivationResidency(),
                auto_shard_residency_explicit=False,
            )
            self.assertFalse(policies[0]["auto_shard_residency_explicit"])


if __name__ == "__main__":
    unittest.main()
