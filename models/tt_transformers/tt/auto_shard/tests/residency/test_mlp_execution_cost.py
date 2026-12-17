import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency, resolve_activation_residency
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model
from models.tt_transformers.tt.auto_shard.mlp_local_layout import plan_mlp


class MLPExecutionCostTests(unittest.TestCase):
    def test_block_policy_environment_and_manual_precedence(self):
        env = dict(
            AUTO_SHARD_MLP_MEM="l1",
            AUTO_SHARD_MLP_LAYOUT="width_sharded",
            AUTO_SHARD_MLP_CORE_GRID="8x1",
            AUTO_SHARD_MLP_GATE_BLOCK_W="2",
            AUTO_SHARD_MLP_DOWN_BLOCK_W="2",
            AUTO_SHARD_MLP_OUT_SUBBLOCK_W="2",
        )
        with patch.dict(os.environ, env, clear=True):
            p = resolve_activation_residency()
            self.assertEqual((p.mlp_gate_block_w, p.mlp_down_block_w, p.mlp_out_subblock_w), (2, 2, 2))
            self.assertEqual(resolve_activation_residency(ActivationResidency()).mlp_gate_block_w, 1)

    def test_invalid_blocks_fail_before_hardware(self):
        for kwargs in (dict(mlp_gate_block_w=2), dict(mlp_down_block_w=0), dict(mlp_out_subblock_w=True)):
            with self.assertRaises(ValueError):
                ActivationResidency(**kwargs)
        with self.assertRaisesRegex(ValueError, "contraction"):
            plan_mlp(
                (1, 1, 32, 3584),
                (1, 1, 3584, 18944),
                (1, 1, 18944, 3584),
                (8, 2),
                "bfloat16",
                "bfloat8_b",
                "bfloat8_b",
                524288,
                gate_block_w=2,
            )

    def test_geometry_budget_and_program_are_joint_constraints(self):
        sharded = model.CANDIDATES[-1]
        self.assertTrue(sharded.feasible(3584, 18944, 1465568))
        self.assertFalse(sharded.feasible(3584, 18944, 1200000))
        self.assertFalse(sharded.feasible(1536, 8960, 1465568))
        p = sharded.policy(ActivationResidency("dram", attention="l1"))
        self.assertEqual(p.attention, "l1")
        self.assertEqual(p.mlp_gate_block_w, 2)

    def test_estimator_selects_only_admitted_feasible_candidates(self):
        coefficients = {
            "dram": dict(intercept_ms=2.0, ms_per_mb=0.0),
            "l1": dict(intercept_ms=1.0, ms_per_mb=0.0),
            "sharded": dict(intercept_ms=0.1, ms_per_mb=0.0),
        }
        self.assertEqual(model.choose(coefficients, ["dram", "l1"], 3584, 18944, 1465568).name, "l1")
        self.assertEqual(model.choose(coefficients, ["dram", "sharded_8_b2"], 3584, 18944, 1200000).name, "dram")
        self.assertIsNone(model.choose(coefficients, [], 3584, 18944, 1465568))

    def fixture(self):
        domain = dict(
            model="Qwen2.5-7B",
            dim=3584,
            hidden=18944,
            mesh=[1, 1],
            batch=1,
            input_dtype="bf16",
            weight_dtypes=["bf4", "bf4", "bf8"],
            projection_dtype="bf8",
            product_dtype="bf8",
            kernel=["test"],
            runtime_sha256="runtime",
            arch="wormhole_b0",
            worker_grid=[8, 7],
        )
        return dict(
            validated_domain=domain,
            evaluation=dict(passed=True),
            real_validation_passed=True,
            execution_sources=model.execution_sources(),
            candidate_registry=json.loads(json.dumps([asdict(c) for c in model.CANDIDATES])),
        )

    def test_unsupported_domain_stale_sources_and_rejected_fit_fall_back(self):
        data = self.fixture()
        context = data["validated_domain"].copy()
        self.assertTrue(model.compatible(data, context))
        for key, value in (
            ("batch", 2),
            ("mesh", [1, 2]),
            ("runtime_sha256", "changed"),
            ("input_dtype", "bf8"),
            ("worker_grid", [7, 7]),
        ):
            other = dict(context, **{key: value})
            self.assertFalse(model.compatible(data, other))
        for key, value in (
            ("execution_sources", {}),
            ("evaluation", {"passed": False}),
            ("real_validation_passed", False),
            ("candidate_registry", []),
        ):
            altered = dict(data, **{key: value})
            self.assertFalse(model.compatible(altered, context))
        self.assertFalse(model.compatible(dict(data, validated_domain={}), context))

    def test_opt_in_off_and_manual_choices_do_not_open_calibration(self):
        module = SimpleNamespace(residency=ActivationResidency())
        with patch.dict(os.environ, {}, clear=True):
            model.maybe_select(module, None)
        self.assertFalse(hasattr(module, "_mlp_execution_resolved"))
        module.residency = ActivationResidency("l1")
        with patch.dict(os.environ, {"AUTO_SHARD_MLP_COST_MODEL": "/missing"}, clear=True):
            model.maybe_select(module, None)
        self.assertEqual(module.mlp_execution_decision["reason"], "manual policy")

    def test_malformed_coefficients_fail_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            data = dict(
                schema=1,
                coefficients={family: dict(intercept_ms=-1, ms_per_mb=1) for family in ("dram", "l1", "sharded")},
            )
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                model.load_calibration(str(path), path.stat().st_mtime_ns)

    def test_v2_grid_overheads_and_v1_compatibility(self):
        coefficients={family:dict(intercept_ms=1.,ms_per_mb=0.) for family in ('dram','l1','sharded')}
        old=model.estimate(model.CANDIDATES[-1],3584,18944,coefficients)
        coefficients['sharded']=dict(intercept_ms_by_cores={'2':.2,'4':.4,'8':.8},ms_per_mb=0.)
        self.assertEqual(old,1.)
        self.assertEqual([model.estimate(c,3584,18944,coefficients) for c in model.CANDIDATES[2:]],[.2,.4,.8])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'v2.json'
            path.write_text(json.dumps(dict(schema=2,coefficients=coefficients)))
            self.assertEqual(model.load_calibration(str(path),path.stat().st_mtime_ns)['schema'],2)
            path=Path(directory)/'mismatch.json'
            path.write_text(json.dumps(dict(schema=1,coefficients=coefficients)))
            with self.assertRaisesRegex(ValueError,'schema/formula'):
                model.load_calibration(str(path),path.stat().st_mtime_ns)

    def test_v2_rejects_missing_negative_and_nonfinite_grid_costs(self):
        for intercepts in ({'2':.2,'4':.4},{'2':.2,'4':.4,'8':-1.},
                           {'2':.2,'4':.4,'8':float('nan')}):
            coefficients={family:dict(intercept_ms=1.,ms_per_mb=0.) for family in ('dram','l1')}
            coefficients['sharded']=dict(intercept_ms_by_cores=intercepts,ms_per_mb=.1)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'invalid.json'
                path.write_text(json.dumps(dict(schema=2,coefficients=coefficients)))
                with self.assertRaises(ValueError):
                    model.load_calibration(str(path),path.stat().st_mtime_ns)

    def test_supported_runtime_selection_and_out_of_domain_fallback(self):
        data = self.fixture()
        data.update(
            schema=1,
            eligible_qwen_candidates=["dram", "l1", "sharded_8_b2"],
            coefficients={
                "dram": dict(intercept_ms=2.0, ms_per_mb=0.0),
                "l1": dict(intercept_ms=1.0, ms_per_mb=0.0),
                "sharded": dict(intercept_ms=3.0, ms_per_mb=0.0),
            },
        )
        runtime = SimpleNamespace(get_max_worker_l1_unreserved_size=lambda: 1465568, DRAM_MEMORY_CONFIG="dram")

        def module(batch):
            return SimpleNamespace(
                residency=ActivationResidency(),
                args=SimpleNamespace(model_name="Qwen2.5-7B", max_batch_size=batch),
                dim=3584,
                hidden_dim=18944,
                mesh_device=SimpleNamespace(
                    shape=(1, 1), compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=7)
                ),
                ccl_dtype="bf8",
                activation_dtype="bf8",
                w1=SimpleNamespace(dtype="bf4"),
                w3=SimpleNamespace(dtype="bf4"),
                w2=SimpleNamespace(dtype="bf8"),
            )

        x = SimpleNamespace(dtype="bf16", padded_shape=(1, 1, 32, 3584), memory_config=lambda: "dram")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text(json.dumps(data))
            with patch.dict(os.environ, {"AUTO_SHARD_MLP_COST_MODEL": str(path)}, clear=True), patch.dict(
                "sys.modules", {"ttnn": runtime}
            ), patch.object(model, "runtime_identity", return_value=("runtime", "wormhole_b0")), patch.object(
                model, "kernel_signature", return_value=["test"]
            ):
                supported = module(1)
                model.maybe_select(supported, x)
                self.assertEqual(supported.residency.mlp, "l1")
                self.assertEqual(supported.residency.residual, "dram")
                unsupported = module(2)
                model.maybe_select(unsupported, x)
                self.assertEqual(unsupported.residency.mlp, "dram")
                self.assertIn("outside", unsupported.mlp_execution_decision["reason"])


if __name__ == "__main__":
    unittest.main()
