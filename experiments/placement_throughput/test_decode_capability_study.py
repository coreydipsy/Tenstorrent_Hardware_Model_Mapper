import os
import unittest
from contextlib import nullcontext
from pathlib import Path
import tempfile
from unittest.mock import patch

from experiments.placement_throughput.block_placement import manual_policy_environment
from experiments.placement_throughput.decode_capability_study import plans
from experiments.placement_throughput import decode_capability_study as study
from experiments.placement_throughput.block_placement_python import failure_kind
from models.tt_transformers.tt.auto_shard.act_layout import resolve_activation_residency
from models.tt_transformers.tt.auto_shard.attention_local_layout import AttentionLayoutError


class ManualCapabilityTests(unittest.TestCase):
    def test_command_uses_manifest_context_length(self):
        manifest = {"config": {"python": "python", "timeout": 1, "max_seq_len": 2048}}
        spec = {"mode": "eager", "prompt": "prompt.json"}
        argv = study.runner.command(manifest, spec)
        self.assertEqual(argv[argv.index("--max_seq_len") + 1], "2048")

    def test_each_requested_policy_round_trips_without_inheriting_shell_overrides(self):
        for name, policy in plans().items():
            with self.subTest(name=name), patch.dict(os.environ, manual_policy_environment(policy), clear=True):
                self.assertEqual(resolve_activation_residency(), resolve_activation_residency(policy))
        self.assertEqual(
            set(plans()),
            {
                "dram",
                "attention_l1_qkv_dram",
                "attention_w2",
                "attention_w4",
                "attention_w8",
                "residual_w4",
                "mlp_w4",
                "composed_w4",
                "composed_w8",
            },
        )

    def test_attention_fix_scope_contains_only_reference_and_corrected_l1(self):
        selected = plans("attention_fix")
        self.assertEqual(set(selected), {"dram", "attention_l1_qkv_dram"})
        self.assertEqual(selected["attention_l1_qkv_dram"]["attention"], "l1")
        self.assertEqual(selected["attention_l1_qkv_dram"]["attention_qkv_memory"], "dram")

    def test_attention_shard_scope_contains_reference_and_three_widths(self):
        selected = plans("attention_shards")
        self.assertEqual(set(selected), {"dram", "attention_wo_w2", "attention_wo_w4", "attention_wo_w8"})
        self.assertEqual(
            {tuple(selected[name]["attention_core_grid"]) for name in selected if name != "dram"},
            {(2, 1), (4, 1), (8, 1)},
        )
        self.assertTrue(all(selected[name]["attention_qkv_memory"] == "dram" for name in selected if name != "dram"))
        self.assertTrue(all(selected[name]["attention_output_block_w"] == 2 for name in selected if name != "dram"))
        block1 = plans("attention_shards", 1)
        self.assertTrue(all(block1[name]["attention_output_block_w"] == 1 for name in block1 if name != "dram"))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            plans("attention_shards", 0)

    def test_expected_geometry_rejection_is_separate_from_device_failure(self):
        self.assertEqual(failure_kind(AttentionLayoutError("unsupported grid")), "rejected")
        self.assertEqual(failure_kind(RuntimeError("device hang")), "failed")
        self.assertEqual(failure_kind(ValueError("unexpected setup error")), "failed")

    def exercise_pipeline(self, baseline_failure=False):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = dict(
                plans=dict(sorted(plans().items())),
                repetitions=3,
                timer=study.runner.model.TIMER,
                config=dict(seed=4821, device=0, checkpoint="fixture"),
            )
            study.runner.save(directory / "prompts/128.json", [{"prompt": "fixture"}])
            observed = []

            def fake_child(directory, manifest, spec):
                observed.append(spec)
                if spec.get("tensor_output"):
                    destination = Path(spec["tensor_output"])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(b"fixture snapshots")
                baseline = spec["manual_policy"] == plans()["dram"]
                reject = spec["mode"] == "eager" and (
                    baseline if baseline_failure else spec["manual_policy"] == plans()["attention_w2"]
                )
                return dict(
                    status="rejected" if reject else "passed",
                    result=dict(identity={}, trajectory=dict(tokens={}), tpot_ms=2.0, reason="fixture rejection"),
                )

            with (
                patch("experiments.activation_residency.synthetic_hardware.idle_lock", return_value=nullcontext()),
                patch.object(study.runner, "run_child", side_effect=fake_child),
                patch.object(study.runner, "check_identity"),
            ):
                if baseline_failure:
                    with self.assertRaisesRegex(RuntimeError, "Baseline numerical/trace failure"):
                        study.run(directory, manifest)
                    self.assertNotIn("timing", [spec["mode"] for spec in observed])
                else:
                    study.run(directory, manifest)
                    summary = study.runner.read(directory / "summary.json")
                    self.assertIn("attention_w2", summary["rejected"])
                    self.assertNotIn("attention_w2", summary["eligible"])
                    timed = [spec for spec in observed if spec["mode"] == "timing"]
                    self.assertEqual(len(timed), 3 * (len(plans()) - 1))
                    self.assertEqual({spec["repetition"] for spec in timed}, {0, 1, 2})
                    self.assertTrue(all(spec["manual_policy"] != plans()["attention_w2"] for spec in timed))

    def test_rejected_plans_never_enter_timing(self):
        self.exercise_pipeline()

    def test_baseline_failure_stops_the_entire_study(self):
        self.exercise_pipeline(baseline_failure=True)


if __name__ == "__main__":
    unittest.main()
