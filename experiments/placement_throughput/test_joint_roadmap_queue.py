"""Host-only checks for the unattended follow-up controller."""

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.placement_throughput import joint_roadmap_queue as queue


class JointRoadmapQueueTests(TestCase):
    def test_joint_and_sequential_demo_environments_are_exclusive(self):
        with patch.dict(os.environ, {"AUTO_SHARD_BLOCK_COST_MODEL": "stale", "FORCE_MESH": "2x2"}), patch.object(
            queue.study.model, "load_profile", return_value={"identity": {"device_ids": [0, 1, 2, 3]}}
        ):
            sequential = queue.demo_env("Qwen2.5-7B", Path("/tmp/profile"), Path("/tmp/index"), "sequential")
            joint = queue.demo_env("Qwen2.5-7B", Path("/tmp/profile"), Path("/tmp/index"), "joint")
        self.assertEqual(sequential["AUTO_SHARD_BLOCK_COST_MODEL"], "/tmp/profile")
        self.assertEqual(sequential["AUTO_SHARD_JOINT_SELECTION"], "0")
        self.assertNotIn("AUTO_SHARD_BLOCK_COST_MODEL", joint)
        self.assertEqual(joint["AUTO_SHARD_JOINT_SELECTION"], "1")
        self.assertEqual(joint["FORCE_MESH"], "1x4")
        self.assertEqual(joint["PINNED_DEVICE_IDS"], "[0, 1, 2, 3]")
        self.assertEqual(joint["TT_METAL_HOME"], str(queue.ROOT))
        self.assertEqual(joint["TT_METAL_RUNTIME_ROOT"], str(queue.RUNTIME))

    def test_upstream_must_finish_with_same_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            upstream = Path(temporary)
            plan = dict(sources=queue.sources())
            queue.save(upstream / "queue-status.json", dict(job="all", stage="complete", status="passed"))
            queue.save(upstream / "queue-plan.json", dict(source={}, measurement_source={}))
            with self.assertRaisesRegex(RuntimeError, "different sources"):
                queue.wait_upstream(upstream, 1, plan, 1)
            queue.save(upstream / "queue-plan.json", dict(
                source=plan["sources"]["execution"], measurement_source=plan["sources"]["measurement"]
            ))
            self.assertEqual(queue.wait_upstream(upstream, 1, plan, 1)["status"], "passed")

    def test_stale_process_does_not_satisfy_wait_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(queue, "upstream_alive", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "exited without final results"):
                    queue.wait_upstream(Path(temporary), 123, dict(sources=queue.sources()), 1)

    def test_demo_workload_is_fixed_and_comparable(self):
        args = queue.demo_args(Path("/tmp/prompts.json"))
        self.assertIn("--max_generated_tokens", args)
        self.assertIn("128", args)
        self.assertIn("--enable_trace", args)
        self.assertIn("--stop_at_eos", args)
        self.assertIn("--input_prompts=/tmp/prompts.json", args)

    def test_only_recognized_heartbeat_is_retried_and_archived(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "demo.log"
            lock = SimpleNamespace(close=lambda: None)
            calls = []

            def fake_run(*args, **kwargs):
                calls.append(1)
                kwargs["stdout"].write(
                    "ETH core heartbeat check failed\nTimed out waiting for ETH heartbeat"
                    if len(calls) == 1 else "Average speed: 20.00ms"
                )
                return SimpleNamespace(returncode=1 if len(calls) == 1 else 0)

            with patch.object(queue, "hardware_lock", return_value=lock), patch.object(
                queue.subprocess, "run", side_effect=fake_run
            ), patch.object(queue.time, "sleep"):
                self.assertIn("Average speed", queue.run_logged(["fake"], {}, log, 1))
            self.assertEqual(len(calls), 2)
            self.assertTrue(log.with_suffix(".heartbeat-01.log").exists())

    def test_capability_cache_requires_disk_headroom(self):
        with patch.object(queue.shutil, "disk_usage", return_value=SimpleNamespace(free=10 * 2**30)):
            with self.assertRaisesRegex(RuntimeError, "free"):
                queue.require_free_space(Path("/tmp"))
        with patch.object(queue.shutil, "disk_usage", return_value=SimpleNamespace(free=30 * 2**30)):
            queue.require_free_space(Path("/tmp"))

