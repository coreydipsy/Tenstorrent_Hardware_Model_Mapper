"""Host-only checks for the serial core-MLP study queue."""

from types import SimpleNamespace
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.placement_throughput import core_mlp_cross_model_queue as queue


class CoreMLPQueueTests(TestCase):
    def test_jobs_use_only_host_feasible_shards_and_matching_controls(self):
        shapes = {
            "Qwen2.5-7B": dict(dim=3584, hidden=20480, mesh=[1, 4], worker_grid=[8, 8], l1_capacity=1465568,
                                n_heads=28, n_kv_heads=4, head_dim=128),
            "Qwen2.5-1.5B": dict(dim=1536, hidden=8960, mesh=[1, 4], worker_grid=[8, 8], l1_capacity=1465568,
                                  n_heads=12, n_kv_heads=2, head_dim=128),
        }
        self.assertEqual([job[1] for job in queue.JOBS], list(shapes))
        for _, model, cores, block in queue.JOBS:
            names = queue.study.selected_candidates(True, False, False, queue.candidates(cores, block))
            self.assertEqual(names[0], queue.study.BASELINE)
            self.assertEqual(len(names), 5)
            for name in names:
                self.assertNotIn("l1w2", name)
                self.assertNotIn("qkv_l1", name)
                if "sharded" in name:
                    candidate = queue.study.model.registry()[name]
                    self.assertIsNone(candidate.rejection_for_identity(shapes[model]))
                    self.assertIsNone(candidate.rejection_for_weight_placement(
                        shapes[model], dict(intermediate_axis=1, model_axis=None)
                    ))

    def test_existing_queue_plan_cannot_change_before_hardware(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(directory=str(root), python="/usr/bin/python", runtime_root="/opt/tt-metal",
                                   models_root="/path/to/models", max_heartbeat_retries=3,
                                   hardware_wait_hours=1, poll_seconds=1, timeout=30)
            with patch.object(queue.hardware, "wait_for_hardware", side_effect=RuntimeError("stop before hardware")):
                with self.assertRaisesRegex(RuntimeError, "stop before hardware"):
                    queue.run(args)
                plan = queue.study.read(root / "queue-plan.json")
                plan["jobs"][0]["cores"] = 2
                queue.study.save(root / "queue-plan.json", plan)
                with self.assertRaisesRegex(RuntimeError, "plan or source identity changed"):
                    queue.run(args)
