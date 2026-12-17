"""Host-only safety checks for the overnight queue gates."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.placement_throughput import direct_l1_overnight as queue


class DirectL1OvernightTests(TestCase):
    def test_baseline_must_be_admitted_before_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = {
                "sources": queue.study.model.execution_sources(),
                "measurement_sources": queue.study.measurement_sources(),
            }
            (directory / "manifest.json").write_text(json.dumps(manifest))
            with patch.object(queue, "process_is_running", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "exited without results"):
                    queue.wait_for_admission(directory, 123, 1)
                (directory / "admission.json").write_text(json.dumps({
                    "complete": True, "eligible": [],
                }))
                with self.assertRaisesRegex(RuntimeError, "baseline or admission"):
                    queue.wait_for_admission(directory, 123, 1)
                (directory / "admission.json").write_text(json.dumps({
                    "complete": True, "eligible": [queue.study.BASELINE],
                }))
                self.assertIn(queue.study.BASELINE, queue.wait_for_admission(directory, 123, 1)["eligible"])

    def test_pid_reuse_is_rejected(self):
        with patch.object(Path, "read_text", return_value="123 (python) S 1"), patch.object(
            Path, "read_bytes", return_value=b"unrelated-process\0"
        ):
            with self.assertRaisesRegex(RuntimeError, "another process"):
                queue.process_is_running(123, "direct_l1_admission_queue")
