"""Host-only checks for the serial direct-L1 admission queue."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.placement_throughput import direct_l1_admission_queue as queue


class DirectL1AdmissionQueueTests(TestCase):
    def test_completed_diagnostic_is_required(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "exited without a report"):
                queue.wait_for_diagnostic(directory, 999999999, 1)
            (directory / "diagnostic-results.json").write_text(json.dumps({"paired_ratios": [{"repetition": 0}]}))
            (directory / "manifest.json").write_text(json.dumps({
                "sources": queue.study.model.execution_sources(),
                "measurement_sources": queue.study.measurement_sources(),
            }))
            self.assertEqual(queue.wait_for_diagnostic(directory, 999999999, 1)["paired_ratios"][0]["repetition"], 0)

    def test_probe_retries_only_recorded_heartbeat_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "manifest.json").write_text("{}")
            with patch.object(queue.subprocess, "run") as child, patch.object(queue.retry, "run") as retry:
                child.return_value.returncode = 1
                with patch.object(queue, "wait_for_hardware"):
                    queue.run_stage(directory, "probe", ["python", "probe"], 3, 1, 100)
                retry.assert_called_once_with(directory, ("probe",), 3, 5.0)

    def test_completed_admission_is_not_restarted(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "admission.json").write_text(json.dumps({"complete": True}))
            with patch.object(queue.retry, "run") as retry:
                queue.run_stage(directory, "admit", ["python", "probe"], 3, 1, 100)
                retry.assert_not_called()

    def test_busy_hardware_waits_without_creating_a_failed_run(self):
        with patch.object(queue, "idle_lock", side_effect=[queue.HardwareBusy("occupied"), object()]) as idle:
            with patch.object(queue.time, "sleep") as sleep, patch.object(queue.time, "monotonic", return_value=0):
                # The second successful lock must support close().
                idle.side_effect = [queue.HardwareBusy("occupied"), type("Lock", (), {"close": lambda self: None})()]
                queue.wait_for_hardware(1, 100)
                sleep.assert_called_once_with(1)
