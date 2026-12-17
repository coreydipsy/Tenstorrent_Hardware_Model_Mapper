import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import sys

from experiments.placement_throughput import retry_heartbeat_study as retry


class RetryHeartbeatStudyTests(unittest.TestCase):
    def make_run(self, directory, reason=retry.HEARTBEAT_REASON, log=retry.HEARTBEAT_LOG):
        run_dir = directory / "runs" / "run-id"
        run_dir.mkdir(parents=True)
        state = {"status": "failed", "run_id": "run-id", "spec": {"mode": "timing"},
                 "result": {"status": "failed", "reason": reason}}
        retry.study.save(run_dir / "state.json", state)
        retry.study.save(run_dir / "spec.json", state["spec"])
        retry.study.save(run_dir / "result.json", state["result"])
        (run_dir / "output.log").write_text(log)
        return run_dir

    def test_only_recorded_heartbeat_failure_is_recoverable(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            run_dir = self.make_run(directory)
            self.assertEqual(retry.failed_heartbeat_runs(directory), [run_dir])
            archive = retry.archive_and_retry(run_dir, 2)
            self.assertEqual(json.loads((archive / "state.json").read_text())["status"], "failed")
            self.assertEqual(json.loads((run_dir / "state.json").read_text())["status"], "running")
            self.assertEqual((archive / "output.log").read_text(), retry.HEARTBEAT_LOG)
            self.assertEqual(retry.failed_heartbeat_runs(directory), [])
            retry.study.save(run_dir / "state.json", json.loads((archive / "state.json").read_text()))
            retry.archive_and_retry(run_dir, 2)
            with self.assertRaisesRegex(RuntimeError, "retry limit"):
                retry.archive_and_retry(run_dir, 2)

    def test_other_failures_stop_without_changing_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            run_dir = self.make_run(directory, reason="PCC gate failed", log="FAILED")
            before = (run_dir / "state.json").read_bytes()
            with self.assertRaisesRegex(RuntimeError, "Non-heartbeat failure"):
                retry.failed_heartbeat_runs(directory)
            self.assertEqual((run_dir / "state.json").read_bytes(), before)
            self.assertFalse((run_dir / "heartbeat-attempts").exists())

    def test_unpromoted_validation_never_starts_smoke(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            retry.study.save(directory / "manifest.json", {
                "sources": retry.study.model.execution_sources(),
                "measurement_sources": retry.study.measurement_sources(),
                "config": {"python": sys.executable},
            })
            with mock.patch.object(retry.subprocess, "run", return_value=mock.Mock(returncode=0)) as run_stage:
                with self.assertRaisesRegex(RuntimeError, "did not promote"):
                    retry.run(directory, ("validate", "smoke"), 1, 0)
            self.assertEqual(run_stage.call_count, 1)


if __name__ == "__main__":
    unittest.main()
