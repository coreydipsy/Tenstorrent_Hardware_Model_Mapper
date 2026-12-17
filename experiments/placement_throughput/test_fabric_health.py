import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments.placement_throughput import fabric_health


class FabricHealthTests(unittest.TestCase):
    def test_missing_probe_is_setup_error(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(fabric_health, "_binary", return_value=None):
            result = fabric_health.run_preflight(None, Path(d) / "preflight.json")
            self.assertFalse(result["ok"])
            self.assertEqual(result["status"], "setup_error")
            self.assertEqual(json.loads((Path(d) / "preflight.json").read_text())["status"], "setup_error")

    def test_heartbeat_failure_is_classified_without_mutation(self):
        completed = mock.Mock(returncode=1, stdout="create_ethernet_map: ETH heartbeat e1-6 failed", stderr="")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(fabric_health, "_binary", return_value=Path("/probe")), mock.patch.object(
            fabric_health.subprocess, "run", return_value=completed
        ) as run:
            result = fabric_health.run_preflight(None, Path(d) / "preflight.json")
            self.assertFalse(result["ok"])
            self.assertEqual(result["failure_class"], "fabric_heartbeat")
            run.assert_called_once()

    def test_success_is_passed(self):
        completed = mock.Mock(returncode=0, stdout="Topology discovery passed", stderr="")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(fabric_health, "_binary", return_value=Path("/probe")), mock.patch.object(
            fabric_health.subprocess, "run", return_value=completed
        ):
            result = fabric_health.run_preflight(None, Path(d) / "preflight.json")
            self.assertTrue(result["ok"])
            self.assertEqual(result["status"], "passed")

    def test_timeout_bytes_output_is_recorded(self):
        timeout = fabric_health.subprocess.TimeoutExpired(
            ["/probe"], 1, output=b"partial topology", stderr=b"heartbeat timeout"
        )
        with tempfile.TemporaryDirectory() as d, mock.patch.object(
            fabric_health, "_binary", return_value=Path("/probe")
        ), mock.patch.object(fabric_health.subprocess, "run", side_effect=timeout):
            result = fabric_health.run_preflight(None, Path(d) / "preflight.json")
            self.assertEqual(result["status"], "timeout")
            self.assertIn("partial topology", result["output_tail"])


if __name__ == "__main__":
    unittest.main()
