from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
from contextlib import nullcontext

from experiments.placement_throughput import attention_hardware_queue as queue
from experiments.activation_residency import synthetic_hardware as hardware


class QueueSafetyTests(unittest.TestCase):
    def test_missing_devices_stop_instead_of_waiting(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan = dict(directory=temporary, publish=False, stages=[dict(name="fixture", kind="synthetic")])
            with (
                patch.object(queue, "verify_sources"),
                patch.object(queue, "verify_checkpoint"),
                patch.object(hardware, "idle_lock", side_effect=RuntimeError("No visible Tenstorrent device nodes")),
                patch.object(queue.time, "sleep") as sleep,
                patch.object(queue, "run_process") as process,
            ):
                queue.execute(plan)
            sleep.assert_not_called()
            process.assert_not_called()
            self.assertIn("No visible", queue.runner.read(Path(temporary) / "state.json")["error"])

    def test_checkpoint_rechecked_after_busy_wait_before_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            events = []

            def check(*_):
                events.append("check")

            def launch(*_):
                events.append("launch")
                raise RuntimeError("fixture stop")

            plan = dict(
                directory=temporary,
                publish=False,
                stages=[dict(name="fixture", kind="synthetic", cwd=temporary, argv=["fixture"])],
            )
            with (
                patch.object(queue, "verify_sources"),
                patch.object(queue, "verify_checkpoint", side_effect=check),
                patch.object(hardware, "idle_lock", side_effect=[hardware.HardwareBusy("owned"), nullcontext()]),
                patch.object(queue.time, "sleep", side_effect=lambda _: events.append("wait")),
                patch.object(queue, "run_process", side_effect=launch),
            ):
                queue.execute(plan)
            self.assertEqual(events, ["check", "wait", "check", "launch"])

    def test_ownership_failures_are_distinct_from_confirmed_busy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            devices = root / "devices"
            devices.mkdir()
            (devices / "0").touch()
            lock = root / "lock"

            def location(name):
                return lock if name.startswith("/tmp/") else devices

            for code, stdout, stderr, error in (
                (0, "12345", "/dev/tenstorrent/0:", hardware.HardwareBusy),
                (2, "", "permission denied", RuntimeError),
                (1, "", "unexpected warning", RuntimeError),
                (0, "", "", RuntimeError),
            ):
                with (
                    self.subTest(code=code, stderr=stderr),
                    patch.object(hardware, "Path", side_effect=location),
                    patch.object(
                        hardware.subprocess, "run", return_value=subprocess.CompletedProcess([], code, stdout, stderr)
                    ),
                ):
                    with self.assertRaises(error) as caught:
                        hardware.idle_lock()
                    if error is RuntimeError:
                        self.assertNotIsInstance(caught.exception, hardware.HardwareBusy)
            with (
                patch.object(hardware, "Path", side_effect=location),
                patch.object(hardware.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "")),
            ):
                with hardware.idle_lock():
                    pass

    def test_archive_excludes_weights_caches_correctness_and_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "input"
            for name in (
                "manifest.json",
                "runs/one/output.log",
                "tensor-cache/metadata.json",
                "runtime-cache/source.json",
                "correctness/snapshot.json",
                "weights.safetensors",
                "values.pt",
            ):
                path = data / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            (data / "external.json").symlink_to(data / "manifest.json")
            archive = root / "results.tar.gz"
            queue.archive_inputs(archive, {"study": data})
            with tarfile.open(archive) as tar:
                self.assertEqual(set(tar.getnames()), {"study/manifest.json", "study/runs/one/output.log"})

    def test_only_known_candidate_numerical_failures_are_rejections(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "result.json"
            queue.runner.save(output, dict(error="AssertionError: Compute baseline PCC 0.98"))
            self.assertTrue(queue.expected_rejection(dict(kind="synthetic", baseline_stage="baseline"), output))
            self.assertFalse(queue.expected_rejection(dict(kind="synthetic", baseline_stage=None), output))
            queue.runner.save(output, dict(error="RuntimeError: device hang"))
            self.assertFalse(queue.expected_rejection(dict(kind="synthetic", baseline_stage="baseline"), output))

    def test_source_change_stops_before_starting_any_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan = dict(directory=temporary, publish=False, stages=[dict(name="fixture")])
            with (
                patch.object(queue, "verify_sources", side_effect=RuntimeError("sources changed")),
                patch.object(queue, "run_process") as process,
            ):
                queue.execute(plan)
                process.assert_not_called()
            self.assertEqual(queue.runner.read(Path(temporary) / "state.json")["status"], "stopped")

    def test_timeout_terminates_only_the_new_stage_process_group(self):
        process = Mock(pid=123456)
        process.wait.side_effect = [subprocess.TimeoutExpired(["fixture"], 1), 0]
        with (
            patch.object(queue.subprocess, "Popen", return_value=process) as start,
            patch.object(queue.os, "killpg") as kill,
        ):
            with self.assertRaisesRegex(TimeoutError, "own process group"):
                queue.run_process(["fixture"], "/tmp", {}, None, 1)
            self.assertTrue(start.call_args.kwargs["start_new_session"])
            kill.assert_called_once_with(123456, queue.signal.SIGTERM)

    def test_completed_or_interrupted_queue_evidence_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "state.json"
            queue.runner.save(state_path, dict(status="stopped", evidence="preserve"))
            with self.assertRaises(FileExistsError):
                queue.execute(dict(directory=temporary))
            self.assertEqual(queue.runner.read(state_path)["evidence"], "preserve")


if __name__ == "__main__":
    unittest.main()
