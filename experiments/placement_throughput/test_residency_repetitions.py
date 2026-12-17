from pathlib import Path
from unittest.mock import patch

from experiments.placement_throughput import run_residency_repetitions as runner


def test_hardware_busy_is_explicit_retry_type():
    assert issubclass(runner.HardwareBusy, RuntimeError)


def test_runner_source_preserves_busy_attempt_logs():
    source = Path(runner.__file__).read_text()
    assert "except HardwareBusy" in source
    assert 'reason="hardware busy"' in source
