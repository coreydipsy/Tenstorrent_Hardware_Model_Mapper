"""Non-invasive fabric health preflight for multi-chip studies.

The probe intentionally uses stock TT-Metal topology discovery rather than the
Auto-Shard worker.  A failed preflight prevents an expensive model launch and
is recorded separately from placement eligibility or numerical results.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time


HEARTBEAT_MARKERS = ("ETH heartbeat", "heartbeat", "create_ethernet_map")
DEFAULT_TIMEOUT = 45


def _binary(runtime_root: str | None) -> Path | None:
    configured = os.environ.get("TT_FABRIC_HEALTH_BINARY")
    candidates = [Path(configured)] if configured else []
    if runtime_root:
        candidates.append(Path(runtime_root) / "build_Release/test/tt_metal/tt_fabric/test_physical_discovery")
    candidates.append(Path("/opt/tt-metal/build_Release/test/tt_metal/tt_fabric/test_physical_discovery"))
    return next((p for p in candidates if p.is_file()), None)


def run_preflight(runtime_root: str | None, output: Path, timeout: int = DEFAULT_TIMEOUT) -> dict:
    """Run stock PrintHostTopology and write an auditable JSON result.

    No reset, firmware operation, or device mutation is performed.  The caller
    may use ``ok`` as a gate before opening a model.  A missing binary is a
    setup failure, not a fabric failure.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    binary = _binary(runtime_root)
    command = None if binary is None else [
        str(binary), "--gtest_filter=PhysicalDiscovery.PrintHostTopology", "--gtest_color=no"
    ]
    started = time.monotonic()
    result = {
        "ok": False,
        "status": "setup_error" if binary is None else "running",
        "command": command,
        "timeout_seconds": timeout,
    }
    if binary is not None:
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
            text = (completed.stdout or "") + (completed.stderr or "")
            result.update(
                ok=completed.returncode == 0,
                status="passed" if completed.returncode == 0 else "failed",
                exit_code=completed.returncode,
                output_tail=text[-12000:],
            )
            if completed.returncode != 0 and any(marker.lower() in text.lower() for marker in HEARTBEAT_MARKERS):
                result["failure_class"] = "fabric_heartbeat"
            elif completed.returncode != 0:
                result["failure_class"] = "topology_probe_failure"
        except subprocess.TimeoutExpired as exc:
            def _text(value):
                if value is None:
                    return ""
                return value.decode(errors="replace") if isinstance(value, bytes) else value

            text = _text(exc.stdout) + _text(exc.stderr)
            result.update(status="timeout", failure_class="fabric_probe_timeout", output_tail=text[-12000:])
    result["elapsed_seconds"] = time.monotonic() - started
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result

