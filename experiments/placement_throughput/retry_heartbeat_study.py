#!/usr/bin/env python3
"""Resume a frozen block-placement study after a bounded ETH heartbeat failure.

This supervisor is outside the study's measurement source set. It never changes
successful results, calibration inputs, or the installed Metalium runtime.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiments.placement_throughput import block_placement as study


HEARTBEAT_REASON = "ETH core heartbeat check failed"
HEARTBEAT_LOG = "Timed out waiting for ETH heartbeat"


def failed_heartbeat_runs(directory):
    failures = []
    for state_path in sorted((directory / "runs").glob("*/state.json")):
        state = study.read(state_path)
        if state.get("status") != "failed":
            continue
        log_path = state_path.parent / "output.log"
        reason = state.get("result", {}).get("reason", "")
        if HEARTBEAT_REASON not in reason or not log_path.exists() or HEARTBEAT_LOG not in log_path.read_text(errors="replace"):
            raise RuntimeError(f"Non-heartbeat failure requires inspection: {state_path}")
        failures.append(state_path.parent)
    return failures


def archive_and_retry(run_dir, max_retries):
    attempts_dir = run_dir / "heartbeat-attempts"
    attempts_dir.mkdir(exist_ok=True)
    existing = sorted(attempts_dir.glob("attempt-*"))
    if len(existing) >= max_retries:
        raise RuntimeError(f"Heartbeat retry limit ({max_retries}) reached: {run_dir}")
    attempt_dir = attempts_dir / f"attempt-{len(existing) + 1:02d}"
    attempt_dir.mkdir()
    state = study.read(run_dir / "state.json")
    if state.get("status") != "failed" or HEARTBEAT_REASON not in state.get("result", {}).get("reason", ""):
        raise RuntimeError(f"Run is not a recorded heartbeat failure: {run_dir}")
    for name in ("state.json", "spec.json", "result.json", "output.log"):
        source = run_dir / name
        if source.exists():
            shutil.copy2(source, attempt_dir / name)
    study.save(attempt_dir / "audit.json", {
        "reason": "Bounded retry of ETH topology heartbeat failure",
        "archived_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_state_sha256": study.model.file_sha(attempt_dir / "state.json"),
    })
    study.save(run_dir / "state.json", {
        "status": "running", "spec": state["spec"], "run_id": state["run_id"],
    })
    return attempt_dir


def run(directory, stages, max_retries, retry_delay):
    manifest = study.read(directory / "manifest.json")
    if manifest["sources"] != study.model.execution_sources() or manifest["measurement_sources"] != study.measurement_sources():
        raise RuntimeError("Study sources changed; a fresh study is required")
    python = manifest["config"]["python"]
    if not Path(python).is_file():
        raise RuntimeError(f"Frozen Python executable is missing: {python}")
    for stage in stages:
        while True:
            before = set(failed_heartbeat_runs(directory))
            if before:
                if len(before) != 1:
                    raise RuntimeError(f"Expected one recoverable failed run; found {len(before)}")
                archive = archive_and_retry(next(iter(before)), max_retries)
                print(f"Archived prior heartbeat failure: {archive}", flush=True)
                time.sleep(retry_delay)
            print(f"START {stage}", flush=True)
            completed = subprocess.run(
                [python, str(study.ROOT / "experiments/placement_throughput/block_placement.py"),
                 stage, "--directory", str(directory)],
                cwd=study.ROOT,
            )
            print(f"FINISH {stage} exit={completed.returncode}", flush=True)
            if completed.returncode == 0:
                if stage == "validate" and not (directory / "profile-validated.json").exists():
                    raise RuntimeError("Held-out validation completed but did not promote a profile; smoke is not eligible")
                break
            after = set(failed_heartbeat_runs(directory))
            if not after or len(after) != 1:
                raise RuntimeError(f"{stage} failed without one recoverable ETH heartbeat failure")
            # The next loop archives and retries exactly that failed worker.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--max-heartbeat-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=5.0)
    parser.add_argument("stages", nargs="+", choices=("probe", "admit", "collect", "fit", "validate", "smoke"))
    args = parser.parse_args(argv)
    if args.max_heartbeat_retries < 1 or args.retry_delay < 0:
        parser.error("Retry count must be positive and delay nonnegative")
    run(args.directory.resolve(), args.stages, args.max_heartbeat_retries, args.retry_delay)


if __name__ == "__main__":
    main()
