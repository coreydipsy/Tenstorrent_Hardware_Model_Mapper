#!/usr/bin/env python3
"""Serial, resumable direct-L1 capability admissions after the paired diagnostic.

This queue does not fit or validate latency profiles. Each study uses the
block-placement worker's hardware lock and immutable source/measurement hashes.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time

from experiments.placement_throughput import block_placement as study
from experiments.placement_throughput import retry_heartbeat_study as retry
from experiments.activation_residency.synthetic_hardware import HardwareBusy, idle_lock


JOBS = (
    ("qwen7-1x4", "Qwen2.5-7B", "N300x1x4"),
    ("qwen15-2x2", "Qwen2.5-1.5B", "N150x4"),
    ("qwen7-2x2", "Qwen2.5-7B", "N150x4"),
)
CANDIDATES = ("r_dram__a_l1__m_dram", "r_dram__a_l1_qkv_l1__m_dram")


def wait_for_diagnostic(directory, pid, interval):
    report = directory / "diagnostic-results.json"
    while not report.exists():
        try:
            # A zombie does not count as an active supervisor.
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except FileNotFoundError:
            raise RuntimeError(f"Diagnostic exited without a report: {directory}") from None
        if state == "Z":
            raise RuntimeError(f"Diagnostic exited without a report: {directory}")
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        if "diagnose_direct_l1" not in command or str(directory) not in command:
            raise RuntimeError(f"Diagnostic PID now identifies another process: {pid}")
        print(f"WAIT diagnostic pid={pid}", flush=True)
        time.sleep(interval)
    result = study.read(report)
    if not result.get("paired_ratios"):
        raise RuntimeError(f"Diagnostic report is incomplete: {report}")
    manifest = study.read(directory / "manifest.json")
    if manifest["sources"] != study.model.execution_sources() or manifest["measurement_sources"] != study.measurement_sources():
        raise RuntimeError("Diagnostic source identity differs from the queued study sources")
    return result


def wait_for_hardware(interval, deadline):
    while True:
        try:
            lock = idle_lock()
        except (HardwareBusy, BlockingIOError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError("Hardware remained busy past the queue deadline") from exc
            print(f"WAIT hardware: {exc}", flush=True)
            time.sleep(interval)
        else:
            lock.close()
            return


def run_stage(directory, stage, command, max_retries, poll_seconds, deadline):
    if stage == "probe" and (directory / "probe.json").exists():
        return
    if stage == "admit" and (directory / "admission.json").exists():
        if study.read(directory / "admission.json").get("complete"):
            return
    wait_for_hardware(poll_seconds, deadline)
    print(f"START {directory.name} {stage}", flush=True)
    if stage == "probe":
        completed = subprocess.run(command, cwd=study.ROOT, check=False)
        if completed.returncode:
            # Only an archived, recognized ETH heartbeat failure may retry.
            if not (directory / "manifest.json").exists():
                raise RuntimeError(f"Probe setup failed: {directory}")
            retry.run(directory, ("probe",), max_retries, 5.0)
    else:
        retry.run(directory, ("admit",), max_retries, 5.0)
    print(f"FINISH {directory.name} {stage}", flush=True)


def run(args):
    diagnostic = Path(args.diagnostic).resolve()
    queue = Path(args.directory).resolve()
    if queue in diagnostic.parents or diagnostic in queue.parents or queue == diagnostic:
        raise ValueError("Queue and diagnostic directories must be separate")
    if not Path(args.python).is_file() or not Path(args.runtime_root).is_dir():
        raise RuntimeError("Metalium Python or runtime root is unavailable")
    wait_for_diagnostic(diagnostic, args.diagnostic_pid, args.poll_seconds)
    queue.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.hardware_wait_hours * 3600
    for name, model, mesh in JOBS:
        if args.jobs and name not in args.jobs:
            continue
        checkpoint = Path(args.models_root) / model
        if not (checkpoint / "config.json").is_file():
            raise RuntimeError(f"Checkpoint missing: {checkpoint}")
        directory = queue / name
        if (directory / "manifest.json").exists():
            old = study.read(directory / "manifest.json")
            if old["sources"] != study.model.execution_sources() or old["measurement_sources"] != study.measurement_sources():
                raise RuntimeError(f"Queued study source identity changed: {directory}")
        command = [
            args.python, str(study.ROOT / "experiments/placement_throughput/block_placement.py"),
            "probe", "--directory", str(directory), "--checkpoint", str(checkpoint),
            "--python", args.python, "--runtime-root", args.runtime_root,
            "--mesh-device", mesh, "--objective", "analytical",
            "--include-direct-l1", "--timeout", str(args.timeout),
        ]
        for candidate in CANDIDATES:
            command += ["--candidate", candidate]
        run_stage(directory, "probe", command, args.max_heartbeat_retries, args.poll_seconds, deadline)
        run_stage(directory, "admit", command, args.max_heartbeat_retries, args.poll_seconds, deadline)
        admission = study.read(directory / "admission.json")
        if study.BASELINE not in admission["eligible"]:
            raise RuntimeError(f"DRAM baseline failed: {directory}")
        print(json.dumps({"job": name, "eligible": admission["eligible"],
                          "rejected": admission["rejected"]}, sort_keys=True), flush=True)
    print("QUEUE COMPLETE: admissions only; no latency profiles fitted", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--diagnostic", required=True)
    parser.add_argument("--diagnostic-pid", type=int, required=True)
    parser.add_argument("--models-root", default="/path/to/models")
    parser.add_argument("--python", default="python3")
    parser.add_argument("--runtime-root", default="/opt/tt-metal")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--max-heartbeat-retries", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--hardware-wait-hours", type=float, default=12)
    parser.add_argument("--job", dest="jobs", action="append", choices=[job[0] for job in JOBS],
                        help="Run only a named independent study; repeat to select several")
    args = parser.parse_args(argv)
    if args.diagnostic_pid <= 0 or args.poll_seconds <= 0 or args.max_heartbeat_retries <= 0 or args.hardware_wait_hours <= 0:
        parser.error("PID, polling interval, retry count, and hardware wait must be positive")
    run(args)


if __name__ == "__main__":
    main()
