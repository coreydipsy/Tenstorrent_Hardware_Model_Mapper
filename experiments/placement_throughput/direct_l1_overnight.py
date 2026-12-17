#!/usr/bin/env python3
"""Resume-safe overnight direct-L1 studies after the Qwen7 1x4 admission.

Serial order: wait for admission, repeat the Qwen1.5B paired diagnostic in a
fresh directory, then Qwen7 development collect/fit/held-out validate/smoke.
Validation failure stops the queue; an unvalidated profile is never used by
the smoke stage. Existing worker locks, source hashes, and heartbeat retry
limits remain authoritative.
"""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from experiments.placement_throughput import block_placement as study
from experiments.placement_throughput import direct_l1_admission_queue as admission_queue


DIRECT = "r_dram__a_l1_qkv_l1__m_dram"
STAGES = ("collect", "fit", "validate", "smoke")


def process_is_running(pid, expected):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except FileNotFoundError:
        return False
    if state == "Z":
        return False
    if expected not in command:
        raise RuntimeError(f"PID {pid} now identifies another process: {command}")
    return True


def wait_for_admission(directory, pid, interval):
    marker = directory / "admission.json"
    while process_is_running(pid, "retry_heartbeat_study"):
        print(f"WAIT Qwen7 admission pid={pid}", flush=True)
        time.sleep(interval)
    if not marker.exists():
        raise RuntimeError(f"Qwen7 admission exited without results: {directory}")
    admission = study.read(marker)
    if not admission.get("complete") or study.BASELINE not in admission.get("eligible", ()):
        raise RuntimeError(f"Qwen7 baseline or admission did not complete: {marker}")
    manifest = study.read(directory / "manifest.json")
    if manifest["sources"] != study.model.execution_sources() or manifest["measurement_sources"] != study.measurement_sources():
        raise RuntimeError("Qwen7 admission source identity changed")
    return admission


def run(args):
    output = Path(args.directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another overnight supervisor already owns this queue") from None
    diagnostic_source = Path(args.diagnostic_source).resolve()
    qwen7 = Path(args.qwen7_study).resolve()
    plan = {
        "kind": "direct_l1_serial_overnight_v1",
        "diagnostic_source": str(diagnostic_source),
        "diagnostic_source_sha256": study.model.file_sha(diagnostic_source / "manifest.json"),
        "qwen7_study": str(qwen7),
        "qwen7_manifest_sha256": study.model.file_sha(qwen7 / "manifest.json"),
        "stages": ["wait_for_qwen7_admission", "qwen15_paired_diagnostic", *[f"qwen7_{s}" for s in STAGES]],
    }
    plan_path = output / "plan.json"
    if plan_path.exists() and study.read(plan_path) != plan:
        raise RuntimeError("Overnight plan or frozen study manifest changed")
    study.save(plan_path, plan)

    def status(stage, state, **extra):
        study.save(output / "status.json", dict(stage=stage, status=state, **extra))
        print(f"{state.upper()} {stage}", flush=True)

    status("wait_for_qwen7_admission", "running")
    admission = wait_for_admission(qwen7, args.admission_pid, args.poll_seconds)
    status("wait_for_qwen7_admission", "passed")

    repeated = output / "qwen15-paired-repeat"
    if not (repeated / "diagnostic-results.json").exists():
        admission_queue.wait_for_hardware(args.poll_seconds, time.monotonic() + args.hardware_wait_hours * 3600)
        status("qwen15_paired_diagnostic", "running")
        with (output / "qwen15-paired-repeat.log").open("a") as log:
            completed = subprocess.run([
                sys.executable, "-m", "experiments.placement_throughput.diagnose_direct_l1",
                "--source", str(diagnostic_source), "--directory", str(repeated),
                "--repetitions", str(args.repetitions),
                "--max-heartbeat-retries", str(args.max_heartbeat_retries),
                "--refresh-worker-source-for-diagnostic",
            ], cwd=study.ROOT, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"Paired repeat failed; inspect {output / 'qwen15-paired-repeat.log'}")
    report = study.read(repeated / "diagnostic-results.json")
    if len(report.get("paired_ratios", ())) != args.repetitions:
        raise RuntimeError("Paired repeat report has the wrong number of repetitions")
    status("qwen15_paired_diagnostic", "passed",
           median_paired_ratios=report["median_paired_ratios"])

    if DIRECT not in admission["eligible"]:
        reason = admission.get("rejected", {}).get(DIRECT, "not admitted")
        status("qwen7_direct_l1_admission", "rejected", reason=reason)
        print("Qwen7 direct L1 is excluded from calibration; continuing with admitted candidates", flush=True)

    for stage in STAGES:
        if stage != "fit":
            admission_queue.wait_for_hardware(args.poll_seconds, time.monotonic() + args.hardware_wait_hours * 3600)
        status(f"qwen7_{stage}", "running")
        with (output / f"qwen7-{stage}.log").open("a") as log:
            with subprocess.Popen([
                sys.executable, "-m", "experiments.placement_throughput.retry_heartbeat_study",
                "--directory", str(qwen7),
                "--max-heartbeat-retries", str(args.max_heartbeat_retries), stage,
            ], cwd=study.ROOT, stdout=log, stderr=subprocess.STDOUT) as worker:
                code = worker.wait()
        if code:
            raise RuntimeError(f"Qwen7 {stage} failed; inspect {output / f'qwen7-{stage}.log'}")
        if stage == "validate" and not (qwen7 / "profile-validated.json").exists():
            raise RuntimeError("Qwen7 profile was not promoted; smoke must not run")
        status(f"qwen7_{stage}", "passed")
    status("complete", "passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--qwen7-study", required=True)
    parser.add_argument("--admission-pid", type=int, required=True)
    parser.add_argument("--diagnostic-source", required=True)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--max-heartbeat-retries", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--hardware-wait-hours", type=float, default=12)
    args = parser.parse_args(argv)
    if min(args.admission_pid, args.repetitions, args.max_heartbeat_retries, args.poll_seconds) <= 0 or args.hardware_wait_hours <= 0:
        parser.error("PID, repetition count, retry count, polling interval, and hardware wait must be positive")
    try:
        run(args)
    except BaseException as exc:
        output = Path(args.directory).resolve()
        if output.is_dir():
            previous = study.read(output / "status.json") if (output / "status.json").exists() else {}
            study.save(output / "status.json", dict(stage=previous.get("stage"), status="failed",
                                                    reason=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
