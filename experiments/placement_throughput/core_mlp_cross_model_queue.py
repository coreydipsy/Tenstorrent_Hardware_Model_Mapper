#!/usr/bin/env python3
"""Serial, source-frozen Qwen core-sharded MLP placement studies on 1x4.

Qwen7 uses the 4-core/block-2 layout; Qwen1.5 uses 2 cores/block-1. Each study
keeps DRAM and interleaved L1 controls, then admits, measures, freezes, and
validates its own profile. Rejected layouts and failed baselines never enter a
latency fit. The block-placement worker owns the hardware lock for each run.
"""

import argparse
import fcntl
from pathlib import Path
import subprocess
import time

from experiments.placement_throughput import block_placement as study
from experiments.placement_throughput import direct_l1_admission_queue as hardware
from experiments.placement_throughput import retry_heartbeat_study as retry


JOBS = (
    ("qwen7-1x4-core-mlp", "Qwen2.5-7B", 4, 2),
    ("qwen15-1x4-core-mlp", "Qwen2.5-1.5B", 2, 1),
)


def candidates(cores, block):
    return (
        "r_dram__a_dram__m_l1",
        "r_dram__a_l1__m_dram",
        f"r_dram__a_dram__m_sharded_{cores}_b{block}",
        f"r_dram__a_l1__m_sharded_{cores}_b{block}",
    )


def run(args):
    output = Path(args.directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "queue.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another core-MLP queue already owns this directory") from None
        python, runtime = Path(args.python).resolve(), Path(args.runtime_root).resolve()
        if not python.is_file() or not runtime.is_dir():
            raise RuntimeError("Installed Metalium Python or runtime root is missing")
        jobs = [
            dict(name=name, checkpoint=str((Path(args.models_root) / model).resolve()),
                 mesh="N300x1x4", candidates=list(candidates(cores, block)), cores=cores, block=block)
            for name, model, cores, block in JOBS
        ]
        plan = dict(kind="serial_core_mlp_cross_model_v1", jobs=jobs, python=str(python),
                    runtime_root=str(runtime), source=study.model.execution_sources(),
                    measurement_source=study.measurement_sources(), max_heartbeat_retries=args.max_heartbeat_retries)
        plan_path = output / "queue-plan.json"
        if plan_path.exists() and study.read(plan_path) != plan:
            raise RuntimeError("Queued plan or source identity changed; use a fresh directory")
        study.save(plan_path, plan)
        deadline = time.monotonic() + args.hardware_wait_hours * 3600
        outcomes = {}

        def status(job, stage, state, **extra):
            row = dict(job=job, stage=stage, status=state, **extra)
            study.save(output / "queue-status.json", row)
            print(f"{state.upper()} {job} {stage}", flush=True)

        for job in jobs:
            name = job["name"]
            directory = output / name
            checkpoint = Path(job["checkpoint"])
            if not (checkpoint / "config.json").is_file():
                raise RuntimeError(f"Checkpoint missing: {checkpoint}")
            if (directory / "manifest.json").exists():
                old = study.read(directory / "manifest.json")
                if old["sources"] != plan["source"] or old["measurement_sources"] != plan["measurement_source"]:
                    raise RuntimeError(f"Study source identity changed: {directory}")
            if not (directory / "probe.json").exists():
                status(name, "probe", "running")
                hardware.wait_for_hardware(args.poll_seconds, deadline)
                cmd = [str(python), str(study.ROOT / "experiments/placement_throughput/block_placement.py"),
                       "probe", "--directory", str(directory), "--checkpoint", str(checkpoint),
                       "--python", str(python), "--runtime-root", str(runtime),
                       "--mesh-device", job["mesh"], "--objective", "analytical", "--include-shards",
                       "--timeout", str(args.timeout)]
                for candidate in job["candidates"]:
                    cmd += ["--candidate", candidate]
                completed = subprocess.run(cmd, cwd=study.ROOT, check=False)
                if completed.returncode:
                    if not (directory / "manifest.json").exists():
                        raise RuntimeError(f"Probe setup failed: {directory}")
                    retry.run(directory, ("probe",), args.max_heartbeat_retries, 5.0)
            probe = study.read(directory / "probe.json")
            manifest = study.read(directory / "manifest.json")
            expected = list(study.selected_candidates(True, False, False, job["candidates"]))
            if (manifest["sources"] != plan["source"] or manifest["measurement_sources"] != plan["measurement_source"]
                    or manifest["config"]["selected_candidates"] != expected
                    or manifest["config"]["checkpoint"] != str(checkpoint)
                    or manifest["config"]["mesh_shape"] != [1, 4]
                    or manifest["config"]["objective"] != "analytical"):
                raise RuntimeError(f"Probed study differs from frozen queue plan: {directory}")
            if probe["identity"]["mesh"] != [1, 4]:
                raise RuntimeError(f"Wrong probed mesh: {directory}")
            for candidate in job["candidates"]:
                if "sharded" in candidate:
                    reason = study.model.registry()[candidate].rejection_for_identity(probe["identity"])
                    if reason:
                        raise RuntimeError(f"Host feasibility changed for {candidate}: {reason}")
            status(name, "probe", "passed")

            if not (directory / "admission.json").exists() or not study.read(directory / "admission.json").get("complete"):
                status(name, "admit", "running")
                hardware.wait_for_hardware(args.poll_seconds, deadline)
                retry.run(directory, ("admit",), args.max_heartbeat_retries, 5.0)
            admission = study.read(directory / "admission.json")
            if study.BASELINE not in admission["eligible"]:
                raise RuntimeError(f"DRAM baseline failed admission: {directory}")
            admitted_shards = [candidate for candidate in admission["eligible"] if "sharded" in candidate]
            status(name, "admit", "passed", eligible=admission["eligible"], rejected=admission["rejected"])
            if not admitted_shards:
                status(name, "complete", "skipped", reason="No core-sharded MLP candidate passed admission")
                outcomes[name] = "skipped"
                continue

            for stage in ("collect", "fit", "validate", "smoke"):
                if stage == "smoke" and not (directory / "profile-validated.json").exists():
                    raise RuntimeError("Smoke requires a validated profile")
                if stage != "fit":
                    hardware.wait_for_hardware(args.poll_seconds, deadline)
                status(name, stage, "running")
                try:
                    retry.run(directory, (stage,), args.max_heartbeat_retries, 5.0)
                except RuntimeError as exc:
                    if (stage == "validate" and str(exc).startswith("Held-out validation completed but did not promote")
                            and (directory / "validation.json").exists()):
                        report = study.read(directory / "validation.json")
                        if report.get("passed") is False and not (directory / "profile-validated.json").exists():
                            status(name, stage, "not_promoted", report=str(directory / "validation.json"))
                            outcomes[name] = "not_promoted"
                            break
                    raise
                status(name, stage, "passed")
            else:
                status(name, "complete", "passed", profile=str(directory / "profile-validated.json"))
                outcomes[name] = "passed"
        status("all", "complete", "passed" if all(value == "passed" for value in outcomes.values()) else "partial",
               outcomes=outcomes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--models-root", default="/path/to/models")
    parser.add_argument("--python", default="python3")
    parser.add_argument("--runtime-root", default="/opt/tt-metal")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--max-heartbeat-retries", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--hardware-wait-hours", type=float, default=24)
    args = parser.parse_args(argv)
    if min(args.timeout, args.max_heartbeat_retries, args.poll_seconds) <= 0 or args.hardware_wait_hours <= 0:
        parser.error("Timeout, retry count, polling interval, and hardware wait must be positive")
    run(args)


if __name__ == "__main__":
    main()
