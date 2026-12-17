#!/usr/bin/env python3
"""Wait behind shared hardware users, run frozen studies serially, publish evidence.

The global hardware lock is never bypassed or removed. Each existing harness
retains its own lock/idle check. A separate queue lock prevents duplicate queues.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import block_placement as runner
from experiments.placement_throughput.decode_capability_study import sources


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def archive_inputs(destination, inputs):
    """Only textual experiment evidence; never weights, tensors or cache contents."""
    excluded = {"tensor-cache", "runtime-cache", "correctness", "__pycache__", ".cache", ".git"}
    allowed = {".json", ".log", ".txt", ".md", ".patch"}
    with tarfile.open(destination, "w:gz") as tar:
        for label, directory in inputs.items():
            directory = Path(directory)
            if not directory.exists():
                continue
            for path in sorted(directory.rglob("*")):
                relative = path.relative_to(directory)
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and not excluded.intersection(relative.parts)
                    and path.suffix in allowed
                ):
                    tar.add(path, arcname=str(Path(label) / relative), recursive=False)


def build_plan(directory, baseline, studies):
    python = sys.executable
    stages = []
    historical = Path("./experiments/placement_throughput/generated/block-hw-01f9-attempt4")
    for model in ("qwen15", "qwen7b"):
        stages.append(
            dict(
                name=f"historical-{model}",
                kind="diagnostic",
                cwd=str(baseline),
                argv=[
                    python,
                    str(baseline / "experiments/placement_throughput/attention_stage_diagnostic.py"),
                    "--study",
                    str(historical / f"{model}-interleaved"),
                    "--directory",
                    "{output}",
                ],
            )
        )
    for profile in ("bf16_hf", "default_performance"):
        baseline_name = f"synthetic-{profile}-dram"
        for cores in (None, 4, 8):
            name = baseline_name if cores is None else f"synthetic-{profile}-w{cores}"
            argv = [
                python,
                str(ROOT / "experiments/activation_residency/synthetic_decoder.py"),
                "--component",
                "attention",
                "--implementation",
                "reference",
                "--profile",
                profile,
                "--memory",
                "dram",
                "--steps",
                "65",
                "--output",
                "{output}",
            ]
            if cores:
                argv += [
                    "--attention-memory",
                    "l1",
                    "--attention-layout",
                    "width_sharded",
                    "--attention-core-grid",
                    f"{cores}x1",
                    "--baseline",
                    "{baseline}",
                    "--baseline-comparison",
                    "compute",
                ]
            stages.append(
                dict(
                    name=name,
                    kind="synthetic",
                    cwd=str(ROOT),
                    argv=argv,
                    baseline_stage=baseline_name if cores else None,
                )
            )
    for model in ("tinyllama", "mistral", "qwen15", "qwen7b"):
        stages.append(
            dict(
                name=f"model-{model}",
                kind="study",
                cwd=str(ROOT),
                study=str(studies / model),
                argv=[
                    python,
                    str(ROOT / "experiments/placement_throughput/decode_capability_study.py"),
                    "run",
                    "--directory",
                    str(studies / model),
                ],
            )
        )
    return dict(
        schema="attention_hardware_queue_v1",
        created=now(),
        directory=str(directory),
        branch=git("branch", "--show-current"),
        commit=git("rev-parse", "HEAD"),
        sources=sources(),
        baseline=str(baseline),
        baseline_commit=git("rev-parse", "HEAD", cwd=baseline),
        environment=runner.read(
            ROOT
            / "experiments/placement_throughput/attention_capability_results/implementation-checkpoint/environment.json"
        ),
        models=runner.read(
            ROOT / "experiments/placement_throughput/attention_capability_results/implementation-checkpoint/models.json"
        ),
        stages=stages,
        studies=str(studies),
        publish=True,
    )


def verify_sources(plan):
    if git("branch", "--show-current") != plan["branch"]:
        raise RuntimeError("Implementation worktree branch changed while queued")
    if git("rev-parse", "HEAD") != plan["commit"] or sources() != plan["sources"]:
        raise RuntimeError("Queued execution sources changed; prepare a fresh queue")
    if git("diff", "HEAD", "--name-only"):
        raise RuntimeError("Tracked local changes appeared; preserve them and stop")
    if git("rev-parse", "HEAD", cwd=plan["baseline"]) != plan["baseline_commit"] or git(
        "diff", "HEAD", "--name-only", cwd=plan["baseline"]
    ):
        raise RuntimeError("Historical diagnostic worktree changed")
    environment = plan["environment"]
    if runner.model.file_sha(environment["binary_path"]) != environment["binary_sha256"]:
        raise RuntimeError("Installed native runtime changed while queued")


def verify_checkpoint(plan, stage):
    if stage["kind"] != "study":
        return
    manifest = runner.read(Path(stage["study"]) / "manifest.json")
    if manifest["sources"] != stage.get("manifest_sources", sources()):
        raise RuntimeError("Prepared model study sources changed")
    checkpoint = Path(manifest["config"]["checkpoint"])
    for model in plan["models"]["models"]:
        if checkpoint.name == model["name"]:
            for entry in model["files"]:
                if runner.model.file_sha(checkpoint / entry["name"]) != entry["sha256"]:
                    raise RuntimeError(f"Downloaded checkpoint changed: {checkpoint / entry['name']}")


def expected_rejection(stage, output):
    if stage["kind"] != "synthetic" or not stage.get("baseline_stage") or not output.exists():
        return False
    error = runner.read(output).get("error", "")
    return error.startswith("AssertionError:") and any(
        text in error
        for text in (
            "Compute baseline PCC",
            "Compute baseline NRMSE",
            "CPU accuracy degradation",
            "CPU-reference output PCC",
            "KV cache PCC",
        )
    )


def run_process(argv, cwd, env, log, timeout):
    # A new process group contains only this queue's stage and its workers.
    # On an outer timeout, do not orphan a worker that still owns the device.
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return subprocess.CompletedProcess(argv, process.wait(timeout=timeout))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
        raise TimeoutError(f"Stage exceeded {timeout}s; stopped only its own process group; inspect device health")
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        raise


def publish(plan, state):
    verify_sources(plan)
    output = ROOT / "experiments/placement_throughput/attention_capability_results" / Path(plan["directory"]).name
    output.mkdir(parents=True, exist_ok=False)
    runner.save(output / "queue-plan.json", plan)
    runner.save(output / "outcome.json", state)
    inputs = {"queue": plan["directory"]}
    inputs.update({f"model-{p.name}": str(p) for p in Path(plan["studies"]).iterdir() if p.is_dir()})
    archive_inputs(output / "results.tar.gz", inputs)
    (output / "README.md").write_text(
        "# Queued attention validation evidence\n\n"
        f"Queue execution status: **{state['status']}**. See outcome.json and archived logs.\n\n"
        "Study completion is separate from candidate admission: rejected plans remain rejected. "
        + plan.get(
            "study_description",
            "This queue performs no fitting or automatic promotion, and does not merge implementation branches. ",
        )
        + "Archive excludes converted weights, caches and correctness tensors; raw tensors remain on the machine.\n"
    )
    hashes = [f"{runner.model.file_sha(p)}  {p.name}" for p in sorted(output.iterdir()) if p.is_file()]
    (output / "SHA256SUMS").write_text("\n".join(hashes) + "\n")
    subprocess.run(["git", "add", "--", str(output.relative_to(ROOT))], cwd=ROOT, check=True)
    subprocess.run(
        ["git", "commit", "-m", f"Record queued attention validation: {state['status']}"], cwd=ROOT, check=True
    )
    subprocess.run(
        ["git", "push", "origin", plan["branch"]],
        cwd=ROOT,
        check=True,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
        timeout=60,
    )
    return dict(commit=git("rev-parse", "HEAD"), branch=plan["branch"], directory=str(output))


def execute(plan):
    directory = Path(plan["directory"])
    with (directory / "queue.lock").open("a+") as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute_locked(plan)


def execute_locked(plan):
    from experiments.activation_residency.synthetic_hardware import HardwareBusy, idle_lock

    directory = Path(plan["directory"])
    if (directory / "state.json").exists():
        raise FileExistsError("Preserve existing queue evidence; prepare a new queue directory")
    state = dict(status="starting", pid=os.getpid(), started=now(), stages=[])
    runner.save(directory / "state.json", state)
    outputs = {}
    started = time.monotonic()
    try:
        wait_for_dependency(plan, state, directory, started)
        for stage in plan["stages"]:
            verify_sources(plan)
            verify_checkpoint(plan, stage)
            attempt = 0
            while True:
                verify_sources(plan)
                if time.monotonic() - started > plan.get("max_seconds", 86400):
                    raise TimeoutError("Queue exceeded its declared deadline; stopped without resetting devices")
                try:
                    with idle_lock():
                        pass
                except (BlockingIOError, HardwareBusy) as error:
                    state.update(
                        status="waiting_for_hardware", active_stage=stage["name"], reason=str(error), updated=now()
                    )
                    runner.save(directory / "state.json", state)
                    time.sleep(30)
                    continue
                # Recheck immediately before launch after a potentially long wait.
                verify_checkpoint(plan, stage)
                verify_sources(plan)
                target = directory / "stages" / stage["name"] / f"attempt-{attempt:03d}"
                target.mkdir(parents=True, exist_ok=False)
                output = target / ("capture" if stage["kind"] == "diagnostic" else "result.json")
                baseline = (
                    str(Path(outputs[stage["baseline_stage"]]).with_suffix(".pt"))
                    if stage.get("baseline_stage")
                    else ""
                )
                argv = [arg.replace("{output}", str(output)).replace("{baseline}", baseline) for arg in stage["argv"]]
                row = dict(
                    name=stage["name"],
                    kind=stage["kind"],
                    attempt=attempt,
                    argv=argv,
                    cwd=stage["cwd"],
                    output=str(output),
                    started=now(),
                    status="running",
                )
                state["stages"].append(row)
                state.update(status="running", active_stage=stage["name"], updated=now())
                state.pop("reason", None)
                runner.save(directory / "state.json", state)
                env = os.environ.copy()
                for key in list(env):
                    if key.startswith(("AUTO_SHARD_", "FORCE_", "MLP_FF", "ATTN_")):
                        env.pop(key, None)
                env.update(
                    PYTHONPATH=stage["cwd"],
                    PYTHONDONTWRITEBYTECODE="1",
                    TT_METAL_HOME="/opt/tt-metal",
                    TT_METAL_RUNTIME_ROOT="/opt/tt-metal",
                    TT_METAL_CACHE="~/.cache/tt-metal-residency",
                )
                with (target / "output.log").open("w") as log:
                    result = run_process(
                        argv, stage["cwd"], env, log, stage.get("timeout", 14400 if stage["kind"] == "study" else 1800)
                    )
                row.update(exit_code=result.returncode, ended=now())
                text = (target / "output.log").read_text(errors="replace")
                if result.returncode and "BlockingIOError" in text and "fcntl.flock" in text:
                    row["status"] = "lock_race_retry"
                    attempt += 1
                    continue
                if result.returncode:
                    if expected_rejection(stage, output):
                        row["status"] = "numerically_rejected"
                        break
                    row["status"] = "failed"
                    raise RuntimeError(
                        f"Stage {stage['name']} failed; no further hardware launched; inspect {target / 'output.log'}"
                    )
                if stage["kind"] == "diagnostic" and not (output / "comparison.json").exists():
                    raise RuntimeError("Diagnostic completion missing")
                if stage["kind"] == "synthetic" and runner.read(output).get("status") != "passed":
                    raise RuntimeError("Synthetic completion missing")
                if stage["kind"] == "study" and not (Path(stage["study"]) / "summary.json").exists():
                    raise RuntimeError("Model study completion missing")
                row["status"] = "passed"
                outputs[stage["name"]] = str(output)
                break
            runner.save(directory / "state.json", state)
        state.update(status="execution_complete", ended=now())
    except BaseException as error:
        state.update(status="stopped", error=f"{type(error).__name__}: {error}", ended=now())
    runner.save(directory / "state.json", state)
    if plan["publish"]:
        try:
            state["publication"] = publish(plan, state)
        except BaseException as error:
            state["publication_error"] = f"{type(error).__name__}: {error}"
    runner.save(directory / "state.json", state)
    print(json.dumps(state, indent=2), flush=True)


def wait_for_dependency(plan, state, directory, started):
    if not plan.get("after"):
        return
    predecessor = Path(plan["after"])
    while True:
        verify_sources(plan)
        previous = runner.read(predecessor) if predecessor.exists() else dict(status="not_started")
        if previous["status"] == "stopped" or previous.get("publication_error"):
            raise RuntimeError(
                "Predecessor stopped or could not publish; corrective review required before follow-up hardware"
            )
        if previous["status"] == "execution_complete" and previous.get("publication"):
            state["dependency"] = dict(path=str(predecessor), publication=previous["publication"])
            return
        if time.monotonic() - started > plan.get("max_seconds", 86400):
            raise TimeoutError("Predecessor did not complete within queue's declared deadline")
        state.update(status="waiting_for_dependency", predecessor=str(predecessor), updated=now())
        runner.save(directory / "state.json", state)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--studies", type=Path)
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    if opts.stage == "prepare":
        if not opts.baseline or not opts.studies:
            parser.error("prepare requires --baseline and --studies")
        directory.mkdir(parents=True, exist_ok=False)
        runner.save(directory / "plan.json", build_plan(directory, opts.baseline.resolve(), opts.studies.resolve()))
    else:

        def stop(*_):
            raise KeyboardInterrupt("Queue cancelled by SIGTERM")

        signal.signal(signal.SIGTERM, stop)
        execute(runner.read(directory / "plan.json"))


if __name__ == "__main__":
    main()
