#!/usr/bin/env python3
"""Serial, source-frozen follow-up to the active core-MLP calibration.

The controller waits for its upstream queue, checks validated profiles, runs
observed 1x4 joint smoke and matched three-way demos, then admits other model
families separately. Known 2x2/DP/14B blockers remain explicit gates.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from experiments.activation_residency.synthetic_hardware import HardwareBusy, idle_lock
from experiments.placement_throughput import block_placement as study


ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python3")
RUNTIME = Path("/opt/tt-metal")
SPEED = re.compile(r"Average speed:\s*([0-9.]+)ms")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sources():
    return dict(execution=study.model.execution_sources(), measurement=study.measurement_sources())


def assert_sources(plan):
    if sources() != plan["sources"]:
        raise RuntimeError("Execution or measurement source changed; stop before hardware")


def upstream_alive(pid, upstream):
    try:
        command = [part.decode(errors="replace") for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if part]
        state = Path(f"/proc/{pid}/stat").read_text().split()[2]
    except FileNotFoundError:
        return False
    if state == "Z" or not any("core_mlp_cross_model_queue" in item for item in command) or "--directory" not in command:
        return False
    requested = Path(command[command.index("--directory") + 1])
    if not requested.is_absolute():
        requested = Path(f"/proc/{pid}/cwd") / requested
    return requested.resolve() == upstream


def wait_upstream(upstream, pid, plan, seconds):
    while True:
        assert_sources(plan)
        status_path = upstream / "queue-status.json"
        if status_path.exists():
            status = read(status_path)
            if status.get("job") == "all" and status.get("stage") == "complete":
                old = read(upstream / "queue-plan.json")
                if old["source"] != plan["sources"]["execution"] or old["measurement_source"] != plan["sources"]["measurement"]:
                    raise RuntimeError("Upstream study used different sources")
                return status
        if not upstream_alive(pid, upstream):
            raise RuntimeError("Upstream queue exited without final results")
        time.sleep(seconds)


def hardware_lock(seconds):
    while True:
        try:
            return idle_lock()
        except (HardwareBusy, BlockingIOError):
            time.sleep(seconds)


def require_free_space(path, gib=20):
    available = shutil.disk_usage(path).free
    if available < gib * 2**30:
        raise RuntimeError(f"Only {available / 2**30:.1f} GiB free; stop before creating model caches")


def run_logged(command, env, log, seconds):
    for attempt in range(4):
        lock = hardware_lock(seconds)
        try:
            with log.open("w") as output:
                code = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=False).returncode
        finally:
            lock.close()
        result = log.read_text(errors="replace")
        if not code:
            return result
        heartbeat = "ETH core heartbeat check failed" in result and "Timed out waiting for ETH heartbeat" in result
        if not heartbeat or attempt == 3:
            raise RuntimeError(f"Hardware command exited {code}: {log}")
        log.rename(log.with_suffix(f".heartbeat-{attempt + 1:02d}.log"))
        time.sleep(5)
    raise AssertionError("Unreachable retry state")


def demo_args(prompt):
    return [
        str(ROOT / "models/tt_transformers/demo/simple_text_demo_auto_shard.py"),
        "-k", "performance and batch-1 and not ci", "-q", "-s", "-c", str(ROOT / "pytest.ini"),
        f"--rootdir={ROOT}", f"--confcutdir={ROOT}", "--color=no", "--timeout=1800",
        "--batch_size", "1", "--max_seq_len", "4096", "--max_generated_tokens", "128",
        "--data_parallel", "1", "--repeat_batches", "1", "--stop_at_eos", "0", "--enable_trace",
        f"--input_prompts={prompt}", "--instruct", "0", "--mode", "full",
        "--page_params", '{"page_block_size":64,"page_max_num_blocks_per_dp":64}',
    ]


def demo_env(model, profile, index, method):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("AUTO_SHARD_", "FORCE_")) or key in ("MESH_DEVICE", "TT_MESH_GRAPH_DESC_PATH"):
            env.pop(key, None)
    env.update(
        HF_MODEL=str(ROOT.parent / "models" / model), MESH_DEVICE="AUTO", FORCE_MESH="1x4", AUTO_DP="0",
        AUTO_SHARD_OBJECTIVE="analytical", AUTO_SHARD_OPTIMIZED="0", FORCE_HOST_SAMPLING="1",
        AUTO_SHARD_JOINT_SELECTION="0",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        # Keep generated mesh/report artifacts in this writable checkout while
        # resolving Metalium kernels and the SFPI toolchain from the installed
        # runtime.  Setting both variables to a temporary overlay mixes source
        # trees and caused the Qwen retry to miss tilize_helpers.hpp.
        TT_METAL_HOME=str(ROOT), TT_METAL_RUNTIME_ROOT=str(RUNTIME),
    )
    ids = study.model.load_profile(profile)["identity"]["device_ids"] if profile else [0, 1, 2, 3]
    env["PINNED_DEVICE_IDS"] = json.dumps(ids)
    if method == "sequential":
        env["AUTO_SHARD_BLOCK_COST_MODEL"] = str(profile)
    elif method == "joint":
        env.update(AUTO_SHARD_JOINT_SELECTION="1", AUTO_SHARD_JOINT_PROFILES=str(index))
    return env


def fixed_mesh(output, upstream, name, model, profile_path, profile, plan, seconds):
    study_dir = upstream / name
    destination = output / name
    destination.mkdir(parents=True, exist_ok=True)
    index = destination / "profile-index.json"
    save(index, [str(profile_path.resolve())])
    observed = destination / "joint-observation.json"
    if not observed.exists():
        assert_sources(plan)
        env = demo_env(model, profile_path, index, "joint")
        env.update(JOINT_OBSERVATION_PATH=str(observed), JOINT_EXPECTED_LAYERS=str(profile["identity"]["n_layers"]))
        command = [str(PYTHON), str(ROOT / "experiments/placement_throughput/joint_plan_observe.py")]
        command += demo_args(study_dir / "prompts/256.json")
        run_logged(command, env, destination / "joint-observe.log", seconds)
    result = read(observed)
    if result["selected"]["mesh"] != [1, 4] or not all(result[role] for role in ("attention", "mlp")):
        raise RuntimeError("Incomplete observed joint plan")
    rows = []
    for length in (256, 768, 1536):
        for repetition in range(2):
            for method in ("default", "sequential", "joint"):
                assert_sources(plan)
                log = destination / f"{method}-{length}-rep{repetition}.log"
                if not log.exists() or not SPEED.search(log.read_text(errors="replace")):
                    run_logged([str(PYTHON), str(ROOT / "experiments/placement_throughput/pinned_demo.py"),
                                *demo_args(study_dir / f"prompts/{length}.json")],
                               demo_env(model, profile_path, index, method), log, seconds)
                match = SPEED.search(log.read_text(errors="replace"))
                if not match:
                    raise RuntimeError(f"Missing measured TPOT: {log}")
                rows.append(dict(prompt=length, repetition=repetition, method=method,
                                 tpot_ms=float(match.group(1)), log=str(log)))
                save(destination / "comparison.json", rows)
    return dict(observation=str(observed), comparison=str(destination / "comparison.json"))


def run(args):
    output, upstream = args.directory.resolve(), args.upstream.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(schema="joint_roadmap_queue_v1", upstream=str(upstream), upstream_pid=args.upstream_pid,
                sources=sources(), controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (output / "plan.json").exists() and read(output / "plan.json") != plan:
        raise RuntimeError("Frozen controller plan changed; use a fresh directory")
    save(output / "plan.json", plan)
    state = dict(status="running", stages={})

    def stage(name, status, **details):
        state["stages"][name] = dict(status=status, **details)
        save(output / "status.json", state)
        print(f"{name}: {status} {details}", flush=True)

    try:
        stage("upstream", "waiting")
        finished = wait_upstream(upstream, args.upstream_pid, plan, args.poll_seconds)
        stage("upstream", "complete", outcomes=finished.get("outcomes", {}))
        completed = []
        for name, model in (("qwen7-1x4-core-mlp", "Qwen2.5-7B"),
                            ("qwen15-1x4-core-mlp", "Qwen2.5-1.5B")):
            path = upstream / name / "profile-validated.json"
            if not path.exists():
                stage(name, "blocked", reason="No validated profile from the frozen study")
                continue
            profile = study.model.load_profile(path)
            identity = profile["identity"]
            if (identity["model"] != model or identity["mesh"] != [1, 4]
                    or identity["mapping_objective"] != "analytical"
                    or identity["execution_sources"] != plan["sources"]["execution"]
                    or "weight_placements" not in profile):
                raise RuntimeError(f"Profile identity or weight placement differs: {path}")
            stage(name, "running", profile=str(path))
            stage(name, "passed", **fixed_mesh(output, upstream, name, model, path, profile, plan, args.poll_seconds))
            completed.append(model)
        if not completed:
            raise RuntimeError("No validated 1x4 profile is available")

        # Try the already supported two-chip line as an alternative topology.
        # A smoke proves basic execution only; local calibration would still
        # require extending the block study runner after upstream completion.
        stage("second_topology_1x2", "running")
        log = output / "qwen15-1x2-dram-baseline.log"
        env = demo_env("Qwen2.5-1.5B", None, None, "default")
        env["FORCE_MESH"] = "1x2"
        assert_sources(plan)
        text = log.read_text(errors="replace") if log.exists() else ""
        if not SPEED.search(text):
            require_free_space(output)
            text = run_logged([str(PYTHON), str(ROOT / "experiments/placement_throughput/pinned_demo.py"), *demo_args(
                upstream / "qwen15-1x4-core-mlp/prompts/256.json"
            )], env, log, args.poll_seconds)
        match = SPEED.search(text)
        if not match:
            raise RuntimeError("1x2 DRAM baseline finished without a TPOT")
        stage("second_topology_1x2", "baseline_passed", tpot_ms=float(match.group(1)), log=str(log))
        stage("second_topology_2x2", "blocked", reason="2x2 DRAM reduce-scatter fabric routing failed on two Qwen models")
        stage("tp_dp_local", "blocked", reason="Local selector is validated only for batch 1 and DP 1")
        stage("qwen14b", "blocked", reason="Prior four-chip DRAM baseline load ran out of memory")
        for model in ("Qwen3-8B", "Mistral-7B-Instruct-v0.3"):
            checkpoint = ROOT.parent / "models" / model
            name = f"{model.lower()}-1x4-capability"
            if not (checkpoint / "config.json").is_file():
                stage(name, "blocked", reason="Checkpoint is missing")
                continue
            assert_sources(plan)
            destination = output / name
            destination.mkdir(parents=True, exist_ok=True)
            base = [str(PYTHON), str(ROOT / "experiments/placement_throughput/decode_capability_study.py")]
            options = ["--directory", str(destination), "--checkpoint", str(checkpoint),
                       "--python", str(PYTHON), "--runtime-root", str(RUNTIME),
                       "--mesh-device", "N300x1x4", "--attention-fix-only"]
            stage(name, "prepare")
            if not (destination / "manifest.json").exists():
                with (destination / "prepare.log").open("w") as log:
                    if subprocess.run([*base, "prepare", *options], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode:
                        raise RuntimeError(f"Capability preparation failed: {log.name}")
            stage(name, "running")
            # The capability runner owns the shared lock for each hardware child.
            if not (destination / "summary.json").exists():
                require_free_space(output)
                with (destination / "run.log").open("w") as log:
                    if subprocess.run([*base, "run", *options], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode:
                        raise RuntimeError(f"Capability baseline/admission failed: {log.name}")
            stage(name, "passed", summary=str(destination / "summary.json"))
        state["status"] = "complete_with_blockers"
        save(output / "status.json", state)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        save(output / "status.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--upstream-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.upstream_pid <= 0 or args.poll_seconds <= 0:
        parser.error("PID and poll interval must be positive")
    run(args)


if __name__ == "__main__":
    main()
