#!/usr/bin/env python3
"""Run repeated, randomized complete-plan residency measurements.

This runner is deliberately model/mesh agnostic: all model, mesh, weight and
workload identity is supplied on the command line.  It records every attempt,
keeps one target/prediction pair per run, serializes access through the shared
hardware lock, and retries only heartbeat failures.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.activation_residency.synthetic_hardware import HardwareBusy, idle_lock

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python3")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def command(prompt, target):
    return [
        str(PYTHON), str(ROOT / "experiments/placement_throughput/joint_plan_benchmark.py"),
        "-q", "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
        "-k", "performance and batch-1 and not ci", "--color=no",
        f"--rootdir={ROOT}", f"--confcutdir={ROOT}", "--timeout=1800",
        "--batch_size", "1", "--max_seq_len", os.environ["RESIDENCY_MAX_SEQ_LEN"],
        "--max_generated_tokens", os.environ["RESIDENCY_DECODE_STEPS"],
        "--data_parallel", "1", "--repeat_batches", "1", "--stop_at_eos", "0",
        "--enable_trace", "--input_prompts", str(prompt), "--instruct", "0", "--mode", "full",
        "--page_params", os.environ["RESIDENCY_PAGE_PARAMS"],
    ]


def target(mesh, dp, attention, mlp, local):
    return {"mesh": list(mesh), "dp": dp, "attention": attention, "mlp": mlp, "local": local}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mesh", required=True, help="rowsxcols, e.g. 2x2")
    parser.add_argument("--attention", required=True, help="JSON placement")
    parser.add_argument("--mlp", required=True, help="JSON placement")
    parser.add_argument("--candidates", required=True, help="comma-separated local candidates")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--decode-steps", type=int, default=200)
    parser.add_argument("--heartbeat-retries", type=int, default=4)
    parser.add_argument(
        "--counterbalanced-order",
        action="store_true",
        help="Rotate candidate order each repetition instead of using a shuffled run order",
    )
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Record a failed candidate/repetition and continue to the next queued run",
    )
    args = parser.parse_args()
    rows, mesh = args.mesh.lower().split("x"), None
    mesh = (int(rows[0]), int(rows[1]))
    attention, mlp = json.loads(args.attention), json.loads(args.mlp)
    candidates = [x for x in args.candidates.split(",") if x]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prompt_path = args.prompt.resolve()
    if not prompt_path.is_file():
        raise FileNotFoundError(f"prompt file does not exist: {prompt_path}")
    prompt_sha256 = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
    os.environ["RESIDENCY_MAX_SEQ_LEN"] = str(args.max_seq_len)
    os.environ["RESIDENCY_DECODE_STEPS"] = str(args.decode_steps)
    page_params = {"page_block_size": 64, "page_max_num_blocks_per_dp": args.max_seq_len // 64}
    os.environ["RESIDENCY_PAGE_PARAMS"] = json.dumps(page_params)
    if args.counterbalanced_order:
        jobs = []
        for repetition in range(1, args.repetitions + 1):
            offset = (repetition - 1) % len(candidates)
            ordered = candidates[offset:] + candidates[:offset]
            jobs.extend((repetition, candidate) for candidate in ordered)
    else:
        jobs = [(rep, candidate) for rep in range(1, args.repetitions + 1) for candidate in candidates]
        random.Random(args.seed).shuffle(jobs)
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    execution_sources = (
        "experiments/placement_throughput/run_residency_repetitions.py",
        "experiments/placement_throughput/joint_plan_benchmark.py",
        "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
        "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py",
        "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py",
        "models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py",
        "models/tt_transformers/tt/auto_shard/cost_model/block_execution.py",
        "models/tt_transformers/tt/auto_shard/cost_model/sharding.py",
        "models/tt_transformers/tt/auto_shard/act_layout.py",
        "models/tt_transformers/tt/auto_shard/attention_auto_shard_optimized.py",
        "models/tt_transformers/tt/auto_shard/mlp_auto_shard_optimized.py",
    )
    source_sha256 = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in execution_sources
    }
    run_identity = {
        "model": args.model,
        "checkpoint": str(args.checkpoint.resolve()),
        "mesh": list(mesh),
        "dp": 1,
        "attention": attention,
        "mlp": mlp,
        "candidates": candidates,
        "repetitions": args.repetitions,
        "seed": args.seed,
        "prompt_sha256": prompt_sha256,
        "max_seq_len": args.max_seq_len,
        "decode_steps": args.decode_steps,
        "batch_size": 1,
        "stop_at_eos": False,
        "page_params": page_params,
        "record_program_observations": os.environ.get("RESIDENCY_RECORD_PROGRAM_OBSERVATIONS") == "1",
        "job_order": "counterbalanced_cyclic" if args.counterbalanced_order else "seeded_random",
        "source_sha256": source_sha256,
    }
    run_identity_sha256 = hashlib.sha256(
        json.dumps(run_identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = {
        "schema": "residency_repeat_manifest_v2",
        **run_identity,
        "prompt_path": str(prompt_path),
        "source_commit": source_commit,
        "run_identity_sha256": run_identity_sha256,
        "jobs": jobs,
    }
    manifest_path = out / "manifest.json"
    results_path = out / "results.json"
    if results_path.exists() and not manifest_path.exists():
        raise RuntimeError(
            f"Refusing to resume results without a workload manifest in {out}; use a fresh output directory"
        )
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("run_identity_sha256") != run_identity_sha256:
            raise RuntimeError(
                f"Refusing to mix or resume measurements with different/unverifiable workload identity in {out}; "
                "use a fresh output directory"
            )
    else:
        save(manifest_path, manifest)
    if results_path.exists():
        results = json.loads(results_path.read_text())["runs"]
    else:
        results = []
    done = {r["run_id"] for r in results if r.get("status") == "passed"}
    env_base = os.environ.copy()
    env_base.update({"HF_MODEL": str(args.checkpoint), "HF_HOME": "~/.cache/huggingface",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "MESH_DEVICE": "AUTO",
        "FORCE_MESH": args.mesh, "AUTO_DP": "0", "ARCH_NAME": "wormhole_b0",
        "AUTO_SHARD_OBJECTIVE": "analytical", "AUTO_SHARD_OPTIMIZED": "0", "AUTO_SHARD_JOINT_SELECTION": "1",
        "AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY": "1", "FORCE_HOST_SAMPLING": "1",
        "TT_METAL_HOME": "/opt/tt-metal", "TT_METAL_RUNTIME_ROOT": "/opt/tt-metal",
        "PINNED_DEVICE_IDS": "[0,1,2,3]", "PATH": "/opt/tt-metal/runtime/sfpi/compiler/bin:" + env_base["PATH"]})
    record_program_observations = os.environ.get("RESIDENCY_RECORD_PROGRAM_OBSERVATIONS") == "1"
    env_base.pop("RESIDENCY_RECORD_PROGRAM_OBSERVATIONS", None)
    env_base.pop("JOINT_BENCHMARK_PROGRAM_OBSERVATIONS", None)
    for repetition, candidate in jobs:
        run_id = f"rep{repetition:02d}-{candidate}"
        if run_id in done:
            continue
        run_target = target(mesh, 1, attention, mlp, candidate)
        target_path, prediction_path = out / f"{run_id}.target.json", out / f"{run_id}.predictions.json"
        save(target_path, run_target)
        row = {"run_id": run_id, "repetition": repetition, "candidate": candidate, "status": "running"}
        for attempt in range(1, args.heartbeat_retries + 2):
            log = out / f"{run_id}-attempt{attempt}.log"
            cache_namespace = os.environ.get("RESIDENCY_CACHE_NAMESPACE")
            if cache_namespace:
                cache_parts = Path(cache_namespace).parts
                if not cache_parts or ".." in cache_parts:
                    raise ValueError(f"Invalid residency cache namespace: {cache_namespace!r}")
                tensor_cache_path = Path("~/.cache/tt-placement-repeats").joinpath(
                    *cache_parts, args.model, args.mesh
                )
            else:
                tensor_cache_path = Path("~/.cache/tt-placement-repeats") / out.name / args.model / args.mesh / run_id
            env = dict(env_base, JOINT_BENCHMARK_TARGET=str(target_path), JOINT_BENCHMARK_PREDICTIONS=str(prediction_path),
                       TT_CACHE_PATH=str(tensor_cache_path),
                       TT_METAL_CACHE="~/.cache/tt-metal-placement-repeats")
            if record_program_observations:
                observation_dir = out / "program-observations"
                observation_dir.mkdir(parents=True, exist_ok=True)
                env["JOINT_BENCHMARK_PROGRAM_OBSERVATIONS"] = str(
                    observation_dir / f"{run_id}-attempt{attempt}.json"
                )
            started = time.monotonic()
            try:
                with idle_lock(), log.open("w") as stream:
                    proc = subprocess.run(command(args.prompt, target_path), cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=2100)
            except HardwareBusy as exc:
                # Another process acquired a device between the shared lock and
                # the ownership check. Preserve this attempt and retry the same
                # run instead of classifying it as a placement failure.
                log.write_text(f"hardware_busy: {exc}\n")
                row.update(attempt=attempt, exit_code=None, elapsed_seconds=time.monotonic() - started,
                           log=str(log.relative_to(ROOT)), reason="hardware busy")
                if attempt > args.heartbeat_retries:
                    row.update(status="failed", reason="hardware ownership retries exhausted")
                    break
                time.sleep(5)
                continue
            row.update(attempt=attempt, exit_code=proc.returncode, elapsed_seconds=time.monotonic() - started, log=str(log.relative_to(ROOT)))
            text = log.read_text(errors="replace")
            if proc.returncode == 0 and "Average speed:" in text:
                row["status"] = "passed"
                break
            heartbeat = "ETH core heartbeat check failed" in text or "Timed out waiting for ETH heartbeat" in text
            if not heartbeat or attempt > args.heartbeat_retries:
                row.update(status="failed", reason="heartbeat retries exhausted" if heartbeat else "run validation failed")
                break
            time.sleep(5)
        results.append(row)
        save(results_path, {"status": "running", "runs": results})
        print(json.dumps(row), flush=True)
        if row["status"] != "passed" and not args.continue_on_failure:
            raise SystemExit(f"Stopped at {run_id}; inspect {row['log']}")
    final_status = "passed" if all(r.get("status") == "passed" for r in results) else "completed_with_failures"
    save(results_path, {"status": final_status, "runs": results})


if __name__ == "__main__":
    main()
