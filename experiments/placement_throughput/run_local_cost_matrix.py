#!/usr/bin/env python3
"""Collect matched local-placement costs across the planned model/mesh matrix."""

import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.activation_residency.synthetic_hardware import idle_lock
from experiments.placement_throughput.fit_local_cost_coefficients import (
    CALIBRATION_SCHEMA,
    fit_matrix,
)
from experiments.placement_throughput.run_local_cost_accuracy_pilot import (
    CANDIDATES,
    make_command,
    run_environment,
    save,
    summarize,
)


PYTHON = Path("python3")
PROMPT_SOURCES = {
    "Qwen2.5-1.5B": ROOT / "experiments/placement_throughput/generated/joint-qwen15-1x4-analytical-20261110/prompts",
    "Qwen2.5-7B": ROOT / "experiments/placement_throughput/generated/qwen7-2x2-placement-20261128/prompts",
}
CELLS = (
    {
        "model": "Qwen2.5-1.5B", "mesh": [1, 4], "checkpoint": "/path/to/models/Qwen2.5-1.5B",
        "attention": {"intermediate_axis": None, "model_axis": 1},
        "mlp": {"intermediate_axis": 1, "model_axis": None},
    },
    {
        "model": "Qwen2.5-1.5B", "mesh": [2, 2], "checkpoint": "/path/to/models/Qwen2.5-1.5B",
        "attention": {"intermediate_axis": 0, "model_axis": None},
        "mlp": {"intermediate_axis": 0, "model_axis": None},
    },
    {
        "model": "Qwen2.5-7B", "mesh": [1, 4], "checkpoint": "/path/to/models/Qwen2.5-7B",
        "attention": {"intermediate_axis": 1, "model_axis": None},
        "mlp": {"intermediate_axis": 1, "model_axis": None},
    },
    {
        "model": "Qwen2.5-7B", "mesh": [2, 2], "checkpoint": "/path/to/models/Qwen2.5-7B",
        "attention": {"intermediate_axis": 0, "model_axis": None},
        "mlp": {"intermediate_axis": 1, "model_axis": 0},
    },
)
SOURCE_FILES = (
    "experiments/placement_throughput/joint_plan_benchmark.py",
    "experiments/placement_throughput/run_local_cost_accuracy_pilot.py",
    "experiments/placement_throughput/fit_local_cost_coefficients.py",
    "experiments/placement_throughput/run_local_cost_matrix.py",
    "experiments/placement_throughput/pinned_demo.py",
    "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
    "models/tt_transformers/tt/auto_shard/attention_auto_shard.py",
    "models/tt_transformers/tt/auto_shard/act_layout.py",
    "models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py",
    "models/tt_transformers/tt/auto_shard/cost_model/sharding.py",
    "models/tt_transformers/tt/auto_shard/cost_model/cost_models.py",
    "models/tt_transformers/tt/auto_shard/cost_model/block_execution.py",
    "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py",
    "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py",
    "models/tt_transformers/tt/auto_shard/mlp_auto_shard.py",
    "models/tt_transformers/tt/auto_shard/model_auto_shard.py",
)
TIMING = re.compile(
    r"Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)"
)
PROMPT_LENGTH = re.compile(r"prompt tokens min=(\d+), max=(\d+)")


def _slug(cell):
    return f"{cell['model'].replace('.', '').replace('-', '').lower()}-{cell['mesh'][0]}x{cell['mesh'][1]}"


def _target(cell, candidate):
    return {
        "mesh": cell["mesh"], "dp": 1, "attention": cell["attention"], "mlp": cell["mlp"],
        "local": candidate,
    }


def _source_hashes():
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in SOURCE_FILES}


def _prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "prompts").mkdir(exist_ok=True)
    for cell in CELLS:
        prompt_dir = output / "prompts" / _slug(cell)
        prompt_dir.mkdir(parents=True, exist_ok=True)
        for size in (256, 768):
            source = PROMPT_SOURCES[cell["model"]] / f"{size}.json"
            if not source.is_file():
                raise FileNotFoundError(f"Missing fixed prompt dataset {source}")
            target = prompt_dir / f"{size}.json"
            target.write_bytes(source.read_bytes())
    return {
        "schema": "local_cost_matrix_study_v1",
        "source_identity": _source_hashes(),
        "checkpoint_paths": sorted({cell["checkpoint"] for cell in CELLS}),
        "cells": list(CELLS),
        "calibration_prompt_lengths": [256, 768],
        "held_out_prompt_length": 1536,
        "repetitions": 5,
        "candidates": list(CANDIDATES),
        "runtime_scope": {
            "batch": 1, "dp": 1, "generated_iterations": 128, "host_sampling": True,
            "trace": True, "cache_per_model_and_mesh": True,
        },
    }


def _make_env(checkpoint, output, target, predictions, model, mesh):
    env = run_environment(
        Path(checkpoint), output, target, predictions, model=model, mesh=tuple(mesh)
    )
    env["PINNED_DEVICE_IDS"] = "[0,1,2,3]"
    env["JOINT_BENCHMARK_TARGET"] = str(target)
    env["JOINT_BENCHMARK_PREDICTIONS"] = str(predictions)
    return env


def _preflight(output, cell, prompt_size, block_dir):
    candidate = CANDIDATES[0]
    target_path = block_dir / f"{candidate}.target.json"
    prediction_path = block_dir / "predictions.json"
    target_path.write_text(json.dumps(_target(cell, candidate), indent=2) + "\n")
    env = _make_env(
        cell["checkpoint"], output, target_path, prediction_path, cell["model"], cell["mesh"]
    )
    env["JOINT_BENCHMARK_DRY_RUN"] = "1"
    prompt = output / "prompts" / _slug(cell) / f"{prompt_size}.json"
    command = make_command(prompt, target_path)
    log = block_dir / "host-preflight.log"
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    if result.returncode or not prediction_path.is_file():
        raise RuntimeError(f"Host selector preflight failed for {cell['model']} {cell['mesh']} {prompt_size}; see {log}")
    prediction = json.loads(prediction_path.read_text())
    matches = [
        row for row in prediction
        if row["mesh"] == cell["mesh"] and row["dp"] == 1
        and row["attention_weight_placement"] == cell["attention"]
        and row["mlp_weight_placement"] == cell["mlp"]
        and row["local_candidate"] in CANDIDATES
    ]
    if {row["local_candidate"] for row in matches} != set(CANDIDATES):
        raise RuntimeError(f"Selector did not enumerate all local candidates for {cell} prompt {prompt_size}")
    save(block_dir / "predictions.json", prediction)


def _validate_run(row, output, cell, prompt_size, target):
    log = ROOT / row["log"]
    text = log.read_text(errors="replace")
    timing = TIMING.findall(text)
    lengths = PROMPT_LENGTH.findall(text)
    prediction_path = output / row["predictions"]
    if row["exit_code"] != 0 or not re.search(r"\b1 passed\b", text) or len(timing) != 1:
        return False
    if lengths != [(str(prompt_size), str(prompt_size))] or not prediction_path.is_file():
        return False
    predictions = json.loads(prediction_path.read_text())
    selected = [item for item in predictions if item["selected_for_run"]]
    if len(selected) != 1:
        return False
    selected = selected[0]
    if (
        selected["local_candidate"] != row["candidate"]
        or selected["mesh"] != cell["mesh"]
        or selected["dp"] != 1
        or selected["attention_weight_placement"] != cell["attention"]
        or selected["mlp_weight_placement"] != cell["mlp"]
        or target["local"] != row["candidate"]
    ):
        return False
    tpot, user, total = map(float, timing[0])
    row.update(
        status="passed", tpot_ms=tpot, tokens_per_second_user=user, tokens_per_second_total=total,
        selected_prediction=selected,
        log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
        predictions_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
    )
    return True


def _run_block(output, cell, prompt_size, repetitions, seed, max_heartbeat_retries):
    block_dir = output / "runs" / _slug(cell) / str(prompt_size)
    block_dir.mkdir(parents=True, exist_ok=True)
    _preflight(output, cell, prompt_size, block_dir)
    results_path = block_dir / "results.json"
    status_path = block_dir / "status.json"
    results = json.loads(results_path.read_text())["runs"] if results_path.exists() else []
    completed = {row["run_id"] for row in results if row.get("status") == "passed"}
    randomizer = random.Random(seed)
    prompt = output / "prompts" / _slug(cell) / f"{prompt_size}.json"
    for repetition in range(1, repetitions + 1):
        order = list(CANDIDATES)
        randomizer.shuffle(order)
        if repetition == 1:
            order.remove(CANDIDATES[0])
            order.insert(0, CANDIDATES[0])  # verify the DRAM baseline before L1 candidates
        for candidate in order:
            run_id = f"rep{repetition:02d}-{candidate}"
            if run_id in completed:
                continue
            previous_attempts = [
                int(match.group(1))
                for path in block_dir.glob(f"{run_id}-attempt*.log")
                if (match := re.search(r"-attempt(\d+)\.log$", path.name))
            ]
            attempt_base = max(previous_attempts, default=0)
            target = _target(cell, candidate)
            target_path = block_dir / f"{candidate}.target.json"
            target_path.write_text(json.dumps(target, indent=2) + "\n")
            prediction_path = block_dir / f"{run_id}.predictions.json"
            row = {
                "run_id": run_id, "candidate": candidate, "repetition": repetition,
                "status": "running",
                "log": str((block_dir / f"{run_id}-attempt{attempt_base + 1}.log").relative_to(ROOT)),
                "predictions": str(prediction_path.relative_to(output)),
            }
            env = _make_env(
                cell["checkpoint"], output, target_path, prediction_path, cell["model"], cell["mesh"]
            )
            command = make_command(prompt, target_path)
            for attempt in range(max_heartbeat_retries + 1):
                log = block_dir / f"{run_id}-attempt{attempt_base + attempt + 1}.log"
                row["log"] = str(log.relative_to(ROOT))
                save(status_path, {"status": "running", "current_run": run_id,
                                   "completed_runs": len(completed)})
                lock = idle_lock()
                started = time.monotonic()
                try:
                    with log.open("x") as stream:
                        process = subprocess.run(
                            command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                            timeout=2100,
                        )
                finally:
                    lock.close()
                row.update(exit_code=process.returncode, elapsed_seconds=time.monotonic() - started)
                if _validate_run(row, output, cell, prompt_size, target):
                    break
                message = log.read_text(errors="replace")
                heartbeat = (
                    "ETH core heartbeat check failed" in message
                    and "Timed out waiting for ETH heartbeat" in message
                )
                if not heartbeat or attempt == max_heartbeat_retries:
                    row.update(status="failed", reason="heartbeat retries exhausted" if heartbeat else "run validation failed")
                    break
                row["status"] = "retrying"
            results.append(row)
            save(results_path, {"status": "running", "runs": results})
            save(status_path, {"status": row["status"], "last_run": run_id,
                               "completed_runs": len(completed) + (row["status"] == "passed")})
            print(json.dumps({"block": _slug(cell), "prompt": prompt_size, **row}), flush=True)
            if row["status"] != "passed":
                raise RuntimeError(f"Calibration stopped at {run_id}; inspect {row.get('log')}")
            completed.add(run_id)
    if len(completed) != repetitions * len(CANDIDATES):
        raise RuntimeError(f"Incomplete paired block {cell} prompt={prompt_size}: {len(completed)} runs")

    predictions_by_name = {}
    for row in results:
        predictions_by_name.setdefault(row["candidate"], row["selected_prediction"])
    summary = summarize(
        results, list(predictions_by_name.values()), mesh=cell["mesh"],
        attention=cell["attention"], mlp=cell["mlp"],
    )
    save(block_dir / "summary.json", summary)
    return results, summary


def run(output, repetitions=5, seed=20261130, max_heartbeat_retries=2, dry_run_only=False):
    output = Path(output).resolve()
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_identity"] != _source_hashes():
            raise RuntimeError("Matrix sources changed after study initialization; use a fresh directory")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Refusing nonempty, unmanifested study directory {output}")
        manifest = _prepare(output)
        manifest["repetitions"] = repetitions
        manifest["seed"] = seed
        manifest["source_identity"] = _source_hashes()
        save(manifest_path, manifest)
    for cell in CELLS:
        for prompt_size in (256, 768):
            block_dir = output / "runs" / _slug(cell) / str(prompt_size)
            block_dir.mkdir(parents=True, exist_ok=True)
            if dry_run_only:
                _preflight(output, cell, prompt_size, block_dir)
                print(f"host preflight passed: {_slug(cell)} prompt={prompt_size}", flush=True)
                continue
            _run_block(output, cell, prompt_size, repetitions, seed, max_heartbeat_retries)

    if dry_run_only:
        return
    results = []
    fit_blocks = []
    summaries = {}
    for cell in CELLS:
        for prompt_size in (256, 768):
            block_dir = output / "runs" / _slug(cell) / str(prompt_size)
            rows = json.loads((block_dir / "results.json").read_text())["runs"]
            results.extend(rows)
            summaries[f"{_slug(cell)}-{prompt_size}"] = json.loads((block_dir / "summary.json").read_text())
            candidate_series = {}
            for candidate in CANDIDATES:
                candidate_series[candidate] = [
                    next(row["tpot_ms"] for row in rows
                         if row["candidate"] == candidate and row["repetition"] == repetition)
                    for repetition in range(1, repetitions + 1)
                ]
            prediction = next(row["selected_prediction"] for row in rows
                              if row["candidate"] == CANDIDATES[0])
            fit_blocks.append({
                "model": cell["model"], "mesh": cell["mesh"], "prompt_tokens": prompt_size,
                "layers": prediction["model_layers"], "timed_steps": prediction["timed_decode_steps"],
                "dim": prediction["model_dim"], "qkv_size": prediction["qkv_size"],
                "tpot_ms": candidate_series,
            })
    save(output / "summaries.json", summaries)
    calibration = {"schema": CALIBRATION_SCHEMA, "blocks": fit_blocks}
    save(output / "calibration-matrix.json", calibration)
    profile = fit_matrix(calibration)
    save(output / "fitted-profile-unvalidated.json", profile)
    save(output / "status.json", {"status": "calibration_matrix_complete",
                                  "runs": len(results), "profile": "fitted-profile-unvalidated.json",
                                  "validated": False,
                                  "note": "1536-token held-out evaluation and operator attribution are still required"})


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--max-heartbeat-retries", type=int, default=2)
    parser.add_argument("--dry-run-only", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 3 or args.repetitions % 2 == 0 or args.max_heartbeat_retries < 0:
        parser.error("The matrix requires an odd number of at least three paired repetitions and nonnegative retries")
    run(args.directory, args.repetitions, args.seed, args.max_heartbeat_retries, args.dry_run_only)


if __name__ == "__main__":
    main()
