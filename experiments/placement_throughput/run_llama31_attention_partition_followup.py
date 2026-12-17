#!/usr/bin/env python3
"""Run a small, resumable Llama 3.1 8B attention/MLP partition follow-up.

The MLP weights remain model-axis sharded. The attention weights switch from
the P0 intermediate-axis split to model-axis. DDD, IDI, and IDS are measured
in three counterbalanced rounds using the already-frozen prediction manifest.
This is a performance study; numerical status is recorded separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput import run_weight_placement_interaction_queue as support

PYTHON = support.PYTHON
MODEL = "Llama-3.1-8B"
CHECKPOINT = Path("/path/to/models/Llama-3.1-8B-Instruct")
PROMPT = Path(
    "experiments/placement_throughput/block_hardware_results/"
    "llama31-1x4-27way-20261207-postreset-v2/prompts/128.json"
)
PREDICTIONS = Path(
    "docs/data-placement/results/llama31-1x4-modelaxis-attention-followup-predictions-20261208.json"
)
OUTPUT = Path(
    "experiments/placement_throughput/results/"
    "llama31-1x4-modelaxis-attention-followup-20261208"
)
RUNNER = Path("experiments/placement_throughput/run_residency_repetitions.py")
ATTENTION = {"intermediate_axis": None, "model_axis": 1}
MLP = {"intermediate_axis": None, "model_axis": 1}
POLICY_NAMES = {
    "DDD": "r_dram__a_dram__m_dram",
    "IDI": "r_l1__a_dram__m_l1",
    "IDS": "r_l1__a_dram__m_auto",
}
ROUND_ORDER = {
    1: ("IDI", "IDS", "DDD"),
    2: ("IDS", "IDI", "DDD"),
    3: ("DDD", "IDI", "IDS"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_manifest(prediction_path: Path, prompt_path: Path, checkpoint: Path):
    predictions = json.loads(prediction_path.read_text())
    expected_prediction_sha = predictions.get("manifest_sha256")
    actual_prediction_sha = sha256(prediction_path)
    if expected_prediction_sha and expected_prediction_sha != actual_prediction_sha:
        raise RuntimeError("Frozen prediction manifest hash does not match its self-recorded hash")
    expected_sources = predictions["source_sha256"]
    changed = [name for name, digest in expected_sources.items() if sha256(ROOT / name) != digest]
    if changed:
        raise RuntimeError(f"Frozen analytical source files changed: {changed}")
    for path in (prompt_path, checkpoint / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    prompt_rows = json.loads(prompt_path.read_text())
    if len(prompt_rows) != 1 or not isinstance(prompt_rows[0].get("prompt"), str):
        raise ValueError("Expected one text prompt fixture")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    if len(tokenizer.encode(prompt_rows[0]["prompt"], add_special_tokens=False)) != 128:
        raise ValueError("The frozen prompt fixture must encode to exactly 128 tokens")
    cases = {row["case_id"]: row for row in predictions["cases"]}
    jobs = []
    for repetition, order in ROUND_ORDER.items():
        for policy in order:
            case = cases[policy]
            jobs.append({
                "job_id": f"rep{repetition:02d}-{policy}",
                "repetition": repetition,
                "policy": policy,
                "candidate": POLICY_NAMES[policy],
                "predicted_tpot_ms": case["predicted_tpot_ms"],
                "target": {
                    "mesh": [1, 4], "dp": 1, "attention": ATTENTION,
                    "mlp": MLP, "local": POLICY_NAMES[policy],
                },
                "expected_execution_mapping": case["resolved_execution_mapping"],
            })
    manifest = {
        "schema": "llama31_attention_partition_followup_queue_v1",
        "model": MODEL,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_config_sha256": sha256(checkpoint / "config.json"),
        "mesh": [1, 4], "batch": 1, "dp": 1,
        "attention_weight_placement": ATTENTION,
        "mlp_weight_placement": MLP,
        "prompt": str(prompt_path.resolve()),
        "prompt_sha256": sha256(prompt_path),
        "prompt_length": 128, "requested_generation_length": 128,
        "max_seq_len": 1024, "timed_decode_steps": 127,
        "frozen_prediction_file": str(prediction_path.resolve()),
        "frozen_prediction_sha256": actual_prediction_sha,
        "source_commit": predictions["source_commit"],
        "source_set_sha256": predictions["source_set_sha256"],
        "queue_script_sha256": sha256(Path(__file__).resolve()),
        "repeat_runner_sha256": sha256(ROOT / RUNNER),
        "benchmark_script_sha256": sha256(ROOT / "experiments/placement_throughput/joint_plan_benchmark.py"),
        "numerical_status": "not measured by performance runner; no admission inferred",
        "job_order": jobs,
    }
    manifest["queue_identity_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return manifest


def summarize(state):
    output = {"schema": "llama31_attention_partition_followup_summary_v1",
              "queue_identity_sha256": state["manifest"]["queue_identity_sha256"],
              "frozen_prediction_sha256": state["manifest"]["frozen_prediction_sha256"],
              "status": state["status"], "cases": {},
              "numerical_status": state["manifest"]["numerical_status"]}
    for policy in POLICY_NAMES:
        rows = [state["jobs"][job["job_id"]] for job in state["manifest"]["job_order"]
                if job["policy"] == policy and job["job_id"] in state["jobs"]]
        values = [row["measured_tpot_ms"] for row in rows
                  if row.get("status") == "passed" and row.get("measured_tpot_ms") is not None]
        values.sort()
        output["cases"][policy] = {
            "candidate": POLICY_NAMES[policy],
            "predicted_tpot_ms": next(job["predicted_tpot_ms"] for job in state["manifest"]["job_order"]
                                      if job["policy"] == policy),
            "successful_repetitions": len(values),
            "measured_median_tpot_ms": values[len(values) // 2] if values else None,
            "range_ms": values[-1] - values[0] if len(values) > 1 else None,
            "runs": rows,
        }
    if output["cases"]["IDI"]["measured_median_tpot_ms"] is not None and output["cases"]["IDS"]["measured_median_tpot_ms"] is not None:
        output["IDS_minus_IDI_median_ms"] = (
            output["cases"]["IDS"]["measured_median_tpot_ms"]
            - output["cases"]["IDI"]["measured_median_tpot_ms"]
        )
    ddd = output["cases"]["DDD"]["measured_median_tpot_ms"]
    if ddd is not None:
        output["median_improvement_vs_DDD_pct"] = {
            policy: 100.0 * (ddd - output["cases"][policy]["measured_median_tpot_ms"]) / ddd
            if output["cases"][policy]["measured_median_tpot_ms"] is not None else None
            for policy in POLICY_NAMES
        }
    by_repetition = {}
    for row in state["jobs"].values():
        if row.get("status") == "passed" and row.get("measured_tpot_ms") is not None:
            by_repetition.setdefault(row["repetition"], {})[row["policy"]] = row["measured_tpot_ms"]
    output["paired_IDS_minus_IDI_ms"] = [
        {"repetition": rep, "delta_ms": values["IDS"] - values["IDI"]}
        for rep, values in sorted(by_repetition.items()) if {"IDS", "IDI"}.issubset(values)
    ]
    return output


def validate_mlp_program_observations(job, observations):
    if job["policy"] != "IDS":
        return "pinned-plan-record-matches; no S program required"
    expected_mapping = job.get("expected_execution_mapping") or {}
    expected = expected_mapping.get("mlp")
    if not expected or not observations:
        return "missing-actual-S-program-observation"
    mlp_rows = [row for row in observations if row.get("module") == "mlp"]
    if not mlp_rows:
        return "missing-MLP-S-observation"
    layers = {}
    for row in mlp_rows:
        if (
            row.get("actual_mapping") != "explicit_program_config"
            or row.get("fallback_count") != 0
            or row.get("actual_compute_grid") != expected["compute_grid"]
            or row.get("requested_grid") != expected["storage_grid"]
            or row.get("active_compute_cores") != expected["active_cores"]
        ):
            return "S-grid-or-fallback-mismatch"
        cfg = row.get("requested_program_config", {})
        planned = expected["program_config"]
        if cfg.get("out_subblock_w") != planned["out_subblock_w"]:
            return "S-program-subblock-mismatch"
        if row.get("stage") == "down" and cfg.get("in0_block_w") != planned["down_block_w"]:
            return "S-down-block-mismatch"
        if row.get("stage") == "gate_or_up" and cfg.get("in0_block_w") != planned["gate_block_w"]:
            return "S-gate-block-mismatch"
        layers.setdefault(row.get("layer_index"), set()).add(row.get("stage"))
    if len(layers) != 32 or any(not {"down", "gate_or_up"}.issubset(stages) for stages in layers.values()):
        return f"incomplete-MLP-S-layer-stage-coverage:{len(layers)}/32"
    return "pinned-plan-grid-program-and-active-core-count-match-for-32-layers; zero fallback"


def run(args):
    prediction_path = (ROOT / args.predictions).resolve()
    prompt_path = (ROOT / args.prompt).resolve()
    checkpoint = args.checkpoint.resolve()
    output = (ROOT / args.output).resolve()
    manifest = build_manifest(prediction_path, prompt_path, checkpoint)
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return

    output.mkdir(parents=True, exist_ok=True)
    manifest_path, state_path = output / "queue-manifest.json", output / "queue-state.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("queue_identity_sha256") != manifest["queue_identity_sha256"]:
            previous_core = {key: value for key, value in previous.items()
                             if key not in ("queue_identity_sha256", "queue_script_sha256")}
            current_core = {key: value for key, value in manifest.items()
                            if key not in ("queue_identity_sha256", "queue_script_sha256")}
            if previous_core != current_core:
                raise RuntimeError("Queue output already belongs to a different experiment identity")
            # Only the host-side result checker changed. Preserve the existing
            # frozen experiment identity and completed run artifacts.
            manifest = previous
    else:
        save(manifest_path, manifest)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("manifest", {}).get("queue_identity_sha256") != manifest["queue_identity_sha256"]:
            raise RuntimeError("Queue state identity mismatch")
    else:
        state = {"manifest": manifest, "status": "running", "jobs": {}}
    state["resume_runner_sha256"] = sha256(Path(__file__).resolve())

    for job in manifest["job_order"]:
        job_id = job["job_id"]
        previous = state["jobs"].get(job_id, {})
        if previous.get("status") in ("passed", "failed"):
            continue
        attempt = previous.get("attempt", 1) if previous.get("status") == "running" else previous.get("attempt", 0) + 1
        job_dir = output / "runs" / job_id / f"attempt-{attempt:02d}"
        job_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = job_dir / f"rep01-{job['candidate']}.predictions.json"
        observations_path = job_dir / "program-observations.json"
        env = os.environ.copy()
        env["JOINT_BENCHMARK_PROGRAM_OBSERVATIONS"] = str(observations_path)
        env["RESIDENCY_CACHE_NAMESPACE"] = "llama31-attention-partition-followup/modelaxis-mlp"
        command = [
            str(PYTHON), str(ROOT / RUNNER), "--checkpoint", str(checkpoint),
            "--prompt", str(prompt_path), "--output", str(job_dir), "--model", MODEL,
            "--mesh", "1x4", "--attention", json.dumps(ATTENTION, sort_keys=True),
            "--mlp", json.dumps(MLP, sort_keys=True), "--candidates", job["candidate"],
            "--repetitions", "1", "--seed", str(20261208 + job["repetition"]),
            "--max-seq-len", "1024", "--decode-steps", "128", "--heartbeat-retries", "4",
        ]
        log_path = job_dir / "queue-runner.log"
        row = dict(job, attempt=attempt, command=command, status="running",
                   numerical_status=manifest["numerical_status"],
                   log=str(log_path.relative_to(ROOT)), started_unix_seconds=time.time())
        state["jobs"][job_id] = row
        state["status"] = "running"
        save(state_path, state)
        print(f"START {job_id} attempt={attempt}", flush=True)
        with log_path.open("w") as stream:
            try:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                row["exit_code"] = completed.returncode
            except BaseException as error:
                row["exit_code"] = None
                row["launch_error"] = f"{type(error).__name__}: {error}"
        inner_path = job_dir / "results.json"
        inner = json.loads(inner_path.read_text()) if inner_path.exists() else {}
        row["measured_tpot_ms"], row["timing_log"] = support.latency_from_result(inner, ROOT)
        row["inner_status"] = inner.get("status")
        row["mapping_status"], row["observed_S_programs"] = support.validate_run_artifacts(
            row, job_dir, predictions_path, observations_path, inner
        )
        row["mapping_status"] = validate_mlp_program_observations(row, row["observed_S_programs"])
        row["finished_unix_seconds"] = time.time()
        row["status"] = "passed" if row.get("exit_code") == 0 and inner.get("status") == "passed" and row["measured_tpot_ms"] is not None else "failed"
        if row["status"] == "failed":
            row["failure_tail"] = log_path.read_text(errors="replace")[-4000:]
        save(state_path, state)
        save(output / "summary.json", summarize(state))
        print(json.dumps({key: row.get(key) for key in ("job_id", "status", "measured_tpot_ms", "mapping_status", "log")}), flush=True)

    statuses = [row.get("status") for row in state["jobs"].values()]
    state["status"] = "complete" if len(statuses) == len(manifest["job_order"]) and all(x in ("passed", "failed") for x in statuses) else "incomplete"
    save(state_path, state)
    summary = summarize(state)
    save(output / "summary.json", summary)
    print(json.dumps({"status": state["status"], "cases": {key: value["measured_median_tpot_ms"] for key, value in summary["cases"].items()}, "output": str(output)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--prompt", type=Path, default=PROMPT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--plan-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
