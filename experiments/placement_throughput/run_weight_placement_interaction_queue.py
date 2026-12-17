#!/usr/bin/env python3
"""Deterministic, resumable Llama 3.1 8B weight-placement interaction study.

Runs the predeclared six-case DDD/IDI/IDS comparison in the frozen-prediction
manifest, then two counterbalanced paired rounds.  Each job is a separate
existing residency runner invocation so lock ownership, heartbeat retries,
and per-run artifacts remain auditable.  A failed candidate is recorded and
the queue continues to the next comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PYTHON = Path("python3")
CHECKPOINT = Path("/path/to/models/Llama-3.1-8B-Instruct")
PROMPT = Path(
    "experiments/placement_throughput/block_hardware_results/"
    "llama31-1x4-27way-20261207-postreset-v2/prompts/128.json"
)
PREDICTIONS = Path(
    "docs/data-placement/results/llama31-1x4-weight-placement-interaction-predictions-20261208.json"
)
OUTPUT = Path(
    "experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208"
)
RUNNER = Path("experiments/placement_throughput/run_residency_repetitions.py")
MODEL = "Llama-3.1-8B"
ATTENTION = {"intermediate_axis": 1, "model_axis": None}
MLP_PLACEMENTS = {
    "model_axis": {"intermediate_axis": None, "model_axis": 1},
    "intermediate_axis": {"intermediate_axis": 1, "model_axis": None},
}
POLICIES = {
    "DDD": "r_dram__a_dram__m_dram",
    "IDI": "r_l1__a_dram__m_l1",
    "IDS": "r_l1__a_dram__m_auto",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def scheduled_jobs():
    """Return the mandated initial order and balanced, paired follow-up rounds."""
    initial = [
        ("model_axis", "IDI"),
        ("model_axis", "IDS"),
        ("intermediate_axis", "IDS"),
        ("intermediate_axis", "IDI"),
        ("model_axis", "DDD"),
        ("intermediate_axis", "DDD"),
    ]
    second = [
        ("model_axis", "IDI"),
        ("model_axis", "IDS"),
        ("model_axis", "DDD"),
        ("intermediate_axis", "IDS"),
        ("intermediate_axis", "IDI"),
        ("intermediate_axis", "DDD"),
    ]
    third = [
        ("model_axis", "IDS"),
        ("model_axis", "IDI"),
        ("model_axis", "DDD"),
        ("intermediate_axis", "IDI"),
        ("intermediate_axis", "IDS"),
        ("intermediate_axis", "DDD"),
    ]
    return [
        {"repetition": repetition, "weight_case": weight, "policy": policy}
        for repetition, order in ((1, initial), (2, second), (3, third))
        for weight, policy in order
    ]


def verify_inputs(prediction_path: Path, prompt_path: Path, checkpoint: Path):
    predictions = json.loads(prediction_path.read_text())
    current_source_hashes = {
        relative: sha256(ROOT / relative)
        for relative in predictions["source_sha256"]
    }
    if current_source_hashes != predictions["source_sha256"]:
        changed = [
            path for path in current_source_hashes
            if current_source_hashes[path] != predictions["source_sha256"][path]
        ]
        raise RuntimeError(f"Frozen prediction source hashes changed: {changed}")
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Model checkpoint missing: {checkpoint / 'config.json'}")
    prompt_data = json.loads(prompt_path.read_text())
    if len(prompt_data) != 1 or not isinstance(prompt_data[0].get("prompt"), str):
        raise ValueError(f"Expected exactly one text prompt in {prompt_path}")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    token_count = len(tokenizer.encode(prompt_data[0]["prompt"], add_special_tokens=False))
    if token_count != 128:
        raise ValueError(f"Expected a 128-token prompt without added special tokens, got {token_count}")
    return predictions, prompt_data[0]["prompt"]


def build_manifest(prediction_path: Path, prompt_path: Path, checkpoint: Path):
    predictions, prompt_text = verify_inputs(prediction_path, prompt_path, checkpoint)
    cases = {case["case_id"]: case for case in predictions["cases"]}
    jobs = scheduled_jobs()
    for job in jobs:
        job["case_id"] = f"{job['weight_case']}-{job['policy']}"
        job["job_id"] = f"rep{job['repetition']:02d}-{job['case_id']}"
        case = cases[job["case_id"]]
        job["predicted_tpot_ms"] = case["predicted_tpot_ms"]
        job["target"] = {
            "mesh": [1, 4],
            "dp": 1,
            "attention": ATTENTION,
            "mlp": MLP_PLACEMENTS[job["weight_case"]],
            "local": POLICIES[job["policy"]],
        }
        job["expected_execution_mapping"] = case["resolved_execution_mapping"]
    identity = {
        "model": MODEL,
        "checkpoint": str(checkpoint.resolve()),
        "mesh": [1, 4],
        "batch": 1,
        "dp": 1,
        "attention_weight_placement": ATTENTION,
        "prompt_path": str(prompt_path.resolve()),
        "prompt_sha256": sha256(prompt_path),
        "max_seq_len": 1024,
        "requested_generation_length": 128,
        "timed_decode_steps": 127,
        "page_params": {"page_block_size": 64, "page_max_num_blocks_per_dp": 16},
        "stop_at_eos": False,
        "prediction_path": str(prediction_path.resolve()),
        "prediction_sha256": sha256(prediction_path),
        "analytical_source_commit": predictions["source_commit"],
        "analytical_source_set_sha256": predictions["source_set_sha256"],
        "runner_sha256": sha256(ROOT / RUNNER),
        "job_order": jobs,
        "prior_measurement_reuse": "none; archived 1x4 repeats used 200 decode steps or a different weight placement",
        "numerical_status": "separate; no numerical metrics are inferred from a performance-only pass",
    }
    identity["queue_identity_sha256"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return identity, predictions, prompt_text


def latency_from_result(result, repo_root: Path):
    for row in reversed(result.get("runs", [])):
        if row.get("status") != "passed" or not row.get("log"):
            continue
        log_path = Path(row["log"])
        if not log_path.is_absolute():
            log_path = repo_root / log_path
        if not log_path.is_file():
            continue
        text = log_path.read_text(errors="replace")
        matches = re.findall(r"Average speed:\s*([0-9]+(?:\.[0-9]+)?)ms", text)
        if matches:
            return float(matches[-1]), str(log_path)
    return None, None


def summarize(state):
    cases = {}
    for job in state["manifest"]["job_order"]:
        case_id = job["case_id"]
        cases.setdefault(case_id, {"weight_case": job["weight_case"], "policy": job["policy"], "runs": []})
        row = state["jobs"].get(job["job_id"])
        if row:
            cases[case_id]["runs"].append(row)
    for case in cases.values():
        latencies = [r["measured_tpot_ms"] for r in case["runs"] if r.get("status") == "passed" and r.get("measured_tpot_ms") is not None]
        case["successful_repetitions"] = len(latencies)
        case["median_tpot_ms"] = sorted(latencies)[len(latencies) // 2] if latencies else None
        if len(latencies) >= 2:
            case["range_ms"] = max(latencies) - min(latencies)
        else:
            case["range_ms"] = None
    return cases


def write_summary(output: Path, state):
    cases = summarize(state)
    summary = {
        "schema": "llama31_weight_shard_interaction_summary_v1",
        "queue_identity_sha256": state["manifest"]["queue_identity_sha256"],
        "frozen_prediction_sha256": state["manifest"]["prediction_sha256"],
        "status": state["status"],
        "cases": cases,
        "numerical_status": "reported separately; performance run success is not numerical admission",
    }
    save(output / "summary.json", summary)
    lines = [
        "# Llama 3.1 8B 1x4 weight-sharding / D-I-S interaction",
        "",
        f"Queue status: `{state['status']}`. Frozen predictions SHA256: `{state['manifest']['prediction_sha256']}`.",
        "Numerical admission is separate; timing success does not imply correctness admission.",
        "",
        "| MLP weight axes | Policy | Predicted TPOT (ms) | Measured median (ms) | Repetitions | Range (ms) | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for job in state["manifest"]["job_order"]:
        if job["repetition"] != 1:
            continue
        case = cases[job["case_id"]]
        rep_rows = case["runs"]
        row = next((r for r in rep_rows if r["job_id"] == job["job_id"]), {})
        measured = case["median_tpot_ms"]
        lines.append(
            f"| {job['weight_case']} | {job['policy']} | {job['predicted_tpot_ms']:.3f} | "
            f"{measured if measured is not None else 'pending'} | {case['successful_repetitions']} | "
            f"{case['range_ms'] if case['range_ms'] is not None else 'pending'} | {row.get('status', 'pending')} |"
        )
    lines.extend(["", "## Per-run records", ""])
    for job in state["manifest"]["job_order"]:
        row = state["jobs"].get(job["job_id"])
        if row:
            lines.append(
                f"- `{job['job_id']}`: {row['status']}; measured={row.get('measured_tpot_ms')} ms; "
                f"mapping={row.get('mapping_status')}; log={row.get('log')}"
            )
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def validate_run_artifacts(job, attempt_dir, prediction_path, observations_path, result):
    selected = None
    if prediction_path.is_file():
        ranked = json.loads(prediction_path.read_text())
        selected = next((row for row in ranked if row.get("selected_for_run")), None)
    if not selected:
        return "missing-selected-plan-record", []
    target = job["target"]
    if (
        selected.get("mesh") != target["mesh"]
        or selected.get("dp") != target["dp"]
        or selected.get("local_candidate") != target["local"]
        or selected.get("attention_weight_placement") != target["attention"]
        or selected.get("mlp_weight_placement") != target["mlp"]
    ):
        return "selected-plan-mismatch", []
    observations = json.loads(observations_path.read_text()) if observations_path.is_file() else []
    if job["policy"] == "IDS":
        expected = job["expected_execution_mapping"].get("mlp")
        if not expected or not observations:
            return "missing-actual-S-program-observation", observations
        expected_grid = expected["compute_grid"]
        if any(
            row.get("actual_mapping") != "explicit_program_config"
            or row.get("fallback_count") != 0
            or row.get("actual_compute_grid") != expected_grid
            or row.get("requested_grid") != expected["storage_grid"]
            for row in observations if row.get("module") == "mlp"
        ):
            return "S-grid-or-fallback-mismatch", observations
        if not any(row.get("module") == "mlp" for row in observations):
            return "missing-MLP-S-observation", observations
        return "pinned-plan-and-actual-MLP-S-grid-match", observations
    return "pinned-plan-record-matches; no S program required", observations


def run_queue(args):
    prediction_path = (ROOT / args.predictions).resolve()
    prompt_path = (ROOT / args.prompt).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output = (ROOT / args.output).resolve()
    manifest, predictions, prompt_text = build_manifest(prediction_path, prompt_path, checkpoint)
    if args.plan_only:
        print(json.dumps({
            "queue_identity_sha256": manifest["queue_identity_sha256"],
            "prediction_sha256": manifest["prediction_sha256"],
            "prompt_sha256": manifest["prompt_sha256"],
            "jobs": [{k: job[k] for k in ("job_id", "target", "predicted_tpot_ms")} for job in manifest["job_order"]],
        }, indent=2))
        return

    queue_manifest_path = output / "queue-manifest.json"
    state_path = output / "queue-state.json"
    if queue_manifest_path.exists():
        previous = json.loads(queue_manifest_path.read_text())
        if previous.get("queue_identity_sha256") != manifest["queue_identity_sha256"]:
            raise RuntimeError("Existing queue identity differs; use a new output directory")
    else:
        save(queue_manifest_path, manifest)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("manifest", {}).get("queue_identity_sha256") != manifest["queue_identity_sha256"]:
            raise RuntimeError("Existing queue state identity differs")
    else:
        state = {"schema": "llama31_weight_shard_interaction_queue_state_v1", "manifest": manifest, "status": "running", "jobs": {}}
        save(state_path, state)

    output.mkdir(parents=True, exist_ok=True)
    state["status"] = "running"
    state["updated_unix_seconds"] = time.time()
    save(state_path, state)
    for job in manifest["job_order"]:
        job_id = job["job_id"]
        prior = state["jobs"].get(job_id)
        if prior and prior.get("status") in ("passed", "failed"):
            continue
        attempt = 1 + (int(prior.get("attempt", 0)) if prior else 0)
        attempt_dir = output / "runs" / job_id / f"attempt-{attempt:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        log_path = attempt_dir / "queue-runner.log"
        predictions_path = attempt_dir / "selected-plan-predictions.json"
        observations_path = attempt_dir / "program-observations.json"
        attention_json = json.dumps(job["target"]["attention"], sort_keys=True)
        mlp_json = json.dumps(job["target"]["mlp"], sort_keys=True)
        cmd = [
            str(PYTHON), str(ROOT / RUNNER),
            "--checkpoint", str(checkpoint),
            "--prompt", str(prompt_path),
            "--output", str(attempt_dir),
            "--model", MODEL,
            "--mesh", "1x4",
            "--attention", attention_json,
            "--mlp", mlp_json,
            "--candidates", POLICIES[job["policy"]],
            "--repetitions", "1",
            "--seed", str(20261208 + job["repetition"]),
            "--max-seq-len", "1024",
            "--decode-steps", "128",
            "--heartbeat-retries", "4",
        ]
        env = os.environ.copy()
        env["JOINT_BENCHMARK_PROGRAM_OBSERVATIONS"] = str(observations_path)
        env["RESIDENCY_CACHE_NAMESPACE"] = (
            f"llama31-weight-placement-interaction/{job['weight_case']}"
        )
        started = time.monotonic()
        row = {
            "job_id": job_id,
            "repetition": job["repetition"],
            "weight_case": job["weight_case"],
            "policy": job["policy"],
            "predicted_tpot_ms": job["predicted_tpot_ms"],
            "status": "running",
            "attempt": attempt,
            "command": cmd,
            "target": job["target"],
            "expected_execution_mapping": job["expected_execution_mapping"],
            "numerical_status": "separate-validation-pending",
            "started_unix_seconds": time.time(),
            "log": str(log_path.relative_to(ROOT)),
        }
        state["jobs"][job_id] = row
        state["updated_unix_seconds"] = time.time()
        save(state_path, state)
        print(f"START {job_id} (attempt {attempt})", flush=True)
        with log_path.open("w") as stream:
            try:
                completed = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                row["exit_code"] = completed.returncode
            except BaseException as error:
                row["exit_code"] = None
                row["launch_error"] = f"{type(error).__name__}: {error}"
        row["elapsed_seconds"] = time.monotonic() - started
        inner_results = attempt_dir / "results.json"
        inner = json.loads(inner_results.read_text()) if inner_results.exists() else {}
        latency, latency_log = latency_from_result(inner, ROOT)
        row["measured_tpot_ms"] = latency
        row["timing_log"] = latency_log
        row["inner_status"] = inner.get("status")
        row["mapping_status"], observations = validate_run_artifacts(
            job, attempt_dir, attempt_dir / f"rep01-{POLICIES[job['policy']]}.predictions.json",
            observations_path, inner,
        )
        row["observed_S_programs"] = observations
        if row.get("exit_code") == 0 and inner.get("status") == "passed" and latency is not None:
            row["status"] = "passed"
        else:
            row["status"] = "failed"
            row["failure_tail"] = log_path.read_text(errors="replace")[-4000:]
        row["finished_unix_seconds"] = time.time()
        state["updated_unix_seconds"] = time.time()
        save(state_path, state)
        write_summary(output, state)
        print(json.dumps({
            "job_id": job_id,
            "status": row["status"],
            "predicted_tpot_ms": row["predicted_tpot_ms"],
            "measured_tpot_ms": row["measured_tpot_ms"],
            "mapping_status": row["mapping_status"],
            "log": row["log"],
        }), flush=True)

    status_values = [row.get("status") for row in state["jobs"].values()]
    state["status"] = "complete" if all(status in ("passed", "failed") for status in status_values) and len(status_values) == len(manifest["job_order"]) else "incomplete"
    state["updated_unix_seconds"] = time.time()
    save(state_path, state)
    write_summary(output, state)
    print(f"QUEUE {state['status']}: {sum(v == 'passed' for v in status_values)}/{len(manifest['job_order'])} jobs passed; output={output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--prompt", type=Path, default=PROMPT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    run_queue(args)


if __name__ == "__main__":
    main()
