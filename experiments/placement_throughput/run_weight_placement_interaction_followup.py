#!/usr/bin/env python3
"""Add counterbalanced repetitions for model-axis MLP IDI versus IDS.

This supplements, without modifying, the completed six-case Llama interaction
queue. It reuses the same frozen predictions, prompt, model, selected plans,
and locked single-run benchmark runner.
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

from experiments.placement_throughput import run_weight_placement_interaction_queue as base

DEFAULT_OUTPUT = Path(
    "experiments/placement_throughput/results/"
    "llama31-1x4-weight-placement-modelaxis-followup-20261208"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_followup_manifest(args):
    prediction_path = (ROOT / args.predictions).resolve()
    prompt_path = (ROOT / args.prompt).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    parent, _, _ = base.build_manifest(prediction_path, prompt_path, checkpoint)
    parent_jobs = {
        (row["weight_case"], row["policy"]): row for row in parent["job_order"]
    }
    jobs = []
    paired_orders = {
        4: ("IDI", "IDS"),
        5: ("IDS", "IDI"),
    }
    for repetition, policies in paired_orders.items():
        for policy in policies:
            job = dict(parent_jobs[("model_axis", policy)])
            job["repetition"] = repetition
            job["job_id"] = f"rep{repetition:02d}-model_axis-{policy}"
            jobs.append(job)

    manifest = dict(parent)
    manifest.pop("queue_identity_sha256", None)
    manifest["job_order"] = jobs
    manifest["study_type"] = "counterbalanced-model-axis-IDI-vs-IDS-followup"
    manifest["parent_queue_identity_sha256"] = parent["queue_identity_sha256"]
    manifest["runner_script_sha256"] = sha256(Path(__file__).resolve())
    manifest["queue_identity_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return manifest, prediction_path, prompt_path, checkpoint


def run_queue(args):
    manifest, prediction_path, prompt_path, checkpoint = build_followup_manifest(args)
    output = (ROOT / args.output).resolve()
    if args.plan_only:
        print(json.dumps({
            "parent_queue_identity_sha256": manifest["parent_queue_identity_sha256"],
            "queue_identity_sha256": manifest["queue_identity_sha256"],
            "prediction_sha256": manifest["prediction_sha256"],
            "jobs": [{key: row[key] for key in ("job_id", "target", "predicted_tpot_ms")} for row in manifest["job_order"]],
        }, indent=2))
        return

    manifest_path = output / "queue-manifest.json"
    state_path = output / "queue-state.json"
    if manifest_path.exists():
        prior_manifest = json.loads(manifest_path.read_text())
        if prior_manifest.get("queue_identity_sha256") != manifest["queue_identity_sha256"]:
            raise RuntimeError("Existing follow-up output has a different identity")
    else:
        save(manifest_path, manifest)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("manifest", {}).get("queue_identity_sha256") != manifest["queue_identity_sha256"]:
            raise RuntimeError("Existing follow-up state has a different identity")
    else:
        state = {
            "schema": "llama31_modelaxis_idi_ids_followup_v1",
            "manifest": manifest,
            "status": "running",
            "jobs": {},
        }

    output.mkdir(parents=True, exist_ok=True)
    state["status"] = "running"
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
        observations_path = attempt_dir / "program-observations.json"
        predictions_path = attempt_dir / f"rep01-{base.POLICIES[job['policy']]}.predictions.json"
        command = [
            str(base.PYTHON), str(ROOT / base.RUNNER),
            "--checkpoint", str(checkpoint),
            "--prompt", str(prompt_path),
            "--output", str(attempt_dir),
            "--model", base.MODEL,
            "--mesh", "1x4",
            "--attention", json.dumps(job["target"]["attention"], sort_keys=True),
            "--mlp", json.dumps(job["target"]["mlp"], sort_keys=True),
            "--candidates", base.POLICIES[job["policy"]],
            "--repetitions", "1",
            "--seed", str(20261208 + job["repetition"]),
            "--max-seq-len", "1024",
            "--decode-steps", "128",
            "--heartbeat-retries", "4",
        ]
        env = os.environ.copy()
        env["JOINT_BENCHMARK_PROGRAM_OBSERVATIONS"] = str(observations_path)
        env["RESIDENCY_CACHE_NAMESPACE"] = "llama31-weight-placement-interaction/model_axis"
        row = {
            "job_id": job_id,
            "repetition": job["repetition"],
            "weight_case": job["weight_case"],
            "policy": job["policy"],
            "predicted_tpot_ms": job["predicted_tpot_ms"],
            "target": job["target"],
            "expected_execution_mapping": job["expected_execution_mapping"],
            "command": command,
            "attempt": attempt,
            "status": "running",
            "numerical_status": "separate-validation-pending",
            "log": str(log_path.relative_to(ROOT)),
            "started_unix_seconds": time.time(),
        }
        state["jobs"][job_id] = row
        save(state_path, state)
        print(f"START {job_id} attempt={attempt}", flush=True)
        with log_path.open("w") as stream:
            try:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                row["exit_code"] = result.returncode
            except BaseException as error:
                row["exit_code"] = None
                row["launch_error"] = f"{type(error).__name__}: {error}"

        inner_path = attempt_dir / "results.json"
        inner = json.loads(inner_path.read_text()) if inner_path.exists() else {}
        latency, timing_log = base.latency_from_result(inner, ROOT)
        mapping_status, observations = base.validate_run_artifacts(
            job, attempt_dir, predictions_path, observations_path, inner
        )
        row.update({
            "elapsed_seconds": time.time() - row["started_unix_seconds"],
            "inner_status": inner.get("status"),
            "measured_tpot_ms": latency,
            "timing_log": timing_log,
            "mapping_status": mapping_status,
            "observed_S_programs": observations,
            "finished_unix_seconds": time.time(),
        })
        row["status"] = "passed" if row["exit_code"] == 0 and inner.get("status") == "passed" and latency is not None else "failed"
        if row["status"] == "failed":
            row["failure_tail"] = log_path.read_text(errors="replace")[-4000:]
        save(state_path, state)
        print(json.dumps({key: row.get(key) for key in ("job_id", "status", "measured_tpot_ms", "mapping_status", "log")}), flush=True)

    states = [row.get("status") for row in state["jobs"].values()]
    state["status"] = "complete" if len(states) == len(manifest["job_order"]) and all(x in ("passed", "failed") for x in states) else "incomplete"
    save(state_path, state)
    by_rep = {}
    for row in state["jobs"].values():
        if row.get("status") == "passed" and row.get("measured_tpot_ms") is not None:
            by_rep.setdefault(row["repetition"], {})[row["policy"]] = row["measured_tpot_ms"]
    paired = [
        {"repetition": rep, "ids_minus_idi_ms": policies["IDS"] - policies["IDI"]}
        for rep, policies in sorted(by_rep.items()) if {"IDI", "IDS"}.issubset(policies)
    ]
    passed = {key: value for key, value in state["jobs"].items() if value.get("status") == "passed"}
    medians = {}
    for policy in ("IDI", "IDS"):
        vals = [row["measured_tpot_ms"] for row in passed.values() if row["policy"] == policy]
        medians[policy] = sorted(vals)[len(vals)//2] if vals else None
    summary = {
        "schema": "llama31_modelaxis_idi_ids_followup_summary_v1",
        "queue_identity_sha256": manifest["queue_identity_sha256"],
        "parent_queue_identity_sha256": manifest["parent_queue_identity_sha256"],
        "status": state["status"],
        "successful_jobs": len(passed),
        "failed_jobs": len(state["jobs"]) - len(passed),
        "policy_medians_ms": medians,
        "IDS_minus_IDI_median_ms": None if None in medians.values() else medians["IDS"] - medians["IDI"],
        "paired_round_differences": paired,
        "numerical_status": "separate-validation-pending",
    }
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=base.PREDICTIONS)
    parser.add_argument("--prompt", type=Path, default=base.PROMPT)
    parser.add_argument("--checkpoint", type=Path, default=base.CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plan-only", action="store_true")
    run_queue(parser.parse_args())


if __name__ == "__main__":
    main()
