#!/usr/bin/env python3
"""Freeze current analytical plans for Llama 3.1 8B joint-search coverage."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput.evaluate_unified_dis_replay import (  # noqa: E402
    MODELS, _decode_workload, _host_context_for, _model_shapes_for,
)
from experiments.placement_throughput.joint_plan_benchmark import _timed_workload  # noqa: E402
from models.tt_transformers.tt.auto_shard.cost_model import joint_selection, mesh_selection  # noqa: E402

OUT = ROOT / "experiments/placement_throughput/results/llama31-joint-search-20261208"
PREDICTIONS = OUT / "frozen-predictions.json"
CSV = OUT / "results.csv"
REPORT = ROOT / "docs/data-placement/results/llama31-joint-search-presentation-20261208.md"
CSV_FIELDS = (
    "mesh", "attention_axes", "mlp_axes", "predicted_best_local", "predicted_ddd_ms",
    "predicted_best_ms", "measured_ddd_ms", "measured_selected_ms", "improvement_pct",
    "ddd_repetitions_ms", "selected_repetitions_ms", "numerical_status", "measurement_source", "status",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def placement(plan):
    return [plan.intermediate_axis, plan.model_axis]


def local_name(plan):
    return plan.local.name if plan.local is not None else "r_dram__a_dram__m_dram"


def generate():
    os.environ.update({
        "FORCE_HOST_SAMPLING": "1", "AUTO_SHARD_OBJECTIVE": "analytical",
        "AUTO_SHARD_OPTIMIZED": "0", "AUTO_SHARD_JOINT_SELECTION": "1",
        "AUTO_SHARD_LOCAL_COST_MODEL": "unified", "AUTO_DP": "0", "ARCH_NAME": "wormhole_b0",
    })
    os.environ.pop("AUTO_SHARD_LOCAL_COST_PROFILE", None)
    spec = MODELS["Llama-3.1-8B"]
    workload = _decode_workload(spec, decode_steps=128)
    timed = _timed_workload(workload)
    shapes = _model_shapes_for(spec)
    rows = []
    plan_records = []
    for shape in ((1, 1), (1, 2), (1, 4), (2, 2)):
        host_args, options, _ = _host_context_for(spec, shape, workload)
        ranked = joint_selection.rank_complete_plans(
            [mesh_selection.PLANS[shape]], shapes, workload, 1024,
            host_args=host_args, options=options,
        )
        groups = {}
        for plan in ranked:
            key = (tuple(placement(plan.attention)), tuple(placement(plan.mlp)))
            groups.setdefault(key, []).append(plan)
        for (attn_axes, mlp_axes), plans in groups.items():
            ddd = next(p for p in plans if p.local is None)
            best = min(plans, key=lambda p: p.predicted_seconds)
            per_token = 1000.0 / timed.decode_steps
            row = {
                "mesh": f"{shape[0]}x{shape[1]}",
                "attention_axes": json.dumps(attn_axes, separators=(",", ":")),
                "mlp_axes": json.dumps(mlp_axes, separators=(",", ":")),
                "predicted_best_local": local_name(best),
                "predicted_ddd_ms": f"{ddd.predicted_seconds * per_token:.6f}",
                "predicted_best_ms": f"{best.predicted_seconds * per_token:.6f}",
                "measured_ddd_ms": "", "measured_selected_ms": "", "improvement_pct": "",
                "ddd_repetitions_ms": "", "selected_repetitions_ms": "",
                "numerical_status": "not measured by timing record",
                "measurement_source": "", "status": "pending hardware",
            }
            rows.append(row)
            plan_records.append({
                "mesh": list(shape), "attention_axes": list(attn_axes), "mlp_axes": list(mlp_axes),
                "feasible_local_candidate_count": len(plans),
                "ddd_plan": {"local": "DDD", "predicted_ms_per_token": ddd.predicted_seconds * per_token,
                             "attention": placement(ddd.attention), "mlp": placement(ddd.mlp)},
                "selected_plan": {"local": local_name(best), "predicted_ms_per_token": best.predicted_seconds * per_token,
                                  "attention": placement(best.attention), "mlp": placement(best.mlp),
                                  "resolved_local_candidate": str(best.local) if best.local else None,
                                  "local_cost_terms": best.local_cost_terms},
                "all_local_predictions_ms_per_token": sorted([
                    {"policy": local_name(p), "predicted_ms_per_token": p.predicted_seconds * per_token,
                     "resolved_local_candidate": str(p.local) if p.local else None}
                    for p in plans
                ], key=lambda x: x["predicted_ms_per_token"]),
            })
    sources = [
        "experiments/placement_throughput/freeze_llama31_joint_mesh_search.py",
        "experiments/placement_throughput/evaluate_unified_dis_replay.py",
        "experiments/placement_throughput/joint_plan_benchmark.py",
        "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py",
        "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py",
        "models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py",
        "models/tt_transformers/tt/auto_shard/cost_model/sharding.py",
    ]
    payload = {
        "schema": "llama31_joint_mesh_predictions_v1", "model": "Llama-3.1-8B",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha(ROOT / name) for name in sources if (ROOT / name).exists()},
        "workload": {"batch": 1, "dp": 1, "prompt_length": 128, "requested_generation": 128,
                     "timed_decode_steps": timed.decode_steps, "max_seq_len": 1024,
                     "prompt_sha256": sha(ROOT / "experiments/placement_throughput/block_hardware_results/llama31-1x4-27way-20261207-postreset-v2/prompts/128.json")},
        "cost_model": "current unfitted unified D/I/S analytical selector; frozen before missing hardware measurements",
        "rows": plan_records,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    import csv
    with CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader(); writer.writerows(rows)
    prediction_sha = sha(PREDICTIONS)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    table = "| Mesh | Attn weights | MLP weights | Predicted local | Pred DDD | Pred selected | Meas DDD | Meas selected | Delta vs DDD | Numerical | Source/status |\n"
    table += "|---|---|---|---|---:|---:|---:|---:|---:|---|---|\n"
    import csv
    for row in csv.DictReader(CSV.open()):
        at = row["attention_axes"].replace("null", "-")
        mlp = row["mlp_axes"].replace("null", "-")
        table += (f"| {row['mesh']} | `{at}` | `{mlp}` | `{row['predicted_best_local']}` | "
                  f"{row['predicted_ddd_ms']} | {row['predicted_best_ms']} | {row['measured_ddd_ms'] or '—'} | "
                  f"{row['measured_selected_ms'] or '—'} | {row['improvement_pct'] or '—'} | "
                  f"{row['numerical_status']} | {row['measurement_source'] or row['status']} |\n")
    REPORT.write_text(
        "# Llama 3.1 8B joint mesh and local-placement evaluation\n\n"
        f"Prediction manifest SHA256: `{prediction_sha}`. Predictions were generated from source commit "
        f"`{payload['source_commit']}` before this evaluation's missing hardware timings. The model was not fit to these results.\n\n"
        "Workload: batch 1, DP 1, prompt 128, requested generation 128 (127 timed decode iterations), "
        "trace enabled, max sequence 1024. Rows cover all feasible weight-sharding pairs returned by the current selector.\n\n"
        "Measurements are incrementally recorded in the adjacent CSV and raw run folders. Existing data is reused only when "
        "mesh, weight axes, exact local policy, prompt/workload identity and timing semantics match. Numerical admission is "
        "reported separately; timing success does not imply correctness admission.\n\n"
        f"Current frozen candidate count: {len(rows)} inter-chip mappings; each row records DDD and the analytically selected local policy.\n\n"
        "## Results\n\n"
        "Blank cells are pending. Existing measurements are reused only when the exact policy and workload match. The fastest tested "
        "entry is not a global oracle because this study measures only DDD and the selected local policy per mapping.\n\n"
        + table
    )
    print(json.dumps({"rows": len(rows), "predictions": str(PREDICTIONS), "csv": str(CSV), "report": str(REPORT), "sha256": prediction_sha}))


if __name__ == "__main__":
    generate()
