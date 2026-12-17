#!/usr/bin/env python3
"""No-fit local D/I/S ranking check from existing single-chip decoder studies.

Uses only the eight interleaved D/I plans and the four residual-S plus
attention/MLP D/I plans whose observed S grid exactly matches today's
shape-driven selector. Strict numerical, placement, eager, and trace gates
are checked before a row is admitted. No model timing is used to change the
analytical costs.
"""

import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.tt_transformers.tt.auto_shard.cost_model import block_execution, local_analytical
from models.tt_transformers.tt.auto_shard.cost_model.sharding import Placement
from models.tt_transformers.tt.auto_shard.local_layout import select_residual_core_grid


DATA_ROOT = ROOT / "experiments/placement_throughput/block_hardware_results"
OUTPUT = ROOT / "docs/data-placement/results/s-joint-local-1x1-measured-comparison-20261208.json"
STUDIES = {
    "llama31": "Llama-3.1-8B",
    "llama32": "Llama-3.2-1B",
    "qwen15": "Qwen2.5-1.5B",
    "qwen7": "Qwen2.5-7B",
    "phi35": "Phi-3.5-mini-instruct",
}


def _rank(values):
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(order)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = (start + 1 + stop) / 2
        for offset in range(start, stop):
            ranks[order[offset]] = rank
        start = stop
    return ranks


def _spearman(left, right):
    x, y = _rank(left), _rank(right)
    mx, my = sum(x) / len(x), sum(y) / len(y)
    covariance = sum((a - mx) * (b - my) for a, b in zip(x, y))
    norm = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return covariance / norm if norm else 1.0


def _observed_residual_grid(candidate):
    for run in candidate["runs"]:
        for observation in run["placement_observations"]:
            if observation["role"] != "residual":
                continue
            match = re.search(r'"end":\{"x":(\d+),"y":(\d+)\}', observation["memory"])
            if match is None:
                raise ValueError("Could not recover observed residual shard grid")
            return (int(match.group(1)) + 1, int(match.group(2)) + 1)
    raise ValueError("Residual S candidate has no placement observation")


def _candidate_names():
    names = [
        f"r_{residual}__a_{attention}__m_{mlp}"
        for residual in ("dram", "l1")
        for attention in ("dram", "l1")
        for mlp in ("dram", "l1")
    ]
    names.extend(
        f"r_auto__a_{attention}__m_{mlp}"
        for attention in ("dram", "l1")
        for mlp in ("dram", "l1")
    )
    return names


def _study(slug, model_name, registry):
    study_dir = DATA_ROOT / f"{slug}-1x1-27way-20261207"
    admission_path = study_dir / "admission.json.gz"
    summary_path = study_dir / "summary.json"
    admission = json.load(gzip.open(admission_path, "rt"))
    summary = json.loads(summary_path.read_text())
    identity = admission["identity"]
    if identity["model"] != model_name or identity["mesh"] != [1, 1]:
        raise ValueError(f"Unexpected study identity for {slug}")
    expected_grid = select_residual_core_grid(
        (1, 1, 32, identity["dim"]),
        "width_sharded",
        tuple(identity["worker_grid"]),
        identity["l1_capacity"],
    )
    args = type("HostModel", (), {
        "dim": identity["dim"],
        "hidden_dim": identity["hidden"],
        "n_heads": identity["n_heads"],
        "n_kv_heads": identity["n_kv_heads"],
        "head_dim": identity["head_dim"],
    })()
    cost_identity = local_analytical.preopen_identity(args, (1, 1), identity["hidden"])
    attention, mlp = Placement(None, None), Placement(None, None)
    qkv_size = (identity["n_heads"] + 2 * identity["n_kv_heads"]) * identity["head_dim"]
    rows = []
    excluded = []
    for name in _candidate_names():
        validation = admission["candidate_matrix"][name]
        if not (
            validation["execution_passed"]
            and validation["placement_match"]
            and validation["trace_correct"]
            and validation["strict_profile_eligible"]
            and all(run["execution_status"] == "passed" for run in validation["runs"])
        ):
            excluded.append({
                "candidate": name,
                "reason": "execution, placement, trace, or strict numerical gate failed",
                "execution_passed": validation["execution_passed"],
                "placement_match": validation["placement_match"],
                "trace_correct": validation["trace_correct"],
                "strict_profile_eligible": validation["strict_profile_eligible"],
            })
            continue
        observed_grid = None
        if name.startswith("r_auto__"):
            observed_grid = _observed_residual_grid(validation)
            if observed_grid != expected_grid:
                excluded.append({
                    "candidate": name,
                    "reason": "measured S grid differs from current analytical choice",
                    "measured_grid": list(observed_grid),
                    "current_analytical_grid": list(expected_grid),
                })
                continue
        candidate = registry[name]
        candidate = local_analytical.resolve_shape_driven_candidate(
            candidate, cost_identity, attention, mlp
        )
        terms = local_analytical.estimate_cost_terms(
            candidate,
            identity["dim"],
            identity["n_layers"],
            1,
            qkv_size,
            attention=attention,
            mlp=mlp,
            mesh=(1, 1),
            identity=cost_identity,
        )
        measured = summary["median_decode_ms"][name]
        variability = summary["timing_variability"][name]
        rows.append({
            "candidate": name,
            "residual_s_grid": list(expected_grid) if observed_grid else None,
            "predicted_local_delta_ms": terms.total_seconds * 1000,
            "measured_median_tpot_ms": measured,
            "repetitions": summary["candidate_repetitions"][name],
            "timing_stdev_ms": variability["stdev_ms"],
            "timing_cv": variability["coefficient_of_variation"],
            "strict_numerical_pass": True,
            "placement_match": True,
            "trace_correct": True,
        })

    predicted = [row["predicted_local_delta_ms"] for row in rows]
    measured = [row["measured_median_tpot_ms"] for row in rows]
    pred_winner = min(rows, key=lambda row: (row["predicted_local_delta_ms"], row["candidate"]))
    measured_winner = min(rows, key=lambda row: (row["measured_median_tpot_ms"], row["candidate"]))
    baseline = next(row for row in rows if row["candidate"] == "r_dram__a_dram__m_dram")
    top3_pred = {row["candidate"] for row in sorted(rows, key=lambda row: (row["predicted_local_delta_ms"], row["candidate"]))[:3]}
    top3_measured = {row["candidate"] for row in sorted(rows, key=lambda row: (row["measured_median_tpot_ms"], row["candidate"]))[:3]}
    oracle = min(measured)
    return {
        "model": model_name,
        "mesh": [1, 1],
        "batch": identity["batch"],
        "layers": identity["n_layers"],
        "cross_chip_weight_placements": admission["weight_placements"],
        "current_shape_selected_residual_grid": list(expected_grid),
        "evaluated_candidates": len(rows),
        "candidates": rows,
        "excluded_candidates": excluded,
        "prediction_kind": "signed local latency correction; common analytical cross-chip baseline omitted from ranking",
        "predicted_winner": pred_winner["candidate"],
        "measured_winner": measured_winner["candidate"],
        "measured_oracle_tpot_ms": oracle,
        "predicted_selection_tpot_ms": pred_winner["measured_median_tpot_ms"],
        "selection_regret_percent": 100 * (pred_winner["measured_median_tpot_ms"] / oracle - 1),
        "predicted_selection_change_vs_all_dram_percent": 100 * (pred_winner["measured_median_tpot_ms"] / baseline["measured_median_tpot_ms"] - 1),
        "oracle_improvement_vs_all_dram_percent": 100 * (oracle / baseline["measured_median_tpot_ms"] - 1),
        "spearman": _spearman(predicted, measured),
        "top1_exact": pred_winner["candidate"] == measured_winner["candidate"],
        "top3_overlap_count": len(top3_pred & top3_measured),
        "eligible_measured_spread_percent": 100 * (max(measured) / oracle - 1),
        "median_candidate_cv_percent": 100 * sorted(row["timing_cv"] for row in rows)[len(rows) // 2],
        "source_identity_note": "Measurements are from the existing 2026-12-07 27-way study. S residual grid and D/I layouts are required to match exactly; this is an ex-post no-fit comparison, not a blind held-out evaluation.",
    }


def main():
    registry = block_execution.registry(include_shape_driven=True)
    result = {
        "schema": "s_joint_local_existing_comparison_v1",
        "purpose": "Fixed 1x1, fixed weight-placement D/I/S-residual end-to-end decoder comparison for the five paper models using existing timing runs.",
        "parameter_policy": "No coefficients, bandwidths, or selector terms were fitted or changed from the measured timings.",
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in (
                "experiments/placement_throughput/evaluate_s_joint_local_existing.py",
                "models/tt_transformers/tt/auto_shard/width_shard_cost.py",
                "models/tt_transformers/tt/auto_shard/local_layout.py",
                "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py",
                "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py",
            )
        },
        "evaluations": [_study(slug, model, registry) for slug, model in STUDIES.items()],
        "excluded": "Every configuration involving MLP S or attention S, and every configuration failing numerical, execution, placement, or trace gates, is excluded. No cross-mesh or alternative weight-placement comparison is made.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
