#!/usr/bin/env python3
"""Compare current analytical S plans with saved, source-matched grid studies.

This is an ex-post descriptive evaluation of existing measurements. It does
not fit parameters or mutate the selector. Only strict-numerical-pass rows
whose measured program matches the current selected program enter regret and
rank statistics; all other runs remain visible as diagnostics.
"""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.tt_transformers.tt.auto_shard.attention_local_layout import enumerate_attention_plans, select_attention_plan
from models.tt_transformers.tt.auto_shard.local_layout import select_residual_core_grid
from models.tt_transformers.tt.auto_shard.mlp_local_layout import enumerate_mlp_plans, select_mlp_plan, tile_bytes
from models.tt_transformers.tt.auto_shard.width_shard_cost import attention_grid_cost, mlp_grid_cost, residual_grid_cost


RESULTS = ROOT / "docs/data-placement/results"
WORKER_GRID = (8, 8)
L1_CAPACITY = 1_465_568


def _rank(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2
        for offset in range(i, j):
            ranks[order[offset]] = rank
        i = j
    return ranks


def _spearman(predicted, measured):
    if len(predicted) < 2:
        return None
    x, y = _rank(predicted), _rank(measured)
    mx, my = sum(x) / len(x), sum(y) / len(y)
    numerator = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denominator = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return numerator / denominator if denominator else 1.0


def _grid_key(grid):
    return f"{grid[0]}x{grid[1]}"


def _qwen_plan(role):
    if role == "residual":
        return select_residual_core_grid((1, 1, 32, 1536), "width_sharded", WORKER_GRID, L1_CAPACITY)
    if role == "mlp":
        return select_mlp_plan(
            (1, 1, 32, 1536), (1, 1, 1536, 8960), (1, 1, 8960, 1536),
            hardware_grid=WORKER_GRID, budget=262144, capacity=L1_CAPACITY,
        )
    return select_attention_plan(
        (1, 1, 32, 1536), (1, 1, 1536, 2048), (1, 1, 1536, 1536),
        hardware_grid=WORKER_GRID, num_heads=12, num_kv_heads=2, head_dim=128,
        budget=262144, capacity=L1_CAPACITY, qkv_sharded=False,
    )


def _plan_program(role, plan):
    if role == "residual":
        return {"grid": list(plan), "program": None}
    if role == "mlp":
        return {"grid": list(plan.grid), "program": {
            "gate_block_w": plan.gate_block_w,
            "down_block_w": plan.down_block_w,
            "out_subblock_w": plan.out_subblock_w,
        }}
    return {"grid": list(plan.grid), "program": {
        "qkv_block_w": plan.qkv_block_w,
        "output_block_w": plan.output_block_w,
        "out_subblock_w": plan.out_subblock_w,
    }}


def _cost(role, grid, plan):
    if role == "residual":
        return residual_grid_cost((1, 1, 32, 1536), grid).predicted_seconds
    if role == "mlp":
        return mlp_grid_cost(
            (1, 1, 32, 1536), (1, 1, 1536, 8960), (1, 1, 8960, 1536), grid,
            gate_block_w=plan.gate_block_w, down_block_w=plan.down_block_w,
        ).predicted_seconds
    return attention_grid_cost(
        (1, 1, 32, 1536), (1, 1, 1536, 2048), (1, 1, 1536, 1536), grid,
        qkv_block_w=plan.qkv_block_w, output_block_w=plan.output_block_w,
        qkv_sharded=False,
    ).predicted_seconds


def _qwen_costed_plans(role):
    """Best analytically costed legal existing program for each measured grid."""
    if role == "residual":
        return {
            grid: (residual_grid_cost((1, 1, 32, 1536), grid).predicted_seconds, None)
            for grid in legal_residual_grids()
        }
    if role == "mlp":
        plans = enumerate_mlp_plans(
            (1, 1, 32, 1536), (1, 1, 1536, 8960), (1, 1, 8960, 1536),
            hardware_grid=WORKER_GRID, budget=262144, capacity=L1_CAPACITY,
        )
        estimate = lambda p: mlp_grid_cost(
            (1, 1, 32, 1536), (1, 1, 1536, 8960), (1, 1, 8960, 1536), p.grid,
            gate_block_w=p.gate_block_w, down_block_w=p.down_block_w,
        ).predicted_seconds
        encode = lambda p: {"gate_block_w": p.gate_block_w, "down_block_w": p.down_block_w,
                            "out_subblock_w": p.out_subblock_w}
    else:
        shapes = ((1, 1, 32, 1536), (1, 1, 1536, 2048), (1, 1, 1536, 1536))
        plans = enumerate_attention_plans(
            *shapes, hardware_grid=WORKER_GRID, num_heads=12, num_kv_heads=2,
            head_dim=128, budget=262144, capacity=L1_CAPACITY,
        )
        estimate = lambda p: attention_grid_cost(
            *shapes, p.grid, qkv_block_w=p.qkv_block_w, output_block_w=p.output_block_w,
            qkv_sharded=False,
        ).predicted_seconds
        encode = lambda p: {"qkv_block_w": p.qkv_block_w, "output_block_w": p.output_block_w,
                            "out_subblock_w": p.out_subblock_w}
    result = {}
    for plan in plans:
        score = estimate(plan)
        old = result.get(tuple(plan.grid))
        key = (score, repr(encode(plan)))
        if old is None or key < old[0]:
            result[tuple(plan.grid)] = (key, plan)
    return {grid: (key[0], plan) for grid, (key, plan) in result.items()}


def legal_residual_grids():
    from models.tt_transformers.tt.auto_shard.local_layout import legal_residual_core_grids

    return legal_residual_core_grids(
        (1, 1, 32, 1536), "width_sharded", WORKER_GRID, l1_capacity=L1_CAPACITY
    )


def _qwen_role(role):
    source = RESULTS / f"qwen15-1x1-s-{role}-measurement-identity-20261207.json"
    data = json.loads(source.read_text())
    selected_plan = _qwen_plan(role)
    selected = _plan_program(role, selected_plan)
    costed_plans = _qwen_costed_plans(role)
    rows = []
    for candidate_name, row in data["rows"].items():
        grid = tuple(row["grid"])
        current_grid_plan = costed_plans.get(grid)
        if role == "residual":
            candidate_program = None
        else:
            candidate_program = data["measurement_programs_by_candidate"][candidate_name]
        program_match = current_grid_plan is not None and (
            candidate_program is None if role == "residual"
            else candidate_program == _plan_program(role, current_grid_plan[1])["program"]
        )
        exact_selected_match = program_match and grid == tuple(selected["grid"]) and candidate_program == selected["program"]
        prediction = current_grid_plan[0] if current_grid_plan is not None else None
        rows.append({
            "grid": list(grid),
            "median_tpot_ms": row["measured_tpot_ms"],
            "min_tpot_ms": row["timing_min_ms"],
            "max_tpot_ms": row["timing_max_ms"],
            "repetitions": row["repetitions"],
            "strict_numerical_eligible": row["strict_numerical_eligible"],
            "measured_program": candidate_program,
            "program_matches_current_analytical_choice_for_grid": program_match,
            "exact_global_selected_plan_match": exact_selected_match,
            "current_prediction_seconds": prediction,
        })
    eligible = [r for r in rows if r["strict_numerical_eligible"] and r["program_matches_current_analytical_choice_for_grid"]]
    selected_measured = next((r for r in eligible if r["exact_global_selected_plan_match"]), None)
    fastest = min((r["median_tpot_ms"] for r in eligible), default=None)
    stats = None
    if eligible:
        stats = {
            "eligible_exact_plan_candidates": len(eligible),
            "predicted_winner_within_measured_subset": min(eligible, key=lambda r: r["current_prediction_seconds"])["grid"] if eligible else None,
            "subset_predicted_winner_median_ms": min(eligible, key=lambda r: r["current_prediction_seconds"])["median_tpot_ms"] if eligible else None,
            "fastest_measured_median_ms": fastest,
            "subset_selection_regret_percent": (min(eligible, key=lambda r: r["current_prediction_seconds"])["median_tpot_ms"] / fastest - 1) * 100 if eligible and fastest else None,
            "global_selected_plan_measured": selected_measured is not None,
            "global_selected_plan_regret_percent": (selected_measured["median_tpot_ms"] / fastest - 1) * 100 if selected_measured and fastest else None,
            "spearman": _spearman(
                [r["current_prediction_seconds"] for r in eligible],
                [r["median_tpot_ms"] for r in eligible],
            ),
        }
    return {
        "model": data["model"], "mesh": data["mesh"], "role": role,
        "study_source_sha256": data["grid_study_source_sha256"],
        "current_analytical_selection": selected,
        "predictions_are_blind": False,
        "measurement_rows": rows,
        "eligible_comparison": stats,
        "ineligible_rows": sum(not row["strict_numerical_eligible"] for row in rows),
        "note": (
            "Existing numerical and timing results are comparators, not fitting targets. "
            "Only exact grid+program matches with strict numerical eligibility enter ranking metrics."
        ),
    }


def _llama_residual():
    data = json.loads((RESULTS / "llama32-1b-residual-grid-measurements-20261208.json").read_text())
    shape = (1, 1, 32, 2048)
    selected = select_residual_core_grid(shape, "width_sharded", WORKER_GRID, L1_CAPACITY)
    rows = []
    for name, row in data["rows"].items():
        grid = tuple(row["grid"])
        rows.append({
            "grid": list(grid), "median_tpot_ms": row["measured_tpot_ms"],
            "min_tpot_ms": row["timing_min_ms"], "max_tpot_ms": row["timing_max_ms"],
            "repetitions": row["repetitions"], "strict_numerical_eligible": row["strict_numerical_eligible"],
            "current_prediction_seconds": residual_grid_cost(shape, grid).predicted_seconds,
            "exact_selected_plan_match": True,
        })
    eligible = [row for row in rows if row["strict_numerical_eligible"]]
    selected_row = next((row for row in eligible if row["grid"] == list(selected)), None)
    fastest = min(row["median_tpot_ms"] for row in eligible)
    return {
        "model": data["model"], "mesh": data["mesh"], "role": "residual",
        "study_source_sha256": data["source_raw_sha256"],
        "frozen_prediction_source_commit": "d924d9e6e09795f25e2297fce0afa6ce07e03cae",
        "current_analytical_selection": {"grid": list(selected), "program": None},
        "predictions_are_blind": False,
        "measurement_rows": rows,
        "eligible_comparison": {
            "eligible_exact_plan_candidates": len(eligible),
            "selected_plan_median_ms": selected_row["median_tpot_ms"] if selected_row else None,
            "fastest_measured_median_ms": fastest,
            "selection_regret_percent": (selected_row["median_tpot_ms"] / fastest - 1) * 100 if selected_row else None,
            "spearman": _spearman(
                [row["current_prediction_seconds"] for row in eligible],
                [row["median_tpot_ms"] for row in eligible],
            ),
        },
        "baseline": data["baseline"], "l1_interleaved": data["l1_interleaved"],
        "note": "Three residual grid candidates pass the unchanged strict gate; measurements were not used to fit this analytical model.",
    }


def _qwen_residual_complete_study():
    """Use the matched five-repetition study that measured the selected grid."""
    data = json.loads(
        (RESULTS / "qwen15-1x1-residual-analytical-grid-measurements-20261208.json").read_text()
    )
    rows = []
    for candidate in data["candidates"]:
        if not candidate["candidate"].startswith("s-"):
            continue
        grid = candidate["grid"]
        rows.append(
            {
                "grid": grid,
                "median_tpot_ms": candidate["median_tpot_ms"],
                "min_tpot_ms": candidate["min_tpot_ms"],
                "max_tpot_ms": candidate["max_tpot_ms"],
                "repetitions": candidate["repetitions"],
                "strict_numerical_eligible": candidate["strict_numerical_passed"],
                "current_prediction_seconds": candidate["predicted_role_cost_us"] / 1e6,
                "program_matches_current_analytical_choice_for_grid": True,
                "exact_global_selected_plan_match": grid == data["prediction"]["analytical_selected_grid"],
            }
        )
    eligible = [row for row in rows if row["strict_numerical_eligible"]]
    selected_grid = data["prediction"]["analytical_selected_grid"]
    selected_row = next((row for row in eligible if row["grid"] == selected_grid), None)
    fastest_row = min(eligible, key=lambda row: row["median_tpot_ms"])
    predicted_row = min(eligible, key=lambda row: row["current_prediction_seconds"])
    return {
        "model": data["model"],
        "mesh": data["mesh"],
        "role": "residual",
        "study_source_sha256": data["source"]["full_raw_report_sha256"],
        "current_analytical_selection": {"grid": selected_grid, "program": None},
        "predictions_are_blind": False,
        "measurement_rows": rows,
        "eligible_comparison": {
            "eligible_exact_plan_candidates": len(eligible),
            "predicted_winner_within_measured_subset": predicted_row["grid"],
            "subset_predicted_winner_median_ms": predicted_row["median_tpot_ms"],
            "fastest_measured_grid": fastest_row["grid"],
            "fastest_measured_median_ms": fastest_row["median_tpot_ms"],
            "selected_plan_median_ms": selected_row["median_tpot_ms"] if selected_row else None,
            "global_selected_plan_measured": selected_row is not None,
            "global_selected_plan_regret_percent": data["comparison"]["selected_regret_percent"],
            "deterministic_top1_exact_match": data["comparison"]["deterministic_top1_exact_match"],
            "predicted_top_tie_includes_measured_winner": data["comparison"]["predicted_top_tie_includes_measured_winner"],
            "subset_selection_regret_percent": data["comparison"]["selected_regret_percent"],
            "spearman": data["comparison"]["spearman_prediction_vs_measured"],
            "selected_vs_largest_change_percent": data["comparison"]["selected_vs_largest_regression_percent"],
            "selected_vs_dram_change_percent": data["comparison"]["selected_vs_dram_latency_change_percent"],
            "selected_vs_l1_interleaved_change_percent": data["comparison"]["selected_vs_l1_interleaved_latency_change_percent"],
            "candidate_spread_percent": data["comparison"]["fastest_to_slowest_s_spread_percent"],
            "selected_timing_range_percent_of_median": data["comparison"]["selected_timing_range_percent_of_median"],
        },
        "prediction_scale": "The analytic value is a role-level S cost estimate used for ranking, not full-decoder TPOT; measured values are end-to-end decoder TPOT.",
        "baseline": next(row for row in data["candidates"] if row["candidate"] == "dram"),
        "l1_interleaved": next(row for row in data["candidates"] if row["candidate"] == "l1-interleaved"),
        "note": (
            "Matched five-repetition follow-up measured the previously unmeasured global 6x8 choice. "
            "Predictions were frozen before these runs; no coefficients were fitted. "
            "Only strict-numerical-pass S grids enter rank and regret metrics."
        ),
    }


def main():
    source_files = [
        "models/tt_transformers/tt/auto_shard/width_shard_cost.py",
        "models/tt_transformers/tt/auto_shard/local_layout.py",
        "models/tt_transformers/tt/auto_shard/mlp_local_layout.py",
        "models/tt_transformers/tt/auto_shard/attention_local_layout.py",
        "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py",
        "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py",
    ]
    output = {
        "schema": "s_analytical_selector_existing_measurements_v1",
        "purpose": "Ex-post no-fit comparison against already existing hardware measurements.",
        "source_head": __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in source_files},
        "parameter_policy": "No coefficients are fit or changed from decoder latency, candidate timings, rankings, or winners.",
        "evaluations": [_qwen_residual_complete_study(), _qwen_role("mlp"), _qwen_role("attention"), _llama_residual()],
        "limitations": [
            "Qwen MLP and attention timing rows use block-width 1 programs and fail the strict numerical comparator; they are diagnostic only.",
            "New analytical MLP/attention selections include program tuples absent from those measurements, so there is no exact eligible comparison.",
            "The available eligible evidence covers residual-only grids on Qwen2.5-1.5B and Llama 3.2-1B single-chip decode.",
            "Predicted role-level costs are compared by ranking against end-to-end TPOT; they are not absolute TPOT predictions.",
            "Residual selector cost omits vector compute service rate; its score is a movement lower bound.",
        ],
    }
    destination = RESULTS / "s-analytical-selector-evaluation-20261208.json"
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
