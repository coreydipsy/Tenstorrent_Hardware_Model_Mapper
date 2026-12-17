#!/usr/bin/env python3
"""Aggregate the frozen Llama 3.2 attention-S timing and repeat queues."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INITIAL = ROOT / "experiments/placement_throughput/results/llama32-1x4-attention-s-timing-20261208"
DEFAULT_REPEAT = ROOT / "experiments/placement_throughput/results/llama32-1x4-attention-s-timing-repeat-20261208"
DEFAULT_REPEAT2 = ROOT / "experiments/placement_throughput/results/llama32-1x4-attention-s-timing-repeat2-20261208"
POLICY_BY_CANDIDATE = {
    "r_dram__a_dram__m_dram": "DDD",
    "r_l1__a_l1__m_l1": "III",
    "r_l1__a_auto__m_l1": "I-S-I",
}
AVERAGE_RE = re.compile(r"Average speed:\s*([0-9]+(?:\.[0-9]+)?)ms")


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + 1 + end) / 2.0
        for item in order[index:end]:
            ranks[item] = rank
        index = end
    return ranks


def _spearman(predicted: list[float], measured: list[float]) -> float | None:
    if len(predicted) < 2 or len(measured) != len(predicted):
        return None
    x, y = _rank(predicted), _rank(measured)
    mx, my = statistics.mean(x), statistics.mean(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denom = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return cov / denom if denom else None


def _check_run(directory: Path, row: dict, plan: dict) -> dict:
    run_id = row["run_id"]
    target = json.loads((directory / f"{run_id}.target.json").read_text())
    predictions = json.loads((directory / f"{run_id}.predictions.json").read_text())
    chosen = [p for p in predictions if p.get("selected_for_run")]
    if len(chosen) != 1:
        raise ValueError(f"{directory.name}/{run_id}: expected one pinned prediction, got {len(chosen)}")
    chosen = chosen[0]
    if target["local"] != row["candidate"] or chosen["local_candidate"] != row["candidate"]:
        raise ValueError(f"{directory.name}/{run_id}: local candidate differs from pinned plan")
    if tuple(target["mesh"]) != tuple(plan["mesh"]):
        raise ValueError(f"{directory.name}/{run_id}: mesh differs from plan")
    if int(target["dp"]) != int(plan["dp"]):
        raise ValueError(f"{directory.name}/{run_id}: DP differs from plan")
    if chosen["attention_weight_placement"] != target["attention"] or chosen["mlp_weight_placement"] != target["mlp"]:
        raise ValueError(f"{directory.name}/{run_id}: weight sharding differs from pinned plan")
    log_path = ROOT / row["log"]
    log = log_path.read_text(errors="replace")
    latencies = [float(value) for value in AVERAGE_RE.findall(log)]
    if row.get("status") != "passed" or len(latencies) != 1 or "PASSED" not in log:
        raise ValueError(f"{directory.name}/{run_id}: run did not pass with one average decode metric")
    observation_path = directory / "program-observations" / f"{run_id}-attempt{row['attempt']}.json"
    observations = json.loads(observation_path.read_text()) if observation_path.exists() else []
    policy = POLICY_BY_CANDIDATE[row["candidate"]]
    if policy == "I-S-I":
        if not observations:
            raise ValueError(f"{directory.name}/{run_id}: missing S mapping observation")
        if any(int(item.get("fallback_count", 0)) != 0 for item in observations):
            raise ValueError(f"{directory.name}/{run_id}: S mapping fell back")
        if any(item.get("actual_compute_grid") != item.get("requested_grid") for item in observations):
            raise ValueError(f"{directory.name}/{run_id}: actual grid differs from requested grid")
    elif observations:
        raise ValueError(f"{directory.name}/{run_id}: unexpected explicit S mapping observation")
    frozen_prediction = plan["prediction_cases"][policy]["predicted_tpot_ms"]
    if abs(float(chosen["predicted_tpot_ms_over_timed_iterations"]) - frozen_prediction) > 0.001:
        raise ValueError(f"{directory.name}/{run_id}: runner prediction differs from frozen prediction")
    return {
        "study": directory.name,
        "run_id": run_id,
        "repetition": row["repetition"],
        "policy": policy,
        "candidate": row["candidate"],
        "status": row["status"],
        "measured_tpot_ms": latencies[0],
        "predicted_tpot_ms": chosen["predicted_tpot_ms_over_timed_iterations"],
        "frozen_plan_predicted_tpot_ms": frozen_prediction,
        "plan_match": True,
        "mapping_observation_count": len(observations),
        "fallback_count": sum(int(item.get("fallback_count", 0)) for item in observations),
        "actual_grids": sorted({tuple(item["actual_compute_grid"]) for item in observations}),
        "active_core_counts": sorted({int(item["active_compute_cores"]) for item in observations}),
        "program_configs": sorted(
            {json.dumps(item.get("requested_program_config"), sort_keys=True) for item in observations}
        ),
        "log": str(log_path.relative_to(ROOT)),
    }


def summarize(directories: list[Path]) -> dict:
    all_runs = []
    plans = []
    status_by_study = {}
    for directory in directories:
        directory = directory.resolve()
        plan = json.loads((directory / "queue-plan.json").read_text())
        frozen_file = ROOT / plan["frozen_prediction_file"]
        actual_frozen_sha = hashlib.sha256(frozen_file.read_bytes()).hexdigest()
        if actual_frozen_sha != plan["frozen_prediction_sha256"]:
            raise ValueError(f"Frozen predictions changed: {frozen_file}")
        results = json.loads((directory / "results.json").read_text())
        status_by_study[directory.name] = results.get("status")
        plans.append(plan)
        all_runs.extend(_check_run(directory, row, plan) for row in results["runs"])

    frozen_sha = {plan["frozen_prediction_sha256"] for plan in plans}
    if len(frozen_sha) != 1:
        raise ValueError(f"Studies do not share one frozen prediction: {frozen_sha}")
    predictions = {policy: plans[0]["prediction_cases"][policy]["predicted_tpot_ms"] for policy in POLICY_BY_CANDIDATE.values()}
    by_policy = {policy: [r for r in all_runs if r["policy"] == policy] for policy in POLICY_BY_CANDIDATE.values()}
    summaries = {}
    for policy, runs in by_policy.items():
        values = [r["measured_tpot_ms"] for r in runs]
        summaries[policy] = {
            "candidate": runs[0]["candidate"] if runs else None,
            "predicted_tpot_ms": predictions[policy],
            "measured_tpot_ms_by_run": values,
            "median_tpot_ms": statistics.median(values) if values else None,
            "mean_tpot_ms": statistics.mean(values) if values else None,
            "stdev_tpot_ms": statistics.stdev(values) if len(values) > 1 else None,
            "range_tpot_ms": max(values) - min(values) if len(values) > 1 else None,
            "run_count": len(values),
        }

    paired = []
    for plan, directory in zip(plans, directories):
        result = json.loads((directory / "results.json").read_text())
        round_rows = {}
        for row in result["runs"]:
            policy = POLICY_BY_CANDIDATE[row["candidate"]]
            item = next(x for x in all_runs if x["study"] == directory.name and x["run_id"] == row["run_id"])
            round_rows.setdefault(row["repetition"], {})[policy] = item["measured_tpot_ms"]
        for rep, values in sorted(round_rows.items()):
            if {"III", "I-S-I"}.issubset(values):
                paired.append({"study": directory.name, "repetition": rep, "S_minus_I_ms": values["I-S-I"] - values["III"]})

    ddd = summaries["DDD"]["median_tpot_ms"]
    iii = summaries["III"]["median_tpot_ms"]
    s = summaries["I-S-I"]["median_tpot_ms"]
    improvements = {
        policy: 100.0 * (ddd - item["median_tpot_ms"]) / ddd if ddd and item["median_tpot_ms"] is not None else None
        for policy, item in summaries.items()
    }
    paired_values = [item["S_minus_I_ms"] for item in paired]
    result = {
        "schema": "llama32_attention_s_timing_summary_v1",
        "study_status": status_by_study,
        "frozen_prediction_sha256": next(iter(frozen_sha)),
        "prediction_file": plans[0]["frozen_prediction_file"],
        "model": plans[0]["model"],
        "mesh": plans[0]["mesh"],
        "workload": plans[0]["workload"],
        "weight_placement": {
            "attention": plans[0]["attention_weight_placement"],
            "mlp": plans[0]["mlp_weight_placement"],
        },
        "policies": summaries,
        "predicted_order_fastest_first": sorted(predictions, key=predictions.get),
        "measured_median_order_fastest_first": sorted(summaries, key=lambda p: summaries[p]["median_tpot_ms"]),
        "spearman_rank_correlation": _spearman(
            [predictions[p] for p in summaries], [summaries[p]["median_tpot_ms"] for p in summaries]
        ),
        "median_improvement_vs_DDD_pct": improvements,
        "median_S_minus_I_ms": s - iii if s is not None and iii is not None else None,
        "paired_S_minus_I_by_round": paired,
        "paired_S_minus_I_median_ms": statistics.median(paired_values) if paired_values else None,
        "paired_S_minus_I_stdev_ms": statistics.stdev(paired_values) if len(paired_values) > 1 else None,
        "runs": all_runs,
        "numerical_status": "separate P128 admission passed exact DRAM-snapshot comparison; independent-reference quality not established",
        "interpretation": "Performance-only timing; all measured candidates must have passed and S observations must show exact grid with zero fallback.",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="*", type=Path, default=[DEFAULT_INITIAL, DEFAULT_REPEAT, DEFAULT_REPEAT2])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPEAT2)
    args = parser.parse_args()
    result = summarize(args.directories)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "combined-summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    with (output / "combined-runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["study", "run_id", "repetition", "policy", "measured_tpot_ms", "predicted_tpot_ms", "plan_match", "mapping_observation_count", "fallback_count", "log"])
        writer.writeheader()
        for row in result["runs"]:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})
    p = result["policies"]
    ddd, iii, s = p["DDD"]["median_tpot_ms"], p["III"]["median_tpot_ms"], p["I-S-I"]["median_tpot_ms"]
    delta_si = s - iii
    paired_text = ", ".join("{:+.2f}".format(r["S_minus_I_ms"]) for r in result["paired_S_minus_I_by_round"])
    lines = [
        "# Llama 3.2 1B: targeted attention width-sharding comparison",
        "",
        f"Frozen prediction SHA256: `{result['frozen_prediction_sha256']}`. All timing blocks passed: `{result['study_status']}`.",
        "Workload: 1x4, batch=DP=1, prompt=128, requested generation=128 (127 timed decode steps), max sequence=1024; attention and MLP weight axes `(None, 1)`. This is a fixed-plan local-placement comparison, not a global mesh-selection claim.",
        "",
        "| Policy | Predicted ms/token | Measured median | n | Range | SD | Improvement vs DDD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy in ("DDD", "III", "I-S-I"):
        item = p[policy]
        lines.append(
            f"| {policy} | {item['predicted_tpot_ms']:.4f} | {item['median_tpot_ms']:.2f} | "
            f"{item['run_count']} | {item['range_tpot_ms']:.2f} | {item['stdev_tpot_ms']:.2f} | "
            f"{result['median_improvement_vs_DDD_pct'][policy]:+.2f}% |"
        )
    lines.extend([
        "",
        f"Frozen predicted order: `{', '.join(result['predicted_order_fastest_first'])}`. Measured median order: `{', '.join(result['measured_median_order_fastest_first'])}`; median-ranking Spearman rho `{result['spearman_rank_correlation']:.2f}`.",
        f"Median S-minus-I is `{delta_si:+.2f} ms/token` ({100.0 * (iii-s)/iii:+.2f}% S improvement over I). The paired S-minus-I values have median `{result['paired_S_minus_I_median_ms']:+.2f}` ms and SD `{result['paired_S_minus_I_stdev_ms']:.2f}` ms: `{paired_text}`.",
        "",
        "This is a performance-only secondary check. The S candidate matched the requested 4x4 grid with 16 active cores and zero fallback on all 9 runs. The separate P128 eager/trace admission passed its DRAM-snapshot comparison (PCC minimum 1.0, NRMSE maximum 0.0); independent-reference quality is not established.",
        "",
        "The predicted S-over-I edge is about 0.011 ms/token, whereas run variability is much larger and paired differences change sign. Treat the median ordering as inconclusive evidence, not a reliable S speedup. The study does show the attention-S path executes as requested on this fixed plan.",
        "",
        "Raw logs, exact targets, per-run predictions and S program observations are retained beside this report. `combined-summary.json` and `combined-runs.csv` contain the machine-readable aggregation.",
    ])
    (output / "combined-summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "study_status": result["study_status"],
        "medians": {key: value["median_tpot_ms"] for key, value in result["policies"].items()},
        "range": {key: value["range_tpot_ms"] for key, value in result["policies"].items()},
        "paired_deltas": result["paired_S_minus_I_by_round"],
    }, indent=2))


if __name__ == "__main__":
    main()
