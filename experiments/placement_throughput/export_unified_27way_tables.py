#!/usr/bin/env python3
"""Export consolidated 270-row CSV and complete summary table for Experiment 1."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json"
OUT_CSV = ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.csv"
OUT_SUMMARY_CSV = ROOT / "docs/data-placement/results/unified-27way-single-chip-summary-20261208.csv"
OUT_SUMMARY_MD = ROOT / "docs/data-placement/results/unified-27way-single-chip-summary-20261208.md"

CODE_MAP = {"dram": "D", "l1": "I", "auto": "S"}


def dis_code(policy: str) -> str:
    return "".join(CODE_MAP[part.split("_", 1)[1]] for part in policy.split("__"))


def pct_regret(cand_ms: float | None, best_ms: float | None) -> float | None:
    if cand_ms is None or best_ms is None or best_ms <= 0:
        return None
    return (cand_ms - best_ms) / best_ms * 100.0


def fmt(val: float | None, digits: int = 3) -> str:
    return "" if val is None else f"{val:.{digits}f}"


def main() -> None:
    data = json.loads(JSON_PATH.read_text())
    summary_by_key = {(s["model"], int(s["prompt_length"])): s for s in data["summaries"]}

    # 1. Consolidated 270-row CSV
    all_rows = []
    for model_name, mdata in data["models"].items():
        for prompt_str, wdata in mdata["workloads"].items():
            prompt_len = int(prompt_str)
            for policy, row in sorted(wdata.items()):
                all_rows.append(
                    {
                        "model": model_name,
                        "prompt_length": prompt_len,
                        "generation_length": data["decode_tokens_requested"],
                        "timed_decode_tokens": data["timed_decode_tokens"],
                        "policy": policy,
                        "dis_code": dis_code(policy),
                        "structurally_feasible": row["structurally_feasible"],
                        "feasibility_reason": row["feasibility_reason"] or "",
                        "predicted_ms": row["predicted_ms"],
                        "predicted_best_rank": row["predicted_best_rank"],
                        "performance_eligible": row["performance_eligible"],
                        "eligible_reason": row["eligible_reason"] or "",
                        "execution_pass": row["execution_pass"],
                        "actual_mapping_match": row["actual_mapping_match"],
                        "timing_sample_count": row["timing_sample_count"],
                        "timing_median_ms": row["timing_median_ms"],
                        "timing_stdev_ms": row["timing_stdev_ms"],
                        "timing_cv": row["timing_cv"],
                        "timing_samples_ms": ";".join(f"{x:.4f}" for x in row["timing_samples_ms"]),
                        "numerical_strict_admission": row["numerical_strict_admission"],
                        "numerical_execution_status": row["numerical_execution_status"],
                        "measurement_source": row["measurement_source"] or "",
                    }
                )

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # 2. Complete per-workload summary table
    summary_rows = []
    md_lines = [
        "# Five-Model Single-Chip 27-Policy Evaluation — Consolidated Summary",
        "",
        f"Source evaluation JSON: `{JSON_PATH.relative_to(ROOT)}`  ",
        f"Frozen predictions: `{data['frozen_prediction_file']}` (`{data['frozen_prediction_sha256']}`)",
        "",
        "| Model | Prompt | Measured/27 | Num Pass/27 | Pred Best (ms) | Meas of Pred (reps, CV) | Fastest Meas (ms, Num) | Fastest Num Admitted (ms) | DDD Meas (ms, reps) | Regret vs Fastest | Regret vs Num Admitted | DDD Reduction | Spearman | Always-DDD Regret | Always-III Regret | Always-IDI Regret |",
        "|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for model_name, mdata in data["models"].items():
        for prompt_str, wdata in mdata["workloads"].items():
            prompt_len = int(prompt_str)
            s = summary_by_key[(model_name, prompt_len)]
            eligible = [r for r in wdata.values() if r["performance_eligible"] and r["timing_median_ms"] is not None]
            admitted = [r for r in eligible if r["numerical_strict_admission"]]

            fastest_all = min(eligible, key=lambda r: r["timing_median_ms"])
            fastest_num = min(admitted, key=lambda r: r["timing_median_ms"]) if admitted else None

            pred_row = wdata[s["predicted_winner"]]
            ddd_row = wdata["r_dram__a_dram__m_dram"]
            iii_row = wdata["r_l1__a_l1__m_l1"]
            idi_row = wdata["r_l1__a_dram__m_l1"]

            pred_ms = pred_row["timing_median_ms"]
            ddd_ms = ddd_row["timing_median_ms"]
            fast_ms = fastest_all["timing_median_ms"]
            fast_num_ms = fastest_num["timing_median_ms"] if fastest_num else None

            regret_fast = pct_regret(pred_ms, fast_ms)
            regret_num = pct_regret(pred_ms, fast_num_ms)
            ddd_red = (ddd_ms - pred_ms) / ddd_ms * 100.0 if (ddd_ms and pred_ms) else None

            always_ddd_reg = pct_regret(ddd_ms, fast_ms)
            always_iii_reg = pct_regret(iii_row["timing_median_ms"], fast_ms)
            always_idi_reg = pct_regret(idi_row["timing_median_ms"], fast_ms)

            rec = {
                "model": model_name,
                "prompt_length": prompt_len,
                "measured_count": len(eligible),
                "numerical_admitted_count": len(admitted),
                "predicted_best_policy": s["predicted_winner"],
                "predicted_best_dis": dis_code(s["predicted_winner"]),
                "predicted_best_pred_ms": pred_row["predicted_ms"],
                "selected_measured_ms": pred_ms,
                "selected_rep_count": pred_row["timing_sample_count"],
                "selected_cv": pred_row["timing_cv"],
                "selected_numerical_pass": pred_row["numerical_strict_admission"],
                "fastest_measured_policy": fastest_all["policy"],
                "fastest_measured_dis": dis_code(fastest_all["policy"]),
                "fastest_measured_ms": fast_ms,
                "fastest_measured_numerical_pass": fastest_all["numerical_strict_admission"],
                "fastest_num_admitted_policy": fastest_num["policy"] if fastest_num else "",
                "fastest_num_admitted_dis": dis_code(fastest_num["policy"]) if fastest_num else "",
                "fastest_num_admitted_ms": fast_num_ms,
                "ddd_measured_ms": ddd_ms,
                "ddd_rep_count": ddd_row["timing_sample_count"],
                "regret_vs_fastest_pct": regret_fast,
                "regret_vs_num_admitted_pct": regret_num,
                "ddd_reduction_pct": ddd_red,
                "spearman": s["spearman"],
                "always_ddd_regret_pct": always_ddd_reg,
                "always_iii_regret_pct": always_iii_reg,
                "always_idi_regret_pct": always_idi_reg,
            }
            summary_rows.append(rec)

            md_lines.append(
                f"| {model_name} | {prompt_len} | {len(eligible)}/27 | {len(admitted)}/27 | "
                f"`{dis_code(s['predicted_winner'])}` ({pred_row['predicted_ms']:.2f}) | "
                f"{pred_ms:.3f} ({pred_row['timing_sample_count']}, CV={pred_row['timing_cv']:.3f}) | "
                f"`{dis_code(fastest_all['policy'])}` ({fast_ms:.3f}, {'pass' if fastest_all['numerical_strict_admission'] else 'fail'}) | "
                f"`{dis_code(fastest_num['policy'])}` ({fast_num_ms:.3f}) | "
                f"{ddd_ms:.3f} ({ddd_row['timing_sample_count']}) | "
                f"{regret_fast:.2f}% | {regret_num:.2f}% | {ddd_red:.2f}% | {s['spearman']:.3f} | "
                f"{always_ddd_reg:.2f}% | {always_iii_reg:.2f}% | {always_idi_reg:.2f}% |"
            )

    mean_regret_fast = statistics.mean(r["regret_vs_fastest_pct"] for r in summary_rows)
    mean_regret_num = statistics.mean(r["regret_vs_num_admitted_pct"] for r in summary_rows)
    mean_ddd_red = statistics.mean(r["ddd_reduction_pct"] for r in summary_rows)
    mean_spearman = statistics.mean(r["spearman"] for r in summary_rows)
    mean_ddd_reg = statistics.mean(r["always_ddd_regret_pct"] for r in summary_rows)
    mean_iii_reg = statistics.mean(r["always_iii_regret_pct"] for r in summary_rows)
    mean_idi_reg = statistics.mean(r["always_idi_regret_pct"] for r in summary_rows)

    md_lines.append(
        f"| **Mean (10 workloads)** | - | **27/27** | - | - | - | - | - | - | "
        f"**{mean_regret_fast:.2f}%** | **{mean_regret_num:.2f}%** | **{mean_ddd_red:.2f}%** | **{mean_spearman:.3f}** | "
        f"**{mean_ddd_reg:.2f}%** | **{mean_iii_reg:.2f}%** | **{mean_idi_reg:.2f}%** |"
    )

    with OUT_SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    OUT_SUMMARY_MD.write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {len(all_rows)} rows -> {OUT_CSV}")
    print(f"Wrote {len(summary_rows)} summary rows -> {OUT_SUMMARY_CSV} and {OUT_SUMMARY_MD}")


if __name__ == "__main__":
    main()
