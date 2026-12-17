#!/usr/bin/env python3
"""Render the incrementally updated Llama 3.1 joint-search table."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/placement_throughput/results/llama31-joint-search-20261208"
CSV_PATH = OUT / "results.csv"
PRED = OUT / "frozen-predictions.json"
REPORT = ROOT / "docs/data-placement/results/llama31-joint-search-presentation-20261208.md"


def main():
    rows = list(csv.DictReader(CSV_PATH.open()))
    predictions = json.loads(PRED.read_text())
    ddd = min(rows, key=lambda x: float(x["predicted_ddd_ms"]))
    joint = min(rows, key=lambda x: float(x["predicted_best_ms"]))
    measured = []
    for row in rows:
        for field in ("measured_ddd_ms", "measured_selected_ms"):
            if row[field]:
                measured.append((float(row[field]), row, field))
    fastest = min(measured, key=lambda x: x[0]) if measured else None
    lines = [
        "# Llama 3.1 8B joint mesh and local-placement evaluation", "",
        f"Frozen prediction source commit: `{predictions['source_commit']}`. "
        f"Prediction manifest SHA256: `{__import__('hashlib').sha256(PRED.read_bytes()).hexdigest()}`. "
        "Predictions were generated before new hardware timings; no fitting was performed.", "",
        "Workload: batch 1, DP 1, prompt 128, requested generation 128 (127 timed decode iterations), "
        "trace enabled, max sequence 1024. The table covers all 27 feasible inter-chip weight-sharding pairs and "
        "compares DDD with the analytically selected local plan. Reused data is included only for exact workload, "
        "weight-axis, local-policy and timing matches. Numerical admission is separate from timing success.", "",
        "| Mesh | Attn axes | MLP axes | Predicted local | Pred DDD (ms/token) | Pred selected | Meas DDD | Meas selected | Improvement vs DDD | Numerical status | Source/status |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        d = float(r["measured_ddd_ms"]) if r["measured_ddd_ms"] else None
        s = float(r["measured_selected_ms"]) if r["measured_selected_ms"] else None
        improvement = f"{100*(d-s)/d:.2f}%" if d is not None and s is not None else "—"
        lines.append(
            f"| {r['mesh']} | `{r['attention_axes']}` | `{r['mlp_axes']}` | `{r['predicted_best_local']}` | "
            f"{r['predicted_ddd_ms']} | {r['predicted_best_ms']} | {d if d is not None else '—'} | "
            f"{s if s is not None else '—'} | {improvement} | {r['numerical_status']} | "
            f"{r['measurement_source'] or r['status']} |"
        )
    lines += [
        "", "## Global selections and measured coverage", "",
        f"- Original inter-chip AutoShard baseline plan (minimum predicted DDD): mesh `{ddd['mesh']}`, attention axes "
        f"`{ddd['attention_axes']}`, MLP axes `{ddd['mlp_axes']}`, predicted `{ddd['predicted_ddd_ms']} ms/token`.",
        f"- Joint predicted plan (minimum predicted local-adjusted cost): mesh `{joint['mesh']}`, attention axes "
        f"`{joint['attention_axes']}`, MLP axes `{joint['mlp_axes']}`, local `{joint['predicted_best_local']}`, "
        f"predicted `{joint['predicted_best_ms']} ms/token`.",
    ]
    if fastest:
        v, r, field = fastest
        lines.append(f"- Fastest measured tested configuration: `{r['mesh']}` / `{r['attention_axes']}` / `{r['mlp_axes']}` / "
                     f"`{r['predicted_best_local'] if field == 'measured_selected_ms' else 'DDD'}` at {v:.3f} ms/token "
                     "(not a global oracle).")
    else:
        lines.append("- Fastest measured tested configuration: pending hardware measurements.")
    lines.append("- A global plan change is not claimed until measured timing coverage supports the comparison.")
    lines += ["", "Repetition values and provenance are in the adjacent CSV; raw logs and targets are under "
              "`experiments/placement_throughput/results/llama31-joint-search-20261208/runs/`.", ""]
    REPORT.write_text("\n".join(lines))
    print(f"rendered {REPORT}")


if __name__ == "__main__":
    main()
