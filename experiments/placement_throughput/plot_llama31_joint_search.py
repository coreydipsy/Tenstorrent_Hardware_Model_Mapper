#!/usr/bin/env python3
"""Generate publication-ready figure for Llama-3.1-8B 27-config joint evaluation."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "experiments/placement_throughput/results/llama31-joint-search-20261208/results.csv"
OUT_PDF = ROOT / "docs/data-placement/figures/llama31-joint-search-20261208.pdf"
OUT_PNG = ROOT / "docs/data-placement/figures/llama31-joint-search-20261208.png"


def short_policy(name: str) -> str:
    code_map = {"dram": "D", "l1": "I", "auto": "S"}
    return "".join(code_map.get(part.split("_", 1)[1], "?") for part in name.split("__"))


def fmt_axes(s: str) -> str:
    vals = json.loads(s)
    return "(" + ",".join("N" if v is None else str(v) for v in vals) + ")"


def main():
    rows = list(csv.DictReader(CSV_PATH.open()))
    # Sort by mesh order then measured_ddd_ms (or predicted)
    mesh_order = {"1x1": 0, "1x2": 1, "1x4": 2, "2x2": 3}
    rows.sort(key=lambda r: (mesh_order[r["mesh"]], float(r["measured_ddd_ms"])))

    labels = [f"{r['mesh']} {fmt_axes(r['attention_axes'])}/{fmt_axes(r['mlp_axes'])}" for r in rows]
    ddd_vals = [float(r["measured_ddd_ms"]) for r in rows]
    sel_vals = [float(r["measured_selected_ms"]) for r in rows]
    sel_codes = [short_policy(r["predicted_best_local"]) for r in rows]

    # Identify global selections
    best_ddd_idx = min(range(len(rows)), key=lambda i: float(rows[i]["predicted_ddd_ms"]))
    best_joint_idx = min(range(len(rows)), key=lambda i: float(rows[i]["predicted_best_ms"]))

    x = np.arange(len(rows))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14, 5.2), constrained_layout=True)
    bars_ddd = ax.bar(x - width / 2, ddd_vals, width, label="Baseline (DDD)", color="#94a3b8", edgecolor="#475569", linewidth=0.5)
    sel_colors = ["#0ea5e9" if "S" not in c else "#f97316" for c in sel_codes]
    bars_sel = ax.bar(x + width / 2, sel_vals, width, color=sel_colors, edgecolor="#1e293b", linewidth=0.5)

    # Custom legend entries for I-only vs S-containing selected local policies
    from matplotlib.patches import Patch
    legend_handles = [
        bars_ddd[0],
        Patch(facecolor="#0ea5e9", edgecolor="#1e293b", label="Selected Local (D/I)"),
        Patch(facecolor="#f97316", edgecolor="#1e293b", label="Selected Local (contains S)"),
    ]

    for i, (b, code, d, s) in enumerate(zip(bars_sel, sel_codes, ddd_vals, sel_vals)):
        ax.text(b.get_x() + b.get_width() / 2, s + 0.4, code, ha="center", va="bottom", fontsize=7, fontweight="bold")

    # Annotate Inter-chip AutoShard (DDD) and Sequential/Joint AutoShard
    ax.annotate(
        f"Inter-chip (DDD)\n{ddd_vals[best_ddd_idx]:.2f} ms",
        xy=(best_ddd_idx - width / 2, ddd_vals[best_ddd_idx]),
        xytext=(best_ddd_idx - 2.3, ddd_vals[best_ddd_idx] + 6.5),
        fontsize=8, fontweight="bold", color="#334155",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
    )
    ax.annotate(
        f"Seq & Joint AutoShard\n(1x4, IDI: {sel_vals[best_joint_idx]:.2f} ms, -3.30%)",
        xy=(best_joint_idx + width / 2, sel_vals[best_joint_idx]),
        xytext=(best_joint_idx + 0.4, sel_vals[best_joint_idx] + 9.5),
        fontsize=8, fontweight="bold", color="#0369a1",
        arrowprops=dict(arrowstyle="->", color="#0369a1", lw=1.2),
    )

    ax.set_ylabel("Measured Decode Latency (ms / token)", fontsize=10)
    ax.set_title("Llama-3.1-8B (B=1, P=128, G=128): Measured DDD vs. Selected Local Policy Across All 27 Feasible Inter-Chip Mappings", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylim(0, max(ddd_vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, fontsize=8.5)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=300)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()

