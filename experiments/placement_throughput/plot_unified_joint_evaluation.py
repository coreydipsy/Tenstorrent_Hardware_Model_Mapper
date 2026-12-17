#!/usr/bin/env python3
"""Plot the corrected six-model joint replay over the measured D/I subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STRATEGIES = (
    ("Original AutoShard (DRAM)", "Original DDD", "#6B7280"),
    ("Sequential (Original mesh -> Unified local)", "Sequential", "#2D7FB8"),
    ("Joint (Unified unfitted model)", "Joint", "#E07A2D"),
    ("Measured Oracle", "Best measured D/I", "#3A9D68"),
)
MODEL_LABELS = {
    "Qwen2.5-1.5B": "Qwen2.5\n1.5B",
    "Qwen2.5-7B": "Qwen2.5\n7B",
    "Llama-3.2-1B": "Llama 3.2\n1B",
    "Phi-3.5-mini-instruct": "Phi-3.5\nmini",
    "Llama-3.1-8B": "Llama 3.1\n8B",
    "Gemma-3-27B": "Gemma 3\n27B",
}
LOCAL_CODES = {
    "r_dram__a_dram__m_dram": "DDD",
    "r_dram__a_dram__m_l1": "DDI",
    "r_dram__a_l1__m_dram": "DID",
    "r_dram__a_l1__m_l1": "DII",
    "r_l1__a_dram__m_dram": "IDD",
    "r_l1__a_dram__m_l1": "IDI",
    "r_l1__a_l1__m_dram": "IID",
    "r_l1__a_l1__m_l1": "III",
}


def plan_label(row: dict) -> str:
    mesh = f"{row['mesh'][0]}×{row['mesh'][1]}"
    local = LOCAL_CODES.get(row["local"], row["local"])
    return f"{mesh} / {local}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/data-placement/results/unified-dis-evaluation-corrected-20261208.json"),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("docs/data-placement/figures/unified-joint-di-subset-20261208"),
    )
    args = parser.parse_args()
    result = json.loads(args.input.read_text())
    has_s_augmentation = bool(result.get("single_chip_s_augmentation"))
    strategies = list(STRATEGIES)
    if has_s_augmentation:
        strategies[-1] = ("Measured Oracle", "Best measured subset", "#3A9D68")
    models = list(result["multimesh_joint_models"])
    data = result["multimesh_joint_models"]

    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 10.5})
    fig = plt.figure(figsize=(12.8, 7.4), constrained_layout=False)
    gs = fig.add_gridspec(2, 1, height_ratios=(1.1, 1.0), hspace=0.36)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(models))
    width = 0.18

    for i, (name, label, color) in enumerate(strategies):
        vals = [data[m][name]["speedup_vs_original_pct"] for m in models]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color, zorder=3)
        for bar, value in zip(bars, vals):
            ax.annotate(
                f"{value:+.1f}%",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x, [MODEL_LABELS[m] for m in models])
    ax.set_ylabel("TPOT reduction vs original AutoShard (%)")
    ax.set_title("Measured latency change across six models")
    ax.grid(axis="y", color="#D9DEE5", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(ncols=4, loc="upper left", frameon=False, fontsize=9)
    ax.set_ylim(min(-1.0, ax.get_ylim()[0]), 43)

    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    columns = ["Original", "Sequential", "Joint", strategies[-1][1]]
    row_labels = [MODEL_LABELS[m].replace("\n", " ") for m in models]
    cell_text = []
    row_changed = []
    seq_name = STRATEGIES[1][0]
    joint_name = STRATEGIES[2][0]
    for model in models:
        plans = [plan_label(data[model][name]) for name, _, _ in strategies]
        cell_text.append(plans)
        row_changed.append(
            tuple(data[model][seq_name][key] for key in ("mesh", "attention", "mlp"))
            != tuple(data[model][joint_name][key] for key in ("mesh", "attention", "mlp"))
        )
    table = ax2.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=columns,
        cellLoc="center",
        rowLoc="center",
        colWidths=[0.19] * 4,
        bbox=[0.07, 0.08, 0.91, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#D6DAE0")
        if row == 0:
            cell.set_facecolor("#E9EEF4")
            cell.set_text_props(weight="bold", color="#253244")
        elif col == -1:
            cell.set_facecolor("#F3F5F7")
            cell.set_text_props(weight="bold")
        elif row > 0 and row_changed[row - 1] and col in (1, 2):
            cell.set_facecolor("#FFF0D8")
        else:
            cell.set_facecolor("white")
    ax2.set_title("Selected mesh and local placement (mesh / residual-attention-MLP)", pad=8)

    coverage = result["multimesh_joint_coverage"]
    measured = sum(v["measured_complete_plan_count"] for v in coverage.values())
    predicted = sum(v["predicted_complete_plan_count"] for v in coverage.values())
    augmentation = result.get("single_chip_s_augmentation")
    scope_note = (
        "D/I across the archived mesh set plus current exact-mapping S at 1×1; no multi-mesh S timings."
        if augmentation
        else "D/I policies only, no multi-mesh S timings."
    )
    oracle_note = (
        "Oracle is best measured plan in this subset, not an exhaustive global optimum."
        if augmentation
        else "Oracle is best measured D/I plan, not an exhaustive global optimum."
    )
    fig.text(
        0.5,
        0.015,
        f"Measured subset: {measured} of {predicted} predicted complete plans; {scope_note} {oracle_note}",
        ha="center",
        fontsize=8.5,
        color="#4B5563",
    )
    title_scope = "measured D/I + current 1×1 S subset" if has_s_augmentation else "measured D/I subset"
    fig.suptitle(f"Unified joint AutoShard selection: {title_scope}", fontsize=15, y=0.98)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.output_prefix.with_suffix(".png"))
    print(args.output_prefix.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
