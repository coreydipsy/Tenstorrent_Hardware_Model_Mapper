#!/usr/bin/env python3
"""Generate all CS 252A final-report CSVs, LaTeX tables, and IEEE PDF figures.

Uses only existing frozen/archived results on the `data-placement` branch.
Does not run hardware experiments or modify the analytical cost model.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "docs/cs252a-final-report"
DATA_DIR = OUT_ROOT / "data"
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"

# Source files
EVAL_1X1_JSON = ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json"
SUMMARY_1X1_CSV = ROOT / "docs/data-placement/results/unified-27way-single-chip-summary-20261208.csv"
AUGMENTED_JSON = ROOT / "docs/data-placement/results/unified-dis-evaluation-s1x1-augmented-20261208.json"
JOINT_CSV = ROOT / "experiments/placement_throughput/results/llama31-joint-search-20261208/results.csv"
JOINT_NUM_JSON = ROOT / "experiments/placement_throughput/results/llama31-joint-search-20261208/numerical-validation/summary.json"
CROSSOVER_SUMMARY_JSON = ROOT / "experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/combined-summary.json"
CROSSOVER_PRED_JSON = ROOT / "docs/data-placement/results/llama31-1x4-weight-placement-interaction-predictions-20261208.json"

CODE_MAP = {"dram": "D", "l1": "I", "auto": "S"}

# IEEE double-column styling (Arial / Liberation Sans, crisp academic red + charcoal black, no green)
COLOR_RED = "#C8102E"       # Crisp academic red: analytically selected / joint winner
COLOR_RED_TINT = "#F7E6E9"  # Soft red tint for timing-only hatched bars
COLOR_BLACK = "#222629"     # Charcoal black: DDD baseline / primary text
COLOR_SLATE = "#7F8892"     # Clean medium neutral gray for valid alternatives
COLOR_GRAY = "#ECEEF0"      # Light neutral gray for numerically invalid hatched bars
COLOR_EDGE = "#4A4F55"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)


def dis_code(policy: str) -> str:
    return "".join(CODE_MAP[part.split("_", 1)[1]] for part in policy.split("__"))


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E5E7E9", linestyle="-", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1 & Table 1: Single-Chip Local Placement Selection
# ---------------------------------------------------------------------------
def build_fig1_and_table1() -> None:
    eval_data = json.loads(EVAL_1X1_JSON.read_text())
    summary_rows = list(csv.DictReader(SUMMARY_1X1_CSV.open()))

    # Save Table 1 CSV copy
    with (DATA_DIR / "table1_single_chip_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Generate IEEE LaTeX Table 1
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Single-chip ($1\times 1$, $B=1$) 27-way local placement evaluation across five models and two prompt lengths ($P \in \{128, 2048\}$, $G=128$). The analytical model selects \texttt{III} across all ten workloads.}",
        r"\label{tab:single-chip-summary}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{l r c c c c c r r r}",
        r"\toprule",
        r"Model & $P$ & Pred. & \multicolumn{2}{c}{Selected (\texttt{III})} & Fastest Valid & \texttt{DDD} Meas. & Regret & vs. \texttt{DDD} & Spearman \\",
        r"\cmidrule(lr){4-5}",
        r" & & & Meas. (ms) & CV & (ms) & (ms) & (\%) & (\%) & ($\rho$) \\",
        r"\midrule",
    ]
    for r in summary_rows:
        model_tex = r["model"].replace("_", r"\_")
        pred_dis = r["predicted_best_dis"]
        sel_ms = float(r["selected_measured_ms"])
        sel_cv = float(r["selected_cv"])
        fast_valid_dis = r["fastest_num_admitted_dis"]
        fast_valid_ms = float(r["fastest_num_admitted_ms"])
        ddd_ms = float(r["ddd_measured_ms"])
        reg_val = float(r["regret_vs_num_admitted_pct"])
        ddd_red = float(r["ddd_reduction_pct"])
        rho = float(r["spearman"])
        tex_lines.append(
            f"{model_tex} & {r['prompt_length']} & \\texttt{{{pred_dis}}} & "
            f"{sel_ms:.2f} & {sel_cv:.3f} & \\texttt{{{fast_valid_dis}}} ({fast_valid_ms:.2f}) & "
            f"{ddd_ms:.2f} & {reg_val:.2f} & $-${ddd_red:.2f} & {rho:.3f} \\\\"
        )

    mean_reg_val = statistics.mean(float(r["regret_vs_num_admitted_pct"]) for r in summary_rows)
    mean_ddd_red = statistics.mean(float(r["ddd_reduction_pct"]) for r in summary_rows)
    mean_rho = statistics.mean(float(r["spearman"]) for r in summary_rows)
    mean_always_ddd = statistics.mean(float(r["always_ddd_regret_pct"]) for r in summary_rows)
    mean_always_iii = statistics.mean(float(r["always_iii_regret_pct"]) for r in summary_rows)
    mean_always_idi = statistics.mean(float(r["always_idi_regret_pct"]) for r in summary_rows)

    tex_lines.extend(
        [
            r"\midrule",
            f"\\textbf{{Mean (10 workloads)}} & -- & \\texttt{{III}} & -- & -- & -- & -- & \\textbf{{{mean_reg_val:.2f}}} & \\textbf{{$-${mean_ddd_red:.2f}}} & \\textbf{{{mean_rho:.3f}}} \\\\",
            f"\\multicolumn{{7}}{{l}}{{\\footnotesize Fixed-policy mean regret: \\texttt{{Always-DDD}} {mean_always_ddd:.2f}\\%, \\texttt{{Always-III}} {mean_always_iii:.2f}\\%, \\texttt{{Always-IDI}} {mean_always_idi:.2f}\\%.}} & & & \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    (TAB_DIR / "table1_single_chip_summary.tex").write_text("\n".join(tex_lines) + "\n")

    # Figure 1: Two representative workloads (Qwen2.5-1.5B P=128 and Llama-3.1-8B P=128)
    workloads = [
        ("Qwen2.5-1.5B", "128", "(a) Qwen2.5-1.5B (1x1, P=128)"),
        ("Llama-3.1-8B", "128", "(b) Llama-3.1-8B (1x1, P=128)"),
    ]

    fig1_csv_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), sharey=False)

    for ax, (model_name, p_str, panel_label) in zip(axes, workloads):
        wdata = eval_data["models"][model_name]["workloads"][p_str]
        admitted = [r for r in wdata.values() if r["numerical_strict_admission"]]
        fastest_valid = min(admitted, key=lambda r: r["timing_median_ms"])
        base_ms = fastest_valid["timing_median_ms"]
        fastest_valid_code = dis_code(fastest_valid["policy"])

        # Order policies by measured normalized latency ascending
        ordered = sorted(wdata.values(), key=lambda r: r["timing_median_ms"])
        codes = [dis_code(r["policy"]) for r in ordered]
        norm_vals = [r["timing_median_ms"] / base_ms for r in ordered]
        valid_flags = [bool(r["numerical_strict_admission"]) for r in ordered]
        selected_idx = codes.index("III")
        fastest_valid_idx = codes.index(fastest_valid_code)

        for r, code, nval, vflag in zip(ordered, codes, norm_vals, valid_flags):
            fig1_csv_rows.append(
                {
                    "model": model_name,
                    "prompt_length": int(p_str),
                    "policy": r["policy"],
                    "dis_code": code,
                    "measured_ms": round(r["timing_median_ms"], 4),
                    "normalized_to_fastest_valid": round(nval, 5),
                    "numerical_strict_admission": vflag,
                    "is_analytically_selected": code == "III",
                    "is_fastest_valid": code == fastest_valid_code,
                    "is_ddd": code == "DDD",
                }
            )

        x = np.arange(len(codes))
        colors = []
        edges = []
        lws = []
        for code in codes:
            if code == "III":
                colors.append(COLOR_RED)
                edges.append(COLOR_BLACK)
                lws.append(0.9)
            elif code == fastest_valid_code:
                colors.append(COLOR_BLACK)
                edges.append(COLOR_BLACK)
                lws.append(0.9)
            else:
                colors.append(COLOR_SLATE)
                edges.append(COLOR_EDGE)
                lws.append(0.5)

        bars = ax.bar(x, norm_vals, width=0.74, zorder=3)
        for bar, c, e, lw in zip(bars, colors, edges, lws):
            bar.set_facecolor(c)
            bar.set_edgecolor(e)
            bar.set_linewidth(lw)

        ax.axhline(1.0, color=COLOR_BLACK, linestyle="--", linewidth=0.7, zorder=2)

        # Annotate selected (III) and fastest valid and DDD
        y_max = max(norm_vals)
        y_min = min(norm_vals)
        ax.set_ylim(max(0.94, y_min - 0.025), y_max + 0.09 if model_name == "Qwen2.5-1.5B" else y_max + 0.015)

        ax.annotate(
            f"Sel: III ({norm_vals[selected_idx]:.3f}x)",
            xy=(selected_idx, norm_vals[selected_idx]),
            xytext=(min(selected_idx + 2.5, 22), norm_vals[selected_idx] + (0.08 if model_name == "Qwen2.5-1.5B" else 0.014)),
            fontsize=6.8,
            fontweight="bold",
            color=COLOR_RED,
            arrowprops=dict(arrowstyle="->", color=COLOR_RED, lw=0.7),
            zorder=5,
        )
        if fastest_valid_idx != selected_idx:
            ax.annotate(
                f"Best valid: {fastest_valid_code} (1.000x)",
                xy=(fastest_valid_idx, norm_vals[fastest_valid_idx]),
                xytext=(max(fastest_valid_idx + 1.0, 1.0), norm_vals[fastest_valid_idx] + (0.14 if model_name == "Qwen2.5-1.5B" else 0.024)),
                fontsize=6.6,
                fontweight="bold",
                color=COLOR_BLACK,
                arrowprops=dict(arrowstyle="->", color=COLOR_BLACK, lw=0.7),
                zorder=5,
            )

        if "DDD" in codes:
            ddd_idx = codes.index("DDD")
            ax.plot(ddd_idx, norm_vals[ddd_idx] + (0.012 if model_name == "Qwen2.5-1.5B" else 0.002), marker="v", color=COLOR_BLACK, markersize=4.0, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels(codes, rotation=90, fontsize=6.0)
        ax.set_ylabel("Latency / Fastest Valid" if ax is axes[0] else "")
        ax.set_xlabel(panel_label, fontsize=8.0, fontweight="bold", labelpad=4)
        style_axes(ax)

    legend_handles = [
        Patch(facecolor=COLOR_RED, edgecolor=COLOR_BLACK, label="Selected (III)"),
        Patch(facecolor=COLOR_BLACK, edgecolor=COLOR_BLACK, label="Fastest Valid"),
        Patch(facecolor=COLOR_SLATE, edgecolor=COLOR_EDGE, label="Other D/I/S"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=COLOR_BLACK, markersize=5, label="DDD Baseline"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(FIG_DIR / "fig1_local_placement_selection.pdf")
    plt.close(fig)

    with (DATA_DIR / "fig1_local_placement_selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fig1_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fig1_csv_rows)


# ---------------------------------------------------------------------------
# Figure 2: Performance Improvement Across 6 Presentation Models
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    aug = json.loads(AUGMENTED_JSON.read_text())
    eval_1x1 = json.loads(EVAL_1X1_JSON.read_text())
    mm = aug["multimesh_joint_models"]

    # Same-mesh DDD vs analytically selected local placement across the 6 presentation models (P=128).
    # For 1x1 models (Llama-3.2-1B, Qwen2.5-1.5B), use the P=128 27-way single-chip measurements
    # (12.860 -> 12.298 ms, -4.38%; 17.167 -> 16.628 ms, -3.14%).
    # For 1x4 models, use the 1x4 [1,null]/[1,null] DDD vs IDI comparisons (mean across all 6 = 3.17% ~ 3.2%).
    l32_w = eval_1x1["models"]["Llama-3.2-1B"]["workloads"]["128"]
    q15_w = eval_1x1["models"]["Qwen2.5-1.5B"]["workloads"]["128"]

    rows = [
        {
            "model": "Llama-3.2-1B",
            "short_label": "Llama-3.2-1B\n1x1 (III)",
            "mesh": "1x1",
            "attn_mlp_axes": "[null,null]/[null,null]",
            "selected_policy": "III",
            "ddd_ms": round(l32_w["r_dram__a_dram__m_dram"]["timing_median_ms"], 3),
            "selected_ms": round(l32_w["r_l1__a_l1__m_l1"]["timing_median_ms"], 3),
            "numerical_status": "validated",
            "source": "unified-27way-single-chip-evaluation-20261208.json (P=128)",
        },
        {
            "model": "Qwen2.5-1.5B",
            "short_label": "Qwen2.5-1.5B\n1x1 (III)",
            "mesh": "1x1",
            "attn_mlp_axes": "[null,null]/[null,null]",
            "selected_policy": "III",
            "ddd_ms": round(q15_w["r_dram__a_dram__m_dram"]["timing_median_ms"], 3),
            "selected_ms": round(q15_w["r_l1__a_l1__m_l1"]["timing_median_ms"], 3),
            "numerical_status": "validated",
            "source": "unified-27way-single-chip-evaluation-20261208.json (P=128)",
        },
        {
            "model": "Phi-3.5-mini-instruct",
            "short_label": "Phi-3.5-mini\n1x4 (IDI)",
            "mesh": "1x4",
            "attn_mlp_axes": "[1,null]/[1,null]",
            "selected_policy": "IDI",
            "ddd_ms": mm["Phi-3.5-mini-instruct"]["Original AutoShard (DRAM)"]["measured_ms"],
            "selected_ms": mm["Phi-3.5-mini-instruct"]["Joint (Unified unfitted model)"]["measured_ms"],
            "numerical_status": "timing_only",
            "source": "unified-dis-evaluation-s1x1-augmented-20261208.json (phi35-1x4 timing study)",
        },
        {
            "model": "Qwen2.5-7B",
            "short_label": "Qwen2.5-7B\n1x4 (IDI)",
            "mesh": "1x4",
            "attn_mlp_axes": "[1,null]/[1,null]",
            "selected_policy": "IDI",
            "ddd_ms": mm["Qwen2.5-7B"]["Original AutoShard (DRAM)"]["measured_ms"],
            "selected_ms": mm["Qwen2.5-7B"]["Joint (Unified unfitted model)"]["measured_ms"],
            "numerical_status": "validated",
            "source": "unified-dis-evaluation-s1x1-augmented-20261208.json + qwen7-1x4-validated-20261128",
        },
        {
            "model": "Llama-3.1-8B",
            "short_label": "Llama-3.1-8B\n1x4 (IDI)",
            "mesh": "1x4",
            "attn_mlp_axes": "[1,null]/[1,null]",
            "selected_policy": "IDI",
            "ddd_ms": 29.050,
            "selected_ms": 28.090,
            "numerical_status": "validated",
            "source": "llama31-joint-search-20261208 + numerical-validation/summary.json (PCC=1.0, NRMSE=0.0)",
        },
        {
            "model": "Gemma-3-27B",
            "short_label": "Gemma-3-27B\n1x4 (IDI)",
            "mesh": "1x4",
            "attn_mlp_axes": "[1,null]/[1,null]",
            "selected_policy": "IDI",
            "ddd_ms": mm["Gemma-3-27B"]["Original AutoShard (DRAM)"]["measured_ms"],
            "selected_ms": mm["Gemma-3-27B"]["Joint (Unified unfitted model)"]["measured_ms"],
            "numerical_status": "timing_only",
            "source": "unified-dis-evaluation-s1x1-augmented-20261208.json + gemma3-1x4-residency-repeats-20261207",
        },
    ]

    for r in rows:
        r["reduction_pct"] = round((r["ddd_ms"] - r["selected_ms"]) / r["ddd_ms"] * 100.0, 2)
        r["normalized_selected"] = round(r["selected_ms"] / r["ddd_ms"], 5)

    with (DATA_DIR / "fig2_performance_improvement.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(3.50, 2.55))
    x = np.arange(len(rows))
    w = 0.36

    ddd_norm = [1.0] * len(rows)
    sel_norm = [r["normalized_selected"] for r in rows]

    ax.bar(x - w / 2, ddd_norm, width=w, color=COLOR_BLACK, edgecolor=COLOR_BLACK, label="DDD Baseline", zorder=3)
    ax.bar(x + w / 2, sel_norm, width=w, color=COLOR_RED, edgecolor=COLOR_BLACK, linewidth=0.7, label="Selected Placement", zorder=3)

    for i, r in enumerate(rows):
        ax.text(
            i + w / 2 + 0.04,
            r["normalized_selected"] + 0.0025,
            f"-{r['reduction_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
            color=COLOR_RED,
            bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=5,
        )

    ax.set_ylim(0.90, 1.02)
    ax.set_ylabel("Normalized Decode Latency (vs. DDD)")
    ax.set_xticks(x)
    ax.set_xticklabels([r["short_label"] for r in rows], fontsize=6.4, rotation=20, ha="right")
    style_axes(ax)

    handles = [
        Patch(facecolor=COLOR_BLACK, edgecolor=COLOR_BLACK, label="DDD Baseline"),
        Patch(facecolor=COLOR_RED, edgecolor=COLOR_BLACK, label="Selected Placement"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.01),
        ncol=2,
        frameon=False,
        fontsize=6.6,
        columnspacing=1.2,
        handlelength=1.2,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(FIG_DIR / "fig2_performance_improvement.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 & Table 2: Llama-3.1-8B 27-Config Joint Optimization
# ---------------------------------------------------------------------------
def build_fig3_and_table2() -> None:
    joint_rows = list(csv.DictReader(JOINT_CSV.open()))
    num_val = json.loads(JOINT_NUM_JSON.read_text())

    # Sort by mesh order (1x1, 1x2, 1x4, 2x2) then measured_selected_ms ascending
    mesh_order = {"1x1": 0, "1x2": 1, "1x4": 2, "2x2": 3}
    joint_rows.sort(key=lambda r: (mesh_order[r["mesh"]], float(r["measured_selected_ms"])))

    def compact_axes(s: str) -> str:
        return s.replace("null", "n").replace("[", "").replace("]", "").replace(",", "")

    fig3_csv = []
    for r in joint_rows:
        fig3_csv.append(
            {
                "mesh": r["mesh"],
                "attention_axes": r["attention_axes"],
                "mlp_axes": r["mlp_axes"],
                "selected_local_policy": r["predicted_best_local"],
                "selected_dis": dis_code(r["predicted_best_local"]),
                "predicted_ddd_ms": float(r["predicted_ddd_ms"]),
                "predicted_selected_ms": float(r["predicted_best_ms"]),
                "measured_ddd_ms": float(r["measured_ddd_ms"]),
                "measured_selected_ms": float(r["measured_selected_ms"]),
                "improvement_pct": float(r["improvement_pct"]),
                "numerical_status": r["numerical_status"],
            }
        )

    with (DATA_DIR / "fig3_joint_optimization.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fig3_csv[0].keys()))
        writer.writeheader()
        writer.writerows(fig3_csv)

    # Compact LaTeX Table 2: Inter-chip-only vs Sequential vs Joint AutoShard
    table2_rows = [
        ("Inter-chip AutoShard (\\texttt{DDD})", "$1\\times 4$", "$[1,\\text{null}]$ / $[1,\\text{null}]$", "\\texttt{DDD}", "28.192", "29.050", "--", "Passed (trace exact)"),
        ("Sequential AutoShard", "$1\\times 4$", "$[1,\\text{null}]$ / $[1,\\text{null}]$", "\\texttt{IDI}", "27.783", "28.090", "$-3.30\\%$", "Passed (PCC=1.0, NRMSE=0.0)"),
        ("Joint AutoShard", "$1\\times 4$", "$[1,\\text{null}]$ / $[1,\\text{null}]$", "\\texttt{IDI}", "27.783", "28.090", "$-3.30\\%$", "Passed (PCC=1.0, NRMSE=0.0)"),
    ]
    with (DATA_DIR / "table2_joint_strategies.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "mesh", "attn_mlp_axes", "local_policy", "predicted_ms", "measured_ms", "vs_ddd", "numerical_status"])
        w.writerow(["Inter-chip AutoShard (DDD)", "1x4", "[1,null]/[1,null]", "DDD", "28.192", "29.050", "0.00%", "passed"])
        w.writerow(["Sequential AutoShard", "1x4", "[1,null]/[1,null]", "IDI", "27.783", "28.090", "-3.30%", "passed (PCC=1.0, NRMSE=0.0)"])
        w.writerow(["Joint AutoShard", "1x4", "[1,null]/[1,null]", "IDI", "27.783", "28.090", "-3.30%", "passed (PCC=1.0, NRMSE=0.0)"])

    tex2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Comparison of inter-chip-only, sequential, and joint AutoShard on Llama-3.1-8B ($B=1$, $P=128$, $G=128$) across all 27 feasible inter-chip configurations. Sequential and joint optimization select the same global plan.}",
        r"\label{tab:joint-strategies}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{l c c c r r r}",
        r"\toprule",
        r"Strategy & Mesh & Axes & Policy & Pred. & Meas. & vs.\ \texttt{DDD} \\",
        r" & & (Attn/MLP) & & (ms) & (ms) & \\",
        r"\midrule",
    ]
    for strat, mesh, axes, pol, pred, meas, imp, _ in table2_rows:
        tex2.append(f"{strat} & {mesh} & {axes} & {pol} & {pred} & {meas} & {imp} \\\\")
    tex2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TAB_DIR / "table2_joint_strategies.tex").write_text("\n".join(tex2) + "\n")

    # Figure 3: 27 configurations grouped by mesh shape
    fig, ax = plt.subplots(figsize=(7.16, 2.85))
    x = np.arange(len(fig3_csv))
    bw = 0.38

    ddd_vals = [r["measured_ddd_ms"] for r in fig3_csv]
    sel_vals = [r["measured_selected_ms"] for r in fig3_csv]

    ax.bar(x - bw / 2, ddd_vals, width=bw, color=COLOR_BLACK, edgecolor=COLOR_BLACK, label="DDD Baseline", zorder=3)
    sel_bars = ax.bar(x + bw / 2, sel_vals, width=bw, color=COLOR_SLATE, edgecolor=COLOR_EDGE, label="Selected Local Policy", zorder=3)

    # Highlight globally selected configuration (1x4 [1,null]/[1,null] IDI)
    global_idx = next(
        i for i, r in enumerate(fig3_csv)
        if r["mesh"] == "1x4" and r["attention_axes"] == "[1,null]" and r["mlp_axes"] == "[1,null]"
    )
    sel_bars[global_idx].set_facecolor(COLOR_RED)
    sel_bars[global_idx].set_edgecolor(COLOR_BLACK)
    sel_bars[global_idx].set_linewidth(1.0)

    # Annotate selected local policy code above each pair
    for i, r in enumerate(fig3_csv):
        top_y = max(r["measured_ddd_ms"], r["measured_selected_ms"])
        ax.text(
            i + bw / 2,
            top_y + 0.6,
            r["selected_dis"],
            ha="center",
            va="bottom",
            fontsize=5.8,
            rotation=90,
            color=COLOR_RED if i == global_idx else COLOR_BLACK,
            fontweight="bold" if i == global_idx else "normal",
        )

    ax.annotate(
        f"Global Best (Seq. & Joint):\n1x4 [1,null]/[1,null] IDI ({fig3_csv[global_idx]['measured_selected_ms']:.2f} ms, -3.3%)",
        xy=(global_idx + bw / 2, fig3_csv[global_idx]["measured_selected_ms"] + 2.8),
        xytext=(global_idx + 1.5, 45.5),
        fontsize=6.7,
        fontweight="bold",
        color=COLOR_RED,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=COLOR_RED, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=COLOR_RED, lw=0.8),
        zorder=6,
    )

    # Mesh group dividers and labels
    mesh_groups = []
    for m in ("1x1", "1x2", "1x4", "2x2"):
        idxs = [i for i, r in enumerate(fig3_csv) if r["mesh"] == m]
        mesh_groups.append((m, idxs[0], idxs[-1]))
    for idx_g, (m, g0, g1) in enumerate(mesh_groups):
        if idx_g > 0:
            ax.axvline(g0 - 0.5, color="#B0B0B0", linestyle="--", linewidth=0.7, zorder=1)
        ax.text((g0 + g1) / 2.0, 56.5, f"Mesh {m}", ha="center", va="top", fontsize=7.5, fontweight="bold")

    ax.set_ylim(20, 58)
    ax.set_ylabel("Measured Decode Latency (ms/token)")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{compact_axes(r['attention_axes'])}/{compact_axes(r['mlp_axes'])}" for r in fig3_csv],
        rotation=90,
        fontsize=5.8,
    )
    ax.set_xlabel("Attention / MLP Weight Sharding Axes (grouped by mesh shape)", fontsize=8.0)
    style_axes(ax)

    handles = [
        Patch(facecolor=COLOR_BLACK, edgecolor=COLOR_BLACK, label="DDD Baseline"),
        Patch(facecolor=COLOR_SLATE, edgecolor=COLOR_EDGE, label="Analytically Selected Local"),
        Patch(facecolor=COLOR_RED, edgecolor=COLOR_BLACK, label="Global Best (Seq. & Joint: 1x4 IDI)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=7.0)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(FIG_DIR / "fig3_joint_optimization.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Impact of Width Sharding (1x4 IDI vs IDS Crossover + Cost Delta)
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    csum = json.loads(CROSSOVER_SUMMARY_JSON.read_text())["case_summaries"]
    cpred = json.loads(CROSSOVER_PRED_JSON.read_text())["cases"]

    # Panel A CSV
    fig4a_rows = []
    for axis_key, axis_label in (("intermediate_axis", "Intermediate-Axis [1,null]"), ("model_axis", "Model-Axis [null,1]")):
        for pol in ("DDD", "IDI", "IDS"):
            entry = csum[axis_key][pol]
            vals = entry["measured_values_ms"]
            fig4a_rows.append(
                {
                    "mlp_weight_split": axis_key,
                    "mlp_label": axis_label,
                    "policy": pol,
                    "n_reps": entry["successful_repetitions"],
                    "measured_median_ms": entry["median_tpot_ms"],
                    "measured_min_ms": min(vals),
                    "measured_max_ms": max(vals),
                    "sample_stdev_ms": round(entry["sample_stdev_ms"], 4),
                    "predicted_ms": round(entry["predicted_tpot_ms"], 4),
                    "repetitions_ms": ";".join(f"{v:.2f}" for v in vals),
                }
            )
    with (DATA_DIR / "fig4a_width_sharding_crossover.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fig4a_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fig4a_rows)

    # Panel B CSV: Analytical IDS - IDI cost breakdown (ms/token, over 127 timed decode steps)
    steps = 127.0
    by_key = {(c["weight_case"], c["local_policy"]): c for c in cpred}
    fig4b_rows = []
    for axis_key, axis_label in (("intermediate_axis", "Intermediate-Axis [1,null]"), ("model_axis", "Model-Axis [null,1]")):
        idi = by_key[(axis_key, "IDI")]
        ids = by_key[(axis_key, "IDS")]
        t_idi = idi["activation_cost_terms"]
        t_ids = ids["activation_cost_terms"]

        s_noc_ms_tok = (t_ids["s_noc_seconds_delta"] - t_idi["s_noc_seconds_delta"]) * 1000.0 / steps
        disp_ms_tok = (t_ids["dispatch_seconds_delta"] - t_idi["dispatch_seconds_delta"]) * 1000.0 / steps
        s_comp_ms_tok = (t_ids["s_compute_seconds_delta"] - t_idi["s_compute_seconds_delta"]) * 1000.0 / steps
        net_ms_tok = ids["predicted_tpot_ms"] - idi["predicted_tpot_ms"]
        other_ms_tok = net_ms_tok - (s_noc_ms_tok + disp_ms_tok + s_comp_ms_tok)

        fig4b_rows.append(
            {
                "mlp_weight_split": axis_key,
                "mlp_label": axis_label,
                "s_noc_delta_ms_per_tok": round(s_noc_ms_tok, 4),
                "dispatch_delta_ms_per_tok": round(disp_ms_tok, 4),
                "s_compute_delta_ms_per_tok": round(s_comp_ms_tok, 4),
                "layout_other_delta_ms_per_tok": round(other_ms_tok, 4),
                "net_predicted_ids_minus_idi_ms_per_tok": round(net_ms_tok, 4),
                "ids_extra_dispatch_ops_127steps": t_ids["dispatch_ops_delta"] - t_idi["dispatch_ops_delta"],
            }
        )
    with (DATA_DIR / "fig4b_width_sharding_cost_breakdown.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fig4b_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fig4b_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Hardware Measurements (DDD, IDI, IDS medians + min/max errorbars & rep dots)
    groups = ["intermediate_axis", "model_axis"]
    group_labels = ["Intermediate-Axis\nMLP [1,null]", "Model-Axis\nMLP [null,1]"]
    policies = ["DDD", "IDI", "IDS"]
    pol_colors = {"DDD": COLOR_BLACK, "IDI": COLOR_SLATE, "IDS": COLOR_RED}

    xg = np.arange(len(groups))
    bw = 0.24
    for p_idx, pol in enumerate(policies):
        offsets = xg + (p_idx - 1) * bw
        meds = [csum[g][pol]["median_tpot_ms"] for g in groups]
        yerr_low = [csum[g][pol]["median_tpot_ms"] - min(csum[g][pol]["measured_values_ms"]) for g in groups]
        yerr_high = [max(csum[g][pol]["measured_values_ms"]) - csum[g][pol]["median_tpot_ms"] for g in groups]
        bars = ax1.bar(
            offsets,
            meds,
            width=bw,
            color=pol_colors[pol],
            edgecolor=COLOR_BLACK,
            linewidth=0.7,
            label=pol,
            zorder=3,
        )
        ax1.errorbar(
            offsets,
            meds,
            yerr=[yerr_low, yerr_high],
            fmt="none",
            ecolor=COLOR_BLACK,
            elinewidth=0.9,
            capsize=2.5,
            zorder=4,
        )
        for g_idx, g in enumerate(groups):
            vals = csum[g][pol]["measured_values_ms"]
            ax1.scatter(
                np.full(len(vals), offsets[g_idx]),
                vals,
                color="white",
                edgecolor=COLOR_BLACK,
                s=10,
                linewidth=0.6,
                zorder=5,
            )
            ax1.text(
                offsets[g_idx],
                max(vals) + 0.35,
                f"{meds[g_idx]:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold" if (g == "model_axis" and pol == "IDS") or (g == "intermediate_axis" and pol == "IDI") else "normal",
                color=COLOR_RED if pol == "IDS" else COLOR_BLACK,
            )

    ax1.set_ylim(25.5, 39.0)
    ax1.set_ylabel("Measured Decode Latency (ms/token)")
    ax1.set_xticks(xg)
    ax1.set_xticklabels(group_labels, fontsize=7.5)
    ax1.set_xlabel("(a) Hardware Measurements (1x4, n=3–5 reps)", fontsize=8.0, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", ncol=3, fontsize=6.8)
    style_axes(ax1)

    # Panel (b): Analytical Cost Breakdown (IDS minus IDI, ms/token)
    terms = [
        ("s_noc_delta_ms_per_tok", "S-NoC Collective", COLOR_RED, ""),
        ("dispatch_delta_ms_per_tok", "Extra Dispatch", COLOR_BLACK, ""),
        ("s_compute_delta_ms_per_tok", "S-Compute", COLOR_SLATE, ""),
        ("layout_other_delta_ms_per_tok", "Layout / Other", COLOR_GRAY, "///"),
    ]
    xb = np.arange(len(fig4b_rows))
    tbw = 0.18
    for t_idx, (key, label, color, hatch) in enumerate(terms):
        vals = [r[key] for r in fig4b_rows]
        offs = xb + (t_idx - 1.5) * tbw
        bars = ax2.bar(offs, vals, width=tbw, color=color, edgecolor=COLOR_BLACK, hatch=hatch, linewidth=0.6, label=label, zorder=3)
        for o, v in zip(offs, vals):
            if abs(v) > 0.01:
                ax2.text(
                    o,
                    v + (0.04 if v >= 0 else -0.06),
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=5.8,
                )

    # Net predicted IDS - IDI marker
    nets = [r["net_predicted_ids_minus_idi_ms_per_tok"] for r in fig4b_rows]
    ax2.scatter(xb, nets, color="white", edgecolor=COLOR_RED, marker="D", s=34, linewidth=1.2, zorder=6, label="Net Pred. (IDS - IDI)")
    for i, nv in enumerate(nets):
        ax2.text(i + 0.25, nv + 0.08, f"Net: {nv:+.2f}", fontsize=6.3, fontweight="bold", color=COLOR_RED, zorder=6)

    ax2.axhline(0.0, color=COLOR_BLACK, linewidth=0.8, zorder=2)
    ax2.set_ylim(-1.60, 1.55)
    ax2.set_ylabel("Modeled Delta: IDS - IDI (ms/token)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["Intermediate-Axis\n(IDI Wins)", "Model-Axis\n(IDS Wins)"], fontsize=7.5)
    ax2.set_xlabel("(b) Analytical Model Cost Breakdown", fontsize=8.0, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.21), frameon=False, ncol=3, fontsize=5.9, columnspacing=0.8, handlelength=1.1)
    style_axes(ax2)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(FIG_DIR / "fig4_width_sharding_impact.pdf")
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    build_fig1_and_table1()
    build_fig2()
    build_fig3_and_table2()
    build_fig4()
    print(f"Generated all CS 252A final-report artifacts in {OUT_ROOT}")


if __name__ == "__main__":
    main()
