#!/usr/bin/env python3
"""Plot frozen and measured D/I/S latency deltas for the 27 single-chip policies.

Measured cells are admitted by the performance-only evaluator. Numerical status
remains recorded separately in the machine-readable evaluation JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


MODEL_ORDER = (
    "Qwen2.5-1.5B",
    "Qwen2.5-7B",
    "Llama-3.1-8B",
    "Llama-3.2-1B",
    "Phi-3.5-mini-instruct",
)
MODEL_LABELS = {
    "Qwen2.5-1.5B": "Qwen2.5 1.5B",
    "Qwen2.5-7B": "Qwen2.5 7B",
    "Llama-3.1-8B": "Llama 3.1 8B",
    "Llama-3.2-1B": "Llama 3.2 1B",
    "Phi-3.5-mini-instruct": "Phi-3.5 mini",
}
PROMPTS = (128, 2048)
OPTIONS = ("dram", "l1", "auto")
OPTION_LABELS = {"dram": "D", "l1": "I", "auto": "S"}
BASELINE = "r_dram__a_dram__m_dram"


def policy_names() -> list[str]:
    return [
        f"r_{r}__a_{a}__m_{m}"
        for r in OPTIONS
        for a in OPTIONS
        for m in OPTIONS
    ]


def policy_label(name: str) -> str:
    parts = name.split("__")
    return "".join(OPTION_LABELS[part.split("_")[1]] for part in parts)


def build_matrices(data: dict) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    names = policy_names()
    models = [m for m in MODEL_ORDER if m in data["models"]]
    row_keys = [f"{model} · P={prompt}" for model in models for prompt in PROMPTS]
    predicted = np.full((len(row_keys), len(names)), np.nan)
    measured = np.full_like(predicted, np.nan)
    numeric_pass = np.zeros_like(predicted, dtype=bool)
    for row_index, (model, prompt) in enumerate(
        (pair for model in models for pair in ((model, p) for p in PROMPTS))
    ):
        policies = data["models"][model]["workloads"].get(str(prompt), {})
        base = policies.get(BASELINE, {})
        base_pred = base.get("predicted_ms")
        base_measured = base.get("timing_median_ms") if base.get("performance_eligible") else None
        for column, name in enumerate(names):
            item = policies.get(name, {})
            pred = item.get("predicted_ms")
            if pred is not None and base_pred:
                predicted[row_index, column] = 100.0 * (1.0 - float(pred) / float(base_pred))
            value = item.get("timing_median_ms")
            if item.get("performance_eligible") and value is not None and base_measured:
                measured[row_index, column] = 100.0 * (1.0 - float(value) / float(base_measured))
            numeric_pass[row_index, column] = bool(item.get("numerical_strict_admission"))
    return row_keys, names, predicted, measured, numeric_pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json"),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("docs/data-placement/figures/unified-27way-five-model-20261208"),
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    row_keys, names, predicted, measured, _ = build_matrices(data)
    if not row_keys:
        raise SystemExit("No matching model/workload rows found")

    finite = np.concatenate((predicted[np.isfinite(predicted)], measured[np.isfinite(measured)]))
    if not finite.size:
        raise SystemExit("No finite predicted or measured cells found")
    extent = max(5.0, float(np.max(np.abs(finite))))
    norm = TwoSlopeNorm(vmin=-extent, vcenter=0.0, vmax=extent)
    plot_data = (predicted, measured)
    titles = ("Frozen analytical prediction", "Measured performance-only results")
    fig, axes = plt.subplots(2, 1, figsize=(18, 9.2), sharex=True, constrained_layout=True)
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#D8DDE3")

    for ax, values, title in zip(axes, plot_data, titles):
        image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, norm=norm)
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_yticks(np.arange(len(row_keys)), row_keys, fontsize=8.5)
        ax.set_xticks(np.arange(len(names)), [policy_label(name) for name in names], fontsize=7.4)
        ax.set_ylabel("Model and prompt length")
        ax.set_xticks(np.arange(-0.5, len(names), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(row_keys), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                value = values[row, col]
                label = "—" if not np.isfinite(value) else f"{value:+.0f}"
                ax.text(col, row, label, ha="center", va="center", fontsize=5.8, color="#20242A")

    axes[-1].set_xlabel("Residual / attention / MLP placement  (D = DRAM interleaved, I = L1 interleaved, S = L1 width-sharded)\n"
                        "Cell value: latency reduction relative to DDD (%)")
    fig.colorbar(image, ax=axes, shrink=0.82, label="Latency reduction vs DDD (%)")
    measured_coverage = int(np.isfinite(measured).sum())
    predicted_coverage = int(np.isfinite(predicted).sum())
    fig.suptitle(
        f"Five-model single-chip D/I/S evaluation — measured cells {measured_coverage}/{predicted_coverage}; "
        "performance eligibility is independent of strict numerical admission",
        fontsize=14,
        weight="bold",
    )
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        output = args.output_prefix.with_suffix(suffix)
        fig.savefig(output, dpi=240 if suffix == ".png" else None, bbox_inches="tight")
        print(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
