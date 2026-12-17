#!/usr/bin/env python3
"""Export the trace-packaging and native-counter findings as a standalone plot."""

import argparse
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(opts.results.read_text())
    case = lambda dim, hidden, candidate: next(
        r for r in data["cases"] if (r["dim"], r["hidden"], r["candidate"]) == (dim, hidden, candidate)
    )
    weak, fast = case(512, 2048, "sharded_8_b2"), case(512, 1024, "sharded_8_b2")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    ax = axes[0]
    single = [statistics.mean(c["control_us_per_mlp"]["50"]) for c in (weak, fast)]
    packed = [statistics.mean(c["matched_work_us_per_mlp"]["50"]) for c in (weak, fast)]
    for offset, values, label, color in (
        (-0.18, single, "50 one-MLP traces", "#277da8"),
        (0.18, packed, "5 ten-MLP traces", "#f29344"),
    ):
        bars = ax.bar([offset, 1 + offset], values, width=0.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks([0, 1], ["512 x 2048\nWeak case", "512 x 1024\nFast neighbor"])
    ax.set_ylabel("Wall time per MLP (microseconds)")
    ax.set_title("8-core sharded L1: 50 MLPs", fontsize=11)
    ax.set_ylim(0, max(single + packed) * 1.3)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    for row, label, color in ((weak, "512 x 2048", "#f29344"), (fast, "512 x 1024", "#277da8")):
        gaps = row["profiled_bursts"][0]["inter_replay_gaps_us"]
        ax.plot(range(1, len(gaps) + 1), gaps, ".-", markersize=3, linewidth=0.8, label=label, color=color)
    ax.set_xlabel("Replay boundary in a burst of 50")
    ax.set_ylabel("Device-observed gap (microseconds)")
    ax.set_title("Periodic gaps between replays", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[2]
    shapes = ((128, 4096), (256, 2048), (1024, 512))
    stages = [
        next(s for s in case(d, h, "dram")["profiled_stages"] if s["operation"] == "linear" and s["index"] == 3)
        for d, h in shapes
    ]
    bars = ax.bar(range(3), [s["median_kernel_us"] for s in stages], color="#58a080")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(
        range(3), [f'{d} x {h}\n{s["core_counts"][0]} cores' for (d, h), s in zip(shapes, stages)], fontsize=9
    )
    ax.set_ylabel("Down-projection kernel (microseconds)")
    ax.set_title("Equal weight bytes, different parallelism", fontsize=11)
    ax.set_ylim(0, max(s["median_kernel_us"] for s in stages) * 1.25)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle("MLP latency depends on geometry and trace replay boundaries", fontsize=14, y=0.99)
    fig.text(
        0.5,
        0.015,
        "Panel 1: unprofiled, two sessions. Panels 2–3: native device counters with profiling enabled.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    fig.savefig(opts.output, dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
