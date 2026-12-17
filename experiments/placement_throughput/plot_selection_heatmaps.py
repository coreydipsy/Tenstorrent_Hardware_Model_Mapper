#!/usr/bin/env python3
"""Create report-ready regret and baseline-speedup heatmaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument(
        "--study-key",
        default="studies",
        help="List key to plot (for example studies or measured_studies).",
    )
    p.add_argument("--regret-output", type=Path, required=True)
    p.add_argument("--speedup-output", type=Path, required=True)
    args = p.parse_args()
    import matplotlib.pyplot as plt
    import numpy as np

    rows = json.loads(args.table.read_text()).get(args.study_key, [])
    if not rows:
        raise SystemExit(f"no studies under {args.study_key!r} in table")
    labels = [f'{r["model"]}\n{r["mesh"]}' for r in rows]
    regret = np.array([100 * (r["selector_regret"] or 0) for r in rows])
    speedup = np.array([100 * (r["baseline_speedup"] or 0) for r in rows])
    for values, output, title, cmap in (
        (regret, args.regret_output, "Analytical selector regret", "YlOrRd"),
        (speedup, args.speedup_output, "Measured speedup over all-DRAM", "YlGn"),
    ):
        fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.2), 3.2))
        image = ax.imshow(values[None, :], cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set_yticks([0], ["percent"])
        for i, value in enumerate(values):
            ax.text(i, 0, f"{value:.2f}%", ha="center", va="center", fontsize=9)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.tight_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
