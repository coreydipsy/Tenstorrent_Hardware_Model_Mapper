#!/usr/bin/env python3
"""Plot measured placement latency from build_final_evaluation.py output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    data = json.loads(args.dataset.read_text())
    studies = [s for s in data["performance_studies"] if s["median_decode_ms"]]
    if not studies:
        raise SystemExit("dataset contains no measured performance studies")
    labels = [
        s["study"].get("model", "unknown")
        if isinstance(s["study"], dict)
        else str(s["study"])
        for s in studies
    ]
    values = [min(s["median_decode_ms"].values()) for s in studies]
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.4), 4.5))
    ax.bar(range(len(labels)), values, color="#4472c4")
    ax.set_ylabel("Best measured decode time (ms)")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_title("Best measured local-placement candidate by study")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
