#!/usr/bin/env python3
"""Wrapper over block_placement_python.py that pins a joint (mesh, attn, mlp, local) plan."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput import block_placement_python, joint_plan_benchmark
from models.tt_transformers.tt.auto_shard.cost_model import joint_selection


def main() -> None:
    target_env = os.environ.get("JOINT_BENCHMARK_TARGET")
    if target_env:
        target = json.loads(Path(target_env).read_text())
        original_rank = joint_selection.rank_complete_plans

        def pinned_rank(*args, **kwargs):
            ranked = original_rank(*args, **kwargs)
            return joint_plan_benchmark.pin_ranked_plan(ranked, target)

        joint_selection.rank_complete_plans = pinned_rank
    block_placement_python.main()


if __name__ == "__main__":
    main()
