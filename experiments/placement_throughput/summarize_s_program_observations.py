#!/usr/bin/env python3
"""Summarize actual S matmul mappings from the Qwen2.5-1.5B run artifacts.

This is a read-only analysis of saved decoder outputs. It does not initialize
TTNN or access hardware. The record distinguishes requested storage geometry,
the explicit TTNN compute program actually observed, fallback, and strict
numerical eligibility.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.tt_transformers.tt.auto_shard.attention_local_layout import select_attention_plan
from models.tt_transformers.tt.auto_shard.cost_model.local_analytical import (
    PREOPEN_L1_BYTES,
    PREOPEN_WORKER_GRID,
)
from models.tt_transformers.tt.auto_shard.mlp_local_layout import select_mlp_plan


STUDY = ROOT / "experiments/placement_throughput/block_hardware_results/qwen15-1x1-s-numerical-20261208"
RESULT = ROOT / "docs/data-placement/results/s-program-observation-audit-20261208.json"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _selected_plans():
    shape = (1, 1, 32, 1536)
    mlp = select_mlp_plan(
        shape,
        (1, 1, 1536, 8960),
        (1, 1, 8960, 1536),
        hardware_grid=PREOPEN_WORKER_GRID,
        budget=262144,
        capacity=PREOPEN_L1_BYTES,
    )
    attention = select_attention_plan(
        shape,
        (1, 1, 1536, 2048),
        (1, 1, 1536, 1536),
        hardware_grid=PREOPEN_WORKER_GRID,
        num_heads=12,
        num_kv_heads=2,
        head_dim=128,
        budget=262144,
        capacity=PREOPEN_L1_BYTES,
        qkv_sharded=False,
    )
    return {
        "mlp": {
            "grid": list(mlp.grid),
            "gate_block_w": mlp.gate_block_w,
            "down_block_w": mlp.down_block_w,
            "out_subblock_w": mlp.out_subblock_w,
        },
        "attention": {
            "grid": list(attention.grid),
            "qkv_block_w": attention.qkv_block_w,
            "output_block_w": attention.output_block_w,
            "out_subblock_w": attention.out_subblock_w,
            "qkv_sharded": False,
        },
    }


def main():
    manifest_path = STUDY / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    identity_paths = {
        role: ROOT / f"docs/data-placement/results/qwen15-1x1-s-{role}-measurement-identity-20261207.json"
        for role in ("mlp", "attention")
    }
    identity = {role: json.loads(path.read_text()) for role, path in identity_paths.items()}
    counts = Counter()
    result_files = sorted(STUDY.glob("runs/*/result.json"))
    for path in result_files:
        run = json.loads(path.read_text())
        for layer in run.get("layout_observations", []):
            for stage, observation in layer.get("program_observations", {}).items():
                config = observation.get("requested_program_config")
                key = (
                    stage,
                    tuple(observation.get("requested_grid", [])),
                    json.dumps(config, sort_keys=True),
                    observation.get("actual_mapping"),
                    tuple(observation.get("actual_compute_grid") or []),
                    observation.get("active_compute_cores"),
                    observation.get("fallback_count", 0),
                )
                counts[key] += 1

    groups = []
    for key, observations in sorted(counts.items()):
        stage, storage_grid, config_json, mapping, compute_grid, active, fallback = key
        groups.append({
            "stage": stage,
            "requested_storage_grid": list(storage_grid),
            "requested_program_config": json.loads(config_json),
            "actual_mapping": mapping,
            "actual_compute_grid": list(compute_grid),
            "active_compute_cores": active,
            "fallback_count_per_observation": fallback,
            "layer_observations": observations,
        })

    mlp_selected = _selected_plans()["mlp"]
    attention_selected = _selected_plans()["attention"]
    selected_program_match = {
        "mlp": all(
            any(
                row["stage"] == stage
                and row["requested_storage_grid"] == mlp_selected["grid"]
                and row["requested_program_config"]["in0_block_w"] == block
                and row["requested_program_config"]["out_subblock_w"] == mlp_selected["out_subblock_w"]
                and row["actual_compute_grid"] == mlp_selected["grid"]
                and row["actual_mapping"] == "explicit_program_config"
                and row["fallback_count_per_observation"] == 0
                for row in groups
            )
            for stage, block in (
                ("gate_or_up", mlp_selected["gate_block_w"]),
                ("down", mlp_selected["down_block_w"]),
            )
        ),
        "attention_output_projection": any(
            row["stage"] == "output_projection"
            and row["requested_storage_grid"] == attention_selected["grid"]
            and row["actual_compute_grid"] == attention_selected["grid"]
            and row["actual_mapping"] == "explicit_program_config"
            and row["fallback_count_per_observation"] == 0
            for row in groups
        ) and any(
            row["stage"] == "output_projection"
            and row["requested_storage_grid"] == attention_selected["grid"]
            and row["requested_program_config"]["in0_block_w"] == attention_selected["output_block_w"]
            for row in groups
        ),
    }
    runtime_root = Path("/opt/tt-metal")
    runtime_commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={runtime_root}", "rev-parse", "HEAD"],
        cwd=runtime_root,
        text=True,
    ).strip()

    result = {
        "schema": "s_program_observation_audit_v1",
        "purpose": "Read-only verification that S storage/core policies reached TTNN's explicit compute programs; this does not establish numerical eligibility.",
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "analysis_script_sha256": _sha256(Path(__file__)),
        "runtime_commit": runtime_commit,
        "model": "Qwen2.5-1.5B",
        "mesh": [1, 1],
        "study_artifact": str(STUDY.relative_to(ROOT)),
        "study_manifest_sha256": _sha256(manifest_path),
        "study_source_hashes": manifest["sources"],
        "result_file_count": len(result_files),
        "current_analytical_choices": _selected_plans(),
        "exact_selected_program_observed": selected_program_match,
        "numerical_admission": {
            role: {
                "strict_eligible": all(row["strict_numerical_eligible"] for row in doc["rows"].values()),
                "candidate_count": len(doc["rows"]),
                "diagnostic_execution_and_trace_passed": all(
                    row["diagnostic_execution_passed"] and row["diagnostic_trace_exact"]
                    for row in doc["rows"].values()
                ),
                "failure_reasons": sorted({row["strict_failure"] for row in doc["rows"].values()}),
            }
            for role, doc in identity.items()
        },
        "program_observations": groups,
        "interpretation": [
            "Recorded MLP S matmuls used explicit compute grids identical to their requested storage grids; all selected cores were active and no fallback was observed.",
            "Recorded attention S matmuls cover the output projection with an explicit grid. The recorded output block is compared to the current selector separately; matching grid alone does not mean matching program tuple.",
            "All MLP and attention candidates in this diagnostic study failed the unchanged strict numerical gate, so none of these timings qualify for eligible-plan ranking.",
        ],
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(RESULT)


if __name__ == "__main__":
    main()
