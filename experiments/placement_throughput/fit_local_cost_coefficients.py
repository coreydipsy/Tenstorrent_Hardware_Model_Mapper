#!/usr/bin/env python3
"""Fit local operator residuals from a matched, multi-cell calibration matrix.

This utility never emits a runtime-eligible profile. Its output remains
``validated: false`` until a separately frozen held-out evaluation promotes a
profile under the project validation policy.

Input schema::

    {
      "schema": "local_cost_calibration_matrix_v1",
      "blocks": [{
        "model": "Qwen2.5-1.5B", "mesh": [1, 4], "prompt_tokens": 256,
        "layers": 28, "timed_steps": 127, "dim": 1536, "qkv_size": 4608,
        "tpot_ms": {
          "r_dram__a_dram__m_dram": [16.4, 16.5, 16.6],
          "r_dram__a_l1__m_dram": [16.5, 16.6, 16.5],
          "r_dram__a_l1_qkv_l1__m_dram": [16.7, 16.8, 16.6]
        }
      }]
    }

The fit estimates aggregate attention-kernel/launch residual per layer-step
and direct-QKV-kernel residual per FLOP after subtracting the frozen DRAM-byte
prior. It does not attempt to infer L1/NoC bandwidth because this candidate
matrix contains only interleaved local layouts. Diagnostic kernel profiling is
needed to split operator time from launch/synchronization time.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from models.tt_transformers.tt.auto_shard.cost_model import block_execution, local_analytical


CALIBRATION_SCHEMA = "local_cost_calibration_matrix_v1"
REQUIRED_CANDIDATES = (
    "r_dram__a_dram__m_dram",
    "r_dram__a_l1__m_dram",
    "r_dram__a_l1_qkv_l1__m_dram",
)
REQUIRED_PROMPTS = frozenset((256, 768))


def fit_matrix(data):
    if data.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(f"Expected input schema {CALIBRATION_SCHEMA}")
    blocks = data.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Calibration matrix must contain blocks")

    cell_prompts = {}
    seen_blocks = set()
    models, meshes = set(), set()
    rows, targets = [], []
    for block in blocks:
        model = block.get("model")
        mesh = block.get("mesh")
        prompt = block.get("prompt_tokens")
        if not isinstance(model, str) or not isinstance(mesh, list) or len(mesh) != 2:
            raise ValueError("Each calibration block needs model and 2D mesh identity")
        if prompt not in REQUIRED_PROMPTS:
            raise ValueError(f"Calibration prompt {prompt} is not in required set {sorted(REQUIRED_PROMPTS)}")
        models.add(model)
        meshes.add(tuple(mesh))
        cell_prompts.setdefault((model, tuple(mesh)), set()).add(prompt)
        block_key = (model, tuple(mesh), prompt)
        if block_key in seen_blocks:
            raise ValueError(f"Duplicate calibration block {block_key}")
        seen_blocks.add(block_key)

        measurements = block.get("tpot_ms", {})
        if any(name not in measurements for name in REQUIRED_CANDIDATES):
            raise ValueError("Every block must measure DRAM, staged-L1, and direct-L1 QKV")
        series = [measurements[name] for name in REQUIRED_CANDIDATES]
        if any(not isinstance(values, list) or len(values) < 3 for values in series):
            raise ValueError("Each candidate needs at least three matched repetitions")
        if len({len(values) for values in series}) != 1:
            raise ValueError("Candidate repetitions must be paired and have equal counts")
        if any(not np.isfinite(value) or value <= 0 for values in series for value in values):
            raise ValueError("Measured TPOT values must be finite and positive")

        layers = block.get("layers")
        steps = block.get("timed_steps")
        dim = block.get("dim")
        qkv_size = block.get("qkv_size")
        if any(type(value) is not int or value <= 0 for value in (layers, steps, dim, qkv_size)):
            raise ValueError("layers, timed_steps, dim, and qkv_size must be positive integers")
        baseline_values = series[0]
        layer_steps = layers * steps
        for candidate_name in REQUIRED_CANDIDATES[1:]:
            candidate_values = measurements[candidate_name]
            candidate = block_execution.registry()[candidate_name]
            frozen_transfer = local_analytical.estimate_cost_terms(
                candidate, dim, layers, steps, qkv_size=qkv_size
            ).total_seconds
            paired_delta_ms = float(np.median([
                candidate_values[index] - baseline_values[index]
                for index in range(len(baseline_values))
            ]))
            measured_delta_seconds = paired_delta_ms / 1000.0 * steps
            residual_seconds = measured_delta_seconds - frozen_transfer
            terms = local_analytical.estimate_cost_terms(
                candidate, dim, layers, steps, qkv_size=qkv_size
            )
            rows.append((
                layer_steps if candidate.policy.attention == "l1" else 0,
                terms.qkv_flops,
            ))
            targets.append(residual_seconds)

    if len(models) < 2 or len(meshes) < 2:
        raise ValueError("Fitting requires at least two models and two mesh shapes")
    incomplete = {cell: sorted(REQUIRED_PROMPTS - prompts) for cell, prompts in cell_prompts.items()
                  if prompts != REQUIRED_PROMPTS}
    if incomplete:
        raise ValueError(f"Each model/mesh cell must include prompt lengths 256 and 768: {incomplete}")
    if len(cell_prompts) < 4:
        raise ValueError("Fitting requires at least four distinct model/mesh cells")

    matrix = np.asarray(rows, dtype=np.float64)
    response = np.asarray(targets, dtype=np.float64)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank != matrix.shape[1]:
        raise ValueError(f"Calibration features are not identifiable (rank {rank}/{matrix.shape[1]})")
    fitted, residuals, _, _ = np.linalg.lstsq(matrix, response, rcond=None)
    predicted = matrix @ fitted
    rmse = float(np.sqrt(np.mean(np.square(response - predicted))))

    source_sha = hashlib.sha256(Path(local_analytical.__file__).read_bytes()).hexdigest()
    from models.tt_transformers.tt.auto_shard.cost_model.mlp_execution import runtime_identity

    runtime_sha, arch = runtime_identity()
    profile = {
        "schema": "local_placement_cost_v1",
        "validated": False,
        "validation_status": "requires_frozen_held_out_evaluation",
        "identity": {
            "models": sorted(models),
            "mesh_shapes": [list(mesh) for mesh in sorted(meshes)],
            "local_model_source_sha256": source_sha,
            "execution_sources": block_execution.execution_sources(),
            "runtime_sha256": runtime_sha,
            "arch": arch,
        },
        "coefficients": {
            **local_analytical.DEFAULT_COST_COEFFICIENTS,
            "attention_l1_kernel_seconds_per_layer_step": float(fitted[0]),
            "direct_qkv_kernel_seconds_per_flop": float(fitted[1]),
        },
        "fit": {
            "calibration_schema": CALIBRATION_SCHEMA,
            "calibration_blocks": len(blocks),
            "paired_delta_observations": int(matrix.shape[0]),
            "feature_rank": rank,
            "fit_rmse_seconds_per_timed_decode_step": rmse / max(
                max(block["timed_steps"] for block in blocks), 1
            ),
            "residuals_sum_squares": float(residuals[0]) if len(residuals) else 0.0,
            "terms_not_identified": [
                "local_bytes_per_second: no core-sharded candidate in this calibration matrix",
                "launch/sync separate from kernel time: requires diagnostic operator timing",
            ],
        },
    }
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    profile = fit_matrix(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "validated": False, "fit": profile["fit"]}, indent=2))


if __name__ == "__main__":
    main()
