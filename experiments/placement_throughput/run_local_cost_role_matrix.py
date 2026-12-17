#!/usr/bin/env python3
"""Collect paired residual/MLP L1 costs, then fit unvalidated shared terms.

The existing attention profile stays frozen. This study measures four role
combinations on Qwen2.5-1.5B and 7B at 1x4, using the existing 256/768 prompt
groups. Fit output is diagnostic only and is never enabled in runtime.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput import run_local_cost_accuracy_pilot as pilot
from experiments.placement_throughput import run_local_cost_matrix as matrix
from experiments.placement_throughput.run_local_cost_accuracy_pilot import save


PROMPTS = (256, 768)
CELLS = (matrix.CELLS[0], matrix.CELLS[2])
CANDIDATES = (
    "r_dram__a_dram__m_dram",
    "r_l1__a_dram__m_dram",
    "r_dram__a_dram__m_l1",
    "r_l1__a_dram__m_l1",
)
PROFILE = ROOT / "experiments/placement_throughput/local_cost_profiles/qwen-v1/profile.json"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sources():
    paths = (*matrix.SOURCE_FILES, "experiments/placement_throughput/run_local_cost_role_matrix.py")
    return {path: _sha(ROOT / path) for path in paths}


def _configure(profile):
    matrix.CELLS = CELLS
    matrix.CANDIDATES = CANDIDATES
    pilot.CANDIDATES = CANDIDATES
    original = matrix._make_env

    def make_env(*args, **kwargs):
        env = original(*args, **kwargs)
        env["AUTO_SHARD_LOCAL_COST_PROFILE"] = str(profile)
        return env

    matrix._make_env = make_env


def _manifest(directory, profile, repetitions, seed):
    prompts = {}
    for cell in CELLS:
        slug = matrix._slug(cell)
        target_dir = directory / "prompts" / slug
        target_dir.mkdir(parents=True, exist_ok=True)
        for length in PROMPTS:
            source = matrix.PROMPT_SOURCES[cell["model"]] / f"{length}.json"
            target = target_dir / f"{length}.json"
            if not source.is_file():
                raise FileNotFoundError(source)
            target.write_bytes(source.read_bytes())
            prompts[f"{slug}-{length}"] = _sha(target)
    return {
        "schema": "local_cost_role_matrix_v1",
        "cells": list(CELLS), "prompt_lengths": list(PROMPTS),
        "prompt_sha256": prompts, "candidates": list(CANDIDATES),
        "repetitions": repetitions, "seed": seed,
        "profile": str(profile), "profile_sha256": _sha(profile),
        "source_identity": _sources(), "no_refit_of_attention_profile": True,
        "runtime_scope": {"batch": 1, "dp": 1, "generated_iterations": 128,
                          "host_sampling": True, "trace": True},
    }


def _fit(directory, repetitions):
    import numpy as np
    from models.tt_transformers.tt.params import BYTES

    rows, target = [], []
    observations = []
    for cell in CELLS:
        slug = matrix._slug(cell)
        for prompt in PROMPTS:
            block = directory / "runs" / slug / str(prompt)
            data = json.loads((block / "results.json").read_text())["runs"]
            by_key = {(row["repetition"], row["candidate"]): row for row in data}
            baseline_name = CANDIDATES[0]
            for candidate in CANDIDATES[1:]:
                paired = [
                    by_key[(rep, candidate)]["tpot_ms"] - by_key[(rep, baseline_name)]["tpot_ms"]
                    for rep in range(1, repetitions + 1)
                ]
                measured_delta_ms = float(np.median(paired))
                cand_prediction = by_key[(1, candidate)]["selected_prediction"]
                base_prediction = by_key[(1, baseline_name)]["selected_prediction"]
                predicted_delta_ms = (
                    cand_prediction["predicted_tpot_ms_over_127_timed_iterations"]
                    - base_prediction["predicted_tpot_ms_over_127_timed_iterations"]
                )
                layers = cand_prediction["model_layers"]
                steps = cand_prediction["timed_decode_steps"]
                dim = cand_prediction["model_dim"]
                dtype_bytes = BYTES
                activation_bytes = 32 * dim * dtype_bytes * layers * steps
                residual_l1 = candidate.startswith("r_l1__")
                mlp_l1 = candidate.endswith("__m_l1")
                # Features represent estimated activation volume times layer
                # steps; fitted weights are signed seconds per activation byte.
                rows.append([
                    activation_bytes if residual_l1 else 0,
                    activation_bytes if mlp_l1 else 0,
                    activation_bytes if residual_l1 and mlp_l1 else 0,
                ])
                target.append((measured_delta_ms - predicted_delta_ms) / 1000.0 * steps)
                observations.append({
                    "model": cell["model"], "mesh": cell["mesh"], "prompt_tokens": prompt,
                    "candidate": candidate, "paired_delta_ms": paired,
                    "measured_median_delta_ms": measured_delta_ms,
                    "frozen_profile_predicted_delta_ms": predicted_delta_ms,
                    "residual_seconds_per_decode": target[-1] / steps,
                    "feature_activation_bytes": activation_bytes,
                })

    matrix_x = np.asarray(rows, dtype=np.float64)
    response = np.asarray(target, dtype=np.float64)
    rank = int(np.linalg.matrix_rank(matrix_x))
    if rank != matrix_x.shape[1]:
        raise ValueError(f"Role features are not identifiable: rank {rank}/{matrix_x.shape[1]}")
    coefficients, residuals, _, _ = np.linalg.lstsq(matrix_x, response, rcond=None)
    prediction = matrix_x @ coefficients
    rmse_sequence_seconds = float(np.sqrt(np.mean((response - prediction) ** 2)))
    timed_steps = 127
    profile = {
        "schema": "local_role_cost_fit_v1", "validated": False,
        "validation_status": "requires_new_prompt_and_model_holdout",
        "feature_units": "signed seconds per estimated activation byte times layers and timed decode steps",
        "coefficients": {
            "residual_l1_seconds_per_activation_byte": float(coefficients[0]),
            "mlp_l1_seconds_per_activation_byte": float(coefficients[1]),
            "residual_mlp_interaction_seconds_per_activation_byte": float(coefficients[2]),
        },
        "fit": {
            "observations": len(observations), "feature_rank": rank,
            "rmse_seconds_per_timed_decode_step": rmse_sequence_seconds / timed_steps,
            "rmse_full_timed_sequence_seconds": rmse_sequence_seconds,
            "residual_sum_squares": float(residuals[0]) if len(residuals) else 0.0,
        },
        "observations": observations,
        "profile_sha256": _sha(PROFILE),
        "source_identity": _sources(),
    }
    return profile


def run(directory, repetitions=5, seed=20261201, dry_run_only=False):
    directory = Path(directory).resolve()
    profile = PROFILE.resolve()
    if not profile.is_file() or json.loads(profile.read_text()).get("validated") is not True:
        raise ValueError(f"Validated frozen attention profile is required: {profile}")
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("source_identity") != _sources() or manifest.get("profile_sha256") != _sha(profile):
            raise RuntimeError("Sources/profile changed; resume in a fresh study directory")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Refusing nonempty, unmanifested study directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        manifest = _manifest(directory, profile, repetitions, seed)
        save(manifest_path, manifest)
    _configure(profile)

    if dry_run_only:
        for cell in CELLS:
            for prompt in PROMPTS:
                block = directory / "runs" / matrix._slug(cell) / str(prompt)
                block.mkdir(parents=True, exist_ok=True)
                matrix._preflight(directory, cell, prompt, block)
        print("Host preflight passed for both models, both prompt lengths, and all four candidates")
        return

    all_runs = []
    summaries = {}
    for cell in CELLS:
        for prompt in PROMPTS:
            rows, summary = matrix._run_block(directory, cell, prompt, repetitions, seed, 2)
            all_runs.extend(rows)
            summaries[f"{matrix._slug(cell)}-{prompt}"] = summary
    save(directory / "summaries.json", summaries)
    save(directory / "role-fit-unvalidated.json", _fit(directory, repetitions))
    save(directory / "status.json", {"status": "calibration_complete_unvalidated",
                                      "runs": len(all_runs), "fit_enabled_for_runtime": False,
                                      "profile_sha256": _sha(profile)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--dry-run-only", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 3 or args.repetitions % 2 == 0:
        parser.error("Use an odd number of at least three paired repetitions")
    run(args.directory, args.repetitions, args.seed, args.dry_run_only)


if __name__ == "__main__":
    main()
