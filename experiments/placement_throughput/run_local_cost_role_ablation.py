#!/usr/bin/env python3
"""Matched one-role-at-a-time L1 ablation for the full local selector.

This does not fit coefficients. It tests the frozen Qwen v1 profile against
DRAM, each individual activation role in L1, and the profile-selected
all-activation-L1 candidate on one fixed model/mesh/workload.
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


CELL = matrix.CELLS[0]  # Qwen2.5-1.5B, 1x4
PROMPT_SIZE = 1536
CANDIDATES = (
    "r_dram__a_dram__m_dram",
    "r_l1__a_dram__m_dram",
    "r_dram__a_l1__m_dram",
    "r_dram__a_dram__m_l1",
    "r_l1__a_l1__m_l1",
)


def _sources():
    paths = (*matrix.SOURCE_FILES, "experiments/placement_throughput/run_local_cost_role_ablation.py")
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def _configure_profile(profile):
    matrix.CANDIDATES = CANDIDATES
    pilot.CANDIDATES = CANDIDATES
    original = matrix._make_env

    def make_env(*args, **kwargs):
        env = original(*args, **kwargs)
        env["AUTO_SHARD_LOCAL_COST_PROFILE"] = str(profile)
        return env

    matrix._make_env = make_env


def run(directory, profile, repetitions=5, dry_run_only=False, seed=20261201):
    directory = Path(directory).resolve()
    profile = Path(profile).resolve()
    profile_data = json.loads(profile.read_text())
    if profile_data.get("validated") is not True:
        raise ValueError(f"Expected a validated, frozen profile: {profile}")
    profile_hash = hashlib.sha256(profile.read_bytes()).hexdigest()
    prompt_source = matrix.PROMPT_SOURCES[CELL["model"]] / f"{PROMPT_SIZE}.json"
    checkpoint = Path(CELL["checkpoint"])
    if not checkpoint.is_dir() or not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Checkpoint is unavailable: {checkpoint}")
    if not prompt_source.is_file():
        raise FileNotFoundError(f"Fixed prompt dataset is unavailable: {prompt_source}")

    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("profile_sha256") != profile_hash:
            raise RuntimeError("Profile changed during the study; resume in a fresh directory")
        if manifest.get("source_identity") != _sources():
            raise RuntimeError("Sources changed during the study; use a fresh directory")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Refusing nonempty, unmanifested study directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        prompt = directory / "prompts" / matrix._slug(CELL) / f"{PROMPT_SIZE}.json"
        prompt.parent.mkdir(parents=True, exist_ok=True)
        prompt.write_bytes(prompt_source.read_bytes())
        manifest = {
            "schema": "local_cost_role_ablation_v1",
            "model": CELL["model"],
            "mesh": CELL["mesh"],
            "weight_placements": {"attention": CELL["attention"], "mlp": CELL["mlp"]},
            "prompt_tokens": PROMPT_SIZE,
            "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
            "checkpoint": str(checkpoint),
            "candidates": list(CANDIDATES),
            "repetitions": repetitions,
            "seed": seed,
            "profile": str(profile),
            "profile_sha256": profile_hash,
            "source_identity": _sources(),
            "no_refit": True,
            "runtime_scope": {"batch": 1, "dp": 1, "generated_iterations": 128,
                              "host_sampling": True, "trace": True},
        }
        save(manifest_path, manifest)

    _configure_profile(profile)
    block_dir = directory / "runs" / str(PROMPT_SIZE)
    block_dir.mkdir(parents=True, exist_ok=True)
    if dry_run_only:
        matrix._preflight(directory, CELL, PROMPT_SIZE, block_dir)
        ranked = json.loads((block_dir / "predictions.json").read_text())
        selected = min(
            (row for row in ranked if row["mesh"] == CELL["mesh"] and row["dp"] == 1
             and row["attention_weight_placement"] == CELL["attention"]
             and row["mlp_weight_placement"] == CELL["mlp"]
             and row["local_candidate"] in CANDIDATES),
            key=lambda row: row["predicted_tpot_ms_over_127_timed_iterations"],
        )
        print(f"Host preflight passed. Profile-ranked choice among ablations: {selected['local_candidate']}")
        return

    rows, summary = matrix._run_block(directory, CELL, PROMPT_SIZE, repetitions, seed, 2)
    predictions = json.loads((block_dir / "predictions.json").read_text())
    subset = [
        row for row in predictions if row["mesh"] == CELL["mesh"] and row["dp"] == 1
        and row["attention_weight_placement"] == CELL["attention"]
        and row["mlp_weight_placement"] == CELL["mlp"]
        and row["local_candidate"] in CANDIDATES
    ]
    predicted_choice = min(subset, key=lambda row: row["predicted_tpot_ms_over_127_timed_iterations"])
    save(directory / "ablation-summary.json", {
        "profile_sha256": profile_hash,
        "fitted_or_refit": False,
        "prediction_scope": "five candidates with fixed TP4 attention and MLP weight placements",
        "predicted_best_candidate": predicted_choice["local_candidate"],
        "predicted_best_tpot_ms": predicted_choice["predicted_tpot_ms_over_127_timed_iterations"],
        "per_candidate": summary,
        "runs": rows,
    })
    save(directory / "status.json", {"status": "complete", "hardware_runs": len(rows),
                                      "predicted_best_candidate": predicted_choice["local_candidate"],
                                      "profile_sha256": profile_hash, "refit": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--dry-run-only", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 3 or args.repetitions % 2 == 0:
        parser.error("Use an odd number of at least three paired repetitions")
    run(args.directory, args.profile, args.repetitions, args.dry_run_only, args.seed)


if __name__ == "__main__":
    main()
