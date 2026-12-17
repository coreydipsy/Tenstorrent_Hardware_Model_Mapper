#!/usr/bin/env python3
"""Run frozen 1536-token local-placement holdout without refitting coefficients."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput import run_local_cost_matrix as matrix
from experiments.placement_throughput.run_local_cost_accuracy_pilot import CANDIDATES, save, summarize


def run(directory, profile_path, repetitions=3, dry_run_only=False):
    directory = Path(directory).resolve()
    profile_path = Path(profile_path).resolve()
    profile = json.loads(profile_path.read_text())
    if profile.get("validated") is not False:
        raise ValueError("Holdout input must be the frozen, not-yet-validated profile")
    profile_sha = hashlib.sha256(profile_path.read_bytes()).hexdigest()
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("profile_sha256") != profile_sha:
            raise RuntimeError("Frozen profile changed; use a fresh holdout directory")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Refusing nonempty, unmanifested holdout directory {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "prompts").mkdir()
        for cell in matrix.CELLS:
            slug = matrix._slug(cell)
            prompt_dir = directory / "prompts" / slug
            prompt_dir.mkdir()
            source = matrix.PROMPT_SOURCES[cell["model"]] / "1536.json"
            if not source.is_file():
                raise FileNotFoundError(source)
            (prompt_dir / "1536.json").write_bytes(source.read_bytes())
        manifest = {
            "schema": "local_cost_holdout_v1",
            "profile": str(profile_path),
            "profile_sha256": profile_sha,
            "source_identity": matrix._source_hashes(),
            "held_out_prompt_tokens": 1536,
            "repetitions": repetitions,
            "candidates": list(CANDIDATES),
            "no_refit": True,
        }
        save(manifest_path, manifest)

    rows_by_cell = {}
    for cell in matrix.CELLS:
        slug = matrix._slug(cell)
        block_dir = directory / "runs" / slug / "1536"
        if dry_run_only:
            block_dir.mkdir(parents=True, exist_ok=True)
            matrix._preflight(directory, cell, 1536, block_dir)
            print(f"host preflight passed: {slug} prompt=1536", flush=True)
            continue
        rows, _ = matrix._run_block(directory, cell, 1536, repetitions, 20261201, 2)
        rows_by_cell[slug] = rows

    if dry_run_only:
        return

    report = {}
    coefficients = profile["coefficients"]
    for cell in matrix.CELLS:
        slug = matrix._slug(cell)
        rows = rows_by_cell[slug]
        measured = summarize(
            rows, [next(r["selected_prediction"] for r in rows if r["candidate"] == name)
                   for name in CANDIDATES],
            mesh=cell["mesh"], attention=cell["attention"], mlp=cell["mlp"],
        )
        corrected = {}
        corrected_predictions = []
        for candidate in CANDIDATES:
            prediction = copy.deepcopy(
                next(r["selected_prediction"] for r in rows if r["candidate"] == candidate)
            )
            terms = prediction["local_cost_terms_timed_decode"]
            layer_steps = prediction["model_layers"] * prediction["timed_decode_steps"]
            extra_seconds = (
                coefficients["attention_l1_kernel_seconds_per_layer_step"] * layer_steps
                if "__a_l1" in candidate else 0.0
            ) + coefficients["direct_qkv_kernel_seconds_per_flop"] * terms["qkv_flops"]
            # The pinned run's prediction already contains the byte-only local
            # model. Add only the frozen fitted kernel correction here.
            corrected[candidate] = prediction["predicted_tpot_ms_over_127_timed_iterations"] + (
                extra_seconds / prediction["timed_decode_steps"] * 1000.0
            )
            prediction["predicted_tpot_ms_over_127_timed_iterations"] = corrected[candidate]
            corrected_predictions.append(prediction)
        corrected_validation = summarize(
            rows, corrected_predictions,
            mesh=cell["mesh"], attention=cell["attention"], mlp=cell["mlp"],
        )
        report[slug] = {
            "measured": measured,
            "frozen_corrected_validation": corrected_validation,
            "frozen_corrected_predicted_tpot_ms": corrected,
            "frozen_corrected_choice": min(corrected, key=corrected.get),
            "profile_sha256": profile_sha,
        }
    save(directory / "holdout-summary.json", report)
    promotion_checks = {
        slug: {
            "choice_matches_measured_median_winner": (
                result["frozen_corrected_validation"]["selector_choice"]
                == result["frozen_corrected_validation"]["measured_best_candidate"]
            ),
            "regret_within_three_percent": (
                result["frozen_corrected_validation"]["median_regret"] <= 0.03
            ),
            "bootstrap_upper_bound_within_three_percent": (
                result["frozen_corrected_validation"]["paired_bootstrap_regret_95pct_ci"][1] <= 0.03
            ),
        }
        for slug, result in report.items()
    }
    promotable = all(all(checks.values()) for checks in promotion_checks.values())
    if promotable:
        validated = copy.deepcopy(profile)
        validated.update(
            validated=True,
            validation_status="accepted_close_frozen_holdout",
            validation={
                "prompt_tokens": 1536,
                "holdout_sha256": hashlib.sha256((directory / "holdout-summary.json").read_bytes()).hexdigest(),
                "promotion_checks": promotion_checks,
                "candidate_scope": list(CANDIDATES),
                "decision_policy": "median regret <= 3 percent and paired-bootstrap 95 percent upper bound <= 3 percent",
                "profile_training_artifact": str(profile_path),
                "profile_training_sha256": profile_sha,
            },
        )
        save(directory / "fitted-profile-validated.json", validated)
    save(directory / "status.json", {
        "status": "holdout_complete", "prompt_tokens": 1536,
        "runs": len(matrix.CELLS) * repetitions * len(CANDIDATES),
        "profile_sha256": profile_sha, "refit": False,
        "validated_profile_created": promotable,
        "promotion_checks": promotion_checks,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--dry-run-only", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 3 or args.repetitions % 2 == 0:
        parser.error("Use an odd number of at least three paired repetitions")
    run(args.directory, args.profile, args.repetitions, args.dry_run_only)


if __name__ == "__main__":
    main()
