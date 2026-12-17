#!/usr/bin/env python3
"""Write a compact summary of a shape-driven attention-S admission run.

The raw block-placement admission includes large correctness tensors. This
summary keeps the execution, placement, trace, program, and numerical-gate
evidence while excluding tensor payloads and model weights.
"""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_candidate(row):
    observations = {}
    layer_counts = {}
    memory_configs = {}
    for run in row.get("runs", []):
        mode = run["mode"]
        role_observations = {}
        for item in run.get("placement_observations", []):
            role = item["role"]
            layer_counts[mode] = layer_counts.get(mode, {})
            layer_counts[mode][role] = max(
                layer_counts[mode].get(role, 0), item["layer"] + 1
            )
            memory_configs.setdefault(mode, {}).setdefault(role, set()).add(
                item.get("memory")
            )
            for stage, program in item.get("program_observations", {}).items():
                static = {
                    key: value for key, value in program.items()
                    if key not in ("explicit_program_count", "fallback_count", "fallback_reasons")
                }
                identity = json.dumps(static, sort_keys=True, separators=(",", ":"))
                aggregate = role_observations.setdefault(stage, {}).setdefault(
                    identity,
                    {
                        **static,
                        "explicit_program_count_max": 0,
                        "fallback_count_max": 0,
                        "fallback_reasons": set(),
                    },
                )
                aggregate["explicit_program_count_max"] = max(
                    aggregate["explicit_program_count_max"],
                    program.get("explicit_program_count", 0),
                )
                aggregate["fallback_count_max"] = max(
                    aggregate["fallback_count_max"],
                    program.get("fallback_count", 0),
                )
                aggregate["fallback_reasons"].update(program.get("fallback_reasons", []))

        programs = {}
        for stage, entries in role_observations.items():
            programs[stage] = []
            for identity in sorted(entries):
                aggregate = dict(entries[identity])
                aggregate["fallback_reasons"] = sorted(aggregate["fallback_reasons"])
                programs[stage].append(aggregate)

        numerical = run.get("numerical") or {}
        trace = run.get("trace")
        observations[mode] = {
            "execution_status": run.get("execution_status"),
            "placement_match": run.get("placement_match"),
            "trace_replay": trace,
            "numerical_comparator": "all-DRAM baseline; comparator only, not ground truth",
            "strict_numerical_passed": numerical.get("strict_passed"),
            "strict_gate_metrics": {
                key: numerical.get(key)
                for key in (
                    "sample_count",
                    "strict_failure_count",
                    "min_pcc",
                    "max_nrmse",
                    "worst_pcc_key",
                    "worst_nrmse_key",
                )
            },
            "observed_memory_configs": {
                role: sorted(configs)
                for role, configs in memory_configs.get(mode, {}).items()
            },
            "observed_layers_by_role": layer_counts.get(mode, {}),
            "observed_programs": programs,
        }

    return {
        key: row.get(key)
        for key in (
            "status",
            "execution_passed",
            "placement_match",
            "trace_correct",
            "strict_thresholds",
            "strict_numerical_passed",
            "strict_profile_eligible",
            "quality_tolerant_eligible",
        )
    } | {"runs": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("admission", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    admission_path = args.admission.resolve()
    raw = json.loads(admission_path.read_text())
    manifest_path = admission_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    candidates = {
        name: summarize_candidate(row)
        for name, row in sorted(raw["candidate_matrix"].items())
    }
    result = {
        "schema": "s_attention_admission_summary_v1",
        "purpose": "Compact current-source execution and numerical admission evidence; no timing fit.",
        "study_directory": str(admission_path.parent),
        "raw_admission_sha256": sha256(admission_path),
        "manifest_sha256": sha256(manifest_path),
        "source_identity": manifest.get("sources"),
        "model": Path(manifest["config"]["checkpoint"]).name,
        "mesh_shape": manifest["config"].get("mesh_shape"),
        "admission_lengths": manifest["config"].get("admission_lengths"),
        "candidates": candidates,
        "ranking_policy": (
            "Only strict-numerical-eligible candidates may enter measured ranking. "
            "Execution-pass numerical discrepancies are diagnostic rows and are excluded."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
