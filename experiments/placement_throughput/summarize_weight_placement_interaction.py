#!/usr/bin/env python3
"""Combine the original and supplemental Llama 1x4 interaction repetitions."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208"
FOLLOWUP = ROOT / "experiments/placement_throughput/results/llama31-1x4-weight-placement-modelaxis-followup-20261208"


def load_state(path):
    state = json.loads(path.read_text())
    if state.get("status") != "complete":
        raise RuntimeError(f"Queue is not complete: {path} has status {state.get('status')}")
    return state


def main():
    base = load_state(BASE / "queue-state.json")
    followup = load_state(FOLLOWUP / "queue-state.json")
    frozen_sha = base["manifest"]["prediction_sha256"]
    if followup["manifest"]["prediction_sha256"] != frozen_sha:
        raise RuntimeError("Supplemental measurements do not use the same frozen prediction manifest")
    if followup["manifest"]["parent_queue_identity_sha256"] != base["manifest"]["queue_identity_sha256"]:
        raise RuntimeError("Supplemental queue does not point to the original queue identity")

    records = []
    for state in (base, followup):
        for row in state["jobs"].values():
            records.append({
                "job_id": row["job_id"],
                "weight_case": row["weight_case"],
                "policy": row["policy"],
                "repetition": row["repetition"],
                "status": row["status"],
                "predicted_tpot_ms": row["predicted_tpot_ms"],
                "measured_tpot_ms": row.get("measured_tpot_ms"),
                "mapping_status": row.get("mapping_status"),
                "numerical_status": row.get("numerical_status", "separate-validation-pending"),
                "log": row.get("log"),
            })

    grouped = {}
    paired = {}
    for row in records:
        key = (row["weight_case"], row["policy"])
        grouped.setdefault(key, []).append(row)
        if row["status"] == "passed" and row["measured_tpot_ms"] is not None:
            paired.setdefault((row["weight_case"], row["repetition"]), {})[row["policy"]] = row["measured_tpot_ms"]

    summaries = {}
    for (weight_case, policy), rows in grouped.items():
        values = [row["measured_tpot_ms"] for row in rows if row["status"] == "passed" and row["measured_tpot_ms"] is not None]
        if not values:
            continue
        summaries.setdefault(weight_case, {})[policy] = {
            "successful_repetitions": len(values),
            "predicted_tpot_ms": rows[0]["predicted_tpot_ms"],
            "measured_values_ms": values,
            "median_tpot_ms": statistics.median(values),
            "range_ms": max(values) - min(values),
            "sample_stdev_ms": statistics.stdev(values) if len(values) > 1 else None,
            "numerical_status": "separate-validation-pending",
        }

    paired_differences = {}
    for weight_case in sorted({key[0] for key in paired}):
        per_rep = [
            {"repetition": repetition, "IDS_minus_IDI_ms": values["IDS"] - values["IDI"]}
            for (case, repetition), values in sorted(paired.items(), key=lambda item: item[0][1])
            if case == weight_case and {"IDS", "IDI"}.issubset(values)
        ]
        paired_differences[weight_case] = {
            "n_paired_repetitions": len(per_rep),
            "per_repetition": per_rep,
            "mean_IDS_minus_IDI_ms": statistics.mean(row["IDS_minus_IDI_ms"] for row in per_rep),
            "median_IDS_minus_IDI_ms": statistics.median(row["IDS_minus_IDI_ms"] for row in per_rep),
        }

    output = {
        "schema": "llama31_weight_shard_interaction_combined_summary_v1",
        "frozen_prediction_sha256": frozen_sha,
        "original_queue_identity_sha256": base["manifest"]["queue_identity_sha256"],
        "supplement_queue_identity_sha256": followup["manifest"]["queue_identity_sha256"],
        "model": "Llama-3.1-8B",
        "mesh": [1, 4],
        "batch": 1,
        "dp": 1,
        "prompt_length": 128,
        "requested_generation_length": 128,
        "timed_decode_steps": 127,
        "case_summaries": summaries,
        "paired_IDS_minus_IDI": paired_differences,
        "measurements": records,
        "numerical_status": "performance-only evidence; separate correctness validation is pending",
        "precision_note": "Frozen traffic model assumes BF8_B, while logs show BFLOAT4_B gate/up weights and BFLOAT8_B down/attention weights.",
    }
    (BASE / "combined-summary.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")

    lines = [
        "# Combined Llama 3.1 8B 1x4 weight/local-placement interaction",
        "",
        f"Frozen prediction SHA256: `{frozen_sha}`. All results are performance-only; numerical admission remains separate.",
        "",
        "| MLP weight split | Policy | Predicted TPOT (ms) | Measured median (ms) | n | Range (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for weight_case in ("model_axis", "intermediate_axis"):
        for policy in ("DDD", "IDI", "IDS"):
            item = summaries.get(weight_case, {}).get(policy)
            if item:
                lines.append(
                    f"| {weight_case} | {policy} | {item['predicted_tpot_ms']:.3f} | "
                    f"{item['median_tpot_ms']:.2f} | {item['successful_repetitions']} | {item['range_ms']:.2f} |"
                )
    lines.extend(["", "## Paired S-minus-I differences", ""])
    for weight_case, item in paired_differences.items():
        values = ", ".join(f"{row['IDS_minus_IDI_ms']:.2f}" for row in item["per_repetition"])
        lines.append(
            f"- `{weight_case}`: n={item['n_paired_repetitions']}; IDS−IDI per round = "
            f"[{values}] ms; mean={item['mean_IDS_minus_IDI_ms']:.3f} ms; "
            f"median={item['median_IDS_minus_IDI_ms']:.3f} ms."
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "The frozen crossover direction was observed: IDS is slower under intermediate-axis MLP sharding and faster under model-axis sharding. The model-axis median benefit is small and should be treated as directional evidence, not a production-quality guarantee. No timing data were used to alter predictions.",
        "",
        "The frozen architecture model assumes BF8_B for all streamed matrices, while runtime logs show BFLOAT4_B gate/up W1/W3 and BFLOAT8_B down W2/attention. Numerical correctness remains pending separate PCC/NRMSE and eager/trace validation.",
    ])
    (BASE / "combined-summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "summary_json": str((BASE / "combined-summary.json").relative_to(ROOT)),
        "summary_markdown": str((BASE / "combined-summary.md").relative_to(ROOT)),
        "paired_IDS_minus_IDI": paired_differences,
    }, indent=2))


if __name__ == "__main__":
    main()
