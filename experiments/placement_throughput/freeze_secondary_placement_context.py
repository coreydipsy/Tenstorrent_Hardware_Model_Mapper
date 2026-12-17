#!/usr/bin/env python3
"""Freeze a small D/I/S prediction for an analytically selected secondary case.

This host-only script captures one fixed Llama 3.2 1x4 cross-chip plan and
three local policies before any hardware measurement. It does not fit costs.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput.evaluate_unified_dis_replay import (  # noqa: E402
    MODELS,
    _decode_workload,
    _host_context_for,
    _model_shapes_for,
)
from experiments.placement_throughput.joint_plan_benchmark import _timed_workload  # noqa: E402
from models.tt_transformers.tt.auto_shard.cost_model import (  # noqa: E402
    block_execution,
    joint_selection,
    local_analytical,
    mesh_selection,
)

MODEL_NAME = "Llama-3.2-1B"
CHECKPOINT = Path("/path/to/models/Llama-3.2-1B-Instruct")
MESH_SHAPE = (1, 4)
ATTENTION_AXES = (None, 1)
MLP_AXES = (None, 1)
LOCAL_CANDIDATES = (
    ("DDD", "r_dram__a_dram__m_dram"),
    ("III", "r_l1__a_l1__m_l1"),
    ("I-S-I", "r_l1__a_auto__m_l1"),
)
OUTPUT = ROOT / "docs/data-placement/results/llama32-1x4-attention-s-predictions-20261208.json"
SOURCE_PATHS = (
    "experiments/placement_throughput/freeze_secondary_placement_context.py",
    "experiments/placement_throughput/evaluate_unified_dis_replay.py",
    "experiments/placement_throughput/joint_plan_benchmark.py",
    "models/tt_transformers/tt/auto_shard/cost_model/block_execution.py",
    "models/tt_transformers/tt/auto_shard/cost_model/cost_models.py",
    "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py",
    "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py",
    "models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py",
    "models/tt_transformers/tt/auto_shard/cost_model/sharding.py",
    "models/tt_transformers/tt/auto_shard/cost_model/workload.py",
    "models/tt_transformers/tt/auto_shard/width_shard_cost.py",
    "models/tt_transformers/tt/auto_shard/mlp_local_layout.py",
    "models/tt_transformers/tt/auto_shard/attention_local_layout.py",
    "models/tt_transformers/tt/auto_shard/local_layout.py",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axes(placement):
    return [placement.intermediate_axis, placement.model_axis]


def local_name(plan):
    return plan.local.name if plan.local is not None else "r_dram__a_dram__m_dram"


def to_jsonable(value):
    if is_dataclass(value):
        return asdict(value)
    return value


def generate():
    os.environ.update({
        "FORCE_HOST_SAMPLING": "1",
        "AUTO_SHARD_OBJECTIVE": "analytical",
        "AUTO_SHARD_OPTIMIZED": "0",
        "AUTO_SHARD_JOINT_SELECTION": "1",
        "AUTO_SHARD_LOCAL_COST_MODEL": "unified",
        "AUTO_DP": "0",
        "ARCH_NAME": "wormhole_b0",
    })
    os.environ.pop("AUTO_SHARD_LOCAL_COST_PROFILE", None)

    spec = MODELS[MODEL_NAME]
    complete_workload = _decode_workload(spec, decode_steps=128)
    timed_workload = _timed_workload(complete_workload)
    shapes = _model_shapes_for(spec)
    host_args, options, _ = _host_context_for(spec, MESH_SHAPE, complete_workload)
    mesh_plan = mesh_selection.PLANS[MESH_SHAPE]
    # Rank using the complete prefill/decode history; use the timed boundary
    # below for predictions, matching the established interaction harness.
    ranked = joint_selection.rank_complete_plans(
        [mesh_plan], shapes, complete_workload, 1024, host_args=host_args, options=options
    )
    candidate_model = mesh_selection._candidate_model(shapes, timed_workload, MESH_SHAPE)
    beta = mesh_selection._beta(MESH_SHAPE, mesh_plan)
    hardware = local_analytical.HardwareResources()
    dtypes = local_analytical.TensorDtypeSpec()
    # Import the placement type directly from its owning module.
    from models.tt_transformers.tt.auto_shard.cost_model.sharding import Placement
    attention = Placement(*ATTENTION_AXES)
    mlp = Placement(*MLP_AXES)
    local_shapes = local_analytical.local_operation_shapes(
        candidate_model.attn.dim,
        candidate_model.mlp.hidden_dim,
        candidate_model.attn.n_heads,
        candidate_model.attn.n_kv_heads,
        candidate_model.attn.head_dim,
        candidate_model.n_layers,
        timed_workload.decode_steps,
        MESH_SHAPE,
        attention,
        mlp,
        batch=1,
    )
    baseline = joint_selection._analytical_seconds(
        mesh_plan, candidate_model, timed_workload, attention, mlp, beta
    )

    cases = []
    for label, name in LOCAL_CANDIDATES:
        matches = [
            plan for plan in ranked
            if axes(plan.attention) == list(ATTENTION_AXES)
            and axes(plan.mlp) == list(MLP_AXES)
            and local_name(plan) == name
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one plan for {label} ({name}); found {len(matches)}")
        plan = matches[0]
        mapping = (
            local_analytical.resolved_execution_mapping_for(
                plan.local, local_shapes, dtypes, hardware
            )
            if plan.local is not None
            else local_analytical.ResolvedExecutionMapping()
        )
        correction = (
            local_analytical.estimate_local_cost(
                local_shapes,
                dtypes,
                hardware,
                plan.local.policy,
                resolved_execution_mapping=mapping,
            ).total_delta_seconds
            if plan.local is not None
            else 0.0
        )
        cases.append({
            "case_id": label,
            "candidate_name": name,
            "mesh": list(MESH_SHAPE),
            "tp": 4,
            "dp": 1,
            "attention_weight_placement": list(ATTENTION_AXES),
            "mlp_weight_placement": list(MLP_AXES),
            "local_operation_shapes": asdict(local_shapes),
            "resolved_local_policy": (
                asdict(plan.local.policy) if plan.local is not None
                else asdict(block_execution.ActivationResidency("dram"))
            ),
            "resolved_execution_mapping": to_jsonable(mapping),
            "local_cost_terms": (
                asdict(local_analytical.estimate_local_cost(
                    local_shapes, dtypes, hardware, plan.local.policy,
                    resolved_execution_mapping=mapping,
                )) if plan.local is not None else None
            ),
            "predicted_cross_chip_baseline_ms": baseline * 1000,
            "predicted_local_correction_ms": correction * 1000,
            "predicted_total_decode_ms": (baseline + correction) * 1000,
            "predicted_tpot_ms": (baseline + correction) * 1000 / timed_workload.decode_steps,
            "prediction_status": "frozen-before-hardware",
        })

    s_case = next(row for row in cases if row["case_id"] == "I-S-I")
    i_case = next(row for row in cases if row["case_id"] == "III")
    source_hashes = {path: sha256(ROOT / path) for path in SOURCE_PATHS}
    manifest = {
        "schema": "secondary_model_s_placement_prediction_v1",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": source_hashes,
        "source_set_sha256": hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest(),
        "analytical_model": "current unfitted unified joint model; no hardware decoder timing used",
        "model": {"name": MODEL_NAME, "checkpoint": str(CHECKPOINT), "config_sha256": sha256(CHECKPOINT / "config.json"), "dimensions": asdict(spec)},
        "workload": {
            "batch": 1,
            "dp": 1,
            "mesh": list(MESH_SHAPE),
            "prompt_length": 128,
            "requested_generation_length": 128,
            "timed_decode_steps": timed_workload.decode_steps,
            "max_seq_len": 1024,
            "page_params": options["page_params"],
            "attention_weight_placement": list(ATTENTION_AXES),
            "mlp_weight_placement": list(MLP_AXES),
        },
        "predicted_local_s_minus_i_ms_total": s_case["predicted_total_decode_ms"] - i_case["predicted_total_decode_ms"],
        "predicted_local_s_minus_i_ms_per_token": s_case["predicted_tpot_ms"] - i_case["predicted_tpot_ms"],
        "cases": cases,
        "numerical_status": "not measured; performance study must not imply numerical admission",
    }
    OUTPUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    result = generate()
    print(json.dumps({
        "output": str(OUTPUT.relative_to(ROOT)),
        "sha256": sha256(OUTPUT),
        "source_commit": result["source_commit"],
        "predicted_s_minus_i_ms_total": result["predicted_local_s_minus_i_ms_total"],
        "predicted_s_minus_i_ms_per_token": result["predicted_local_s_minus_i_ms_per_token"],
        "cases": [{"id": row["case_id"], "tpot_ms": row["predicted_tpot_ms"], "mapping": row["resolved_execution_mapping"]} for row in result["cases"]],
    }, indent=2))
