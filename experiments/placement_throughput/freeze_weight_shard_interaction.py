#!/usr/bin/env python3
"""Freeze the Llama 3.1 8B 1x4 weight-sharding/placement predictions.

This is host-only. It uses the active unfitted joint selector, captures the six
predeclared weight/local-placement cases, and records the exact resolved local
S mappings before any performance measurements are inspected.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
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
    cost_models,
    joint_selection,
    local_analytical,
    mesh_selection,
    sharding,
)

OUTPUT = ROOT / "docs/data-placement/results/llama31-1x4-weight-placement-interaction-predictions-20261208.json"
MODEL_NAME = "Llama-3.1-8B"
MESH_SHAPE = (1, 4)
LOCAL_NAMES = {
    "DDD": "r_dram__a_dram__m_dram",
    "IDI": "r_l1__a_dram__m_l1",
    "IDS": "r_l1__a_dram__m_auto",
}
WEIGHT_CASES = (
    {"name": "intermediate_axis", "attention": (1, None), "mlp": (1, None)},
    {"name": "model_axis", "attention": (1, None), "mlp": (None, 1)},
)
SOURCE_PATHS = (
    "experiments/placement_throughput/freeze_weight_shard_interaction.py",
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


def placement_axes(placement):
    return [placement.intermediate_axis, placement.model_axis]


def local_name(plan):
    return plan.local.name if plan.local is not None else LOCAL_NAMES["DDD"]


def _placement_cost_rows(plan, model_shapes, timed_workload, beta):
    attn_groups = cost_models.placement_costs(
        plan.attention, model_shapes.attn, plan.mesh.shape, beta, timed_workload
    )
    mlp_groups = cost_models.placement_costs(
        plan.mlp, model_shapes.mlp, plan.mesh.shape, beta, timed_workload
    )
    return {
        "attention_seconds_by_batch_and_replica": [list(row) for row in attn_groups],
        "mlp_seconds_by_batch_and_replica": [list(row) for row in mlp_groups],
    }


def _projection_components(placement, shapes, mesh_shape, beta):
    """Expose the existing `_regime` compute/collective split for one decode token."""
    intermediate = 1 if placement.intermediate_axis is None else mesh_shape[placement.intermediate_axis]
    model = 1 if placement.model_axis is None else mesh_shape[placement.model_axis]
    flops_per_token, col_out, row_out, n_col_reduces, n_matmuls = cost_models._flops_and_comm(shapes)
    split = intermediate * model
    weight_bound = flops_per_token / (split * cost_models.TFLOPS_DECODE) + n_matmuls * cost_models.DECODE_OP_S
    saturated_compute = flops_per_token / split / cost_models.TFLOPS_PREFILL
    compute_seconds = max(weight_bound, saturated_compute)
    collective_bytes = 0.0
    collective_seconds = 0.0
    terms = []
    if model > 1:
        payload = n_col_reduces * 2 * (model - 1) / model * (col_out / intermediate) * cost_models.BYTES
        seconds = n_col_reduces * (
            cost_models.ALPHA
            + 2 * (model - 1) / model * (col_out / intermediate) * cost_models.BYTES / beta[placement.model_axis]
        )
        terms.append({"axis": placement.model_axis, "collective": "column_all_reduce", "bytes_per_layer_decode": payload, "seconds_per_layer_decode": seconds})
        collective_bytes += payload
        collective_seconds += seconds
    if intermediate > 1:
        payload = 2 * (intermediate - 1) / intermediate * (row_out / model) * cost_models.BYTES
        seconds = cost_models.ALPHA + payload / beta[placement.intermediate_axis]
        terms.append({"axis": placement.intermediate_axis, "collective": "row_all_reduce", "bytes_per_layer_decode": payload, "seconds_per_layer_decode": seconds})
        collective_bytes += payload
        collective_seconds += seconds
    if intermediate > 1 and model > 1:
        payload = 2 * (model - 1) / model * (row_out / model) * cost_models.BYTES
        seconds = cost_models.ALPHA + payload / beta[placement.model_axis]
        terms.append({"axis": placement.model_axis, "collective": "post_row_gather", "bytes_per_layer_decode": payload, "seconds_per_layer_decode": seconds})
        collective_bytes += payload
        collective_seconds += seconds
    return {
        "flops_per_token": flops_per_token,
        "split_factor": split,
        "matmuls": n_matmuls,
        "weight_bound_seconds_per_layer_decode": weight_bound,
        "saturated_compute_seconds_per_layer_decode": saturated_compute,
        "compute_seconds_per_layer_decode": compute_seconds,
        "collective_bytes_per_layer_decode": collective_bytes,
        "collective_seconds_per_layer_decode": collective_seconds,
        "collectives": terms,
        "dominant_projection_term": "weight_bound" if weight_bound >= saturated_compute else "saturated_compute",
    }


def _weight_traffic(model_shapes, local_shapes, weight_bytes_per_element):
    # Matrices are the active per-chip QKV/Wo and gated-MLP weights. Biases and
    # small normalization vectors are outside this first-order decoder model.
    attention_elements = (
        local_shapes.attention_in_width * local_shapes.attention_qkv_width
        + local_shapes.attention_head_width * local_shapes.attention_dense_width
    )
    mlp_elements = (
        2 * local_shapes.mlp_in_width * local_shapes.mlp_hidden_width
        + local_shapes.mlp_hidden_width * local_shapes.mlp_dense_width
    )
    per_layer = (attention_elements + mlp_elements) * weight_bytes_per_element
    return {
        "weight_dtype_assumption": mesh_selection._DEFAULT_DTYPE,
        "bytes_per_element": weight_bytes_per_element,
        "attention_elements_per_chip_layer": attention_elements,
        "mlp_elements_per_chip_layer": mlp_elements,
        "total_bytes_per_chip_layer": per_layer,
        "total_bytes_per_chip_decode": per_layer * model_shapes.n_layers,
        "total_bytes_per_chip_timed_decode": per_layer * model_shapes.n_layers * local_shapes.decode_steps,
        "assumption": "Each layer's locally sharded BF8_B matrices stream once per decode iteration; excludes norm vectors and allocator/cache effects.",
    }


def _layout_conversion_estimate(policy, local_shapes, dtypes, mapping, hw):
    transitions = local_analytical.required_layout_transitions_for(
        local_shapes, dtypes, policy, resolved_execution_mapping=None
    )
    rows = local_shapes.row_tiles
    moved_bytes = 0.0
    dram_bytes = 0.0
    l1_bytes = 0.0
    dispatches = 0
    s_seconds_per_layer = 0.0
    transition_rows = []
    role_grids = {
        "residual": mapping.residual.storage_grid if mapping and mapping.residual else None,
        "attention": mapping.attention.storage_grid if mapping and mapping.attention else None,
        "mlp": mapping.mlp.storage_grid if mapping and mapping.mlp else None,
    }
    for t in transitions:
        if t.src_memory == t.dst_memory and t.src_layout == t.dst_layout:
            continue
        b = float(rows * t.padded_width) * t.bytes_per_element * t.count
        transition_moved_bytes = 2.0 * b
        moved_bytes += transition_moved_bytes
        dispatches += t.count
        if t.src_memory == "dram":
            dram_bytes += b
        else:
            l1_bytes += b
        if t.dst_memory == "dram":
            dram_bytes += b
        else:
            l1_bytes += b
        role = next((name for name in role_grids if name in t.reason), None)
        grid = role_grids.get(role) if role else None
        transition_seconds = 0.0
        method = "bandwidth_and_dispatch"
        if grid is not None and "width_sharded" in (t.src_layout, t.dst_layout):
            tensor_bytes = int(rows * t.padded_width * t.bytes_per_element)
            _, _, max_link, _ = local_analytical._layout_exchange(tensor_bytes, grid)
            noc_seconds = max_link / local_analytical.WIDTH_SHARD_RATES.noc_effective_payload_bytes_per_s
            local_seconds = (2.0 * tensor_bytes) / (
                math.prod(grid) * local_analytical.WIDTH_SHARD_RATES.l1_bytes_per_core_s
            )
            transition_seconds = max(noc_seconds, local_seconds) * t.count
            method = "shape-derived S redistribution: max(NoC link, local L1 traffic)"
            s_seconds_per_layer += transition_seconds
        else:
            transition_seconds = (
                (b if t.src_memory == "dram" else 0.0) / hw.dram_act_bytes_per_second
                + (b if t.dst_memory == "dram" else 0.0) / hw.dram_act_bytes_per_second
                + (b if t.src_memory != "dram" else 0.0) / hw.l1_noc_bytes_per_second
                + (b if t.dst_memory != "dram" else 0.0) / hw.l1_noc_bytes_per_second
                + t.count * hw.dispatch_seconds
            )
        transition_rows.append({
            **asdict(t),
            "moved_bytes_per_layer_decode": transition_moved_bytes,
            "estimated_seconds_per_layer_decode": transition_seconds,
            "estimate_method": method,
        })
    return {
        "transitions": transition_rows,
        "moved_bytes_per_layer_decode": moved_bytes,
        "dram_bytes_per_layer_decode": dram_bytes,
        "l1_bytes_per_layer_decode": l1_bytes,
        "dispatches_per_layer_decode": dispatches,
        "estimated_seconds_per_layer_decode": sum(row["estimated_seconds_per_layer_decode"] for row in transition_rows),
        "estimated_seconds_over_timed_decode": sum(row["estimated_seconds_per_layer_decode"] for row in transition_rows) * local_shapes.layers * local_shapes.decode_steps,
        "s_redistribution_seconds_over_timed_decode": s_seconds_per_layer * local_shapes.layers * local_shapes.decode_steps,
    }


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
    workload = _decode_workload(spec, decode_steps=128)
    timed_workload = _timed_workload(workload)
    model_shapes = _model_shapes_for(spec)
    host_args, options, _ = _host_context_for(spec, MESH_SHAPE, workload)
    mesh_plan = mesh_selection.PLANS[MESH_SHAPE]
    ranked = joint_selection.rank_complete_plans(
        [mesh_plan], model_shapes, workload, 1024, host_args=host_args, options=options
    )
    hardware = local_analytical.HardwareResources()
    beta = mesh_selection._beta(MESH_SHAPE, mesh_plan)
    weight_bpe = sharding._BYTES_PER_ELEM[mesh_selection._DEFAULT_DTYPE]
    dtypes = local_analytical.TensorDtypeSpec()
    cases = []

    for weight_case in WEIGHT_CASES:
        attn_axes = weight_case["attention"]
        mlp_axes = weight_case["mlp"]
        for label, requested_name in LOCAL_NAMES.items():
            matches = [
                p for p in ranked
                if placement_axes(p.attention) == list(attn_axes)
                and placement_axes(p.mlp) == list(mlp_axes)
                and local_name(p) == requested_name
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected one exact plan for {weight_case['name']} {label}, found {len(matches)}"
                )
            plan = matches[0]
            candidate_model = mesh_selection._candidate_model(model_shapes, timed_workload, MESH_SHAPE)
            baseline_seconds = joint_selection._analytical_seconds(
                plan.mesh, candidate_model, timed_workload, plan.attention, plan.mlp, beta
            )
            local_policy = plan.local.policy if plan.local is not None else block_execution.ActivationResidency("dram")
            local_shapes = local_analytical.local_operation_shapes(
                candidate_model.attn.dim,
                candidate_model.mlp.hidden_dim,
                candidate_model.attn.n_heads,
                candidate_model.attn.n_kv_heads,
                candidate_model.attn.head_dim,
                candidate_model.n_layers,
                timed_workload.decode_steps,
                MESH_SHAPE,
                plan.attention,
                plan.mlp,
                batch=1,
            )
            mapping = (
                local_analytical.resolved_execution_mapping_for(
                    plan.local, local_shapes, dtypes, hardware
                ) if plan.local is not None else local_analytical.ResolvedExecutionMapping()
            )
            breakdown = local_analytical.estimate_local_cost(
                local_shapes, dtypes, hardware, local_policy, resolved_execution_mapping=mapping
            )
            local_weight_traffic = _weight_traffic(model_shapes, local_shapes, weight_bpe)
            conversion = _layout_conversion_estimate(local_policy, local_shapes, dtypes, mapping, hardware)
            attn_components = _projection_components(plan.attention, candidate_model.attn, MESH_SHAPE, beta)
            mlp_components = _projection_components(plan.mlp, candidate_model.mlp, MESH_SHAPE, beta)
            local_candidate_name = local_name(plan)
            total_seconds = baseline_seconds + breakdown.total_delta_seconds
            cases.append({
                "case_id": f"{weight_case['name']}-{label}",
                "weight_case": weight_case["name"],
                "mesh": list(MESH_SHAPE),
                "tp": 4,
                "dp": 1,
                "attention_weight_placement": placement_axes(plan.attention),
                "mlp_weight_placement": placement_axes(plan.mlp),
                "local_policy": label,
                "local_candidate_name": local_candidate_name,
                "resolved_local_policy": asdict(local_policy),
                "local_operation_shapes": asdict(local_shapes),
                "resolved_execution_mapping": (
                    asdict(mapping) if mapping is not None else asdict(local_analytical.ResolvedExecutionMapping())
                ),
                "weight_traffic": local_weight_traffic,
                "activation_cost_terms": asdict(breakdown),
                "layout_conversion_estimate": conversion,
                "cross_chip_projection_components_per_layer_decode": {
                    "attention": attn_components,
                    "mlp": mlp_components,
                },
                "cross_chip_placement_costs_timed_workload": _placement_cost_rows(
                    plan, candidate_model, timed_workload, beta
                ),
                "beta_bytes_per_second_by_axis": list(beta),
                "predicted_cross_chip_baseline_ms": baseline_seconds * 1000.0,
                "predicted_local_correction_ms": breakdown.total_delta_seconds * 1000.0,
                "predicted_total_decode_ms": total_seconds * 1000.0,
                "predicted_tpot_ms": total_seconds * 1000.0 / timed_workload.decode_steps,
                "prediction_status": "frozen_before_hardware_measurement",
            })

    source_hashes = {path: sha256(ROOT / path) for path in SOURCE_PATHS}
    manifest = {
        "schema": "weight_shard_activation_placement_predictions_v1",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": source_hashes,
        "source_set_sha256": hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest(),
        "analytical_model": "unified unfitted; no decoder-latency fitting",
        "hardware_resources": asdict(hardware),
        "model": {
            "name": MODEL_NAME,
            "checkpoint": "/path/to/models/Llama-3.1-8B-Instruct",
            "config_sha256": sha256(Path("/path/to/models/Llama-3.1-8B-Instruct/config.json")),
            "dimensions": asdict(spec),
        },
        "workload": {
            "batch": 1,
            "dp": 1,
            "mesh": list(MESH_SHAPE),
            "prompt_length": 128,
            "requested_generation_length": 128,
            "timed_decode_steps": timed_workload.decode_steps,
            "timing_boundary": "exclude iteration zero; 127 steady-state decode steps",
            "max_seq_len": 1024,
            "page_params": options["page_params"],
            "attention_weight_placement": [1, None],
        },
        "predicted_crossover": {
            "intermediate_axis": "IDI predicted faster than IDS",
            "model_axis": "IDS predicted faster than IDI",
            "model_axis_ids_minus_ids_ms_per_token": next(
                c["predicted_tpot_ms"] for c in cases if c["case_id"] == "model_axis-IDI"
            ) - next(c["predicted_tpot_ms"] for c in cases if c["case_id"] == "model_axis-IDS"),
        },
        "cases": cases,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    result = generate()
    print(json.dumps({
        "output": str(OUTPUT.relative_to(ROOT)),
        "sha256": sha256(OUTPUT),
        "source_commit": result["source_commit"],
        "crossover": result["predicted_crossover"],
        "cases": [{"id": c["case_id"], "predicted_tpot_ms": c["predicted_tpot_ms"]} for c in result["cases"]],
    }, indent=2))
