#!/usr/bin/env python3
"""Freeze and evaluate the unified analytical model on five single-chip 27-way studies.

Run ``--freeze`` before ``--evaluate``. Prediction generation does not read timing or
admission archives. Evaluation joins that immutable prediction file to completed
hardware records, admits performance rows independently of numerical admission,
and requires the observed S grid/program to match the frozen current mapping.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/placement_throughput"))

import evaluate_unified_dis_replay as unified  # noqa: E402
from models.tt_transformers.tt.auto_shard.cost_model import (  # noqa: E402
    block_execution,
    joint_selection,
    local_analytical,
    mesh_selection,
    sharding,
)
from models.tt_transformers.tt.auto_shard.cost_model.workload import (  # noqa: E402
    AttentionLayer,
    SequenceWorkload,
    Workload,
)


PREDICTION_PATH = ROOT / "docs/data-placement/results/unified-27way-single-chip-predictions-20261208.json"
RESULT_PATH = ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json"
STUDY_DIRS = {
    "Qwen2.5-1.5B": "qwen15-1x1-27way-20261207",
    "Llama-3.2-1B": "llama32-1x1-27way-20261207",
    "Phi-3.5-mini-instruct": "phi35-1x1-27way-20261207",
    "Llama-3.1-8B": "llama31-1x1-27way-20261207",
    "Qwen2.5-7B": "qwen7-1x1-27way-20261207",
}
ROLES = ("residual", "attention", "mlp")
OPTIONS = ("dram", "l1", "auto")  # auto is the current shape-driven S strategy
PROMPT_LENGTHS = (128, 2048)
DECODED_TOKENS = 128
TIMED_TOKENS = DECODED_TOKENS - 1  # timer excludes decode iteration zero
GRID_RE = re.compile(r'"end":\{"x":(\d+),"y":(\d+)\}')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_sources() -> dict[str, str]:
    relative = (
        "models/tt_transformers/tt/auto_shard/cost_model/block_execution.py",
        "models/tt_transformers/tt/auto_shard/cost_model/cost_models.py",
        "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py",
        "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py",
        "models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py",
        "models/tt_transformers/tt/auto_shard/width_shard_cost.py",
        "models/tt_transformers/tt/auto_shard/act_layout.py",
        "models/tt_transformers/tt/auto_shard/local_layout.py",
        "models/tt_transformers/tt/auto_shard/mlp_local_layout.py",
        "models/tt_transformers/tt/auto_shard/attention_local_layout.py",
    )
    return {path: sha(ROOT / path) for path in relative}


def candidate_names() -> tuple[str, ...]:
    return tuple(
        f"r_{residual}__a_{attention}__m_{mlp}"
        for residual in OPTIONS
        for attention in OPTIONS
        for mlp in OPTIONS
    )


def _role_mappings(mapping) -> dict:
    result = {}
    for role in ROLES:
        role_map = getattr(mapping, role, None) if mapping is not None else None
        result[role] = None if role_map is None else asdict(role_map)
    return result


def freeze_predictions(output: Path = PREDICTION_PATH) -> dict:
    """Produce predictions without opening any measured-result files."""
    registry = block_execution.registry(include_shape_driven=True)
    names = candidate_names()
    missing = set(names) - set(registry)
    if missing:
        raise RuntimeError(f"Unified registry lacks basic 27-way candidates: {sorted(missing)}")

    resources = local_analytical.HardwareResources()
    dtypes = local_analytical.TensorDtypeSpec()
    models = {}
    for model_key, study_dir in STUDY_DIRS.items():
        ms = unified.MODELS[model_key]
        mesh_shape = (1, 1)
        attention = sharding.Placement(None, None)
        mlp = sharding.Placement(None, None)
        host_args, _, padded_hidden = unified._host_context_for(
            ms, mesh_shape, unified._decode_workload(ms, 1)
        )
        identity = local_analytical.preopen_identity(host_args, mesh_shape, padded_hidden)
        model_shapes = mesh_selection._candidate_model(
            unified._model_shapes_for(ms),
            Workload(((SequenceWorkload(0, 0, 0),),), TIMED_TOKENS, 1, (AttentionLayer(),) * ms.layers),
            mesh_shape,
        )
        mesh_plan = mesh_selection.PLANS[mesh_shape]
        beta = mesh_selection._beta(mesh_shape, mesh_plan)
        qkv_width = (ms.n_heads + 2 * ms.n_kv_heads) * ms.head_dim

        workload_predictions = {}
        for prompt_length in PROMPT_LENGTHS:
            workload = Workload(
                ((SequenceWorkload(prompt_length, 0, prompt_length + 1),),),
                TIMED_TOKENS,
                1,
                (AttentionLayer(),) * ms.layers,
                ((1, 1024),),
            )
            baseline_seconds = joint_selection._analytical_seconds(
                mesh_plan, model_shapes, workload, attention, mlp, beta
            )
            local_shapes = local_analytical.local_operation_shapes(
                ms.dim,
                padded_hidden,
                ms.n_heads,
                ms.n_kv_heads,
                ms.head_dim,
                ms.layers,
                TIMED_TOKENS,
                mesh=mesh_shape,
                attention=attention,
                mlp=mlp,
                batch=1,
                norm_per_module_residual=ms.norm_per_module_residual,
            )
            rows = {}
            for name in names:
                candidate = registry[name]
                row = {
                    "policy": asdict(candidate.policy),
                    "feasible": False,
                    "rejection": None,
                    "predicted_ms_per_decode_token": None,
                    "local_delta_ms_per_decode_token": None,
                    "resolved_roles": {},
                }
                try:
                    resolved = local_analytical.resolve_shape_driven_candidate(
                        candidate, identity, attention, mlp
                    )
                    reason = local_analytical.rejection(resolved, identity, attention, mlp)
                    if reason:
                        row["rejection"] = reason
                        rows[name] = row
                        continue
                    mapping = local_analytical.resolved_execution_mapping_for(
                        resolved, local_shapes, dtypes, resources
                    )
                    breakdown = local_analytical.estimate_local_cost(
                        local_shapes,
                        dtypes,
                        resources,
                        resolved.policy,
                        resolved_execution_mapping=mapping,
                    )
                    delta_seconds = breakdown.total_delta_seconds
                    row.update(
                        feasible=True,
                        policy=asdict(resolved.policy),
                        local_delta_ms_per_decode_token=delta_seconds / TIMED_TOKENS * 1000.0,
                        predicted_ms_per_decode_token=(baseline_seconds + delta_seconds)
                        / TIMED_TOKENS
                        * 1000.0,
                        resolved_roles=_role_mappings(mapping),
                        local_cost_breakdown=asdict(breakdown),
                    )
                except (ValueError, ZeroDivisionError) as error:
                    row["rejection"] = f"{type(error).__name__}: {error}"
                rows[name] = row
            workload_predictions[str(prompt_length)] = {
                "decode_tokens_requested": DECODED_TOKENS,
                "timed_decode_tokens": TIMED_TOKENS,
                "context_start_for_timed_decode": prompt_length + 1,
                "analytical_ddd_baseline_ms_per_decode_token": baseline_seconds
                / TIMED_TOKENS
                * 1000.0,
                "candidates": rows,
            }
        models[model_key] = {
            "study_dir": study_dir,
            "model_dimensions": asdict(ms),
            "mesh": list(mesh_shape),
            "attention_weight_placement": [None, None],
            "mlp_weight_placement": [None, None],
            "identity": identity,
            "local_operation_shapes": asdict(local_shapes),
            "workloads": workload_predictions,
        }

    result = {
        "schema": "unified_27way_frozen_predictions_v1",
        "prediction_stage": "pre-measurement-join; timing archives were not read by freeze_predictions",
        "note": "The hardware runs predate this freeze. This is a frozen retrospective replay of the current unfitted model, not a prospective held-out study.",
        "source_commit": __import__("subprocess").check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_sha256": current_sources(),
        "hardware_resources_unfitted": asdict(resources),
        "candidate_semantics": {"dram": "DRAM interleaved", "l1": "L1 interleaved", "auto": "L1 shape-driven width-sharded"},
        "candidate_names": list(names),
        "models": models,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _observed_grid(memory: str):
    match = GRID_RE.search(memory or "")
    return None if match is None else [int(match.group(1)) + 1, int(match.group(2)) + 1]


def _expected_option(candidate_name: str, role: str) -> str:
    return candidate_name.split("__")[ROLES.index(role)].split("_")[1]


def _check_observation_match(candidate_name: str, frozen_candidate: dict, admission_runs: list[dict]) -> tuple[bool, list[str]]:
    reasons = []
    resolved = frozen_candidate["resolved_roles"]
    for run in admission_runs:
        if run.get("execution_status") != "passed" or not run.get("placement_match"):
            reasons.append(f"{run.get('mode')} P={run.get('prompt_length')}: execution/placement gate failed")
            continue
        if run.get("mode") == "trace" and not run.get("trace", {}).get("passed", False):
            reasons.append(f"trace P={run.get('prompt_length')}: replay mismatch")
        role_rows = {}
        for obs in run.get("placement_observations", []):
            role_rows.setdefault(obs.get("role"), []).append(obs)
        for role in ROLES:
            option = _expected_option(candidate_name, role)
            expected_memory = "BufferType::DRAM" if option == "dram" else "BufferType::L1"
            observations = role_rows.get(role, [])
            if not observations:
                reasons.append(f"{run.get('mode')} P={run.get('prompt_length')}: no {role} observation")
                continue
            for obs in observations:
                memory = obs.get("memory", "")
                if expected_memory not in memory:
                    reasons.append(f"{role} requested {option}, observed memory mismatch")
                    break
                if option != "auto":
                    if "TensorMemoryLayout::INTERLEAVED" not in memory:
                        reasons.append(f"{role} requested interleaved {option}, observed non-interleaved layout")
                        break
                    continue
                role_map = resolved.get(role)
                if not role_map:
                    reasons.append(f"{role} S mapping missing from frozen prediction")
                    break
                if role == "residual":
                    if "TensorMemoryLayout::WIDTH_SHARDED" not in memory:
                        reasons.append("residual requested S, observed non-width-sharded memory layout")
                        break
                    if _observed_grid(memory) != role_map["storage_grid"]:
                        reasons.append(
                            f"residual grid mismatch observed={_observed_grid(memory)} expected={role_map['storage_grid']}"
                        )
                        break
                else:
                    plan = obs.get("projection_plan")
                    if not plan:
                        reasons.append(f"{role} S execution plan not observed")
                        break
                    if plan.get("grid") != role_map["storage_grid"]:
                        reasons.append(f"{role} grid mismatch observed={plan.get('grid')} expected={role_map['storage_grid']}")
                        break
                    expected_program = role_map.get("program_config") or {}
                    for key, value in expected_program.items():
                        if plan.get(key) != value:
                            reasons.append(f"{role} program {key} mismatch observed={plan.get(key)} expected={value}")
                            break
                    if reasons:
                        break
                    # The projection plan records the selected high-level
                    # blocks. Reuse an old timing only when the runtime also
                    # recorded its actual TTNN program and any fallback.
                    programs = obs.get("program_observations")
                    if not programs:
                        reasons.append(f"{role} actual TTNN program/fallback was not recorded")
                        break
                    for stage, program in programs.items():
                        if program.get("fallback_count", 0):
                            reasons.append(f"{role}/{stage} used a fallback program")
                            break
                        if program.get("explicit_program_count", 0) <= 0:
                            reasons.append(f"{role}/{stage} explicit program use was not observed")
                            break
                        if program.get("requested_grid") != role_map["storage_grid"]:
                            reasons.append(
                                f"{role}/{stage} requested grid {program.get('requested_grid')} "
                                f"differs from frozen {role_map['storage_grid']}"
                            )
                            break
                        if program.get("actual_compute_grid") != role_map["compute_grid"]:
                            reasons.append(
                                f"{role}/{stage} actual compute grid {program.get('actual_compute_grid')} "
                                f"differs from frozen {role_map['compute_grid']}"
                            )
                            break
                        if not program.get("requested_program_config"):
                            reasons.append(f"{role}/{stage} actual TTNN program config was not recorded")
                            break
                    if reasons:
                        break
    return not reasons, reasons


def _rank(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=lambda key: values[key])
    ranks = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and values[ordered[j + 1]] == values[ordered[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for key in ordered[i : j + 1]:
            ranks[key] = rank
        i = j + 1
    return ranks


def _spearman(predicted: dict[str, float], measured: dict[str, float]) -> float | None:
    common = sorted(set(predicted) & set(measured))
    if len(common) < 2:
        return None
    x, y = _rank({key: predicted[key] for key in common}), _rank({key: measured[key] for key in common})
    mx, my = statistics.mean(x.values()), statistics.mean(y.values())
    numerator = sum((x[key] - mx) * (y[key] - my) for key in common)
    denominator = math.sqrt(sum((x[key] - mx) ** 2 for key in common) * sum((y[key] - my) ** 2 for key in common))
    return numerator / denominator if denominator else None


def _summarize(model_name: str, prompt_length: int, candidates: dict[str, dict]) -> dict:
    performance = {
        name: row
        for name, row in candidates.items()
        if row.get("performance_eligible") and row.get("timing_median_ms") is not None and row.get("predicted_ms") is not None
    }
    if not performance:
        return {"model": model_name, "prompt_length": prompt_length, "performance_candidate_count": 0}
    measured = {name: row["timing_median_ms"] for name, row in performance.items()}
    predicted = {name: row["predicted_ms"] for name, row in performance.items()}
    measured_winner = min(measured, key=measured.get)
    predicted_winner = min(predicted, key=predicted.get)
    fastest = measured[measured_winner]
    baseline = measured.get("r_dram__a_dram__m_dram")
    always_idi = measured.get("r_l1__a_dram__m_l1")
    always_iii = measured.get("r_l1__a_l1__m_l1")
    random_mean = statistics.mean(measured.values())
    return {
        "model": model_name,
        "prompt_length": prompt_length,
        "performance_candidate_count": len(performance),
        "predicted_winner": predicted_winner,
        "measured_winner": measured_winner,
        "selected_regret_pct": (measured[predicted_winner] / fastest - 1.0) * 100.0,
        "spearman": _spearman(predicted, measured),
        "predicted_top3": sorted(predicted, key=predicted.get)[:3],
        "top1_correct": predicted_winner == measured_winner,
        "top3_contains_winner": measured_winner in sorted(predicted, key=predicted.get)[:3],
        "measured_spread_pct": (max(measured.values()) / fastest - 1.0) * 100.0,
        "ddd_speedup_pct": None if baseline is None else (baseline / fastest - 1.0) * 100.0,
        "always_idi_regret_pct": None if always_idi is None else (always_idi / fastest - 1.0) * 100.0,
        "always_iii_regret_pct": None if always_iii is None else (always_iii / fastest - 1.0) * 100.0,
        "random_uniform_expected_regret_pct": (random_mean / fastest - 1.0) * 100.0,
        "random_uniform_candidate_mean_ms": random_mean,
    }


def evaluate(
    prediction_path: Path = PREDICTION_PATH,
    output: Path = RESULT_PATH,
    *,
    allow_source_drift: bool = False,
) -> dict:
    predictions = json.loads(prediction_path.read_text())
    if predictions.get("schema") != "unified_27way_frozen_predictions_v1":
        raise ValueError("Unsupported or unfrozen prediction artifact")
    if not allow_source_drift and predictions["source_sha256"] != current_sources():
        raise RuntimeError("Cost-model sources changed after predictions were frozen")

    rows_by_cell = {}
    summaries = []
    for model_name, study_dir in STUDY_DIRS.items():
        study = ROOT / "experiments/placement_throughput/block_hardware_results" / study_dir
        admission = json.loads(gzip.open(study / "admission.json.gz", "rt").read())
        identity = admission["identity"]
        source_hashes = identity.get("execution_sources", {})
        source_match = {
            name: source_hashes.get(name) == digest
            for name, digest in predictions["source_sha256"].items()
        }
        timing_records = {}
        for spec_path in sorted((study / "runs").glob("*/spec.json")):
            spec = json.loads(spec_path.read_text())
            if spec.get("mode") != "timing" or spec.get("candidate") not in predictions["candidate_names"]:
                continue
            if spec.get("prompt_length") not in PROMPT_LENGTHS:
                continue
            state_path = spec_path.with_name("state.json")
            result_path = spec_path.with_name("result.json")
            state = json.loads(state_path.read_text())
            result = json.loads(result_path.read_text())
            key = (spec["candidate"], int(spec["prompt_length"]))
            timing_records.setdefault(key, []).append({"spec": spec, "state": state, "result": result})

        current_s_candidates = {}
        current_s_identity = None
        current_s_summary_path = (
            ROOT / "experiments/placement_throughput/block_hardware_results"
            / study_dir.replace("-20261207", "-current-s-20261208")
            / "current-s-summary.json"
        )
        if current_s_summary_path.exists():
            current_s_data = json.loads(current_s_summary_path.read_text())
            if current_s_data.get("prediction_sha256") == sha(prediction_path):
                current_s_candidates = current_s_data.get("candidates", {})
                current_s_identity = current_s_data.get("probe_identity")

        per_model = {}
        for prompt_length in PROMPT_LENGTHS:
            frozen = predictions["models"][model_name]["workloads"][str(prompt_length)]["candidates"]
            candidates = {}
            for name in predictions["candidate_names"]:
                plan = frozen[name]
                val = admission["candidate_matrix"].get(name, {})
                gate_runs = [run for run in val.get("runs", []) if run.get("prompt_length") == prompt_length]
                execution_checks_pass = bool(gate_runs) and all(
                    run.get("execution_status") == "passed" and run.get("placement_match")
                    and (run.get("mode") != "trace" or run.get("trace", {}).get("passed", False))
                    for run in gate_runs
                )
                mapping_match, mapping_reasons = (False, ["analytical candidate is infeasible"])
                if plan.get("feasible"):
                    mapping_match, mapping_reasons = _check_observation_match(name, plan, gate_runs)

                runs = timing_records.get((name, prompt_length), [])
                passed_values = []
                identity_match = True
                fallback_markers = []
                for item in runs:
                    result = item["result"]
                    state = item["state"]
                    if state.get("status") != "passed" or result.get("status") != "passed":
                        continue
                    identity_match &= result.get("identity") == identity
                    if result.get("policy") != item["spec"].get("policy", result.get("policy")):
                        fallback_markers.append("result policy differs from requested spec")
                    if any(key in result for key in ("fallback", "fallback_reason")):
                        fallback_markers.append("runtime reported fallback")
                    value = result.get("tpot_ms")
                    if value is not None and math.isfinite(float(value)):
                        passed_values.append(float(value))
                sample_count_ok = len(passed_values) >= 3
                performance_eligible = bool(
                    plan.get("feasible") and execution_checks_pass and mapping_match
                    and sample_count_ok and identity_match and not fallback_markers
                )
                measurement_source = str(study.relative_to(ROOT))
                measurement_commit = identity.get("git_commit")
                row_source_match = source_match
                num_strict_adm = val.get("strict_profile_eligible", False)
                num_status = val.get("status")
                num_strict_passed = val.get("strict_numerical_passed", False)

                # Overlay exact current-S source-matched measurements when historical rows mismatched.
                cs_row = (
                    current_s_candidates.get(name, {})
                    .get("workloads", {})
                    .get(str(prompt_length))
                )
                if not performance_eligible and cs_row and plan.get("feasible"):
                    eager_adm = cs_row.get("admission", {}).get("eager", {})
                    trace_adm = cs_row.get("admission", {}).get("trace", {})
                    cs_exec_ok = (
                        eager_adm.get("status") == "passed"
                        and trace_adm.get("status") == "passed"
                        and bool(trace_adm.get("trace_correctness", {}).get("passed", False))
                    )
                    cs_map_ok = bool(cs_row.get("mapping_match"))
                    cs_vals = [float(v) for v in cs_row.get("measured_values_ms", []) if math.isfinite(float(v))]
                    cs_timings = [t for t in cs_row.get("timings", []) if t.get("status") == "passed"]
                    def _id_match(a: dict, b: dict) -> bool:
                        if not allow_source_drift:
                            return a == b
                        ignored = {"execution_sources", "git_commit"}
                        return {k: v for k, v in a.items() if k not in ignored} == {
                            k: v for k, v in b.items() if k not in ignored
                        }

                    cs_id_ok = bool(current_s_identity) and all(
                        _id_match(t.get("identity", {}), current_s_identity) for t in cs_timings
                    )
                    if cs_exec_ok and cs_map_ok and len(cs_vals) >= 3 and cs_id_ok:
                        execution_checks_pass = True
                        mapping_match = True
                        mapping_reasons = []
                        passed_values = cs_vals
                        identity_match = True
                        fallback_markers = []
                        sample_count_ok = True
                        performance_eligible = True
                        measurement_source = str(current_s_summary_path.parent.relative_to(ROOT))
                        measurement_commit = current_s_identity.get("git_commit")
                        cs_hashes = current_s_identity.get("execution_sources", {})
                        row_source_match = {
                            k: cs_hashes.get(k) == digest
                            for k, digest in predictions["source_sha256"].items()
                        }
                        num_strict_adm = bool(cs_row.get("strict_numerical_pass", False))
                        num_strict_passed = num_strict_adm
                        num_status = "passed" if num_strict_adm else "execution_pass_numerical_discrepancy"

                matrix_row = {
                    "policy": name,
                    "placement_code": "".join(token.split("_")[1].upper() for token in name.split("__")),
                    "predicted_ms": plan.get("predicted_ms_per_decode_token"),
                    "predicted_local_delta_ms": plan.get("local_delta_ms_per_decode_token"),
                    "predicted_best_rank": None,
                    "resolved_roles": plan.get("resolved_roles"),
                    "structurally_feasible": plan.get("feasible", False),
                    "feasibility_reason": plan.get("rejection"),
                    "execution_pass": execution_checks_pass,
                    "actual_mapping_match": mapping_match,
                    "mapping_mismatch_reasons": mapping_reasons,
                    "timing_samples_ms": passed_values,
                    "timing_sample_count": len(passed_values),
                    "timing_median_ms": statistics.median(passed_values) if passed_values else None,
                    "timing_stdev_ms": statistics.stdev(passed_values) if len(passed_values) > 1 else 0.0,
                    "timing_cv": (statistics.stdev(passed_values) / statistics.mean(passed_values)) if len(passed_values) > 1 and statistics.mean(passed_values) else None,
                    "timing_run_config_identity_match": identity_match,
                    "fallback_markers": fallback_markers,
                    "numerical_strict_admission": num_strict_adm,
                    "numerical_execution_status": num_status,
                    "strict_numerical_passed": num_strict_passed,
                    "performance_eligible": performance_eligible,
                    "eligible_reason": None if performance_eligible else "; ".join(
                        (["infeasible"] if not plan.get("feasible") else [])
                        + (["execution/placement/trace admission failed"] if not execution_checks_pass else [])
                        + (mapping_reasons if not mapping_match else [])
                        + ([f"fewer than three passed timings ({len(passed_values)})"] if not sample_count_ok else [])
                        + (["timing run identity differs from admission probe"] if not identity_match else [])
                        + fallback_markers
                    ),
                    "measurement_source": measurement_source,
                    "measurement_source_commit": measurement_commit,
                    "source_hash_match": row_source_match,
                }
                candidates[name] = matrix_row
            # Rank fields are added only after the eligibility set is frozen.
            pred_values = {k: v["predicted_ms"] for k, v in candidates.items() if v["performance_eligible"]}
            pred_order = sorted(pred_values, key=pred_values.get)
            for rank, name in enumerate(pred_order, start=1):
                candidates[name]["predicted_best_rank"] = rank
            per_model[str(prompt_length)] = candidates
            summaries.append(_summarize(model_name, prompt_length, candidates))
        rows_by_cell[model_name] = {
            "study_directory": str(study.relative_to(ROOT)),
            "measurement_identity": identity,
            "source_hash_match": source_match,
            "workloads": per_model,
        }

    result = {
        "schema": "unified_27way_performance_evaluation_v1",
        "frozen_prediction_file": str(prediction_path.relative_to(ROOT)),
        "frozen_prediction_sha256": sha(prediction_path),
        "measurement_note": "Historical timing studies were completed before the frozen current-model predictions. Rows are reusable only when per-role observed layout/grid/program, workload and runtime identity match. This retrospective replay is not a prospective blind test.",
        "performance_admission": "Execution, placement, eager/trace, timing reliability, and exact current S mapping are required. Strict DRAM-relative numerical admission is recorded separately and is not an eligibility gate here.",
        "candidate_semantics": predictions["candidate_semantics"],
        "prompt_lengths": list(PROMPT_LENGTHS),
        "decode_tokens_requested": DECODED_TOKENS,
        "timed_decode_tokens": TIMED_TOKENS,
        "models": rows_by_cell,
        "summaries": summaries,
        "aggregate": {
            "cell_count": len(summaries),
            "complete_27_candidate_cells": sum(row.get("performance_candidate_count") == 27 for row in summaries),
            "mean_regret_pct": statistics.mean(row["selected_regret_pct"] for row in summaries if row.get("selected_regret_pct") is not None) if any(row.get("selected_regret_pct") is not None for row in summaries) else None,
            "mean_spearman": statistics.mean(row["spearman"] for row in summaries if row.get("spearman") is not None) if any(row.get("spearman") is not None for row in summaries) else None,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Generate predictions without reading study archives")
    parser.add_argument("--evaluate", action="store_true", help="Join frozen predictions to completed measurements")
    parser.add_argument("--predictions", type=Path, default=PREDICTION_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-source-drift", action="store_true")
    args = parser.parse_args()
    if args.freeze == args.evaluate:
        parser.error("choose exactly one of --freeze or --evaluate")
    if args.freeze:
        result = freeze_predictions(args.output or args.predictions)
        print(f"Froze {len(result['candidate_names'])} candidates x {len(result['models'])} models at {args.output or args.predictions}")
    else:
        result = evaluate(args.predictions, args.output or RESULT_PATH, allow_source_drift=args.allow_source_drift)
        print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
