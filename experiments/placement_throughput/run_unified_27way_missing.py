#!/usr/bin/env python3
"""Run exact current S mappings missing from the historical single-chip matrix.

This is a resumable, serial hardware queue. It pins the per-role policies from
the frozen unified-model artifact, records eager/trace execution and actual
program/fallback observations, then collects three TPOT repetitions at each of
the two already-used prompt lengths. DRAM-relative numerical failures are
saved as metrics and never stop a performance timing row.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/placement_throughput"))

import block_placement as bp  # noqa: E402
import evaluate_unified_27way as ev  # noqa: E402
from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency  # noqa: E402
from models.tt_transformers.tt.auto_shard.cost_model import block_execution  # noqa: E402


PREDICTIONS = ROOT / "docs/data-placement/results/unified-27way-single-chip-predictions-20261208.json"
EVALUATION = ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json"
QUEUE_STATE = ROOT / "docs/data-placement/results/unified-27way-current-s-queue-20261208.json"
RESULT_ROOT = ROOT / "experiments/placement_throughput/block_hardware_results"
PROMPTS = (128, 2048)
REPETITIONS = 3
MAX_INFRA_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 5
TRANSIENT_RE = re.compile(
    r"heartbeat|ethernet|forwarding direction|fabric|topology discovery|timeout|active owners|hardware busy",
    re.I,
)


def load_json(path: Path):
    return json.loads(path.read_text())


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _missing_plan() -> dict:
    result = load_json(EVALUATION)
    pred = load_json(PREDICTIONS)
    missing = {}
    for model_name, model_row in result["models"].items():
        candidate_names = set()
        for prompt in map(str, PROMPTS):
            for name, row in model_row["workloads"][prompt].items():
                if not row["actual_mapping_match"]:
                    candidate_names.add(name)
        missing[model_name] = {
            "study_id": pred["models"][model_name]["study_dir"],
            "study_dir": pred["models"][model_name]["study_dir"].replace(
                "-20261207", "-current-s-20261208"
            ),
            "candidates": sorted(candidate_names),
            "policies": {
                name: pred["models"][model_name]["workloads"]["128"]["candidates"][name]["policy"]
                for name in sorted(candidate_names)
            },
        }
    return missing


def _study_root(study_id: str) -> Path:
    return RESULT_ROOT / study_id


def _make_opts(study_dir: Path, old_manifest: dict, allow_source_drift: bool = False) -> SimpleNamespace:
    config = old_manifest["config"]
    return SimpleNamespace(
        stage="probe",
        directory=study_dir,
        checkpoint=Path(config["checkpoint"]),
        python=config["python"],
        runtime_root=Path(config["runtime_root"]) if config.get("runtime_root") else None,
        cache_dir=Path(config["cache_dir"]),
        device=int(config.get("device", 0)),
        mesh_device="N150",
        objective=config.get("objective", "memory_first"),
        seed=int(config.get("seed", 4821)),
        timeout=int(config.get("timeout", 1800)),
        include_shards=False,
        include_experimental=False,
        include_direct_l1=False,
        include_shape_driven=True,
        candidate=[],
        capability_study=True,
        admission_lengths=list(PROMPTS),
        allow_source_drift=allow_source_drift,
    )


def _run_id(manifest: dict, spec: dict) -> str:
    return bp.model.digest(dict(manifest=bp.model.digest(manifest), spec=spec))[:24]


def _retryable_state(state: dict | None, error: BaseException | None = None) -> bool:
    if state and state.get("status") == "rejected":
        return False
    reason = str(error or "")
    if state:
        reason += " " + str(state.get("result", {}).get("reason", ""))
    return bool(TRANSIENT_RE.search(reason))


def run_idempotent(study_dir: Path, manifest: dict, spec: dict) -> dict:
    """Run or recover a single child, preserving all attempt-specific logs."""
    for attempt in range(MAX_INFRA_ATTEMPTS):
        attempt_spec = dict(spec, attempt=attempt)
        run_id = _run_id(manifest, attempt_spec)
        state_path = study_dir / "runs" / run_id / "state.json"
        if state_path.exists():
            saved = load_json(state_path)
            if saved.get("status") in ("passed", "rejected"):
                return saved
            if saved.get("status") == "failed" and not _retryable_state(saved):
                return saved
        try:
            return bp.run_child(study_dir, manifest, attempt_spec)
        except (RuntimeError, OSError, TimeoutError) as error:
            state = load_json(state_path) if state_path.exists() else None
            if not _retryable_state(state, error) or attempt + 1 >= MAX_INFRA_ATTEMPTS:
                return state or {"status": "failed", "reason": str(error), "run_id": run_id}
            time.sleep(RETRY_DELAY_SECONDS)
    raise AssertionError("unreachable retry loop")


def _compact_run(state: dict) -> dict:
    result = state.get("result", {})
    return {
        "status": state.get("status"),
        "run_id": state.get("run_id"),
        "exit_code": state.get("exit_code"),
        "result_sha256": state.get("result_sha256"),
        "reason": result.get("reason"),
        "identity": result.get("identity"),
        "policy": result.get("policy"),
        "layout_observations": result.get("layout_observations", []),
        "baseline_metrics": result.get("baseline_metrics", {}),
        "trace_metrics": result.get("trace_metrics", {}),
        "trace_correctness": result.get("trace_correctness", {}),
        "numerical_status": result.get("status"),
        "tpot_ms": result.get("tpot_ms"),
        "timed_steps": result.get("timed_steps"),
        "timed_history_bounds": result.get("timed_history_bounds"),
    }


def _base_spec(directory: Path, manifest: dict, mode: str, prompt: int, *, plan_id: str, policy: dict, **extra):
    spec = bp.spec_for(
        directory,
        manifest,
        mode,
        candidate=None,
        prompt_length=prompt,
        **extra,
    )
    spec["plan_id"] = plan_id
    spec["manual_policy"] = policy
    return spec


def _fresh_or_saved_probe(directory: Path, manifest: dict, allow_source_drift: bool = False) -> dict:
    probe_file = directory / "probe.json"
    if probe_file.exists():
        probe = load_json(probe_file)
        if not allow_source_drift and probe.get("identity", {}).get("execution_sources") != block_execution.execution_sources():
            raise RuntimeError(f"Saved probe source identity changed: {directory}")
        return probe
    # One-chip health check. This must pass before any model allocation.
    lock = __import__("experiments.activation_residency.synthetic_hardware", fromlist=["idle_lock"]).idle_lock()
    try:
        preflight = bp.run_preflight(manifest["config"].get("runtime_root"), directory / "fabric-preflight.json")
    finally:
        lock.close()
    if not preflight.get("ok"):
        raise RuntimeError(f"Single-chip preflight failed: {preflight}")
    state = run_idempotent(directory, manifest, bp.spec_for(directory, manifest, "probe"))
    if state.get("status") != "passed":
        raise RuntimeError(f"Single-chip probe failed: {state.get('result', {}).get('reason')}")
    probe = state["result"]
    bp.save(probe_file, probe)
    return probe


def _index_passed_runs(study_dir: Path) -> dict:
    indexed = {}
    runs_dir = study_dir / "runs"
    if not runs_dir.exists():
        return indexed
    for stf in runs_dir.glob("*/state.json"):
        try:
            st = load_json(stf)
        except Exception:
            continue
        if st.get("status") != "passed":
            continue
        sp = st.get("spec", {})
        cid = sp.get("plan_id") or sp.get("candidate")
        prompt = sp.get("prompt_length")
        mode = sp.get("mode")
        if cid and prompt is not None and mode:
            key = (cid, int(prompt), mode, sp.get("repetition"))
            indexed[key] = st
    return indexed


def _cached_state(directory: Path, manifest: dict, spec: dict) -> dict | None:
    for attempt in range(MAX_INFRA_ATTEMPTS):
        spec_with_attempt = dict(spec, attempt=attempt)
        state_path = directory / "runs" / _run_id(manifest, spec_with_attempt) / "state.json"
        if state_path.exists():
            state = load_json(state_path)
            if state.get("status") in ("passed", "rejected"):
                return state
            if state.get("status") == "failed" and not _retryable_state(state):
                return state
    return None


def _execute_cached(directory: Path, manifest: dict, spec: dict) -> dict:
    saved = _cached_state(directory, manifest, spec)
    return saved if saved is not None else run_idempotent(directory, manifest, spec)


def _check_missing_cell(plan: dict, admission: dict, model_layers: int) -> tuple[bool, list[str]]:
    # Reuse the same checks as the frozen-evaluation join, plus full layer
    # coverage to prevent one observed layer standing in for a decoder-wide run.
    adapted = []
    for mode_name in ("eager", "trace"):
        state = admission[mode_name]
        result = state.get("result", {})
        adapted.append({
            "mode": mode_name,
            "prompt_length": admission["prompt_length"],
            "execution_status": "passed" if state.get("status") == "passed" else state.get("status"),
            "placement_match": bool(result.get("layout_observations")),
            "placement_observations": result.get("layout_observations", []),
            "trace": result.get("trace_correctness", {}),
        })
    ok, reasons = ev._check_observation_match(admission["candidate"], plan, adapted)
    for mode in adapted:
        by_role = {}
        for observation in mode["placement_observations"]:
            by_role.setdefault(observation.get("role"), set()).add(observation.get("layer"))
        for role in ev.ROLES:
            option = ev._expected_option(admission["candidate"], role)
            if option != "dram" and by_role.get(role, set()) != set(range(model_layers)):
                reasons.append(
                    f"{mode['mode']}: {role} observed layers {sorted(by_role.get(role, set()))}, "
                    f"expected all {model_layers}"
                )
    return ok and not reasons, reasons


def _checkpoint_summary(state: dict, *, model_name: str, study_dir: Path, candidate: str,
                        prompt: int, stage: str, repetition: int | None = None):
    model_row = state["models"].setdefault(model_name, {"study_directory": str(study_dir.relative_to(ROOT)), "candidates": {}})
    candidate_row = model_row["candidates"].setdefault(candidate, {"policy": None, "workloads": {}})
    workload = candidate_row["workloads"].setdefault(str(prompt), {"admission": {}, "timings": []})
    if stage in ("eager", "trace"):
        workload["admission"][stage] = _compact_run(state["current_run"])
    elif stage == "timing":
        compact = _compact_run(state["current_run"])
        compact["repetition"] = repetition
        workload["timings"] = [x for x in workload["timings"] if x.get("repetition") != repetition]
        workload["timings"].append(compact)
        workload["timings"].sort(key=lambda row: row["repetition"])


def run_queue(
    *,
    plan_only: bool = False,
    limit_candidates: int | None = None,
    models: list[str] | None = None,
    queue_state_path: Path = QUEUE_STATE,
    allow_source_drift: bool = False,
):
    queue_state_path = Path(queue_state_path)
    predictions = load_json(PREDICTIONS)
    if predictions.get("source_sha256") != ev.current_sources():
        if not allow_source_drift:
            raise RuntimeError("The analytical source changed after predictions were frozen")
        current_preds = ev.freeze_predictions(Path("/tmp/check_27way_preds_live.json"))
        for model_name, model_row in predictions["models"].items():
            for prompt_key, workload_row in model_row["workloads"].items():
                curr_workload = current_preds["models"][model_name]["workloads"][prompt_key]
                for cand_name, cand_row in workload_row["candidates"].items():
                    curr_cand = curr_workload["candidates"][cand_name]
                    if (
                        abs(cand_row.get("predicted_tpot_ms", 0.0) - curr_cand.get("predicted_tpot_ms", 0.0)) > 1e-9
                        or cand_row.get("rejection") != curr_cand.get("rejection")
                    ):
                        raise RuntimeError(
                            f"Analytical predictions drifted for {model_name} P={prompt_key} {cand_name}"
                        )
    missing = _missing_plan()
    if models:
        missing = {m: v for m, v in missing.items() if m in models}
    if limit_candidates is not None:
        remaining = limit_candidates
        for row in missing.values():
            row["candidates"] = row["candidates"][:remaining]
            row["policies"] = {key: row["policies"][key] for key in row["candidates"]}
            remaining = max(0, remaining - len(row["candidates"]))
    plan_data = {
        "schema": "unified_27way_missing_current_s_plan_v1",
        "source_commit": predictions["source_commit"],
        "prediction_sha256": ev.sha(PREDICTIONS),
        "required_candidate_count": sum(len(row["candidates"]) for row in missing.values()),
        "models": missing,
    }
    if plan_only:
        print(json.dumps({
            "missing_candidate_count": plan_data["required_candidate_count"],
            "per_model": {model: len(row["candidates"]) for model, row in missing.items()},
        }, indent=2))
        # A dry-run must never replace a resumable queue checkpoint.
        return

    if queue_state_path.exists():
        state = load_json(queue_state_path)
        if state.get("prediction_sha256") != plan_data["prediction_sha256"]:
            raise RuntimeError("Queue state belongs to a different frozen prediction artifact")
    else:
        state = {**plan_data, "status": "running", "completed_cells": [], "failed_cells": [], "models": {}}
    state["status"] = "running"
    save_json(queue_state_path, state)

    # Fresh DDD snapshots and token paths are reused across every candidate in
    # each model/prompt cohort. These files are deleted after all candidate
    # eager/trace checks for that cohort have finished.
    for model_name, row in missing.items():
        if not row["candidates"]:
            continue
        old_dir = _study_root(row["study_id"])
        old_manifest = load_json(old_dir / "manifest.json")
        study_dir = RESULT_ROOT / row["study_dir"]
        opts = _make_opts(study_dir, old_manifest, allow_source_drift=allow_source_drift)
        study_dir.mkdir(parents=True, exist_ok=True)
        manifest = bp.manifest_for(opts)
        state["models"].setdefault(model_name, {"study_directory": str(study_dir.relative_to(ROOT)), "candidates": {}})
        try:
            probe = _fresh_or_saved_probe(study_dir, manifest, allow_source_drift=allow_source_drift)
        except Exception as error:
            state["failed_cells"].append({"model": model_name, "stage": "preflight/probe", "reason": str(error)})
            save_json(queue_state_path, state)
            continue

        if probe.get("identity", {}).get("mesh") != [1, 1]:
            raise RuntimeError(f"Unexpected probe mesh for {model_name}: {probe.get('identity', {}).get('mesh')}")
        bp.prepare_prompts(study_dir, manifest)
        baseline_policy = asdict(ActivationResidency())
        # Ensure baseline trajectories and one eager reference per length exist.
        baseline_tensors = {}
        model_failed = False
        for prompt in PROMPTS:
            trajectory_path = study_dir / "trajectories" / f"{prompt}.json"
            record_spec = _base_spec(study_dir, manifest, "record", prompt,
                                     plan_id="DDD-current-baseline", policy=baseline_policy)
            record = _execute_cached(study_dir, manifest, record_spec)
            if record.get("status") != "passed":
                state["failed_cells"].append({"model": model_name, "candidate": "DDD", "prompt": prompt,
                                               "stage": "record", "reason": record.get("result", {}).get("reason")})
                model_failed = True
                break
            trajectory = record["result"].get("trajectory")
            if not trajectory:
                raise RuntimeError(f"Baseline did not record token trajectory: {model_name} P={prompt}")
            if trajectory_path.exists() and bp.read(trajectory_path) != trajectory:
                raise RuntimeError(f"Baseline trajectory changed during resume: {model_name} P={prompt}")
            bp.save(trajectory_path, trajectory)
            baseline_path = study_dir / "correctness" / f"ddd-eager-{prompt}.pt"
            baseline_path.parent.mkdir(parents=True, exist_ok=True)
            eager_spec = _base_spec(study_dir, manifest, "eager", prompt,
                                    plan_id="DDD-current-baseline", policy=baseline_policy,
                                    tensor_output=str(baseline_path.resolve()))
            if not baseline_path.exists():
                for attempt in range(MAX_INFRA_ATTEMPTS):
                    stale = study_dir / "runs" / _run_id(manifest, dict(eager_spec, attempt=attempt)) / "state.json"
                    stale.unlink(missing_ok=True)
            eager = _execute_cached(study_dir, manifest, eager_spec)
            if eager.get("status") != "passed":
                state["failed_cells"].append({"model": model_name, "candidate": "DDD", "prompt": prompt,
                                               "stage": "eager-reference", "reason": eager.get("result", {}).get("reason")})
                model_failed = True
                break
            baseline_tensors[prompt] = baseline_path
        if model_failed:
            save_json(queue_state_path, state)
            continue

        # Admit all missing current mappings first. Timing starts only for a
        # candidate with successful eager/trace and exact observed geometry.
        passed_index = _index_passed_runs(study_dir)
        layers = int(predictions["models"][model_name]["model_dimensions"]["layers"])
        for candidate in row["candidates"]:
            candidate_result = state["models"][model_name]["candidates"].setdefault(
                candidate, {"policy": row["policies"][candidate], "workloads": {}}
            )
            candidate_result["policy"] = row["policies"][candidate]
            for prompt in PROMPTS:
                workload_result = candidate_result["workloads"].setdefault(
                    str(prompt), {"admission": {}, "timings": [], "performance_eligible": False}
                )
                if not (
                    workload_result.get("mapping_match") is True
                    and all(workload_result.get("admission", {}).get(m, {}).get("status") == "passed" for m in ("eager", "trace"))
                ):
                    st_e = passed_index.get((candidate, prompt, "eager", 0))
                    st_t = passed_index.get((candidate, prompt, "trace", 0))
                    if st_e and st_t:
                        workload_result["admission"]["eager"] = _compact_run(st_e)
                        workload_result["admission"]["trace"] = _compact_run(st_t)
                        admission_view = {"candidate": candidate, "prompt_length": prompt, "eager": st_e, "trace": st_t}
                        plan_entry = predictions["models"][model_name]["workloads"][str(prompt)]["candidates"][candidate]
                        mapping_ok, mapping_reasons = _check_missing_cell(plan_entry, admission_view, layers)
                        workload_result["mapping_match"] = mapping_ok
                        workload_result["mapping_mismatch_reasons"] = mapping_reasons
                        if mapping_ok:
                            workload_result["performance_eligible"] = True
                            eager_bm = workload_result["admission"].get("eager", {}).get("baseline_metrics", {})
                            workload_result["strict_numerical_pass"] = bool(eager_bm) and all(
                                bool(metric.get("strict_passed", False)) for metric in eager_bm.values()
                            )
                            workload_result["numerical_metrics"] = {
                                mode: {
                                    "baseline": workload_result["admission"].get(mode, {}).get("baseline_metrics", {}),
                                    "trace": workload_result["admission"].get(mode, {}).get("trace_metrics", {}),
                                }
                                for mode in ("eager", "trace")
                            }
                    for rep in range(REPETITIONS):
                        st_r = passed_index.get((candidate, prompt, "timing", rep))
                        if st_r and all(x.get("repetition") != rep for x in workload_result.get("timings", [])):
                            compact = _compact_run(st_r)
                            compact["repetition"] = rep
                            workload_result.setdefault("timings", []).append(compact)
                    workload_result["timings"].sort(key=lambda x: x["repetition"])
                # Successful admission runs have already had their temporary
                # comparison tensors removed. Reuse the persisted exact
                # placement/program observation instead of rebuilding a spec
                # that requires those disposable tensor files.
                admission_ready = (
                    workload_result.get("mapping_match") is True
                    and all(
                        workload_result.get("admission", {}).get(mode, {}).get("status") == "passed"
                        for mode in ("eager", "trace")
                    )
                )
                if admission_ready:
                    continue
                for mode in ("eager", "trace"):
                    tensor_path = study_dir / "correctness" / f"{candidate}-{prompt}-{mode}.pt"
                    kwargs = {"tensor_output": str(tensor_path.resolve())}
                    if mode == "eager":
                        kwargs["baseline"] = str(baseline_tensors[prompt].resolve())
                    else:
                        eager_path = study_dir / "correctness" / f"{candidate}-{prompt}-eager.pt"
                        kwargs["baseline"] = str(baseline_tensors[prompt].resolve())
                        kwargs["eager_reference"] = str(eager_path.resolve())
                    spec = _base_spec(
                        study_dir, manifest, mode, prompt,
                        plan_id=candidate, policy=row["policies"][candidate], **kwargs
                    )
                    run_state = _execute_cached(study_dir, manifest, spec)
                    workload_result["admission"][mode] = _compact_run(run_state)
                    state["current_candidate"] = {"model": model_name, "candidate": candidate,
                                                   "prompt": prompt, "stage": mode,
                                                   "status": run_state.get("status")}
                    save_json(queue_state_path, state)
                    if run_state.get("status") != "passed":
                        workload_result["admission_failure"] = run_state.get("result", {}).get("reason", run_state.get("status"))
                        break
                if "admission_failure" in workload_result:
                    continue
                # The exact workload/role checks use the same frozen mapping
                # matcher as the evaluation. Numerical metrics are never used
                # to reject this performance-only run.
                raw_states = {}
                for mode in ("eager", "trace"):
                    spec = _base_spec(study_dir, manifest, mode, prompt,
                                      plan_id=candidate, policy=row["policies"][candidate],
                                      tensor_output=str((study_dir / "correctness" / f"{candidate}-{prompt}-{mode}.pt").resolve()),
                                      **({"baseline": str(baseline_tensors[prompt].resolve())} if mode == "eager" else {
                                          "baseline": str(baseline_tensors[prompt].resolve()),
                                          "eager_reference": str((study_dir / "correctness" / f"{candidate}-{prompt}-eager.pt").resolve()),
                                      }))
                    raw_states[mode] = _cached_state(study_dir, manifest, spec)
                admission_view = {"candidate": candidate, "prompt_length": prompt,
                                  "eager": raw_states["eager"], "trace": raw_states["trace"]}
                layers = int(predictions["models"][model_name]["model_dimensions"]["layers"])
                plan_entry = predictions["models"][model_name]["workloads"][str(prompt)]["candidates"][candidate]
                mapping_ok, mapping_reasons = _check_missing_cell(plan_entry, admission_view, layers)
                workload_result["mapping_match"] = mapping_ok
                workload_result["mapping_mismatch_reasons"] = mapping_reasons
                if not mapping_ok:
                    workload_result["admission_failure"] = "observed execution mapping differs from frozen selector"
                save_json(queue_state_path, state)

            # Time only candidates that passed both admission workloads with
            # the exact current mapping. Every S/DRAM-relative numerical result
            # remains recorded, but is deliberately not a timing gate.
            for prompt in PROMPTS:
                workload_result = candidate_result["workloads"][str(prompt)]
                if workload_result.get("admission_failure") or not workload_result.get("mapping_match"):
                    continue
                timing_rows = {row.get("repetition"): row for row in workload_result.get("timings", [])}
                for repetition in range(REPETITIONS):
                    if repetition in timing_rows and timing_rows[repetition].get("status") == "passed":
                        continue
                    spec = _base_spec(
                        study_dir, manifest, "timing", prompt,
                        plan_id=candidate, policy=row["policies"][candidate],
                        repetition=repetition,
                    )
                    timing_state = _execute_cached(study_dir, manifest, spec)
                    compact = _compact_run(timing_state)
                    compact["repetition"] = repetition
                    workload_result["timings"] = [x for x in workload_result.get("timings", []) if x.get("repetition") != repetition]
                    workload_result["timings"].append(compact)
                    workload_result["timings"].sort(key=lambda x: x["repetition"])
                    state["current_candidate"] = {"model": model_name, "candidate": candidate,
                                                   "prompt": prompt, "stage": "timing",
                                                   "repetition": repetition, "status": timing_state.get("status")}
                    save_json(queue_state_path, state)
                successful = [x for x in workload_result.get("timings", []) if x.get("status") == "passed" and x.get("timed_steps") == 127]
                workload_result["measured_values_ms"] = [float(x["tpot_ms"]) for x in successful if x.get("tpot_ms") is not None]
                workload_result["performance_eligible"] = len(workload_result["measured_values_ms"]) >= REPETITIONS
                workload_result["timing_median_ms"] = statistics.median(workload_result["measured_values_ms"]) if workload_result["measured_values_ms"] else None
                workload_result["timing_stdev_ms"] = statistics.stdev(workload_result["measured_values_ms"]) if len(workload_result["measured_values_ms"]) > 1 else 0.0
                eager_bm = workload_result["admission"].get("eager", {}).get("baseline_metrics") or {}
                workload_result["strict_numerical_pass"] = bool(eager_bm) and all(
                    bool(metric.get("strict_passed", False)) for metric in eager_bm.values()
                )
                # Preserve reference-comparison values without using them as
                # a performance eligibility predicate.
                workload_result["numerical_metrics"] = {
                    mode: {
                        "baseline": workload_result["admission"].get(mode, {}).get("baseline_metrics", {}),
                        "trace": workload_result["admission"].get(mode, {}).get("trace_metrics", {}),
                    }
                    for mode in ("eager", "trace")
                }
                save_json(queue_state_path, state)

            # Keep compact reports; tensors are reproducibility aids for the
            # just-completed comparison and can be rebuilt from the stored spec.
            for prompt in PROMPTS:
                for mode in ("eager", "trace"):
                    (study_dir / "correctness" / f"{candidate}-{prompt}-{mode}.pt").unlink(missing_ok=True)
            candidate_result["status"] = "complete" if all(
                candidate_result["workloads"][str(prompt)].get("performance_eligible")
                or candidate_result["workloads"][str(prompt)].get("admission_failure")
                for prompt in PROMPTS
            ) else "partial_or_blocked"
            state["completed_cells"].append({"model": model_name, "candidate": candidate,
                                              "status": candidate_result["status"]})
            save_json(queue_state_path, state)

        # Leave baseline references until all remaining candidates for this model finish.
        if limit_candidates is None:
            for prompt in PROMPTS:
                baseline_tensors[prompt].unlink(missing_ok=True)
        # Refresh the compact per-model artifact for the evaluation join.
        save_json(study_dir / "current-s-summary.json", {
            "schema": "unified_27way_current_s_measurements_v1",
            "model": model_name,
            "study_directory": str(study_dir.relative_to(ROOT)),
            "source_commit": predictions["source_commit"],
            "prediction_sha256": ev.sha(PREDICTIONS),
            "probe_identity": probe.get("identity"),
            "candidates": state["models"][model_name]["candidates"],
        })
        state["current_candidate"] = None
        save_json(queue_state_path, state)

    completed = sum(
        candidate_row.get("status") == "complete"
        for model_row in state.get("models", {}).values()
        for candidate_row in model_row.get("candidates", {}).values()
    )
    expected = int(state.get("required_candidate_count", 0))
    if completed >= expected:
        state["status"] = "completed_with_failures" if state.get("failed_cells") else "complete"
    else:
        state["status"] = "partial_with_failures" if state.get("failed_cells") else "partial"
    save_json(queue_state_path, state)
    print(json.dumps({"status": state["status"], "completed_cells": len(state.get("completed_cells", [])),
                      "failed_cells": len(state.get("failed_cells", []))}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--limit-candidates", type=int)
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--queue-state", type=Path, default=QUEUE_STATE,
        help="Resumable state file; use a different file for separate queue scopes.",
    )
    parser.add_argument(
        "--allow-source-drift", action="store_true",
        help="Allow source SHA drift if batch=1 frozen predictions remain numerically identical.",
    )
    args = parser.parse_args()
    run_queue(
        plan_only=args.plan_only, limit_candidates=args.limit_candidates,
        models=args.models, queue_state_path=args.queue_state,
        allow_source_drift=args.allow_source_drift,
    )


if __name__ == "__main__":
    main()
