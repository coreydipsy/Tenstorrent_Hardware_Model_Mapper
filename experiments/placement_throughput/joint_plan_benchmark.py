#!/usr/bin/env python3
"""Run the auto-shard demo with one eligible joint plan pinned for a comparison."""

import json
import os
from pathlib import Path
import sys
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _placement(value):
    return {
        "intermediate_axis": value.intermediate_axis,
        "model_axis": value.model_axis,
    }


def _candidate_name(plan):
    return plan.local.name if plan.local is not None else "r_dram__a_dram__m_dram"


def pin_ranked_plan(ranked, target):
    matches = [
        item
        for item in ranked
        if tuple(item.mesh.shape) == tuple(target["mesh"])
        and item.mesh.max_split == target["dp"]
        and _placement(item.attention) == target["attention"]
        and _placement(item.mlp) == target["mlp"]
        and _candidate_name(item) == target["local"]
    ]
    if len(matches) > 1:
        # A calibrated local candidate can coexist with the analytical DRAM
        # baseline for the same visible local name.  The calibrated plan is
        # the exact plan intended by a pinned timing target; retain the
        # historical ambiguity error when neither match carries a profile.
        profiled = [item for item in matches if getattr(item, "profile_path", None)]
        if len(profiled) == 1:
            matches = profiled
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one eligible joint plan matching {target}, found {len(matches)}")
    selected = matches[0]
    return [selected, *(item for item in ranked if item is not selected)]


def _timed_workload(workload):
    if workload.decode_steps < 2:
        raise ValueError(f"Expected at least two requested decode iterations, got {workload.decode_steps}")
    return replace(
        workload,
        batches=tuple(
            tuple(replace(sequence, prefill_length=0, decode_start=sequence.decode_start + 1) for sequence in batch)
            for batch in workload.batches
        ),
        decode_steps=workload.decode_steps - 1,
    )


def _rank_context(call_args, call_kwargs):
    """Resolve optional ranking inputs whether the caller passed them by name or position."""
    # rank_complete_plans(mesh_plans, model, workload_for_dp, max_seq_len,
    #                     profiles=(), host_args=None, options=None)
    host_args = call_kwargs.get("host_args", call_args[5] if len(call_args) > 5 else None)
    options = call_kwargs.get("options", call_args[6] if len(call_args) > 6 else None)
    return host_args, options


def _dump_ranked(path, ranked, selected, call_args, call_kwargs):
    from models.tt_transformers.tt.auto_shard.cost_model import joint_selection, mesh_selection

    _, model, workload_for_dp, *_ = call_args
    host_args, _ = _rank_context(call_args, call_kwargs)
    rows = []
    for rank, plan in enumerate(ranked, start=1):
        workload = workload_for_dp(plan.mesh.max_split) if callable(workload_for_dp) else workload_for_dp
        timed = _timed_workload(workload)
        candidate_model = mesh_selection._candidate_model(model, timed, plan.mesh.shape)
        beta = mesh_selection._beta(plan.mesh.shape, plan.mesh)
        timed_seconds = joint_selection._analytical_seconds(
            plan.mesh, candidate_model, timed, plan.attention, plan.mlp, beta
        )
        if plan.local is not None:
            from models.tt_transformers.tt.auto_shard.cost_model import local_analytical

            terms = local_analytical.estimate_cost_terms(
                plan.local,
                candidate_model.attn.dim,
                candidate_model.n_layers,
                timed.decode_steps,
                qkv_size=candidate_model.attn.qkv_size,
                attention=plan.attention,
                mesh=plan.mesh.shape,
                coefficients=local_analytical.coefficients_for(host_args.base_model_name, plan.mesh.shape)
                if host_args is not None else None,
            )
            # The ranked plan is authoritative: rank_complete_plans may have
            # loaded calibrated coefficients from its captured host context,
            # which is not guaranteed to be present in call_kwargs here.
            correction = plan.local_correction_seconds
            term_breakdown = terms.as_dict()
            term_breakdown["execution_geometry"] = local_analytical.execution_geometry(plan.local)
            term_breakdown["unattributed_profile_correction_seconds"] = correction - terms.total_seconds
            term_breakdown["total_seconds"] = correction
            timed_seconds += correction
        else:
            term_breakdown = {
                "dram_bytes_delta": 0,
                "local_layout_bytes": 0,
                "qkv_flops": 0,
                "dram_transfer_seconds": 0.0,
                "local_transfer_seconds": 0.0,
                "attention_kernel_seconds": 0.0,
                "direct_qkv_kernel_seconds": 0.0,
                "launch_sync_seconds": 0.0,
                "execution_geometry": None,
                "active_core_count": 0,
                "program_geometry_units": 0,
                "geometry_seconds": 0.0,
                "total_seconds": 0.0,
            }
        rows.append(
            {
                "selector_rank": rank,
                "mesh": list(plan.mesh.shape),
                "dp": plan.mesh.max_split,
                "attention_weight_placement": _placement(plan.attention),
                "mlp_weight_placement": _placement(plan.mlp),
                "local_candidate": _candidate_name(plan),
                "model_dim": candidate_model.attn.dim,
                "model_layers": candidate_model.n_layers,
                "qkv_size": candidate_model.attn.qkv_size,
                "timed_decode_steps": timed.decode_steps,
                "analytical_dram_baseline_seconds": plan.analytical_seconds,
                "local_correction_seconds": plan.local_correction_seconds,
                "local_cost_terms_timed_decode": term_breakdown,
                "predicted_complete_plan_seconds": plan.predicted_seconds,
                "predicted_timed_decode_seconds_excluding_prefill_and_iteration_zero": timed_seconds,
                "predicted_tpot_ms_over_timed_iterations": timed_seconds * 1000 / timed.decode_steps,
                "selected_for_run": plan is selected,
            }
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")


def main():
    import pytest
    import ttnn

    from models.tt_transformers.tt.auto_shard.cost_model import joint_selection
    from experiments.placement_throughput.pinned_demo import pin_mesh_open

    device_ids = json.loads(os.environ["PINNED_DEVICE_IDS"])
    if device_ids != [0, 1, 2, 3]:
        raise ValueError("The four-chip pilot requires physical device order [0, 1, 2, 3]")
    target_path = Path(os.environ["JOINT_BENCHMARK_TARGET"])
    prediction_path = Path(os.environ["JOINT_BENCHMARK_PREDICTIONS"])
    target = json.loads(target_path.read_text())
    original = joint_selection.rank_complete_plans
    open_original = pin_mesh_open(ttnn, device_ids)
    captured = []

    # Optional runtime evidence for S mappings.  The frozen selector manifest
    # records the requested mapping; these observations record which explicit
    # TTNN program actually ran and whether the existing L1-overlap fallback
    # was taken.  Keep the instrumentation outside the cost model and disabled
    # for ordinary callers.
    program_observation_path = os.environ.get("JOINT_BENCHMARK_PROGRAM_OBSERVATIONS")
    observed_modules = {}
    program_recorders = []
    if program_observation_path:
        from models.tt_transformers.tt.auto_shard import attention_local_layout, mlp_local_layout

        for module_name, module in (
            ("attention", attention_local_layout),
            ("mlp", mlp_local_layout),
        ):
            recorder = module.record_program_execution
            program_recorders.append((module, recorder))

            def observe(module_instance, *args, _recorder=recorder, _module_name=module_name, **kwargs):
                result = _recorder(module_instance, *args, **kwargs)
                observed_modules.setdefault(id(module_instance), (_module_name, module_instance))
                return result

            module.record_program_execution = observe

    def ranked_and_pinned(*args, **kwargs):
        ranked = original(*args, **kwargs)
        ordered = pin_ranked_plan(ranked, target)
        selected = ordered[0]
        _dump_ranked(prediction_path, ranked, selected, args, kwargs)
        captured.append(selected)
        if os.environ.get("JOINT_BENCHMARK_DRY_RUN") == "1":
            pytest.exit("Host-only joint plan capture complete", returncode=0)
        return ordered

    joint_selection.rank_complete_plans = ranked_and_pinned
    try:
        result = pytest.main(sys.argv[1:])
    finally:
        joint_selection.rank_complete_plans = original
        ttnn.open_mesh_device = open_original
        if program_observation_path:
            observations = []
            for instance_id, (module_name, module_instance) in observed_modules.items():
                stages = getattr(module_instance, "width_shard_program_observations", {})
                for stage, observation in sorted(stages.items()):
                    observations.append(
                        {
                            "module": module_name,
                            "module_instance_id": instance_id,
                            "layer_index": next(
                                (getattr(module_instance, name) for name in ("layer_num", "layer_idx", "layer_index")
                                 if hasattr(module_instance, name)),
                                None,
                            ),
                            "stage": stage,
                            **observation,
                        }
                    )
            out = Path(program_observation_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(observations, indent=2, sort_keys=True) + "\n")
            for module, recorder in program_recorders:
                module.record_program_execution = recorder
    if result:
        raise SystemExit(int(result))
    if len(captured) != 1:
        raise RuntimeError(f"Expected one complete-plan selection, observed {len(captured)}")


if __name__ == "__main__":
    main()
