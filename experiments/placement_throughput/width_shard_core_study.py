#!/usr/bin/env python3
"""Targeted, resumable single-chip width-sharded core-grid study.

This uses the normal decoder worker for eager/trace correctness and TPOT
measurement.  It compares DRAM/L1-interleaved references with a small,
shape-derived grid sample: the analytical winner, the previous largest-grid
choice, and cost-ranked points spanning the remaining legal candidates.  It
does not tune matmul blocks or change numerical admission thresholds.

Create the source-matched probe first with block_placement.py. Then run this
script against that study directory. Results are append/checkpointed after
each worker invocation and can be resumed safely.
"""

import argparse
from dataclasses import asdict
import json
from math import prod
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput import block_placement as bp
from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
from models.tt_transformers.tt.auto_shard.attention_local_layout import (
    enumerate_attention_plans,
    select_attention_plan,
)
from models.tt_transformers.tt.auto_shard.local_layout import (
    legal_residual_core_grids,
    select_residual_core_grid,
)
from models.tt_transformers.tt.auto_shard.mlp_local_layout import (
    enumerate_mlp_plans,
    select_mlp_plan,
)
from models.tt_transformers.tt.auto_shard.width_shard_cost import (
    attention_grid_cost,
    mlp_grid_cost,
    residual_grid_cost,
)


def _grid_label(grid):
    return f"{grid[0]}x{grid[1]}"


def _program_tuple(role, plan):
    if plan is None:
        return None
    names = (
        ("gate_block_w", "down_block_w", "out_subblock_w")
        if role == "mlp"
        else ("qkv_block_w", "output_block_w", "out_subblock_w")
    )
    return {name: getattr(plan, name) for name in names}


def _cost(role, shapes, grid, program=None):
    if role == "residual":
        return residual_grid_cost(shapes[0], grid)
    if role == "mlp":
        return mlp_grid_cost(*shapes, grid, input_dtype_bytes=2,
                             projection_dtype_bytes=1088 / 1024,
                             product_dtype_bytes=1088 / 1024,
                             gate_block_w=program.gate_block_w if program else 1,
                             down_block_w=program.down_block_w if program else 1)
    return attention_grid_cost(*shapes, grid, input_dtype_bytes=2,
                               projection_dtype_bytes=1088 / 1024,
                               qkv_block_w=program.qkv_block_w if program else 1,
                               output_block_w=program.output_block_w if program else 1,
                               qkv_sharded=False)


def _average_ranks(values):
    ordered = sorted((value, key) for key, value in values.items())
    ranks = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        rank = (index + 1 + end) / 2
        for _, key in ordered[index:end]:
            ranks[key] = rank
        index = end
    return ranks


def _spearman(left, right):
    if set(left) != set(right) or len(left) < 2:
        return None
    a, b = _average_ranks(left), _average_ranks(right)
    am, bm = statistics.mean(a.values()), statistics.mean(b.values())
    numerator = sum((a[k] - am) * (b[k] - bm) for k in a)
    denominator = (sum((x - am) ** 2 for x in a.values()) *
                   sum((x - bm) ** 2 for x in b.values())) ** 0.5
    return numerator / denominator if denominator else None


def _strict_numerical_passed(candidate_row):
    """Use recorded correctness metrics, not process status, for eligibility.

    Capability studies preserve numerical mismatches as execution passes, so a
    successful worker exit is not sufficient for strict admission.
    """
    correctness = candidate_row.get("correctness", {})
    eager = correctness.get("eager", {}).get("result", {})
    trace = correctness.get("trace", {}).get("result", {})
    eager_metrics = eager.get("baseline_metrics", {})
    trace_metrics = trace.get("baseline_metrics", {})
    return bool(
        eager_metrics
        and trace_metrics
        and all(row.get("strict_passed", False) for row in eager_metrics.values())
        and all(row.get("strict_passed", False) for row in trace_metrics.values())
        and trace.get("trace_correctness", {}).get("passed", False)
    )


def enumerate_candidates(role, identity):
    dim, hidden = identity["dim"], identity["hidden"]
    physical = tuple(identity["worker_grid"])
    capacity = identity["l1_capacity"]
    activation = (1, 1, 32, dim)
    plan_by_grid = {}
    if role == "residual":
        grids = legal_residual_core_grids(activation, "width_sharded", physical,
                                          l1_capacity=capacity)
        selected = select_residual_core_grid(activation, "width_sharded", physical,
                                             capacity)
        selected_plan = None
        shapes = (activation,)
    elif role == "mlp":
        column, row = (1, 1, dim, hidden), (1, 1, hidden, dim)
        plans = enumerate_mlp_plans(
            activation, column, row, physical, "bfloat16", "bfloat8_b", "bfloat8_b",
            262144, capacity,
        )
        grids = tuple(dict.fromkeys(plan.grid for plan in plans))
        for plan in plans:
            key = (_cost(role, (activation, column, row), plan.grid, plan).predicted_seconds,
                   plan.gate_block_w, plan.down_block_w, plan.out_subblock_w)
            if plan.grid not in plan_by_grid or key < plan_by_grid[plan.grid][0]:
                plan_by_grid[plan.grid] = (key, plan)
        plan_by_grid = {grid: row[1] for grid, row in plan_by_grid.items()}
        selected_plan = select_mlp_plan(
            activation, column, row, hardware_grid=physical, input_dtype="bfloat16",
            projection_dtype="bfloat8_b", product_dtype="bfloat8_b", budget=262144,
            capacity=capacity,
        )
        selected = selected_plan.grid
        shapes = (activation, column, row)
    else:
        qkv_width = (identity["n_heads"] + 2 * identity["n_kv_heads"]) * identity["head_dim"]
        head_width = identity["n_heads"] * identity["head_dim"]
        qkv, output = (1, 1, dim, qkv_width), (1, 1, head_width, dim)
        plans = enumerate_attention_plans(
            activation, qkv, output, hardware_grid=physical, input_dtype="bfloat16",
            projection_dtype="bfloat8_b", num_heads=identity["n_heads"],
            num_kv_heads=identity["n_kv_heads"], head_dim=identity["head_dim"],
            budget=262144, capacity=capacity,
        )
        grids = tuple(dict.fromkeys(plan.grid for plan in plans))
        for plan in plans:
            key = (_cost(role, (activation, qkv, output), plan.grid, plan).predicted_seconds,
                   plan.qkv_block_w, plan.output_block_w, plan.out_subblock_w)
            if plan.grid not in plan_by_grid or key < plan_by_grid[plan.grid][0]:
                plan_by_grid[plan.grid] = (key, plan)
        plan_by_grid = {grid: row[1] for grid, row in plan_by_grid.items()}
        selected_plan = select_attention_plan(
            activation, qkv, output, hardware_grid=physical, input_dtype="bfloat16",
            projection_dtype="bfloat8_b", num_heads=identity["n_heads"],
            num_kv_heads=identity["n_kv_heads"], head_dim=identity["head_dim"],
            budget=262144, capacity=capacity, qkv_sharded=False,
        )
        selected = selected_plan.grid
        shapes = (activation, qkv, output)
    if not grids:
        raise ValueError(f"No legal {role} width-sharded grid for execution identity")
    ranked = sorted(grids, key=lambda g: (_cost(role, shapes, g, plan_by_grid.get(g)).predicted_seconds, g))
    # Existing policy chose the first maximum-area grid from the feasibility
    # enumeration. Use the same deterministic tie break for a fair comparison.
    largest = max(grids, key=lambda g: (prod(g), g[0], g[1]))
    sample_indexes = {0, len(ranked) // 2, len(ranked) - 1}
    sampled = set(grids) if len(grids) <= 6 else {
        selected, largest, *(ranked[index] for index in sample_indexes)
    }
    chosen = sorted(sampled, key=lambda g: (_cost(role, shapes, g, plan_by_grid.get(g)).predicted_seconds, g))
    costs = {_grid_label(grid): _cost(role, shapes, grid, plan_by_grid.get(grid)).as_dict() for grid in grids}
    selected_programs = {
        _grid_label(grid): _program_tuple(role, plan_by_grid.get(grid)) for grid in grids
    }
    selected_program = _program_tuple(role, selected_plan)
    return shapes, tuple(chosen), selected, largest, costs, selected_programs, selected_program, plan_by_grid


def policy_for(role, *, placement, grid=None, plan=None):
    if placement == "dram":
        return asdict(ActivationResidency())
    if placement == "interleaved":
        extra = {"attention_qkv_memory": "dram"} if role == "attention" else {}
        return asdict(ActivationResidency("dram", **{role: "l1"}, **extra))
    extra = {}
    if role == "mlp" and plan is not None:
        extra.update(
            mlp_gate_block_w=plan.gate_block_w,
            mlp_down_block_w=plan.down_block_w,
            mlp_out_subblock_w=plan.out_subblock_w,
        )
    if role == "attention":
        # Standard attention-S means the Wo projection uses the selected S
        # program while QKV remains on the existing DRAM path. Direct-L1 QKV
        # is a separate experimental execution strategy.
        extra["attention_qkv_memory"] = "dram"
        if plan is not None:
            extra.update(
                attention_qkv_block_w=plan.qkv_block_w,
                attention_output_block_w=plan.output_block_w,
                attention_out_subblock_w=plan.out_subblock_w,
            )
    policy = ActivationResidency(
        "dram", **{role: "l1", f"{role}_layout": "width_sharded",
                   f"{role}_core_grid": grid},
        **extra,
    )
    return asdict(policy)


def run_one(directory, manifest, *, mode, name, policy, prompt_length, repetition,
            **extra):
    spec = bp.spec_for(
        directory, manifest, mode, candidate=bp.BASELINE if name == "dram" else None,
        prompt_length=prompt_length, repetition=repetition,
        manual_policy=policy if name != "dram" else None, **extra,
    )
    # Remove optional null fields to keep the child spec minimal and canonical.
    if spec.get("manual_policy") is None:
        spec.pop("manual_policy", None)
    state = bp.run_child(directory, manifest, spec)
    if state["status"] == "passed":
        bp.check_identity(manifest, state["result"]["identity"], directory)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--role", choices=("residual", "attention", "mlp"), required=True)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--capacity", type=int, help="Override only when a matching probe documents it")
    parser.add_argument("--list-only", action="store_true", help="Print derived legal grids and their model costs")
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    manifest = bp.read(directory / "manifest.json")
    probe = bp.read(directory / "probe.json")
    identity = probe["identity"]
    if identity["mesh"] != [1, 1]:
        raise ValueError("This width-shard grid study currently supports single-chip (1x1) workloads only")
    if opts.capacity is not None:
        if opts.capacity != identity["l1_capacity"]:
            raise ValueError("Capacity override must match the hardware probe identity")
    (shapes, sampled, selected, largest, costs, selected_programs,
     selected_program, plan_by_grid) = enumerate_candidates(opts.role, identity)
    report_path = directory / f"core-grid-{opts.role}.json"
    report = bp.read(report_path) if report_path.exists() else dict(
        schema="width_shard_grid_study_v1", model=identity["model"], mesh=identity["mesh"],
        role=opts.role,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        runner_sha256=bp.model.file_sha(__file__),
        probe_identity=identity, shapes=[list(shape) for shape in shapes],
        legal_grid_costs=costs, analytical_grid=list(selected),
        analytical_program=selected_program,
        analytical_program_by_grid=selected_programs,
        largest_grid=list(largest),
        sampled_grids=[list(g) for g in sampled], prompt_length=opts.prompt_length,
        repetitions=opts.repetitions, candidates={},
    )
    runner_hash = bp.model.file_sha(__file__)
    report.setdefault("runner_versions", [])
    if runner_hash not in report["runner_versions"]:
        report["runner_versions"].append(runner_hash)
    report["current_runner_sha256"] = runner_hash
    if opts.list_only:
        print(json.dumps({
            "role": opts.role, "shapes": report["shapes"], "legal_grids": len(costs),
            "analytical_grid": selected, "largest_grid": largest,
            "sampled_grids": sampled,
            "predicted_cost_us": {k: round(v["predicted_seconds"] * 1e6, 3) for k, v in costs.items()},
        }, indent=2))
        return
    prompt_path = directory / "prompts" / f"{opts.prompt_length}.json"
    if not prompt_path.exists():
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(manifest["config"]["checkpoint"], local_files_only=True)
        text = "The engineer measured the system and recorded the results. " * (opts.prompt_length + 1)
        prompt = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)[:opts.prompt_length],
                                  skip_special_tokens=False)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) != opts.prompt_length:
            raise ValueError("Prompt fixture failed token-count round trip")
        bp.save(prompt_path, [dict(prompt=prompt)])
    trajectory_path = directory / "trajectories" / f"{opts.prompt_length}.json"
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    if not trajectory_path.exists():
        state = run_one(directory, manifest, mode="record", name="dram",
                        policy=policy_for(opts.role, placement="dram"),
                        prompt_length=opts.prompt_length, repetition=0)
        bp.save(trajectory_path, state["result"]["trajectory"])
    correctness_dir = directory / "correctness" / opts.role
    baseline_eager = correctness_dir / "dram-eager.pt"
    baseline_trace = correctness_dir / "dram-trace.pt"
    baseline_eager.parent.mkdir(parents=True, exist_ok=True)
    if not list(directory.glob("runs/*/state.json")) or not baseline_eager.exists():
        state = run_one(directory, manifest, mode="eager", name="dram",
                        policy=policy_for(opts.role, placement="dram"),
                        prompt_length=opts.prompt_length, repetition=0,
                        tensor_output=str(baseline_eager))
        if state["status"] != "passed":
            raise RuntimeError("DRAM eager reference did not pass")
    if not baseline_trace.exists():
        state = run_one(directory, manifest, mode="trace", name="dram",
                        policy=policy_for(opts.role, placement="dram"),
                        prompt_length=opts.prompt_length, repetition=0,
                        tensor_output=str(baseline_trace), eager_reference=str(baseline_eager))
        if state["status"] != "passed":
            raise RuntimeError("DRAM trace reference did not pass eager/trace exactness")

    candidates = [("dram", policy_for(opts.role, placement="dram")),
                  ("l1-interleaved", policy_for(opts.role, placement="interleaved"))]
    candidates.extend((f"s-{_grid_label(grid)}", policy_for(
        opts.role, placement="sharded", grid=grid, plan=plan_by_grid.get(grid)
    ))
                      for grid in sampled)
    for name, policy in candidates:
        row = report["candidates"].setdefault(name, dict(policy=policy, correctness={}, timings=[]))
        if name != "dram":
            eager_path = correctness_dir / f"{name}-eager.pt"
            trace_path = correctness_dir / f"{name}-trace.pt"
            if "eager" not in row["correctness"]:
                state = run_one(directory, manifest, mode="eager", name=name, policy=policy,
                                prompt_length=opts.prompt_length, repetition=0,
                                baseline=str(baseline_eager), tensor_output=str(eager_path))
                row["correctness"]["eager"] = dict(status=state["status"], result=state["result"])
                bp.save(report_path, report)
            eager = row["correctness"]["eager"]
            if eager["status"] != "passed":
                # Preserve the strict rejection above. Re-run only numerical
                # failures with the existing matrix-diagnostic mode so we can
                # separately capture layout, trace consistency, and timings.
                # These runs never become numerical or selector-eligible.
                if "Numerical/trace gate failed" not in eager.get("result", {}).get("reason", ""):
                    continue
                diagnostic = row.setdefault("diagnostic_only", dict(correctness={}, timings=[]))
                diagnostic_dir = directory / "diagnostic-correctness" / opts.role
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                diagnostic_eager = diagnostic_dir / f"{name}-eager.pt"
                diagnostic_trace = diagnostic_dir / f"{name}-trace.pt"
                if "eager" not in diagnostic["correctness"]:
                    state = run_one(
                        directory, manifest, mode="eager", name=name, policy=policy,
                        prompt_length=opts.prompt_length, repetition=0,
                        baseline=str(baseline_eager), tensor_output=str(diagnostic_eager),
                        diagnostic_only=True, matrix_sweep=True,
                    )
                    diagnostic["correctness"]["eager"] = dict(
                        status=state["status"], result=state["result"]
                    )
                    bp.save(report_path, report)
                if diagnostic["correctness"]["eager"]["status"] != "passed":
                    continue
                if "trace" not in diagnostic["correctness"]:
                    state = run_one(
                        directory, manifest, mode="trace", name=name, policy=policy,
                        prompt_length=opts.prompt_length, repetition=0,
                        baseline=str(baseline_eager), eager_reference=str(diagnostic_eager),
                        tensor_output=str(diagnostic_trace), diagnostic_only=True, matrix_sweep=True,
                    )
                    diagnostic["correctness"]["trace"] = dict(
                        status=state["status"], result=state["result"]
                    )
                    bp.save(report_path, report)
                trace_result = diagnostic["correctness"]["trace"].get("result", {})
                diagnostic["execution_passed"] = (
                    diagnostic["correctness"]["eager"]["status"] == "passed"
                    and diagnostic["correctness"]["trace"]["status"] == "passed"
                )
                diagnostic["trace_exact"] = trace_result.get("trace_correctness", {}).get("passed", False)
                diagnostic["strict_numerical_passed"] = False
                if not diagnostic["execution_passed"] or not diagnostic["trace_exact"]:
                    continue
                for repetition in range(opts.repetitions):
                    if any(s["repetition"] == repetition for s in diagnostic["timings"]):
                        continue
                    state = run_one(
                        directory, manifest, mode="timing", name=name, policy=policy,
                        prompt_length=opts.prompt_length, repetition=repetition,
                        diagnostic_only=True,
                    )
                    diagnostic["timings"].append(dict(
                        repetition=repetition, status=state["status"],
                        tpot_ms=state["result"].get("tpot_ms"),
                        per_step_ms=state["result"].get("per_step_ms"),
                        result=state["result"] if state["status"] != "passed" else None,
                    ))
                    bp.save(report_path, report)
                continue
            if "trace" not in row["correctness"]:
                state = run_one(directory, manifest, mode="trace", name=name, policy=policy,
                                prompt_length=opts.prompt_length, repetition=0,
                                baseline=str(baseline_eager), eager_reference=str(eager_path),
                                tensor_output=str(trace_path))
                row["correctness"]["trace"] = dict(status=state["status"], result=state["result"])
                bp.save(report_path, report)
            if row["correctness"]["trace"]["status"] != "passed":
                continue
        eligible = name == "dram" or (
            row["correctness"].get("eager", {}).get("status") == "passed"
            and row["correctness"].get("trace", {}).get("status") == "passed"
        )
        if not eligible:
            continue
        for repetition in range(opts.repetitions):
            if any(sample["repetition"] == repetition for sample in row["timings"]):
                continue
            state = run_one(directory, manifest, mode="timing", name=name, policy=policy,
                            prompt_length=opts.prompt_length, repetition=repetition)
            if state["status"] != "passed":
                row["timings"].append(dict(repetition=repetition, status=state["status"],
                                           result=state["result"]))
            else:
                row["timings"].append(dict(repetition=repetition, status="passed",
                                           tpot_ms=state["result"]["tpot_ms"],
                                           per_step_ms=state["result"]["per_step_ms"]))
            bp.save(report_path, report)
    measured = {}
    diagnostic_measured = {}
    for name, row in report["candidates"].items():
        values = [sample["tpot_ms"] for sample in row["timings"] if sample["status"] == "passed"]
        if len(values) >= 1:
            timing = dict(
                median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                repetitions=len(values), strict_numerical_eligible=(
                    name == "dram" or (
                        row.get("correctness", {}).get("eager", {}).get("status") == "passed"
                        and row.get("correctness", {}).get("trace", {}).get("status") == "passed"
                        and _strict_numerical_passed(row)
                    )
                ),
            )
            (measured if timing["strict_numerical_eligible"] else diagnostic_measured)[name] = timing
    report["measured_summary"] = measured
    for name, row in report["candidates"].items():
        diagnostic = row.get("diagnostic_only", {})
        values = [s["tpot_ms"] for s in diagnostic.get("timings", ())
                  if s.get("status") == "passed" and s.get("tpot_ms") is not None]
        if values:
            diagnostic_measured[name] = dict(
                median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                repetitions=len(values), strict_numerical_eligible=False,
                eager_trace_execution_passed=diagnostic.get("execution_passed", False),
                trace_exact=diagnostic.get("trace_exact", False),
            )
    report["diagnostic_only_summary"] = diagnostic_measured
    grid_measurements = {}
    for name in set(measured) | set(diagnostic_measured):
        if not name.startswith("s-"):
            continue
        timing = measured.get(name) or diagnostic_measured.get(name)
        grid = tuple(map(int, name[2:].split("x")))
        cost = costs[_grid_label(grid)]["predicted_seconds"]
        grid_measurements[name] = dict(
            grid=list(grid), predicted_cost_us=cost * 1e6,
            measured_tpot_ms=timing["median_ms"],
            timing_min_ms=timing["min_ms"], timing_max_ms=timing["max_ms"],
            repetitions=timing["repetitions"],
            strict_numerical_eligible=(name in measured and measured[name]["strict_numerical_eligible"]),
        )
    if grid_measurements:
        predicted = {name: row["predicted_cost_us"] for name, row in grid_measurements.items()}
        observed = {name: row["measured_tpot_ms"] for name, row in grid_measurements.items()}
        fastest = min(grid_measurements, key=lambda name: observed[name])
        selected_name, largest_name = f"s-{_grid_label(selected)}", f"s-{_grid_label(largest)}"
        eligible_names = [name for name, row in grid_measurements.items()
                          if row["strict_numerical_eligible"]]
        strict_fastest = min(eligible_names, key=lambda name: observed[name]) if eligible_names else None
        report["grid_ranking"] = dict(
            rows=grid_measurements,
            diagnostic_fastest_grid=grid_measurements[fastest]["grid"],
            diagnostic_selector_regret=(observed[selected_name] / observed[fastest] - 1
                                        if selected_name in observed else None),
            diagnostic_largest_grid_regret=(observed[largest_name] / observed[fastest] - 1
                                            if largest_name in observed else None),
            diagnostic_spearman=_spearman(predicted, observed),
            strict_eligible_grid_count=len(eligible_names),
            strict_fastest_grid=grid_measurements[strict_fastest]["grid"] if strict_fastest else None,
            strict_selector_regret=(observed[selected_name] / observed[strict_fastest] - 1
                                    if strict_fastest and selected_name in observed else None),
            all_diagnostic_s_grids_strict_numerically_ineligible=not eligible_names,
            diagnostic_timing_range_percent=(max(observed.values()) / min(observed.values()) - 1) * 100,
            dram_baseline_ms=measured.get("dram", {}).get("median_ms"),
            l1_interleaved_ms=measured.get("l1-interleaved", {}).get("median_ms"),
        )
    s_names = [name for name in measured if name.startswith("s-") and measured[name]["strict_numerical_eligible"]]
    diagnostic_s_names = [name for name in diagnostic_measured if name.startswith("s-")]
    if s_names:
        report["selection_summary"] = dict(
            analytical_grid=list(selected), largest_grid=list(largest),
            fastest_measured_s=min(s_names, key=lambda name: measured[name]["median_ms"]),
            baseline_dram_ms=measured.get("dram", {}).get("median_ms"),
            interleaved_l1_ms=measured.get("l1-interleaved", {}).get("median_ms"),
        )
    elif diagnostic_s_names:
        report["selection_summary"] = dict(
            analytical_grid=list(selected), largest_grid=list(largest),
            fastest_measured_s=None,
            fastest_diagnostic_s=min(diagnostic_s_names,
                                     key=lambda name: diagnostic_measured[name]["median_ms"]),
            strict_numerical_eligible_s_grid_count=0,
            baseline_dram_ms=measured.get("dram", {}).get("median_ms"),
            interleaved_l1_ms=measured.get("l1-interleaved", {}).get("median_ms"),
            note="S timings are execution diagnostics only because the unchanged strict numerical gates failed",
        )
    bp.save(report_path, report)
    print(json.dumps({
        "strict_eligible_selection": report.get("selection_summary"),
        "grid_ranking": report.get("grid_ranking"),
        "strict_measured": measured,
        "diagnostic_only": diagnostic_measured,
    }, indent=2))


if __name__ == "__main__":
    main()
