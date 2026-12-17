#!/usr/bin/env python3
"""Wait for the five-model current-S queue, then regenerate its evaluation artifacts.

This process is host-only. It never starts or stops hardware work. If the runner
exits early, it still snapshots the stable partial records for a resumable report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE = Path(
    "experiments/placement_throughput/results/"
    "unified-27way-current-s-five-model-20261208/queue-state.json"
)
DEFAULT_PID = 2158882
PYTHON = Path("python3")


def runner_matches(pid: int, state_path: Path) -> bool:
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    state_text = str(state_path)
    try:
        state_relative = str(state_path.relative_to(ROOT))
    except ValueError:
        state_relative = state_text
    return "run_unified_27way_missing.py" in command and (
        state_text in command or state_relative in command
    )


def wait_until_stable(state_path: Path, pid: int, poll_seconds: float) -> dict:
    last = None
    while True:
        alive = runner_matches(pid, state_path)
        # The live checkpoint embeds per-layer admission metrics and can grow
        # to hundreds of megabytes. Do not repeatedly parse it while the
        # hardware worker is updating it; the PID is enough to know whether
        # finalization may begin. Read the final state only after that exact
        # worker exits, then require a stable snapshot before evaluation.
        if alive:
            print(f"queue worker pid={pid} is still running", flush=True)
            time.sleep(poll_seconds)
            continue

        state = json.loads(state_path.read_text())
        key = (state.get("status"), len(state.get("completed_cells", [])), len(state.get("failed_cells", [])))
        if key == last:
            return state
        last = key
        time.sleep(max(2.0, min(poll_seconds, 10.0)))


def render_summary(evaluation: dict, output: Path) -> None:
    lines = [
        "# Five-model single-chip 27-policy evaluation",
        "",
        f"Frozen prediction file: `{evaluation['frozen_prediction_file']}`  ",
        f"Prediction SHA256: `{evaluation['frozen_prediction_sha256']}`  ",
        f"Performance admission: {evaluation['performance_admission']}",
        "",
        "| Model | Prompt | Measured / 27 | Predicted winner (ms) | Measured winner (ms) | Regret | Spearman | Top-1 / Top-3 | DDD reduction | Always-IDI regret | Always-III regret | Random regret | Spread | Winner CV | Numerical gate (winner) |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for summary in evaluation.get("summaries", []):
        model = summary["model"]
        prompt = str(summary["prompt_length"])
        per_model = evaluation["models"][model]["workloads"][prompt]
        top3 = summary.get("predicted_top3") or []
        pred = top3[0] if top3 else None
        winner = summary.get("measured_winner")
        pred_ms = per_model.get(pred, {}).get("predicted_ms") if pred else None
        measured_row = per_model.get(winner, {}) if winner else {}
        measured_ms = measured_row.get("timing_median_ms")
        winner_cv = measured_row.get("timing_cv")
        numerical = per_model.get(winner, {}).get("numerical_strict_admission") if winner else None
        strict = "unknown" if numerical is None else ("pass" if numerical else "fail")
        count = summary.get("performance_candidate_count", 0)
        values = (
            model,
            prompt,
            f"{count}/27",
            f"`{pred}` {pred_ms:.3f}" if pred and pred_ms is not None else "—",
            f"`{winner}` {measured_ms:.3f}" if winner and measured_ms is not None else "—",
            f"{summary['selected_regret_pct']:.2f}%" if summary.get("selected_regret_pct") is not None else "—",
            f"{summary['spearman']:.3f}" if summary.get("spearman") is not None else "—",
            f"{'yes' if summary.get('top1_correct') else 'no'} / {'yes' if summary.get('top3_contains_winner') else 'no'}",
            f"{summary['ddd_speedup_pct']:.2f}%" if summary.get("ddd_speedup_pct") is not None else "—",
            f"{summary['always_idi_regret_pct']:.2f}%" if summary.get("always_idi_regret_pct") is not None else "—",
            f"{summary['always_iii_regret_pct']:.2f}%" if summary.get("always_iii_regret_pct") is not None else "—",
            f"{summary['random_uniform_expected_regret_pct']:.2f}%" if summary.get("random_uniform_expected_regret_pct") is not None else "—",
            f"{summary['measured_spread_pct']:.2f}%" if summary.get("measured_spread_pct") is not None else "—",
            f"{winner_cv:.3f}" if winner_cv is not None else "—",
            strict,
        )
        lines.append("| " + " | ".join(values) + " |")
    aggregate = evaluation.get("aggregate", {})
    mean_regret = aggregate.get("mean_regret_pct")
    mean_spearman = aggregate.get("mean_spearman")
    lines.extend(
        [
            "",
            f"Complete 27-way cells: {aggregate.get('complete_27_candidate_cells', 0)}/{aggregate.get('cell_count', 0)}. "
            f"Mean regret across available measured subsets: {mean_regret:.2f}%; "
            f"mean Spearman: {mean_spearman:.3f}."
            if mean_regret is not None and mean_spearman is not None
            else "Mean regret and rank correlation are unavailable because no candidate set is measurable.",
            "",
            "Numerical status is reported separately; a DRAM-relative strict failure does not remove a reliably executed, exact-mapping timing from the performance-only ranking.",
            "Top-1/Top-3 compare the predicted ranking to the measured winner; winner CV is sample standard deviation divided by sample mean. Random regret is the uniform expected regret over the measured eligible set.",
            "",
            f"Measurement note: {evaluation['measurement_note']}",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--pid", type=int, default=DEFAULT_PID)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--no-wait", action="store_true", help="Finalize current stable state immediately")
    args = parser.parse_args()
    state_path = args.state if args.state.is_absolute() else ROOT / args.state
    if not state_path.exists():
        raise SystemExit(f"queue state not found: {state_path}")
    state = (
        json.loads(state_path.read_text())
        if args.no_wait
        else wait_until_stable(state_path, args.pid, args.poll_seconds)
    )
    print(
        f"Finalizing queue snapshot: status={state.get('status')} "
        f"completed={len(state.get('completed_cells', []))}/"
        f"{state.get('required_candidate_count')} failed={len(state.get('failed_cells', []))}",
        flush=True,
    )
    evaluation_json = ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json"
    evaluation_md = ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.md"
    heatmap_prefix = ROOT / "docs/data-placement/figures/unified-27way-five-model-20261208"
    joint_eval_json = ROOT / "docs/data-placement/results/unified-dis-evaluation-s1x1-augmented-20261208.json"
    joint_eval_md = ROOT / "docs/data-placement/results/unified-dis-evaluation-s1x1-augmented-20261208.md"
    joint_figure_prefix = ROOT / "docs/data-placement/figures/unified-joint-di-plus-current-s1x1-20261208"
    subprocess.run(
        [str(PYTHON), "experiments/placement_throughput/evaluate_unified_27way.py", "--evaluate", "--allow-source-drift"],
        cwd=ROOT,
        check=True,
    )
    evaluation = json.loads(evaluation_json.read_text())
    render_summary(evaluation, evaluation_md)
    subprocess.run(
        [
            str(PYTHON),
            "experiments/placement_throughput/plot_unified_27way.py",
            "--input",
            str(evaluation_json),
            "--output-prefix",
            str(heatmap_prefix),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            str(PYTHON),
            "experiments/placement_throughput/evaluate_unified_dis_replay.py",
            "--stage",
            "evaluate",
            "--predictions",
            "docs/data-placement/results/unified-dis-predictions-20261208.json",
            "--eval-json",
            str(joint_eval_json),
            "--eval-md",
            str(joint_eval_md),
            "--single-chip-eval-json",
            str(evaluation_json),
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            str(PYTHON),
            "experiments/placement_throughput/plot_unified_joint_evaluation.py",
            "--input",
            str(joint_eval_json),
            "--output-prefix",
            str(joint_figure_prefix),
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    print(f"summary={evaluation_md}")
    print(f"evaluation={evaluation_json}")
    print(f"joint_evaluation={joint_eval_json}")
    print(f"joint_evaluation_report={joint_eval_md}")
    print(f"joint_figure={joint_figure_prefix}.pdf")
    print(f"runner_alive={runner_matches(args.pid, state_path)}")


if __name__ == "__main__":
    main()
