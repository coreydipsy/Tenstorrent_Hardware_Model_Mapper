#!/usr/bin/env python3
"""Summarize repeated residency runs into medians, variability, and regret."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean, median, pstdev

TIMING = re.compile(r"Average speed:\s*([0-9.]+)ms")
PREDICTED = re.compile(r"predicted=([0-9.]+)\s*ms")
DRAM_BASELINE = "r_dram__a_dram__m_dram"


def _rankdata(values):
    """Average ranks, retaining ties for a deterministic Spearman score."""
    ordered = sorted((value, index) for index, value in enumerate(values))
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][0] == ordered[cursor][0]:
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for _, index in ordered[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def _spearman(predicted, measured):
    names = sorted(set(predicted) & set(measured))
    if len(names) < 2:
        return None
    x = _rankdata([predicted[name] for name in names])
    y = _rankdata([measured[name] for name in names])
    x_mean, y_mean = mean(x), mean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    denominator = (sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y)) ** 0.5
    return numerator / denominator if denominator else 1.0


def _prediction_rows(study, rows):
    """Read the selector's unchanged ranked prediction artifact if available."""
    predictions = {}
    for row in rows:
        path = study / f"{row['run_id']}.predictions.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for item in data:
            name = item.get("local_candidate")
            value = item.get("predicted_tpot_ms_over_timed_iterations")
            if name is not None and value is not None:
                predictions.setdefault(name, float(value))
        if predictions:
            break
    if predictions:
        return predictions, "ranked predictions artifact (analytical cost model, unchanged)"
    for row in rows:
        log_path = Path(row["log"])
        if not log_path.is_absolute():
            log_path = study / log_path
        text = log_path.read_text(errors="replace")
        match = PREDICTED.search(text)
        if match:
            predictions.setdefault(row["candidate"], float(match.group(1)))
    return predictions, "selector log fallback"


def _ranking_metrics(medians, predictions):
    measured_order = sorted(medians, key=lambda name: (medians[name], name))
    predicted_order = sorted(predictions, key=lambda name: (predictions[name], name))
    measured_top3 = measured_order[:3]
    predicted_top3 = predicted_order[:3]
    baseline = medians.get(DRAM_BASELINE)
    fastest = medians[measured_order[0]] if measured_order else None
    slowest = medians[measured_order[-1]] if measured_order else None
    return {
        "predicted_tpot_ms": predictions,
        "predicted_ranked_candidates": predicted_order,
        "measured_ranked_candidates": measured_order,
        "spearman_rank_correlation": _spearman(predictions, medians),
        "predicted_top1": predicted_order[0] if predicted_order else None,
        "measured_top1": measured_order[0] if measured_order else None,
        "predicted_top3": predicted_top3,
        "measured_top3": measured_top3,
        "top1_selection_accuracy": bool(predicted_order and measured_order and predicted_order[0] == measured_order[0]),
        "top3_selection_accuracy": bool(predicted_order and measured_order and predicted_order[0] in measured_top3),
        "top3_overlap_count": len(set(predicted_top3) & set(measured_top3)),
        "all_dram_baseline_candidate": DRAM_BASELINE,
        "all_dram_baseline_median_ms": baseline,
        "improvement_vs_all_dram": {
            name: ((baseline - value) / baseline if baseline else None)
            for name, value in medians.items()
        },
        "performance_spread_ms": (slowest - fastest) if fastest is not None else None,
        "performance_spread_fraction": ((slowest / fastest) - 1.0 if fastest else None),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    study = args.study
    results_path = study / "results.json"
    if results_path.is_file():
        data = json.loads(results_path.read_text())
    else:
        # block_placement.py stores resumable studies as one state/result/log
        # triplet per run rather than the older aggregate results.json.  Keep
        # the summarizer usable for those studies without changing the
        # hardware harness or rewriting its evidence.
        runs = []
        for state_path in sorted((study / "runs").glob("*/state.json")):
            state = json.loads(state_path.read_text())
            spec = state.get("spec", {})
            if spec.get("mode") != "timing":
                continue
            run_dir = state_path.parent
            runs.append({
                "status": state.get("status"),
                "candidate": spec.get("candidate"),
                "run_id": state.get("run_id", run_dir.name),
                "log": str(run_dir.relative_to(study) / "output.log"),
                "spec": spec,
            })
        data = {"runs": runs}
    rows = []
    for row in data["runs"]:
        if row.get("status") != "passed":
            continue
        log_path = Path(row["log"])
        if not log_path.is_absolute():
            log_path = study / log_path
        text = log_path.read_text(errors="replace")
        values = [float(x) for x in TIMING.findall(text)]
        if not values:
            continue
        rows.append({**row, "decode_ms": values[-1]})
    by_candidate = {}
    for row in rows:
        by_candidate.setdefault(row["candidate"], []).append(row["decode_ms"])
    medians = {candidate: median(values) for candidate, values in by_candidate.items()}
    best = min(medians.values()) if medians else None
    variability = {
        candidate: {
            "values_ms": values,
            "mean_ms": mean(values),
            "stdev_ms": pstdev(values) if len(values) > 1 else 0.0,
            "coefficient_of_variation": (pstdev(values) / mean(values)) if mean(values) else None,
            "min_ms": min(values),
            "max_ms": max(values),
        }
        for candidate, values in by_candidate.items()
    }
    predictions, prediction_source = _prediction_rows(study, rows)
    summary = {
        "study": str(study),
        "completed_runs": len(rows),
        "candidate_repetitions": {k: len(v) for k, v in by_candidate.items()},
        "median_decode_ms": medians,
        "min_median_decode_ms": best,
        "measured_winner": min(medians, key=medians.get) if medians else None,
        "regret_vs_measured_winner": {
            k: (v / best - 1.0) if best else None for k, v in medians.items()
        },
        "timing_variability": variability,
        "ranking_metrics": _ranking_metrics(medians, predictions),
        "prediction_source": prediction_source,
        "analytical_predictions_preserved": True,
        "timing_source": "last Average speed line per completed decoder invocation",
        "ranking_status": "pending" if (
            (study / "manifest.json").is_file()
            and len(rows) < len(json.loads((study / "manifest.json").read_text()).get("jobs", []))
        ) else "complete",
    }
    output = args.output or study / "summary.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
