#!/usr/bin/env python3
"""Recompute new-model metrics directly from raw times and explicit formulas."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "experiments/placement_throughput"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    assert not opts.output.exists()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    read = lambda p: json.loads(p.read_text())
    result = read(DIRECTORY / "mlp-accuracy-refinement-results.json")
    integration = read(DIRECTORY / "mlp-accuracy-integration-results.json")
    fit = result["frozen_fit"]
    scorer = "models/tt_transformers/tt/auto_shard/cost_model/mlp_execution.py"
    for path, digest in fit["source_data_sha256"].items():
        if path == scorer:
            historical = subprocess.check_output(["git", "show", f"6e59ce0982:{path}"], cwd=ROOT)
            assert hashlib.sha256(historical).hexdigest() == digest
        else:
            assert sha(ROOT / path) == digest
    assert integration["manifest"]["scorer_sha256"] == sha(ROOT / scorer)
    assert integration["manifest"]["study_sha256"] == sha(DIRECTORY / "mlp-accuracy-refinement-results.json")
    for name, record in integration["manifest"]["models"].items():
        profile_path = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration" / record["profile"]
        assert sha(profile_path) == record["profile_sha256"]
        profile = read(profile_path)
        assert profile == integration["profiles"][name] and profile["schema"] == 3
        assert profile["coefficients"]["prediction_bounds"] == fit["prediction_bounds"]
        assert profile["accuracy_study_sha256"] == sha(DIRECTORY / "mlp-accuracy-refinement-results.json")
        for family in ("dram", "l1", "sharded"):
            assert profile["coefficients"][family] == fit["coefficients"][family]
    groups = {}
    for session, data in enumerate(result["fresh_measurements"]):
        for row in data["rows"]:
            groups.setdefault((row["dim"], row["hidden"], row["candidate"]), []).append(dict(row, session=session))
            if row["status"] == "passed":
                assert row["pcc"] >= 0.999 and row["nrmse"] <= 0.05 and row["cpu_nrmse_increase"] <= 0.01
                assert row["trace_eager_exact"] and statistics.median(row["trace_ms"]) == row["median_ms"]
    rows = []
    for (dim, hidden, candidate), cases in groups.items():
        assert len(cases) == 4 and {(r["session"], r["sample"]) for r in cases} == {
            (i, s) for i in (0, 1) for s in ("3101", "3102")
        }
        if not all(r["status"] == "passed" for r in cases) or not (512 <= dim <= 4096 and 2048 <= hidden <= 18944):
            continue
        size = dim * hidden * (2 * 576 + 1088) / 1024 / 1e6
        if candidate.startswith("sharded_"):
            cores = int(candidate.split("_")[1])
            terms = fit["coefficients"]["sharded"]
            prediction = max(
                terms["intercept_ms_by_cores"][str(cores)] + terms["ms_per_mb"] * size / cores,
                terms["floor_ms_by_cores"][str(cores)],
            )
        else:
            terms = fit["coefficients"][candidate]
            prediction = terms["intercept_ms"] + terms["ms_per_mb"] * size
        measured = statistics.median(r["median_ms"] for r in cases)
        rows.append(
            dict(
                dim=dim,
                hidden=hidden,
                candidate=candidate,
                measured_ms=measured,
                predicted_ms=prediction,
                relative_error=abs(prediction - measured) / measured,
                samples={f"{r['session']}-{r['sample']}": r["median_ms"] for r in cases},
            )
        )
    errors = [r["relative_error"] for r in rows]
    assert abs(max(errors) - result["evaluation"]["max_relative_error"]) < 1e-12
    assert abs(statistics.mean(errors) - result["evaluation"]["mean_absolute_relative_error"]) < 1e-12
    winners = []
    seed_regrets = []
    for dim, hidden in sorted({(r["dim"], r["hidden"]) for r in rows}):
        cases = [r for r in rows if (r["dim"], r["hidden"]) == (dim, hidden)]
        selected = min(cases, key=lambda r: (r["predicted_ms"], r["candidate"]))
        best = min(cases, key=lambda r: r["measured_ms"])
        winners.append(
            dict(
                dim=dim,
                hidden=hidden,
                predicted=selected["candidate"],
                measured=best["candidate"],
                regret=selected["measured_ms"] / best["measured_ms"] - 1,
            )
        )
        for key in selected["samples"]:
            seed_regrets.append(selected["samples"][key] / min(r["samples"][key] for r in cases) - 1)
    assert (
        len(winners) == 7
        and abs(max(r["regret"] for r in winners) - result["evaluation"]["max_selection_regret"]) < 1e-12
    )
    repeatability = []
    for candidate in fit["baseline"]["candidate_registry"]:
        values = []
        for data in fit["development_measurements"]:
            times = [
                r["median_ms"]
                for r in data["rows"]
                if (r["dim"], r["hidden"], r["candidate"]) == (512, 2048, candidate["name"]) and r["status"] == "passed"
            ]
            values.append(statistics.median(times))
        repeatability.append(
            dict(
                candidate=candidate["name"],
                session_medians=values,
                relative_range=(max(values) - min(values)) / statistics.median(values),
            )
        )
    matched = []
    for dim, hidden in ((128, 4096), (256, 2048), (1024, 512)):
        times = [
            r["median_ms"]
            for data in fit["transition_measurements"]
            for r in data["rows"]
            if (r["dim"], r["hidden"], r["candidate"]) == (dim, hidden, "dram") and r["status"] == "passed"
        ]
        matched.append(
            dict(
                dim=dim,
                hidden=hidden,
                weight_bytes=dim * hidden * (2 * 576 + 1088) / 1024,
                median_dram_ms=statistics.median(times),
            )
        )
    statuses = {
        name: dict(Counter(r["status"] for d in data for r in d["rows"]))
        for name, data in (
            ("development", fit["development_measurements"]),
            ("transition", fit["transition_measurements"]),
            ("fresh", result["fresh_measurements"]),
        )
    }
    output = dict(
        passed=True,
        independent_formula_recomputation=True,
        winners=winners,
        rows=rows,
        weak_repeatability=repeatability,
        matched_weight_size_diagnosis=matched,
        statuses=statuses,
        max_individual_session_seed_regret=max(seed_regrets),
        source_sha256=sha(Path(__file__)),
        original_unrestricted_passed=False,
        bounded_study_passed=result["passed"],
        integration_passed=integration["passed"],
    )
    opts.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k not in ("rows", "winners")}, indent=2))


if __name__ == "__main__":
    main()
