#!/usr/bin/env python3
"""Freeze a grid-aware fit on seen data, then evaluate six fresh shapes."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.tt_transformers.tt.auto_shard.cost_model.mlp_execution import CANDIDATES, estimate, feature
from experiments.placement_throughput import collect_mlp_costs as collector

FRESH_SHAPES = (
    ("fresh768_3072", 768, 3072, "fresh_v2"),
    ("fresh1024_6144", 1024, 6144, "fresh_v2"),
    ("fresh1536_6144", 1536, 6144, "fresh_v2"),
    ("fresh2048_12288", 2048, 12288, "fresh_v2"),
    ("fresh3072_12288", 3072, 12288, "fresh_v2"),
    ("fresh4096_16384", 4096, 16384, "fresh_v2"),
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def aggregate(data):
    groups = {}
    for row in data:
        groups.setdefault((row["shape"], row["candidate"]), []).append(row)
    result = []
    for (shape, name), rows in groups.items():
        assert len(rows) == 2
        if not all(r["status"] == "passed" for r in rows):
            continue
        for r in rows:
            assert (
                r["pcc"] >= 0.999 and r["nrmse"] <= 0.05 and r["cpu_nrmse_increase"] <= 0.01 and r["trace_eager_exact"]
            )
        result.append(
            dict(
                shape=shape,
                candidate=name,
                dim=rows[0]["dim"],
                hidden=rows[0]["hidden"],
                measured_ms=statistics.median(r["median_ms"] for r in rows),
            )
        )
    return result


def fit_rows(rows):
    import numpy as np
    from scipy.optimize import nnls

    registry = {c.name: c for c in CANDIDATES}
    coefficients = {}
    for family in ("dram", "l1", "sharded"):
        cases = [r for r in rows if registry[r["candidate"]].family == family]
        matrix = []
        for r in cases:
            candidate = registry[r["candidate"]]
            size = feature(candidate, r["dim"], r["hidden"])
            matrix.append(
                ([int(candidate.grid[0] == cores) for cores in (2, 4, 8)] + [size])
                if family == "sharded"
                else [1, size]
            )
        x = np.array(matrix)
        y = np.array([r["measured_ms"] for r in cases])
        assert np.linalg.matrix_rank(x) == x.shape[1], "Fit features must be identifiable"
        values, _ = nnls(x / y[:, None], np.ones(len(y)))
        coefficients[family] = (
            dict(intercept_ms_by_cores=dict(zip(("2", "4", "8"), map(float, values[:3]))), ms_per_mb=float(values[3]))
            if family == "sharded"
            else dict(intercept_ms=float(values[0]), ms_per_mb=float(values[1]))
        )
    return coefficients


def evaluate(rows, coefficients):
    registry = {c.name: c for c in CANDIDATES}
    measured = []
    for r in rows:
        predicted = estimate(registry[r["candidate"]], r["dim"], r["hidden"], coefficients)
        measured.append(
            dict(r, predicted_ms=predicted, relative_error=abs(predicted - r["measured_ms"]) / r["measured_ms"])
        )
    winners = []
    for shape in sorted({r["shape"] for r in measured}):
        cases = [r for r in measured if r["shape"] == shape]
        predicted = min(cases, key=lambda r: r["predicted_ms"])
        best = min(cases, key=lambda r: r["measured_ms"])
        winners.append(
            dict(
                shape=shape,
                predicted=predicted["candidate"],
                measured=best["candidate"],
                regret=predicted["measured_ms"] / best["measured_ms"] - 1,
            )
        )
    worst = max(r["relative_error"] for r in measured)
    regret = max(r["regret"] for r in winners)
    return dict(
        passed=worst <= 0.20 and regret <= 0.01,
        max_relative_error=worst,
        max_selection_regret=regret,
        latency_error_limit=0.20,
        selection_regret_limit=0.01,
        strict_winner_matches=sum(r["predicted"] == r["measured"] for r in winners),
        winners=winners,
        rows=measured,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "collect", "evaluate"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    v1 = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v1.json"
    manifest_path = directory / "frozen-fit.json"
    if opts.mode == "fit":
        directory.mkdir(parents=True, exist_ok=False)
        original = ROOT / "experiments/placement_throughput/mlp-cost-shapes.json"
        additional = ROOT / "experiments/placement_throughput/extended-mlp-results.json"
        data = json.loads(original.read_text())["rows"] + json.loads(additional.read_text())["shape_data"]["rows"]
        rows = aggregate(data)
        assert len({r["shape"] for r in rows}) == 9
        coefficients = fit_rows(rows)
        development = evaluate(rows, coefficients)
        leave_one_out = []
        for shape in sorted({r["shape"] for r in rows}):
            fitted = fit_rows([r for r in rows if r["shape"] != shape])
            leave_one_out.append(
                dict(shape=shape, evaluation=evaluate([r for r in rows if r["shape"] == shape], fitted))
            )
        result = dict(
            schema=2,
            coefficients=coefficients,
            coefficients_sha256=digest(coefficients),
            fit_sources={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (original, additional)
            },
            v1_profile_sha256=hashlib.sha256(v1.read_bytes()).hexdigest(),
            fresh_shapes=FRESH_SHAPES,
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            refinement_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            development=development,
            leave_one_shape_out=leave_one_out,
            note="All nine seen shapes are development data, including previous hold-outs. No fresh timing enters fitting.",
        )
        manifest_path.write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                dict(
                    coefficients=coefficients,
                    development_max_error=development["max_relative_error"],
                    loo_max_error=max(r["evaluation"]["max_relative_error"] for r in leave_one_out),
                ),
                indent=2,
            )
        )
        return
    frozen = json.loads(manifest_path.read_text())
    assert digest(frozen["coefficients"]) == frozen["coefficients_sha256"]
    assert hashlib.sha256(v1.read_bytes()).hexdigest() == frozen["v1_profile_sha256"]
    assert json.loads(json.dumps(FRESH_SHAPES)) == frozen["fresh_shapes"]
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == frozen["refinement_source_sha256"]
    if opts.mode == "collect":
        if opts.checkpoint is None:
            raise ValueError("Need --checkpoint for hardware collection")
        collector.ADDITIONAL_SHAPES = FRESH_SHAPES
        sys.argv = [
            "collect_mlp_costs.py",
            "--checkpoint",
            str(opts.checkpoint.resolve()),
            "--output",
            str(directory / "fresh-measurements.json"),
            "--additional-shapes",
        ]
        collector.main()
        return
    data_path = directory / "fresh-measurements.json"
    data = json.loads(data_path.read_text())
    assert data["status"] == "completed" and len(data["rows"]) == 60
    assert data["shapes"] == frozen["fresh_shapes"]
    assert not ({r["shape"] for r in data["rows"]} & {r["shape"] for r in frozen["development"]["rows"]})
    result = evaluate(aggregate(data["rows"]), frozen["coefficients"])
    report = dict(
        status="completed",
        frozen_fit=frozen,
        evaluation=result,
        measurements=data,
        measured_data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
    )
    (directory / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    profile = deepcopy(json.loads(v1.read_text()))
    profile.update(
        schema=2,
        method="relative-residual NNLS; grid-specific sharded intercepts, shared weight-MB/core slope",
        coefficients=frozen["coefficients"],
        evaluation=result,
        development=frozen["development"],
        fresh_shapes=frozen["fresh_shapes"],
        coefficients_sha256=frozen["coefficients_sha256"],
        source_refinement_sha256=frozen["refinement_source_sha256"],
        real_validation_note="Same execution sources, programs and candidate eligibility as v1; no domain expansion.",
    )
    # Do not retain v1 fitting provenance as if it described this different fit.
    for key in ("rows", "measurements_sha256", "measurement_file", "fit_harness_sha256"):
        profile.pop(key, None)
    profile["development_sources"] = frozen["fit_sources"]
    profile["fresh_measurements_sha256"] = report["measured_data_sha256"]
    (directory / "candidate-profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                passed=result["passed"],
                max_relative_error=result["max_relative_error"],
                max_selection_regret=result["max_selection_regret"],
                strict_winner_matches=result["strict_winner_matches"],
                winners=result["winners"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
