#!/usr/bin/env python3
"""Repeat small-shape measurements, fit on development only, freeze, then evaluate."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import collect_mlp_costs as collector
from experiments.placement_throughput.refine_mlp_costs import fit_rows
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model

DEV = (
    (512, 2048),
    (1024, 4096),
    (3584, 18944),
    (256, 1024),
    (512, 1024),
    (512, 4096),
    (768, 2048),
    (768, 4096),
    (1024, 2048),
    (1024, 8192),
    (1536, 4096),
)
FRESH = ((384, 1536), (512, 3072), (640, 2560), (768, 5120), (1024, 5120), (1280, 7680), (2048, 6144), (3072, 15360))
DIRECTORY = ROOT / "experiments/placement_throughput"
BASE = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v2.json"
REGISTRY = {c.name: c for c in model.CANDIDATES}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(data, indent=2) + "\n")


def historical():
    return (
        read(DIRECTORY / "mlp-cost-shapes.json")["rows"]
        + read(DIRECTORY / "extended-mlp-results.json")["shape_data"]["rows"]
        + read(DIRECTORY / "mlp-v2-results.json")["refinement"]["measurements"]["rows"]
        + read(DIRECTORY / "unseen-shapes-v2-results.json")["measurements"]["rows"]
    )


def shapes(pairs, split):
    return [(f"accuracy{d}_{h}", d, h, split) for d, h in pairs]


def audit(data, pairs):
    assert data["status"] == "completed"
    assert data["execution_sources"] == model.execution_sources()
    assert data["harness_sha256"] == sha(Path(collector.__file__))
    keys = [(r["dim"], r["hidden"], r["candidate"], r["sample"]) for r in data["rows"]]
    expected = {(d, h, c.name, seed) for d, h in pairs for c in model.CANDIDATES for seed in ("3101", "3102")}
    assert len(keys) == len(set(keys)) and set(keys) == expected
    for row in data["rows"]:
        assert row["status"] in {"passed", "filtered", "rejected_numerical"}
        if row["status"] == "passed":
            assert row["pcc"] >= 0.999 and row["nrmse"] <= 0.05 and row["cpu_nrmse_increase"] <= 0.01
            assert row["trace_eager_exact"] and len(row["trace_ms"]) == 5
            assert all(math.isfinite(t) and t > 0 for t in row["trace_ms"])
            assert statistics.median(row["trace_ms"]) == row["median_ms"]


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["dim"], row["hidden"], row["candidate"]), []).append(row)
    accepted = []
    for (dim, hidden, name), cases in groups.items():
        if not all(r["status"] == "passed" for r in cases):
            continue
        accepted.append(
            dict(
                shape=f"{dim}_{hidden}",
                dim=dim,
                hidden=hidden,
                candidate=name,
                measured_ms=statistics.median(r["median_ms"] for r in cases),
            )
        )
    return accepted


def predict(candidate, dim, hidden, coefficients):
    value = model.estimate(candidate, dim, hidden, coefficients)
    terms = coefficients[candidate.family]
    if "floor_ms_by_cores" in terms:
        value = max(value, terms["floor_ms_by_cores"][str(math.prod(candidate.grid))])
    return value


def fit(rows, formula):
    coefficients = fit_rows(rows)
    if formula == "refit":
        return coefficients
    import numpy as np
    from scipy.optimize import least_squares

    cases = [r for r in rows if REGISTRY[r["candidate"]].grid]
    cores = [math.prod(REGISTRY[r["candidate"]].grid) for r in cases]
    indices = np.array([(2, 4, 8).index(n) for n in cores])
    size = np.array([model.feature(REGISTRY[r["candidate"]], r["dim"], r["hidden"]) for r in cases])
    y = np.array([r["measured_ms"] for r in cases])
    terms = coefficients["sharded"]
    start = [terms["intercept_ms_by_cores"][str(n)] for n in (2, 4, 8)] + [terms["ms_per_mb"]]

    def residual(values):
        return (np.maximum(values[indices] + values[3] * size, values[4 + indices]) - y) / y

    fits = []
    for quantile in (0.0, 0.15, 0.3):
        floors = [float(np.quantile(y[indices == i], quantile)) for i in range(3)]
        result = least_squares(
            residual, start + floors, bounds=(0, np.inf), max_nfev=10000, ftol=1e-11, xtol=1e-11, gtol=1e-11
        )
        if result.success:
            fits.append(result)
    if not fits:
        raise RuntimeError("No floor optimizer start converged")
    values = min(fits, key=lambda r: float(r.fun @ r.fun)).x
    coefficients["sharded"] = dict(
        intercept_ms_by_cores={str(n): float(values[i]) for i, n in enumerate((2, 4, 8))},
        ms_per_mb=float(values[3]),
        floor_ms_by_cores={str(n): float(values[4 + i]) for i, n in enumerate((2, 4, 8))},
    )
    return coefficients


def evaluate(rows, coefficients):
    predictions = []
    for row in rows:
        value = predict(REGISTRY[row["candidate"]], row["dim"], row["hidden"], coefficients)
        predictions.append(
            dict(row, predicted_ms=value, relative_error=abs(value - row["measured_ms"]) / row["measured_ms"])
        )
    winners = []
    complete = True
    for shape in sorted({r["shape"] for r in predictions}):
        cases = [r for r in predictions if r["shape"] == shape]
        complete &= {"dram", "l1"}.issubset({r["candidate"] for r in cases})
        selected = min(cases, key=lambda r: (r["predicted_ms"], r["candidate"]))
        best = min(cases, key=lambda r: r["measured_ms"])
        winners.append(
            dict(
                shape=shape,
                predicted=selected["candidate"],
                measured=best["candidate"],
                regret=selected["measured_ms"] / best["measured_ms"] - 1,
            )
        )
    return dict(
        complete=bool(complete),
        max_relative_error=max(r["relative_error"] for r in predictions),
        mean_absolute_relative_error=statistics.mean(r["relative_error"] for r in predictions),
        max_selection_regret=max(r["regret"] for r in winners),
        strict_winner_matches=sum(r["predicted"] == r["measured"] for r in winners),
        winners=winners,
        rows=predictions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "collect-dev", "collect-fresh", "worker", "fit", "evaluate"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stage", choices=("dev", "fresh"))
    parser.add_argument("--session", type=int)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    manifest_path = directory / "manifest.json"
    if opts.mode == "prepare":
        previous = {(r["dim"], r["hidden"]) for r in historical()}
        assert len(previous) == 23 and not set(FRESH) & (previous | set(DEV))
        files = [
            Path(__file__),
            Path(collector.__file__),
            Path(model.__file__),
            DIRECTORY / "refine_mlp_costs.py",
            ROOT / "docs/data-placement/mlp-accuracy-refinement-plan.md",
            BASE,
            BASE.with_name("mlp_execution_wormhole_v2_qwen15.json"),
        ]
        directory.mkdir(parents=True, exist_ok=False)
        write(
            manifest_path,
            dict(
                dev=DEV,
                fresh=FRESH,
                previous=sorted(previous),
                checkpoint=str(opts.checkpoint.resolve()),
                baseline=read(BASE),
                execution_sources=model.execution_sources(),
                sources_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                historical_sha256={
                    str((DIRECTORY / n).relative_to(ROOT)): sha(DIRECTORY / n)
                    for n in (
                        "mlp-cost-shapes.json",
                        "extended-mlp-results.json",
                        "mlp-v2-results.json",
                        "unseen-shapes-v2-results.json",
                    )
                },
            ),
        )
        print("Prepared 3 development sessions; 8 disjoint fresh shapes reserved.")
        return
    manifest = read(manifest_path)
    amendment = None
    for name, digest in (manifest["sources_sha256"] | manifest["historical_sha256"]).items():
        if sha(ROOT / name) != digest and ROOT / name == Path(__file__).resolve():
            amendment = read(directory / "implementation-amendment.json")
            assert amendment["old_sha256"] == digest == sha(directory / "initial-runner.py")
            assert amendment["new_sha256"] == sha(Path(__file__))
        else:
            assert sha(ROOT / name) == digest, f"Changed frozen source: {name}"
    assert model.execution_sources() == manifest["execution_sources"]
    if opts.mode in ("collect-dev", "collect-fresh"):
        stage = "dev" if opts.mode == "collect-dev" else "fresh"
        if stage == "fresh":
            assert (directory / "frozen-fit.json").is_file()
            assert read(directory / "frozen-fit.json")["implementation_amendment"] == amendment
        for session in range(3 if stage == "dev" else 2):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "worker",
                "--directory",
                str(directory),
                "--stage",
                stage,
                "--session",
                str(session),
            ]
            with (directory / f"{stage}-{session}.log").open("x") as log:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
            print("Completed", stage, session, flush=True)
        return
    if opts.mode == "worker":
        pairs = DEV if opts.stage == "dev" else FRESH
        if opts.session % 2:
            pairs = tuple(reversed(pairs))
            model.CANDIDATES = (model.CANDIDATES[0], *reversed(model.CANDIDATES[1:]))
        collector.ADDITIONAL_SHAPES = shapes(pairs, opts.stage)
        sys.argv = [
            "collect_mlp_costs.py",
            "--checkpoint",
            manifest["checkpoint"],
            "--additional-shapes",
            "--output",
            str(directory / f"{opts.stage}-{opts.session}.json"),
        ]
        collector.main()
        return
    dev = [read(directory / f"dev-{i}.json") for i in range(3)]
    for data in dev:
        audit(data, DEV)
    repeated = [r for data in dev for r in data["rows"]]
    # Fresh repeats replace old data at those same geometries to avoid temporal duplicates.
    development = aggregate([r for r in historical() if (r["dim"], r["hidden"]) not in set(DEV)] + repeated)
    assert len({r["shape"] for r in development}) == 31
    if opts.mode == "fit":
        hypotheses = {}
        for formula in ("refit", "floor"):
            coefficients = fit(development, formula)
            folds = []
            for shape in sorted({r["shape"] for r in development}):
                trained = fit([r for r in development if r["shape"] != shape], formula)
                folds.append(evaluate([r for r in development if r["shape"] == shape], trained))
            hypotheses[formula] = dict(
                coefficients=coefficients,
                development=evaluate(development, coefficients),
                loo_mean_absolute_relative_error=statistics.mean(r["relative_error"] for f in folds for r in f["rows"]),
                loo_max_relative_error=max(f["max_relative_error"] for f in folds),
                folds=folds,
            )
        valid = [name for name, h in hypotheses.items() if h["development"]["max_selection_regret"] <= 0.01]
        if not valid:
            write(directory / "rejected-fit.json", hypotheses)
            raise RuntimeError("Neither revised formula passed development selection-regret gate")
        selected = min(valid, key=lambda name: (hypotheses[name]["loo_mean_absolute_relative_error"], name != "refit"))
        result = dict(
            implementation_amendment=amendment,
            selected=selected,
            coefficients=hypotheses[selected]["coefficients"],
            hypotheses=hypotheses,
            development=development,
            dev_data_sha256={f"dev-{i}.json": sha(directory / f"dev-{i}.json") for i in range(3)},
        )
        write(directory / "frozen-fit.json", result)
        print(
            json.dumps(
                dict(
                    selected=selected,
                    diagnostics={
                        n: {k: v for k, v in h.items() if k not in ("coefficients", "development", "folds")}
                        for n, h in hypotheses.items()
                    },
                ),
                indent=2,
            )
        )
        return
    frozen = read(directory / "frozen-fit.json")
    assert frozen["implementation_amendment"] == amendment
    for name, digest in frozen["dev_data_sha256"].items():
        assert sha(directory / name) == digest
    fresh = [read(directory / f"fresh-{i}.json") for i in range(2)]
    for data in fresh:
        audit(data, FRESH)
    fresh_rows = aggregate([r for data in fresh for r in data["rows"]])
    assert len({r["shape"] for r in fresh_rows}) == 8
    improved = evaluate(fresh_rows, frozen["coefficients"])
    baseline = evaluate(fresh_rows, manifest["baseline"]["coefficients"])
    weak = [r for r in development if (r["dim"], r["hidden"]) == (512, 2048)]
    weak_before, weak_after = [
        evaluate(weak, c) for c in (manifest["baseline"]["coefficients"], frozen["coefficients"])
    ]
    passed = (
        improved["complete"]
        and improved["max_relative_error"] <= 0.15
        and improved["max_relative_error"] <= baseline["max_relative_error"]
        and improved["mean_absolute_relative_error"] <= baseline["mean_absolute_relative_error"]
        and improved["max_selection_regret"] <= 0.01
        and weak_after["max_relative_error"] < weak_before["max_relative_error"]
    )
    repeats = []
    for candidate in model.CANDIDATES:
        samples = [
            [
                r["median_ms"]
                for r in data["rows"]
                if (r["dim"], r["hidden"], r["candidate"]) == (512, 2048, candidate.name) and r["status"] == "passed"
            ]
            for data in dev
        ]
        medians = [statistics.median(r) for r in samples]
        repeats.append(
            dict(
                candidate=candidate.name,
                session_medians=medians,
                relative_session_range=(max(medians) - min(medians)) / statistics.median(medians),
            )
        )
    result = dict(
        passed=bool(passed),
        manifest=manifest,
        frozen_fit=frozen,
        frozen_fit_sha256=sha(directory / "frozen-fit.json"),
        dev_measurements=dev,
        fresh_measurements=fresh,
        evaluation=improved,
        v2_same_fresh=baseline,
        weak_before=weak_before,
        weak_after=weak_after,
        weak_repeatability=repeats,
        fresh_sessions=[
            dict(
                revised=evaluate(aggregate(d["rows"]), frozen["coefficients"]),
                baseline=evaluate(aggregate(d["rows"]), manifest["baseline"]["coefficients"]),
            )
            for d in fresh
        ],
        profiles_unchanged=True,
        scope_expanded=False,
    )
    assert opts.output is not None
    write(opts.output, result)
    print(
        json.dumps(
            dict(
                passed=passed,
                evaluation={k: v for k, v in improved.items() if k not in ("rows", "winners")},
                baseline={k: v for k, v in baseline.items() if k not in ("rows", "winners")},
                repeats=repeats,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
