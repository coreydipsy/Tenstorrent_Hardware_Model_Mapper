#!/usr/bin/env python3
"""Freeze, fit and evaluate MLP replay contexts without production promotion."""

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
from experiments.placement_throughput import mlp_context_model as scorer
from experiments.placement_throughput import collect_mlp_contexts as collector
from experiments.placement_throughput.refine_mlp_accuracy import historical

DIRECTORY = ROOT / "experiments/placement_throughput"
CALIBRATION = Path(scorer.production.__file__).parent / "calibration"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(data, indent=2) + "\n")


def known_pairs():
    accuracy = read(DIRECTORY / "mlp-accuracy-refinement-results.json")
    rows = historical()
    for key in ("development_measurements", "transition_measurements"):
        rows += [r for data in accuracy["frozen_fit"][key] for r in data["rows"]]
    rows += [r for data in accuracy["fresh_measurements"] for r in data["rows"]]
    return {(r["dim"], r["hidden"]) for r in rows}


def audit(data, pairs, session):
    assert data["status"] == "completed" and data["profiled"] is False and data["session"] == session
    assert data["pairs"] == [list(p) for p in pairs] and data["source_sha256"] == sha(Path(collector.__file__))
    assert data["context_definitions"] == scorer.CONTEXTS and data["seed_values"] == [3101, 3102]
    assert data["total_mlps_per_block"] == 50 and data["timing_blocks"] == 5 and data["capacity"] == 1465568
    identity = data["identity"]
    old = read(CALIBRATION / "mlp_execution_wormhole_v3.json")["validated_domain"]
    for key in (
        "runtime_sha256",
        "arch",
        "worker_grid",
        "mesh",
        "batch",
        "input_dtype",
        "weight_dtypes",
        "projection_dtype",
        "kernel",
    ):
        assert identity[key] == old[key], key
    assert identity["product_dtype"] == "DataType.BFLOAT8_B"
    assert identity["execution_sources"] == scorer.production.execution_sources()
    assert identity["candidate_registry"] == json.loads(json.dumps([asdict(c) for c in scorer.production.CANDIDATES]))
    expected = {
        (d, h, c.name, context, seed)
        for d, h in pairs
        for c in scorer.production.CANDIDATES
        for context in scorer.CONTEXTS
        for seed in (3101, 3102)
    }
    keys = [(r["dim"], r["hidden"], r["candidate"], r["context"], r["seed"]) for r in data["rows"]]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Incomplete context/candidate/seed coverage")
    for row in data["rows"]:
        candidate = next(c for c in scorer.production.CANDIDATES if c.name == row["candidate"])
        assert (row["status"] == "filtered") == (not candidate.feasible(row["dim"], row["hidden"], data["capacity"]))
        assert row["status"] in ("passed", "filtered", "rejected_numerical")
        if row["status"] != "passed":
            continue
        pack = scorer.CONTEXTS[row["context"]]
        assert (
            row["pcc"] >= 0.999
            and row["nrmse"] <= 0.05
            and row["cpu_nrmse_increase"] <= 0.01
            and row["trace_eager_exact"]
        )
        assert row["mlps_per_trace"] == pack and row["launches_per_block"] == [50 // pack] * 5
        assert row["measured_total_mlps"] == [50] * 5 and len(row["timing_ms"]) == 5
        assert (
            all(math.isfinite(t) and t > 0 for t in row["timing_ms"])
            and statistics.median(row["timing_ms"]) == row["median_ms"]
        )


def aggregate(reports):
    groups = {}
    for report in reports:
        for row in report["rows"]:
            key = (row["dim"], row["hidden"], row["candidate"], row["context"])
            groups.setdefault(key, []).append(dict(row, session=report["session"]))
    rows = []
    for (dim, hidden, candidate, context), cases in groups.items():
        if len(cases) != 4 or {(r["session"], r["seed"]) for r in cases} != {
            (i, s) for i in (0, 1) for s in (3101, 3102)
        }:
            raise ValueError("Incomplete session/seed coverage")
        if all(r["status"] == "passed" for r in cases):
            rows.append(
                dict(
                    dim=dim,
                    hidden=hidden,
                    candidate=candidate,
                    context=context,
                    median_ms=statistics.median(r["median_ms"] for r in cases),
                    sample_ms={f"{r['session']}-{r['seed']}": r["median_ms"] for r in cases},
                )
            )
    return rows


def brief(evaluation):
    return {c: {k: v for k, v in e.items() if k not in ("rows", "winners")} for c, e in evaluation.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "collect-dev", "collect-fresh", "fit", "evaluate"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    manifest_path = directory / "manifest.json"
    if opts.mode == "prepare":
        old = known_pairs()
        assert len(old) == 47 and set(collector.DEV) <= old and not set(collector.FRESH) & (old | set(collector.DEV))
        assert len(set(collector.FRESH)) == 8 and opts.checkpoint is not None
        files = [
            Path(__file__),
            Path(scorer.__file__),
            Path(collector.__file__),
            ROOT / "docs/data-placement/mlp-context-calibration-plan.md",
            DIRECTORY / "mlp-accuracy-refinement-results.json",
            DIRECTORY / "mlp-stage-profile-results.json",
        ] + list(CALIBRATION.glob("*.json"))
        directory.mkdir(parents=True, exist_ok=False)
        manifest = dict(
            development=collector.DEV,
            fresh=collector.FRESH,
            previous_pairs=sorted(old),
            checkpoint=str(opts.checkpoint.resolve()),
            config_sha256=sha(opts.checkpoint / "config.json"),
            source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
            execution_sources=scorer.production.execution_sources(),
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            baseline_v3=read(CALIBRATION / "mlp_execution_wormhole_v3.json"),
        )
        write(manifest_path, manifest)
        print("Frozen 12 development pairs and 8 genuinely unseen evaluation pairs.")
        return
    manifest = read(manifest_path)
    for name, digest in manifest["source_sha256"].items():
        assert sha(ROOT / name) == digest, f"Changed frozen source: {name}"
    assert manifest["execution_sources"] == scorer.production.execution_sources()
    assert sha(Path(manifest["checkpoint"]) / "config.json") == manifest["config_sha256"]
    if opts.mode in ("collect-dev", "collect-fresh"):
        split = "development" if opts.mode == "collect-dev" else "fresh"
        if split == "fresh":
            write(directory / "fresh-start.json", dict(frozen_fit_sha256=sha(directory / "frozen-fit.json")))
        for session in (0, 1):
            cmd = [
                sys.executable,
                str(Path(collector.__file__).resolve()),
                "--checkpoint",
                manifest["checkpoint"],
                "--split",
                split,
                "--session",
                str(session),
                "--output",
                str(directory / f"{split}-{session}.json"),
            ]
            with (directory / f"{split}-{session}.log").open("x") as log:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
            print("Completed", split, session, flush=True)
        return
    dev = [read(directory / f"development-{i}.json") for i in (0, 1)]
    for i, data in enumerate(dev):
        audit(data, collector.DEV, i)
    assert dev[0]["identity"] == dev[1]["identity"]
    development = aggregate(dev)
    if opts.mode == "fit":
        assert not (directory / "fresh-start.json").exists()
        fits = {}
        for kind in ("bytes", "geometry"):
            coefficients = scorer.fit(development, kind)
            folds = []
            for pair in collector.DEV:
                training = [r for r in development if (r["dim"], r["hidden"]) != pair]
                testing = [r for r in development if (r["dim"], r["hidden"]) == pair]
                folds.append(dict(pair=pair, evaluation=scorer.evaluate(testing, scorer.fit(training, kind), kind)))
            fits[kind] = dict(
                coefficients=coefficients,
                development=scorer.evaluate(development, coefficients, kind),
                leave_one_geometry_out=folds,
            )
        frozen = dict(
            fits=fits,
            identity=dev[0]["identity"],
            manifest_sha256=sha(manifest_path),
            development_sha256={f"development-{i}.json": sha(directory / f"development-{i}.json") for i in (0, 1)},
        )
        write(directory / "frozen-fit.json", frozen)
        print(json.dumps({k: brief(f["development"]) for k, f in fits.items()}, indent=2))
        return
    frozen = read(directory / "frozen-fit.json")
    assert frozen["manifest_sha256"] == sha(manifest_path)
    assert read(directory / "fresh-start.json")["frozen_fit_sha256"] == sha(directory / "frozen-fit.json")
    for name, digest in frozen["development_sha256"].items():
        assert sha(directory / name) == digest
    fresh = [read(directory / f"fresh-{i}.json") for i in (0, 1)]
    for i, data in enumerate(fresh):
        audit(data, collector.FRESH, i)
        assert data["identity"] == frozen["identity"]
    rows = aggregate(fresh)
    evaluations = {k: scorer.evaluate(rows, f["coefficients"], k) for k, f in frozen["fits"].items()}
    gates = {}
    for context in scorer.CONTEXTS:
        geometry = evaluations["geometry"][context]
        baseline = evaluations["bytes"][context]
        gates[context] = dict(
            passed=bool(
                geometry["complete"]
                and geometry["max_relative_error"] <= 0.15
                and geometry["max_relative_error"] <= baseline["max_relative_error"]
                and geometry["mean_absolute_relative_error"] <= baseline["mean_absolute_relative_error"]
                and geometry["max_selection_regret"] <= 0.01
            ),
            worst_error_limit=0.15,
            selection_regret_limit=0.01,
        )
    v3 = []
    registry = {c.name: c for c in scorer.production.CANDIDATES}
    for row in rows:
        value = scorer.production.estimate(
            registry[row["candidate"]], row["dim"], row["hidden"], manifest["baseline_v3"]["coefficients"]
        )
        v3.append(dict(row, predicted_ms=value, relative_error=abs(value - row["median_ms"]) / row["median_ms"]))
    profile = dict(
        schema=scorer.SCHEMA,
        kind="geometry",
        prediction_bounds=scorer.BOUNDS,
        identity=frozen["identity"],
        coefficients=frozen["fits"]["geometry"]["coefficients"],
        evaluation=gates,
        note="Experiment-only. packed10 repeats one MLP/weight set; neither context is a production decoder calibration.",
    )
    result = dict(
        status="completed",
        gates=gates,
        manifest=manifest,
        frozen_fit=frozen,
        frozen_fit_sha256=sha(directory / "frozen-fit.json"),
        development_measurements=dev,
        fresh_measurements=fresh,
        evaluations=evaluations,
        v3_transfer_diagnostic=v3,
        experiment_profile=profile,
        production_profiles_changed=False,
        production_scope_expanded=False,
    )
    assert opts.output is not None
    write(opts.output, result)
    write(directory / "experiment-profile.json", profile)
    print(json.dumps(dict(gates=gates, evaluations={k: brief(v) for k, v in evaluations.items()}), indent=2))


if __name__ == "__main__":
    main()
