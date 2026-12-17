#!/usr/bin/env python3
"""Amended bounded study; preserve unrestricted failures and all raw measurements."""

import argparse
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import refine_mlp_accuracy as study
from experiments.placement_throughput import probe_mlp_transition as transition

BOUNDS = dict(min_dim=512, max_dim=4096, min_hidden=2048, max_hidden=18944)


def supported(row):
    return 512 <= row["dim"] <= 4096 and 2048 <= row["hidden"] <= 18944


def brief(result):
    return {k: v for k, v in result.items() if k not in ("rows", "winners")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "collect", "worker", "evaluate"))
    for name in ("directory", "development", "transition"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--session", type=int, choices=(0, 1))
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    directory, devdir, transdir = [getattr(opts, n).resolve() for n in ("directory", "development", "transition")]
    read, write, sha = study.read, study.write, study.sha
    frozen_path = directory / "frozen-fit.json"
    if opts.mode == "fit":
        assert not list(devdir.glob("fresh-*.json"))
        dev = [read(devdir / f"dev-{i}.json") for i in range(3)]
        probes = [read(transdir / f"session-{i}.json") for i in range(2)]
        for data in dev:
            study.audit(data, study.DEV)
        for data in probes:
            study.audit(data, transition.PAIRS)
        raw = [r for d in dev for r in d["rows"]]
        old = [r for r in study.historical() if (r["dim"], r["hidden"]) not in set(study.DEV)]
        rows = [r for r in study.aggregate(old + raw) if supported(r)]
        assert len({r["shape"] for r in rows}) == 29
        hypotheses = {}
        for formula in ("refit", "floor"):
            coefficients = study.fit(rows, formula)
            evaluation = study.evaluate(rows, coefficients)
            folds = []
            if evaluation["max_selection_regret"] <= 0.01:
                for shape in sorted({r["shape"] for r in rows}):
                    coefficients_fold = study.fit([r for r in rows if r["shape"] != shape], formula)
                    folds.append(study.evaluate([r for r in rows if r["shape"] == shape], coefficients_fold))
            hypotheses[formula] = dict(
                coefficients=coefficients,
                development=evaluation,
                folds=folds,
                loo_mean=statistics.mean(r["relative_error"] for f in folds for r in f["rows"]) if folds else None,
                loo_max=max(f["max_relative_error"] for f in folds) if folds else None,
            )
        valid = [n for n, h in hypotheses.items() if h["folds"]]
        assert valid, "No bounded formula passed the development regret gate"
        chosen = min(valid, key=lambda n: (hypotheses[n]["loo_mean"], n != "refit"))
        files = [
            Path(__file__),
            Path(study.__file__),
            Path(transition.__file__),
            Path(study.model.__file__),
            Path(study.collector.__file__),
            ROOT / "docs/data-placement/mlp-bounded-refinement-plan.md",
            study.BASE,
            study.BASE.with_name("mlp_execution_wormhole_v2_qwen15.json"),
        ]
        files += [devdir / f"dev-{i}.json" for i in range(3)] + [transdir / f"session-{i}.json" for i in range(2)]
        files += [devdir / "rejected-fit.json", devdir / "implementation-amendment.json", devdir / "manifest.json"]
        frozen = dict(
            selected=chosen,
            coefficients=hypotheses[chosen]["coefficients"],
            prediction_bounds=BOUNDS,
            hypotheses=hypotheses,
            development=rows,
            baseline=read(study.BASE),
            checkpoint=read(devdir / "manifest.json")["checkpoint"],
            fresh_pairs=study.FRESH,
            original_unrestricted_passed=False,
            unrestricted_rejected_fits=read(devdir / "rejected-fit.json"),
            initial_implementation_amendment=read(devdir / "implementation-amendment.json"),
            execution_sources=study.model.execution_sources(),
            source_data_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
            development_measurements=dev,
            transition_measurements=probes,
        )
        directory.mkdir(parents=True, exist_ok=False)
        write(frozen_path, frozen)
        print(
            dict(
                selected=chosen,
                development=brief(hypotheses[chosen]["development"]),
                loo_mean=hypotheses[chosen]["loo_mean"],
                loo_max=hypotheses[chosen]["loo_max"],
            ),
            flush=True,
        )
        return
    frozen = read(frozen_path)
    for name, digest in frozen["source_data_sha256"].items():
        assert sha(ROOT / name) == digest, f"Changed frozen source/data: {name}"
    assert frozen["execution_sources"] == study.model.execution_sources()
    if opts.mode == "collect":
        for session in range(2):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "worker",
                "--directory",
                str(directory),
                "--development",
                str(devdir),
                "--transition",
                str(transdir),
                "--session",
                str(session),
            ]
            with (directory / f"fresh-{session}.log").open("x") as log:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
            print("Completed fresh session", session, flush=True)
        return
    if opts.mode == "worker":
        pairs = study.FRESH
        if opts.session:
            pairs = tuple(reversed(pairs))
            study.model.CANDIDATES = (study.model.CANDIDATES[0], *reversed(study.model.CANDIDATES[1:]))
        study.collector.ADDITIONAL_SHAPES = study.shapes(pairs, "bounded_fresh")
        sys.argv = [
            "collect_mlp_costs.py",
            "--checkpoint",
            frozen["checkpoint"],
            "--additional-shapes",
            "--output",
            str(directory / f"fresh-{opts.session}.json"),
        ]
        study.collector.main()
        return
    data = [read(directory / f"fresh-{i}.json") for i in range(2)]
    for d in data:
        study.audit(d, study.FRESH)
    rows = study.aggregate([r for d in data for r in d["rows"]])
    inside = [r for r in rows if supported(r)]
    assert len({r["shape"] for r in rows}) == 8 and len({r["shape"] for r in inside}) == 7
    revised = study.evaluate(inside, frozen["coefficients"])
    baseline = study.evaluate(inside, frozen["baseline"]["coefficients"])
    weak = [r for r in frozen["development"] if (r["dim"], r["hidden"]) == (512, 2048)]
    before, after = [study.evaluate(weak, c) for c in (frozen["baseline"]["coefficients"], frozen["coefficients"])]
    passed = (
        revised["complete"]
        and revised["max_relative_error"] <= 0.15
        and revised["max_relative_error"] <= baseline["max_relative_error"]
        and revised["mean_absolute_relative_error"] <= baseline["mean_absolute_relative_error"]
        and revised["max_selection_regret"] <= 0.01
        and after["max_relative_error"] < before["max_relative_error"]
    )
    result = dict(
        passed=bool(passed),
        frozen_fit=frozen,
        frozen_fit_sha256=sha(frozen_path),
        evaluation=revised,
        v2_same_fresh=baseline,
        weak_before=before,
        weak_after=after,
        fresh_measurements=data,
        outside_domain_diagnostic=[r for r in rows if not supported(r)],
        fresh_sessions=[
            dict(
                revised=study.evaluate([r for r in study.aggregate(d["rows"]) if supported(r)], frozen["coefficients"]),
                baseline=study.evaluate(
                    [r for r in study.aggregate(d["rows"]) if supported(r)], frozen["baseline"]["coefficients"]
                ),
            )
            for d in data
        ],
        profiles_unchanged=True,
        scope_expanded=False,
    )
    assert opts.output is not None
    write(opts.output, result)
    print(
        dict(
            passed=passed,
            revised=brief(revised),
            baseline=brief(baseline),
            weak_before=before["max_relative_error"],
            weak_after=after["max_relative_error"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
