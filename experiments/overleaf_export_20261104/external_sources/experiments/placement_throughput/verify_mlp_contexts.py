#!/usr/bin/env python3
"""Independent formula, coverage and context-gate audit from saved raw evidence."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import mlp_context_model as model


def manual_features(name, dim, hidden, kind):
    tiles = dim * hidden / 1024
    if name.startswith("sharded_"):
        cores = int(name.split("_")[1])
        values = [float(cores == n) for n in (2, 4, 8)] + [tiles * (2 * 576 + 1088) / cores / 1e6]
        if kind == "geometry":
            values.append(hidden / 32 / cores)
        return values
    if kind == "bytes":
        return [1.0, tiles * (2 * 576 + 1088) / 1e6]
    return [
        1.0,
        tiles * 2 * 576 / min(hidden // 32, 64) / 1e6,
        tiles * 1088 / min(dim // 32, 64) / 1e6,
        (hidden // 32) / min(hidden // 32, 64),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    canonical_sha = lambda data: hashlib.sha256((json.dumps(data, indent=2) + "\n").encode()).hexdigest()
    result = json.loads(opts.results.read_text())
    frozen = result["frozen_fit"]
    manifest = result["manifest"]
    assert result["status"] == "completed"
    assert canonical_sha(frozen) == result["frozen_fit_sha256"]
    assert canonical_sha(manifest) == frozen["manifest_sha256"]
    for name, digest in manifest["source_sha256"].items():
        assert sha(ROOT / name) == digest
    assert manifest["execution_sources"] == model.production.execution_sources()
    fresh_pairs = {tuple(p) for p in manifest["fresh"]}
    assert len(fresh_pairs) == 8 and not fresh_pairs & {tuple(p) for p in manifest["previous_pairs"]}
    assert not fresh_pairs & {tuple(p) for p in manifest["development"]}
    assert len(manifest["previous_pairs"]) == 47
    identity = frozen["identity"]
    groups = {}
    statuses = {}
    for split, key in (("development", "development_measurements"), ("fresh", "fresh_measurements")):
        for session, data in enumerate(result[key]):
            assert data["identity"] == identity and data["session"] == session and data["profiled"] is False
            assert data["status"] == "completed" and data["total_mlps_per_block"] == 50
            if split == "development":
                assert canonical_sha(data) == frozen["development_sha256"][f"development-{session}.json"]
            pairs = {tuple(p) for p in manifest[split if split == "fresh" else "development"]}
            expected = {
                (d, h, c.name, context, seed)
                for d, h in pairs
                for c in model.production.CANDIDATES
                for context in model.CONTEXTS
                for seed in (3101, 3102)
            }
            keys = [(r["dim"], r["hidden"], r["candidate"], r["context"], r["seed"]) for r in data["rows"]]
            assert len(keys) == len(set(keys)) and set(keys) == expected
            statuses[f"{split}-{session}"] = dict(Counter(r["status"] for r in data["rows"]))
            for row in data["rows"]:
                if row["status"] == "passed":
                    pack = {"single_trace_50": 1, "packed10_trace_50": 10}[row["context"]]
                    assert row["launches_per_block"] == [50 // pack] * 5 and row["measured_total_mlps"] == [50] * 5
                    assert (
                        row["pcc"] >= 0.999
                        and row["nrmse"] <= 0.05
                        and row["cpu_nrmse_increase"] <= 0.01
                        and row["trace_eager_exact"]
                    )
                    assert len(row["timing_ms"]) == 5 and all(math.isfinite(t) and t > 0 for t in row["timing_ms"])
                    assert statistics.median(row["timing_ms"]) == row["median_ms"]
                if split == "fresh":
                    groups.setdefault((row["dim"], row["hidden"], row["candidate"], row["context"]), []).append(
                        dict(row, session=session)
                    )
    predictions = {kind: [] for kind in ("bytes", "geometry")}
    for (dim, hidden, name, context), rows in groups.items():
        assert len(rows) == 4 and {(r["session"], r["seed"]) for r in rows} == {
            (i, s) for i in (0, 1) for s in (3101, 3102)
        }
        if not all(r["status"] == "passed" for r in rows):
            continue
        family = "sharded" if name.startswith("sharded_") else name
        measured = statistics.median(r["median_ms"] for r in rows)
        for kind in predictions:
            vector = manual_features(name, dim, hidden, kind)
            values = frozen["fits"][kind]["coefficients"][context][family]
            assert len(values) == len(vector) and all(math.isfinite(v) and v >= 0 for v in values)
            predicted = sum(a * b for a, b in zip(vector, values))
            predictions[kind].append(
                dict(
                    dim=dim,
                    hidden=hidden,
                    candidate=name,
                    context=context,
                    measured_ms=measured,
                    predicted_ms=predicted,
                    relative_error=abs(predicted - measured) / measured,
                    samples={f"{r['session']}-{r['seed']}": r["median_ms"] for r in rows},
                )
            )
    metrics = {}
    seed_regrets = {}
    winners = {}
    for kind, rows in predictions.items():
        metrics[kind] = {}
        seed_regrets[kind] = {}
        winners[kind] = {}
        for context in model.CONTEXTS:
            cases = [r for r in rows if r["context"] == context]
            assert {(r["dim"], r["hidden"]) for r in cases} == fresh_pairs
            errors = [r["relative_error"] for r in cases]
            choices = []
            regrets = []
            for pair in sorted(fresh_pairs):
                options = [r for r in cases if (r["dim"], r["hidden"]) == pair]
                assert {"dram", "l1"} <= {r["candidate"] for r in options}
                selected = min(options, key=lambda r: (r["predicted_ms"], r["candidate"]))
                fastest = min(options, key=lambda r: r["measured_ms"])
                choices.append(
                    dict(
                        dim=pair[0],
                        hidden=pair[1],
                        predicted=selected["candidate"],
                        measured=fastest["candidate"],
                        regret=selected["measured_ms"] / fastest["measured_ms"] - 1,
                    )
                )
                for sample in selected["samples"]:
                    regrets.append(selected["samples"][sample] / min(r["samples"][sample] for r in options) - 1)
            measured = dict(
                max_relative_error=max(errors),
                mean_absolute_relative_error=statistics.mean(errors),
                max_selection_regret=max(r["regret"] for r in choices),
                strict_winner_matches=sum(r["predicted"] == r["measured"] for r in choices),
            )
            for key, value in measured.items():
                assert abs(value - result["evaluations"][kind][context][key]) < 1e-12
            metrics[kind][context] = measured
            seed_regrets[kind][context] = max(regrets)
            winners[kind][context] = choices
    for context in model.CONTEXTS:
        geometry, baseline = metrics["geometry"][context], metrics["bytes"][context]
        passed = (
            geometry["max_relative_error"] <= 0.15
            and geometry["max_relative_error"] <= baseline["max_relative_error"]
            and geometry["mean_absolute_relative_error"] <= baseline["mean_absolute_relative_error"]
            and geometry["max_selection_regret"] <= 0.01
        )
        assert passed == result["gates"][context]["passed"]
    estimator = model.Estimator(result["experiment_profile"], identity)
    registry = {c.name: c for c in model.production.CANDIDATES}
    for row in predictions["geometry"]:
        if result["gates"][row["context"]]["passed"]:
            assert (
                abs(
                    estimator.estimate(row["context"], registry[row["candidate"]], row["dim"], row["hidden"])
                    - row["predicted_ms"]
                )
                < 1e-12
            )
        else:
            try:
                estimator.estimate(row["context"], registry[row["candidate"]], row["dim"], row["hidden"])
            except ValueError:
                pass
            else:
                raise AssertionError("Failed context accepted by experiment API")
    summary = dict(
        audit_passed=True,
        results_sha256=sha(opts.results),
        metrics=metrics,
        gates=result["gates"],
        winners=winners,
        max_individual_session_seed_regret=seed_regrets,
        status_counts=statuses,
        source_sha256=sha(Path(__file__)),
        production_changed=False,
    )
    opts.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("winners",)}, indent=2))


if __name__ == "__main__":
    main()
