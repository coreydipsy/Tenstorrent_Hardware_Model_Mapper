#!/usr/bin/env python3
"""Freeze, collect and evaluate additional geometry probes without refitting."""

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
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model

SHAPES = tuple(
    (f"unseen{dim}_{hidden}", dim, hidden, "unseen_v2")
    for dim, hidden in (
        (512, 2048),
        (1280, 5120),
        (1792, 7168),
        (2048, 8192),
        (2560, 10240),
        (3072, 10240),
        (3840, 15360),
        (4096, 18432),
    )
)
SEEDS = {"3101", "3102"}
PROFILE = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v2.json"
PLAN = ROOT / "docs/data-placement/unseen-shapes-validation-plan.md"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_unseen(shapes, old_pairs):
    pairs = [(r[1], r[2]) for r in shapes]
    if len(set(pairs)) != len(pairs) or set(pairs) & set(old_pairs):
        raise ValueError("Study geometries must be unique and previously unseen")


def aggregate(rows, shapes, candidates):
    expected = {(s[0], c.name, seed) for s in shapes for c in candidates for seed in SEEDS}
    keys = [(r["shape"], r["candidate"], r["sample"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Incomplete or duplicate shape/candidate/seed coverage")
    summaries, accepted = [], []
    for name, dim, hidden, split in shapes:
        for candidate in candidates:
            cases = [r for r in rows if r["shape"] == name and r["candidate"] == candidate.name]
            for row in cases:
                assert (row["dim"], row["hidden"], row["split"]) == (dim, hidden, split)
                assert row["status"] in {"passed", "filtered", "rejected_numerical"}
                if row["status"] == "passed":
                    assert row["pcc"] >= 0.999 and row["nrmse"] <= 0.05 and row["cpu_nrmse_increase"] <= 0.01
                    assert row["trace_eager_exact"] is True and len(row["trace_ms"]) == 5
                    assert all(math.isfinite(t) and t > 0 for t in row["trace_ms"])
                    assert statistics.median(row["trace_ms"]) == row["median_ms"]
            admitted = all(r["status"] == "passed" for r in cases)
            summaries.append(
                dict(
                    shape=name,
                    candidate=candidate.name,
                    admitted=admitted,
                    statuses={seed: next(r["status"] for r in cases if r["sample"] == seed) for seed in sorted(SEEDS)},
                )
            )
            if admitted:
                accepted.append(
                    dict(
                        shape=name,
                        dim=dim,
                        hidden=hidden,
                        candidate=candidate.name,
                        measured_ms=statistics.median(r["median_ms"] for r in cases),
                        seed_ms={r["sample"]: r["median_ms"] for r in cases},
                    )
                )
    return accepted, summaries


def evaluate(rows, shapes, coefficients):
    registry = {c.name: c for c in model.CANDIDATES}
    predictions, winners = [], []
    complete = True
    for name, _, _, _ in shapes:
        cases = []
        for row in rows:
            if row["shape"] != name:
                continue
            predicted = model.estimate(registry[row["candidate"]], row["dim"], row["hidden"], coefficients)
            cases.append(
                dict(
                    row, predicted_ms=predicted, relative_error=abs(predicted - row["measured_ms"]) / row["measured_ms"]
                )
            )
        complete &= {"dram", "l1"}.issubset({r["candidate"] for r in cases})
        if not cases:
            continue
        predicted = min(cases, key=lambda r: (r["predicted_ms"], r["candidate"]))
        measured = min(cases, key=lambda r: r["measured_ms"])
        winners.append(
            dict(
                shape=name,
                predicted=predicted["candidate"],
                measured=measured["candidate"],
                regret=predicted["measured_ms"] / measured["measured_ms"] - 1,
                per_seed_regret={
                    seed: predicted["seed_ms"][seed] / min(r["seed_ms"][seed] for r in cases) - 1
                    for seed in sorted(SEEDS)
                },
            )
        )
        predictions.extend(cases)
    worst = max((r["relative_error"] for r in predictions), default=None)
    regret = max((r["regret"] for r in winners), default=None)
    return dict(
        passed=bool(complete and worst is not None and worst <= 0.20 and regret <= 0.01),
        complete=bool(complete),
        max_relative_error=worst,
        max_selection_regret=regret,
        latency_error_limit=0.20,
        selection_regret_limit=0.01,
        strict_winner_matches=sum(r["predicted"] == r["measured"] for r in winners),
        winners=winners,
        rows=predictions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "collect", "evaluate"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    manifest_path = directory / "frozen-study.json"
    if opts.mode == "prepare":
        assert opts.checkpoint is not None
        profile = read(PROFILE)
        original = ROOT / "experiments/placement_throughput/mlp-cost-shapes.json"
        extended = ROOT / "experiments/placement_throughput/extended-mlp-results.json"
        previous = read(original)["rows"] + read(extended)["shape_data"]["rows"]
        old_pairs = {(r["dim"], r["hidden"]) for r in previous}
        old_pairs |= {(r[1], r[2]) for r in profile["fresh_shapes"]}
        assert len(old_pairs) == 15
        verify_unseen(SHAPES, old_pairs)
        checkpoint = opts.checkpoint.resolve()
        sources = [
            Path(__file__),
            Path(collector.__file__),
            Path(model.__file__),
            PLAN,
            PROFILE,
            PROFILE.with_name("mlp_execution_wormhole_v2_qwen15.json"),
            original,
            extended,
        ]
        manifest = dict(
            shapes=SHAPES,
            previously_seen_pairs=sorted(old_pairs),
            checkpoint=str(checkpoint),
            config_sha256=sha(checkpoint / "config.json"),
            coefficients=profile["coefficients"],
            execution_sources=model.execution_sources(),
            candidates=[asdict(c) for c in model.CANDIDATES],
            sources_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
            feasibility={s[0]: {c.name: c.feasible(s[1], s[2], 1465568) for c in model.CANDIDATES} for s in SHAPES},
            reference_capacity_bytes=1465568,
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            gate=dict(max_relative_error=0.20, max_selection_regret=0.01),
            note="Frozen v2; no fit, profile update or scope expansion in this study.",
        )
        directory.mkdir(parents=True, exist_ok=False)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            json.dumps(
                dict(previously_seen_pairs=len(old_pairs), new_shapes=len(SHAPES), feasibility=manifest["feasibility"]),
                indent=2,
            )
        )
        return
    frozen = read(manifest_path)
    for source, digest in frozen["sources_sha256"].items():
        assert sha(ROOT / source) == digest, f"Changed frozen source: {source}"
    assert sha(Path(frozen["checkpoint"]) / "config.json") == frozen["config_sha256"]
    assert frozen["execution_sources"] == model.execution_sources()
    assert frozen["candidates"] == json.loads(json.dumps([asdict(c) for c in model.CANDIDATES]))
    assert frozen["shapes"] == json.loads(json.dumps(SHAPES))
    assert frozen["coefficients"] == read(PROFILE)["coefficients"]
    verify_unseen(SHAPES, map(tuple, frozen["previously_seen_pairs"]))
    measurement = directory / "measurements.json"
    if opts.mode == "collect":
        collector.ADDITIONAL_SHAPES = SHAPES
        sys.argv = [
            "collect_mlp_costs.py",
            "--checkpoint",
            frozen["checkpoint"],
            "--output",
            str(measurement),
            "--additional-shapes",
        ]
        collector.main()
        return
    assert opts.output is not None and not opts.output.exists()
    data = read(measurement)
    assert data["status"] == "completed" and data["shapes"] == frozen["shapes"]
    assert data["execution_sources"] == frozen["execution_sources"]
    assert data["harness_sha256"] == sha(Path(collector.__file__))
    assert data["candidates"] == frozen["candidates"]
    assert data["runtime_sha256"] == read(PROFILE)["validated_domain"]["runtime_sha256"]
    assert data["arch"] == read(PROFILE)["validated_domain"]["arch"]
    assert data["capacity"] == frozen["reference_capacity_bytes"]
    rows, summary = aggregate(data["rows"], SHAPES, model.CANDIDATES)
    for row in summary:
        feasible = frozen["feasibility"][row["shape"]][row["candidate"]]
        assert all((status != "filtered") == feasible for status in row["statuses"].values())
    result = dict(
        status="completed",
        frozen_study=frozen,
        measurements=data,
        measurements_sha256=sha(measurement),
        numerical_summary=summary,
        evaluation=evaluate(rows, SHAPES, frozen["coefficients"]),
        in_range_evaluation=evaluate(rows, SHAPES[1:], frozen["coefficients"]),
        profiles_unchanged=True,
        production_scope_expanded=False,
        default_changed=False,
        limitations=[
            "Synthetic inputs and weights, not a pretrained-model benchmark.",
            "One runtime/device, batch 1 and reference decode only.",
            "Repeated timing samples do not establish cross-session confidence intervals.",
        ],
    )
    opts.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: {n: v for n, v in result[k].items() if n != "rows"} for k in ("evaluation", "in_range_evaluation")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
