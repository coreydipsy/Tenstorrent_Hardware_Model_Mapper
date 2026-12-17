#!/usr/bin/env python3
"""Fit nonnegative local decode latency formulas; entire shapes are held out."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.tt_transformers.tt.auto_shard.cost_model.mlp_execution import CANDIDATES, estimate, feature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-validation", type=Path)
    parser.add_argument("--hardware-scope", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError("Use a fresh output file")
    import numpy as np
    from scipy.optimize import nnls

    data = json.loads(opts.measurements.read_text())
    assert data["status"] == "completed"
    scope = json.loads(opts.hardware_scope.read_text())
    assert scope["runtime_sha256"] == data["runtime_sha256"] and scope["arch"] == data["arch"]
    assert scope["l1_unreserved"] == data["capacity"]
    registry = {c.name: c for c in CANDIDATES}
    groups = {}
    for row in data["rows"]:
        groups.setdefault((row["shape"], row["candidate"]), []).append(row)
    valid = []
    for (shape, name), rows in groups.items():
        if not all(r["status"] == "passed" for r in rows):
            continue
        assert len(rows) == 2
        for r in rows:
            assert (
                r["pcc"] >= 0.999 and r["nrmse"] <= 0.05 and r["cpu_nrmse_increase"] <= 0.01 and r["trace_eager_exact"]
            )
        valid.append(
            dict(
                shape=shape,
                candidate=name,
                dim=rows[0]["dim"],
                hidden=rows[0]["hidden"],
                split=rows[0]["split"],
                measured_ms=statistics.median(r["median_ms"] for r in rows),
            )
        )
    assert {r["shape"] for r in valid if r["split"] == "heldout"} == {"qwen3", "llama8"}
    coefficients = {}
    for family in ("dram", "l1", "sharded"):
        rows = [r for r in valid if r["split"] == "fit" and registry[r["candidate"]].family == family]
        assert len(rows) >= 3
        x = np.array([[1, feature(registry[r["candidate"]], r["dim"], r["hidden"])] for r in rows])
        y = np.array([r["measured_ms"] for r in rows])
        coef, _ = nnls(x / y[:, None], np.ones(len(y)))
        coefficients[family] = dict(intercept_ms=float(coef[0]), ms_per_mb=float(coef[1]))
    for row in valid:
        row["predicted_ms"] = estimate(registry[row["candidate"]], row["dim"], row["hidden"], coefficients)
        row["relative_error"] = abs(row["predicted_ms"] - row["measured_ms"]) / row["measured_ms"]
    heldout = [r for r in valid if r["split"] == "heldout"]
    winners = []
    for shape in ("qwen3", "llama8"):
        rows = [r for r in heldout if r["shape"] == shape]
        winners.append(
            dict(
                shape=shape,
                predicted=min(rows, key=lambda r: r["predicted_ms"])["candidate"],
                measured=min(rows, key=lambda r: r["measured_ms"])["candidate"],
            )
        )
    passed = max(r["relative_error"] for r in heldout) <= 0.20 and all(r["predicted"] == r["measured"] for r in winners)
    result = dict(
        schema=1,
        method="relative-residual NNLS: intercept_ms + ms_per_mb * quantized weight MB; per selected core for row sharding",
        coefficients=coefficients,
        measurements_sha256=hashlib.sha256(opts.measurements.read_bytes()).hexdigest(),
        measurement_file=str(opts.measurements),
        candidate_registry=data["candidates"],
        execution_sources=data["execution_sources"],
        validated_domain=data["qwen_context"],
        eligible_qwen_candidates=[],
        real_validation_passed=False,
        evaluation=dict(
            passed=passed,
            max_heldout_relative_error=max(r["relative_error"] for r in heldout),
            heldout_winners=winners,
            latency_error_limit=0.20,
        ),
        rows=valid,
        fit_harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if opts.real_validation:
        real = json.loads(opts.real_validation.read_text())
        assert real["status"] == "completed"
        assert real["execution_sources"] == data["execution_sources"]
        assert real["qwen_context"] == data["qwen_context"]
        for name in registry:
            rows = [r for r in real["rows"] if r["candidate"] == name]
            if len(rows) == 9 and all(r["status"] == "passed" for r in rows):
                result["eligible_qwen_candidates"].append(name)
        result["real_validation_passed"] = set(result["eligible_qwen_candidates"]) == {"dram", "l1", "sharded_8_b2"}
        result["real_validation_sha256"] = hashlib.sha256(opts.real_validation.read_bytes()).hexdigest()
    result["validated_domain"]["worker_grid"] = scope["worker_grid"]
    result["hardware_scope"] = scope
    opts.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                coefficients=coefficients, evaluation=result["evaluation"], eligible=result["eligible_qwen_candidates"]
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
