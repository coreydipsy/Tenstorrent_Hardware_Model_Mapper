#!/usr/bin/env python3
"""Audit captured-input checks and produce a small offline calibration exercise."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--capture-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-model", type=Path)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError("Use a fresh output file")
    root = Path(__file__).resolve().parents[2]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    data = json.loads(opts.validation.read_text())
    assert data["status"] == "completed" and len(data["results"]) == 45
    assert data["harness_sha256"] == sha(Path(__file__).with_name("validate_real_mlp.py"))
    capture_path = Path(data["capture_path"])
    assert sha(capture_path / "samples.pt") == data["captures"]["samples_sha256"]
    assert sha(Path(__file__).with_name("capture_mlp_python.py")) == data["captures"]["harness_sha256"]
    expected = set(data["captures"]["samples"])
    eligible = []
    for candidate in data["summary"]:
        rows = [r for r in data["results"] if r["candidate"] == candidate]
        assert len(rows) == 9 and {r["sample"] for r in rows} == expected
        for row in rows:
            assert row["trace_eager_exact"]
            passes = row["pcc"] >= 0.999 and row["nrmse"] <= 0.05 and row["cpu_nrmse_increase"] <= 0.01
            assert passes == (row["numerical_status"] == "accepted")
            if passes:
                assert len(row["trace_ms"]) == 5 and statistics.median(row["trace_ms"]) == row["median_trace_ms"]
            if candidate == "dram":
                assert row["baseline_exact_capture_match"]
            if "l1_plan" in row:
                p = row["l1_plan"]
                assert p["tensor_peak_bytes_per_core"] <= p["tensor_budget_bytes"]
                assert p["tensor_peak_bytes_per_core"] + p["workspace_reserve_bytes"] <= data["l1_unreserved_bytes"]
        if all(r["numerical_status"] == "accepted" for r in rows):
            eligible.append(candidate)
    assert set(eligible) == {"dram", "l1", "sharded_8core_block2"}
    # A measured lookup for ONE geometry, not a shape-general analytic model.
    # Layer 27 timings are excluded from fitting these candidate constants.
    estimates = {
        c: statistics.median(
            r["median_trace_ms"] for r in data["results"] if r["candidate"] == c and r["layer"] in (0, 13)
        )
        for c in eligible
    }
    predicted = min(estimates, key=estimates.get)
    holdout = []
    for pos in data["captures"]["positions"]:
        rows = [r for r in data["results"] if r["layer"] == 27 and r["position"] == pos and r["candidate"] in eligible]
        measured = min(rows, key=lambda r: r["median_trace_ms"])["candidate"]
        holdout.append(
            dict(
                layer=27,
                position=pos,
                predicted_winner=predicted,
                measured_winner=measured,
                errors=[
                    dict(
                        candidate=r["candidate"],
                        predicted_ms=estimates[r["candidate"]],
                        measured_ms=r["median_trace_ms"],
                        relative_error=abs(estimates[r["candidate"]] - r["median_trace_ms"]) / r["median_trace_ms"],
                    )
                    for r in rows
                ],
            )
        )
    manifest = json.loads((opts.capture_run / "manifest.json").read_text())
    capture_runs = json.loads((opts.capture_run / "results.json").read_text())
    assert len(capture_runs) == 1 and capture_runs[0]["status"] == "passed"
    log = opts.capture_run / capture_runs[0]["log"]
    assert sha(log) == capture_runs[0]["log_sha256"]
    for p, digest in manifest["source_sha256"].items():
        assert sha(root / p) == digest, p
    sources = [
        Path(__file__),
        Path(__file__).with_name("capture_mlp_python.py"),
        Path(__file__).with_name("validate_real_mlp.py"),
    ]
    artifact = dict(
        status="completed",
        validation=data,
        capture_run=dict(
            manifest=manifest,
            log=str(log),
            log_sha256=sha(log),
            note="Decode tracing overridden off for capture; timing is not a benchmark result.",
        ),
        source_sha256={str(p.relative_to(root)): sha(p) for p in sources},
        offline_calibration=dict(
            eligible_candidates=eligible,
            fit_layers=[0, 13],
            heldout_layers=[27],
            predicted_ms=estimates,
            heldout_checks=holdout,
            scope="Single-chip Qwen reference decode MLP, batch1, BF16 input, BF4 gate/up and BF8 down weights; includes common DRAM input clone.",
            limitation="Same geometry and prompt; this does not validate other shapes, workloads, devices, or full-model accuracy.",
        ),
        runtime_identity=json.loads(Path(__file__).with_name("qwen-results.json").read_text())["runtime_identity"],
    )
    validation_log = opts.validation.with_suffix(".log")
    if validation_log.exists():
        artifact["validation_log"] = dict(path=str(validation_log), sha256=sha(validation_log))
    if opts.full_model:
        full_manifest = json.loads((opts.full_model / "manifest.json").read_text())
        full_runs = json.loads((opts.full_model / "results.json").read_text())
        full_summary = json.loads((opts.full_model / "summary.json").read_text())
        assert len(full_runs) == 6
        generations = {}
        for row in full_runs:
            log_path = opts.full_model / row["log"]
            text = log_path.read_text()
            assert row["status"] == "passed" and sha(log_path) == row["log_sha256"]
            assert len(re.findall("1 passed, 43 deselected", text)) == 1
            assert re.findall(r"prompt tokens min=(\d+), max=(\d+)", text) == [("128", "128")]
            assert "MLP_BLOCK2_OVERRIDE:" in text and "Done Capturing Decode Trace" in text
            assert len(re.findall(r"^Auto Sharding MLP$", text, re.M)) == 28
            output = re.findall(r"==USER 0 - OUTPUT\n(.*?)\n\n", text, re.S)
            assert len(output) == 1
            generations[(row["variant"], row["repetition"])] = output[0]
            row["raw_log"] = str(log_path)
        matches = [generations[("dram", rep)] == generations[("mlp_sharded_8core_block2", rep)] for rep in (1, 2, 3)]
        for name, digest in full_manifest["source_sha256"].items():
            assert sha(root / name) == digest, name
        for row in full_summary:
            values = [r["tokens_per_second"] for r in full_runs if r["variant"] == row["variant"]]
            assert len(values) == 3 and statistics.median(values) == row["median_tokens_per_second"]
        launcher = Path(__file__).with_name("mlp_block2_python.py")
        artifact["full_model_confirmation"] = dict(
            manifest=full_manifest,
            runs=full_runs,
            summary=full_summary,
            experimental_program=dict(
                grid=[8, 1],
                in0_block_w=2,
                out_subblock_w=2,
                tensor_budget_bytes=524288,
                launcher=str(launcher.relative_to(root)),
                launcher_sha256=sha(launcher),
            ),
            generated_text_exact_matches=matches,
            limitation="Text equality for this one fixture is not a full-model quality benchmark or token-ID comparison.",
        )
    opts.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                eligible=eligible,
                predicted_ms=estimates,
                heldout_winner_matches=sum(r["predicted_winner"] == r["measured_winner"] for r in holdout),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
