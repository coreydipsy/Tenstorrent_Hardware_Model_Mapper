#!/usr/bin/env python3
"""Audit additional tests against the frozen v1 calibration; never refit it."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.tt_transformers.tt.auto_shard.cost_model.mlp_execution import CANDIDATES, estimate, execution_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError("Use a fresh output file")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    directory = opts.directory.resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    profile_path = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v1.json"
    assert sha(profile_path) == manifest["profile_sha256"]
    profile = json.loads(profile_path.read_text())
    assert profile["execution_sources"] == execution_sources()
    registry = {c.name: c for c in CANDIDATES}
    collector = Path(__file__).with_name("collect_mlp_costs.py")

    def audit_collection(path):
        data = json.loads(path.read_text())
        assert data["status"] == "completed"
        assert data["harness_sha256"] == sha(collector)
        assert data["execution_sources"] == profile["execution_sources"]
        for row in data["rows"]:
            if row["status"] == "passed":
                assert row["pcc"] >= 0.999 and row["nrmse"] <= 0.05 and row["cpu_nrmse_increase"] <= 0.01
                assert row["trace_eager_exact"] and len(row["trace_ms"]) == 5
                assert statistics.median(row["trace_ms"]) == row["median_ms"]
        return data

    shapes = audit_collection(directory / "additional-shapes.json")
    assert len(shapes["rows"]) == 30
    groups = {}
    for row in shapes["rows"]:
        assert row["split"] == "additional_heldout"
        groups.setdefault((row["shape"], row["candidate"]), []).append(row)
    predictions = []
    for (shape, name), rows in groups.items():
        assert len(rows) == 2
        if not all(r["status"] == "passed" for r in rows):
            continue
        measured = statistics.median(r["median_ms"] for r in rows)
        predicted = estimate(registry[name], rows[0]["dim"], rows[0]["hidden"], profile["coefficients"])
        predictions.append(
            dict(
                shape=shape,
                candidate=name,
                measured_ms=measured,
                predicted_ms=predicted,
                relative_error=abs(measured - predicted) / measured,
            )
        )
    winners = []
    for shape in sorted({r["shape"] for r in predictions}):
        rows = [r for r in predictions if r["shape"] == shape]
        winners.append(
            dict(
                shape=shape,
                predicted=min(rows, key=lambda r: r["predicted_ms"])["candidate"],
                measured=min(rows, key=lambda r: r["measured_ms"])["candidate"],
            )
        )

    def audit_run(path, expected):
        data = json.loads((path / "results.json").read_text())
        meta = json.loads((path / "manifest.json").read_text())
        assert len(data) == expected
        generations = {}
        for row in data:
            p = path / row["log"]
            text = p.read_text()
            assert row["status"] == "passed" and sha(p) == row["log_sha256"]
            assert len(re.findall("1 passed, 43 deselected", text)) == 1
            assert re.findall(r"prompt tokens min=(\d+), max=(\d+)", text) == [("128", "128")]
            assert "128th token decode time:" in text
            if expected > 1:
                assert "Done Capturing Decode Trace" in text
            if row["variant"] == "calibrated_mlp":
                assert len(re.findall("local MLP cost choice=l1 ", text)) == 28
            outputs = re.findall(r"==USER 0 - OUTPUT\n(.*?)\n\n", text, re.S)
            assert len(outputs) == 1
            generations[row["variant"]] = outputs[0]
            row["raw_log"] = str(p.relative_to(ROOT))
        for name, digest in meta["source_sha256"].items():
            assert sha(ROOT / name) == digest
        return dict(manifest=meta, runs=data, generated_texts=generations)

    real = {}
    for prompt, fixture in manifest["prompts"].items():
        assert sha(Path(fixture["path"])) == fixture["sha256"]
        data = audit_collection(directory / f"{prompt}-real.json")
        assert len(data["rows"]) == 45
        capture_dir = directory / f"{prompt}-captures"
        capture_manifest = json.loads((capture_dir / "manifest.json").read_text())
        assert capture_manifest["status"] == "complete" and len(capture_manifest["samples"]) == 9
        assert sha(capture_dir / "samples.pt") == capture_manifest["samples_sha256"]
        assert capture_manifest["harness_sha256"] == sha(Path(__file__).with_name("capture_mlp_python.py"))
        summary = {}
        for name in registry:
            rows = [r for r in data["rows"] if r["candidate"] == name]
            assert len(rows) == 9
            timed = [r for r in rows if r["status"] == "passed"]
            evaluated = [r for r in rows if "pcc" in r]
            summary[name] = dict(
                passed=len(timed),
                total=9,
                filtered=sum(r["status"] == "filtered" for r in rows),
                rejected=sum(r["status"] == "rejected_numerical" for r in rows),
                worst_pcc=min((r["pcc"] for r in evaluated), default=None),
                worst_nrmse=max((r["nrmse"] for r in evaluated), default=None),
                largest_cpu_nrmse_increase=max((r["cpu_nrmse_increase"] for r in evaluated), default=None),
                median_ms=statistics.median(r["median_ms"] for r in timed) if timed else None,
            )
        captured = audit_run(directory / f"{prompt}-capture-run", 1)
        integrated = audit_run(directory / f"{prompt}-integration", 3)
        baseline = captured["generated_texts"]["dram"]
        text_matches = {name: output == baseline for name, output in integrated["generated_texts"].items()}
        real[prompt] = dict(
            fixture=fixture,
            capture=capture_manifest,
            collection=data,
            summary=summary,
            capture_run=captured,
            integration=integrated,
            generated_text_matches_capture_baseline=text_matches,
        )
    worst = max(r["relative_error"] for r in predictions)
    sources = [collector, Path(__file__), Path(__file__).with_name("extended_mlp_validation.py")]
    result = dict(
        status="completed",
        profile_sha256=sha(profile_path),
        profile_unchanged=True,
        candidate_registry=[asdict(c) for c in CANDIDATES],
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
        shape_data=shapes,
        additional_predictions=predictions,
        additional_winners=winners,
        additional_shape_evaluation=dict(
            max_relative_error=worst,
            latency_limit=0.20,
            passed=worst <= 0.20 and all(r["predicted"] == r["measured"] for r in winners),
        ),
        prompts=real,
        scope="Additional validation only; no refitting or automatic-domain expansion.",
        limitations=[
            "Synthetic shape timings, not other full pretrained models.",
            "One full-model repetition per prompt/configuration; timing is preliminary.",
            "Captured checks cover three layers and three positions per prompt.",
            "Printed text equality is not token-ID equality or a language-quality benchmark.",
        ],
    )
    opts.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                shape_evaluation=result["additional_shape_evaluation"],
                winners=winners,
                real_checks={name: value["summary"] for name, value in real.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
