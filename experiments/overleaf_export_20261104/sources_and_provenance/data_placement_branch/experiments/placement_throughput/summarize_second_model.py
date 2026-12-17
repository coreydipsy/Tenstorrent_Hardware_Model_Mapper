#!/usr/bin/env python3
"""Independently audit second-model captures, frozen predictions and integration."""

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
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    directory = opts.directory.resolve()
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    read = lambda path: json.loads(path.read_text())
    manifest = read(directory / "manifest.json")
    assert manifest["status"] == "integrated"
    assert manifest["harness_sha256"] == sha(Path(__file__).with_name("validate_second_model.py"))
    base_path = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v2.json"
    base = read(base_path)
    assert sha(base_path) == manifest["source_profile_sha256"]
    profile = read(directory / "model-profile.json")
    evaluation = read(directory / "evaluation.json")
    assert profile["coefficients"] == base["coefficients"] == manifest["coefficients"]
    assert profile["real_validation_sha256"] == sha(directory / "evaluation.json")
    assert model.compatible(profile, evaluation["model_context"])
    assert not model.compatible(base, evaluation["model_context"])
    assert profile["candidate_registry"] == json.loads(json.dumps([asdict(c) for c in model.CANDIDATES]))
    assert profile["eligible_qwen_candidates"] == evaluation["eligible"]
    registry = {c.name: c for c in model.CANDIDATES}
    prompts = {}
    prediction_errors, regrets = [], []
    for index, (name, fixture) in enumerate(manifest["prompts"].items()):
        assert sha(Path(fixture["path"])) == fixture["sha256"]
        capture_dir = directory / f"{name}-captures"
        capture = read(capture_dir / "manifest.json")
        assert capture["status"] == "complete" and len(capture["samples"]) == 9
        assert capture["config_sha256"] == sha(Path(manifest["checkpoint"]) / "config.json")
        assert capture["layers"] == [0, 13, 27] and capture["positions"] == [128, 143, 191]
        assert capture["harness_sha256"] == sha(Path(__file__).with_name("capture_mlp_python.py"))
        assert capture["samples_sha256"] == sha(capture_dir / "samples.pt")
        collection_path = directory / f"{name}-real.json"
        collection = read(collection_path)
        assert sha(collection_path) == evaluation["collection_sha256"][name]
        assert collection["status"] == "completed" and len(collection["rows"]) == 45
        assert collection["harness_sha256"] == sha(Path(__file__).with_name("collect_mlp_costs.py"))
        assert collection["execution_sources"] == model.execution_sources()
        for sample in capture["samples"]:
            rows = [r for r in collection["rows"] if r["sample"] == sample and r["candidate"] in evaluation["eligible"]]
            assert len(rows) == len(evaluation["eligible"])
            for row in rows:
                assert row["status"] == "passed" and row["trace_eager_exact"]
                assert row["pcc"] >= 0.999 and row["nrmse"] <= 0.05 and row["cpu_nrmse_increase"] <= 0.01
                assert len(row["trace_ms"]) == 5 and statistics.median(row["trace_ms"]) == row["median_ms"]
                prediction = model.estimate(
                    registry[row["candidate"]], row["dim"], row["hidden"], profile["coefficients"]
                )
                prediction_errors.append(abs(prediction - row["median_ms"]) / row["median_ms"])
            selected = min(
                rows,
                key=lambda r: model.estimate(registry[r["candidate"]], r["dim"], r["hidden"], profile["coefficients"]),
            )
            regrets.append(selected["median_ms"] / min(r["median_ms"] for r in rows) - 1)
        runs = {}
        baseline_text = None
        for suffix, expected in (("capture-run", 1), ("integration", 12 if index == 0 else 4)):
            path = directory / f"{name}-{suffix}"
            metadata = read(path / "manifest.json")
            for source, digest in metadata["source_sha256"].items():
                assert sha(ROOT / source) == digest
            results = read(path / "results.json")
            assert len(results) == expected
            for row in results:
                log = path / row["log"]
                text = log.read_text()
                assert sha(log) == row["log_sha256"] and row["status"] == "passed"
                assert re.findall(r"prompt tokens min=(\d+), max=(\d+)", text) == [("128", "128")]
                assert "128th token decode time:" in text
                if suffix == "integration":
                    assert "Done Capturing Decode Trace" in text
                if row["variant"] == "calibrated_mlp":
                    assert len(re.findall("local MLP cost choice=l1 ", text)) == 28
                texts = re.findall(r"==USER 0 - OUTPUT\n(.*?)\n\n", text, re.S)
                assert len(texts) == 1
                if suffix == "capture-run":
                    baseline_text = texts[0]
                else:
                    assert texts[0] == baseline_text
                    runs.setdefault(row["variant"], []).append(row["tokens_per_second"])
            if suffix == "integration":
                assert set(runs) == {"dram", "calibrated_mlp", "manual_l1", "manual_sharded_4_b2"}
        prompts[name] = dict(
            collection=collection,
            capture=capture,
            runs=runs,
            median_tokens_per_second={key: statistics.median(values) for key, values in runs.items()},
            generated_text_matches_capture_baseline=True,
        )
    assert max(prediction_errors) == evaluation["evaluation"]["max_relative_error"] <= 0.2
    assert max(regrets) == evaluation["evaluation"]["max_selection_regret"] <= 0.01
    result = dict(
        status="passed",
        profile=profile,
        profile_sha256=sha(directory / "model-profile.json"),
        manifest=manifest,
        evaluation=evaluation,
        prompts=prompts,
        integration_runs=20,
        coefficients_unchanged=True,
        source_sha256={
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("validate_second_model.py"),
                Path(__file__).with_name("checkpoint_files.py"),
            )
        },
        limitations=[
            "This geometry was used in synthetic development; this is real-model transfer, not unseen-shape validation.",
            "One device, batch 1, reference decode; three layers and three positions per prompt.",
            "Three throughput repetitions for science, one each for programming and story; preliminary timings.",
            "Printed text equality does not prove token-ID equality or language quality.",
            "Manual MLP L1 also places the preceding norm in L1; automatic selection changes only MLP internals.",
        ],
    )
    opts.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                status=result["status"],
                evaluation=evaluation["evaluation"]["max_relative_error"],
                throughput={name: data["median_tokens_per_second"] for name, data in prompts.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
