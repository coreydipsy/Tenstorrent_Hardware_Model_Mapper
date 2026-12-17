#!/usr/bin/env python3
"""Gate new profiles with existing real-input evidence and fresh full-model runs."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import run
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model

DIRECTORY = ROOT / "experiments/placement_throughput"
CALIBRATION = Path(model.__file__).parent / "calibration"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "integrate", "audit"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    source = DIRECTORY / "mlp-accuracy-refinement-results.json"
    study = read(source)
    assert study["passed"] and model.execution_sources() == study["frozen_fit"]["execution_sources"]
    configs = (
        (
            "qwen7",
            "Qwen2.5-7B",
            "mlp_execution_wormhole_v2.json",
            "mlp_execution_wormhole_v3.json",
            "extended-mlp-results.json",
        ),
        (
            "qwen15",
            "Qwen2.5-1.5B",
            "mlp_execution_wormhole_v2_qwen15.json",
            "mlp_execution_wormhole_v3_qwen15.json",
            "qwen15_second_model_validation.json",
        ),
    )
    if opts.mode == "prepare":
        directory.mkdir(parents=True, exist_ok=False)
        coefficients = deepcopy(study["frozen_fit"]["coefficients"])
        coefficients["prediction_bounds"] = study["frozen_fit"]["prediction_bounds"]
        records = {}
        for name, checkpoint, old_name, new_name, evidence_name in configs:
            old = read(CALIBRATION / old_name)
            evidence = read(DIRECTORY / evidence_name)
            registry = {c.name: c for c in model.CANDIDATES}
            predictions = []
            winners = []
            for prompt, data in evidence["prompts"].items():
                collection = data["collection"]
                assert collection["execution_sources"] == model.execution_sources()
                for sample in sorted({r["sample"] for r in collection["rows"]}):
                    rows = [
                        r
                        for r in collection["rows"]
                        if r["sample"] == sample and r["candidate"] in old["eligible_qwen_candidates"]
                    ]
                    assert len(rows) == len(old["eligible_qwen_candidates"])
                    cases = []
                    for row in rows:
                        assert (
                            row["status"] == "passed"
                            and row["pcc"] >= 0.999
                            and row["nrmse"] <= 0.05
                            and row["cpu_nrmse_increase"] <= 0.01
                            and row["trace_eager_exact"]
                        )
                        value = model.estimate(registry[row["candidate"]], row["dim"], row["hidden"], coefficients)
                        cases.append(
                            dict(
                                prompt=prompt,
                                sample=sample,
                                candidate=row["candidate"],
                                measured_ms=row["median_ms"],
                                predicted_ms=value,
                                relative_error=abs(value - row["median_ms"]) / row["median_ms"],
                            )
                        )
                    chosen = min(cases, key=lambda r: (r["predicted_ms"], r["candidate"]))
                    winners.append(
                        dict(
                            prompt=prompt,
                            sample=sample,
                            choice=chosen["candidate"],
                            regret=chosen["measured_ms"] / min(r["measured_ms"] for r in cases) - 1,
                        )
                    )
                    predictions.extend(cases)
            metrics = dict(
                max_relative_error=max(r["relative_error"] for r in predictions),
                max_selection_regret=max(r["regret"] for r in winners),
                winners=winners,
                rows=predictions,
            )
            metrics["passed"] = metrics["max_relative_error"] <= 0.15 and metrics["max_selection_regret"] <= 0.01
            assert metrics["passed"], (name, metrics["max_relative_error"], metrics["max_selection_regret"])
            write(directory / f"{name}-real-evaluation.json", metrics)
            profile = dict(
                schema=3,
                method="Bounded grid-aware affine latency with nonnegative per-grid sharded floors; relative-residual constrained fit",
                coefficients=coefficients,
                candidate_registry=old["candidate_registry"],
                execution_sources=model.execution_sources(),
                validated_domain=old["validated_domain"],
                eligible_qwen_candidates=old["eligible_qwen_candidates"],
                evaluation=dict(
                    passed=True, **{k: v for k, v in study["evaluation"].items() if k not in ("rows", "winners")}
                ),
                real_validation_passed=True,
                real_model_evaluation=metrics,
                real_validation_sha256=sha(directory / f"{name}-real-evaluation.json"),
                real_input_evidence_sha256=sha(DIRECTORY / evidence_name),
                accuracy_study_file=str(source.relative_to(ROOT)),
                accuracy_study_sha256=sha(source),
                training_geometries=sorted({(r["dim"], r["hidden"]) for r in study["frozen_fit"]["development"]}),
                checkpoint_provenance=read(Path("/home/corey/models") / checkpoint / "download-provenance.json"),
                real_validation_note="Reused identical execution-source numerical evidence; new scoring checked on all 27 real inputs. Scope remains exact and opt-in.",
            )
            write(directory / new_name, profile)
            assert model.compatible(profile, old["validated_domain"])
            model.load_calibration(str(directory / new_name), (directory / new_name).stat().st_mtime_ns)
            records[name] = dict(
                profile=new_name,
                profile_sha256=sha(directory / new_name),
                legacy_profile=old_name,
                legacy_sha256=sha(CALIBRATION / old_name),
                real_evaluation=metrics,
                checkpoint=str(Path("/home/corey/models") / checkpoint),
            )
        fixture = read(DIRECTORY / "qwen15_second_model_validation.json")["manifest"]["prompts"]["science"]["path"]
        write(
            directory / "manifest.json",
            dict(
                study_sha256=sha(source),
                scorer_sha256=sha(Path(model.__file__)),
                harness_sha256=sha(Path(__file__)),
                models=records,
                prompt=fixture,
                prompt_sha256=sha(Path(fixture)),
            ),
        )
        print(
            {
                n: {k: v for k, v in r["real_evaluation"].items() if k not in ("rows", "winners")}
                for n, r in records.items()
            }
        )
        return
    manifest = read(directory / "manifest.json")
    assert (
        manifest["study_sha256"] == sha(source)
        and manifest["scorer_sha256"] == sha(Path(model.__file__))
        and manifest["harness_sha256"] == sha(Path(__file__))
    )
    assert sha(Path(manifest["prompt"])) == manifest["prompt_sha256"]
    for name, record in manifest["models"].items():
        assert sha(directory / record["profile"]) == record["profile_sha256"]
        assert sha(CALIBRATION / record["legacy_profile"]) == record["legacy_sha256"]
    if opts.mode == "integrate":
        for name, record in manifest["models"].items():
            run.VARIANTS = dict(
                dram={"AUTO_SHARD_ACT_MEM": "dram"},
                calibrated_mlp={"AUTO_SHARD_MLP_COST_MODEL": str(directory / record["profile"])},
            )
            sys.argv = [
                "run.py",
                "--checkpoint",
                record["checkpoint"],
                "--output-dir",
                str(directory / f"{name}-integration"),
                "--input-prompts",
                manifest["prompt"],
                "--instruct",
                "0",
                "--max-seq-len",
                "256",
                "--page-block-size",
                "64",
                "--backend",
                "reference",
                "--expected-prompt-tokens",
                "128",
                "--repeats",
                "1",
            ]
            run.main()
        return
    results = {}
    for name, record in manifest["models"].items():
        path = directory / f"{name}-integration"
        rows = read(path / "results.json")
        metadata = read(path / "manifest.json")
        assert len(rows) == 2
        for file, digest in metadata["source_sha256"].items():
            assert sha(ROOT / file) == digest
        outputs = {}
        for row in rows:
            log = path / row["log"]
            text = log.read_text()
            assert row["status"] == "passed" and sha(log) == row["log_sha256"]
            assert re.findall(r"prompt tokens min=(\d+), max=(\d+)", text) == [("128", "128")]
            assert "Done Capturing Decode Trace" in text and "128th token decode time:" in text
            if row["variant"] == "calibrated_mlp":
                assert len(re.findall("local MLP cost choice=l1 ", text)) == 28
            generation = re.findall(r"==USER 0 - OUTPUT\n(.*?)\n\n", text, re.S)
            assert len(generation) == 1
            outputs[row["variant"]] = generation[0]
        assert outputs["dram"] == outputs["calibrated_mlp"]
        results[name] = dict(runs=rows, generated_text_equal=True, all_28_layers_chose_l1=True)
    assert opts.output is not None
    write(
        opts.output,
        dict(
            passed=True,
            manifest=manifest,
            integration=results,
            profiles={n: read(directory / r["profile"]) for n, r in manifest["models"].items()},
            note="Four fresh full-model integration runs; printed text equality is not a token-ID or language-quality evaluation.",
        ),
    )
    print("Both model integrations and profile/source hashes passed.")


if __name__ == "__main__":
    main()
