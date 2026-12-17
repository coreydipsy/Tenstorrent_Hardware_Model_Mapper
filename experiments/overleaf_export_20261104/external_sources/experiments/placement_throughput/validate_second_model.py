#!/usr/bin/env python3
"""Real-model transfer checks with frozen v2 coefficients and model-specific gates."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import run
from experiments.placement_throughput.extended_mlp_validation import TEXTS
from models.tt_transformers.tt.auto_shard.cost_model.mlp_execution import CANDIDATES, estimate, execution_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "evaluate", "integrate"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--python", default="/home/abhi/miniforge3/envs/metalium/bin/python")
    opts = parser.parse_args()
    checkpoint = opts.checkpoint.resolve()
    directory = opts.directory.resolve()
    source = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v2.json"
    base = json.loads(source.read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest_path = directory / "manifest.json"

    def benchmark(prompt, output, variants, repeats=1, python=opts.python):
        run.VARIANTS = variants
        sys.argv = [
            "run.py",
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output),
            "--input-prompts",
            str(prompt),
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
            str(repeats),
            "--python",
            python,
        ]
        run.main()

    if opts.mode == "capture":
        directory.mkdir(parents=True, exist_ok=False)
        from transformers import AutoTokenizer

        config = json.loads((checkpoint / "config.json").read_text())
        assert (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"]) == (1536, 8960, 28)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        manifest = dict(
            status="collecting",
            checkpoint=str(checkpoint),
            checkpoint_provenance=json.loads((checkpoint / "download-provenance.json").read_text()),
            source_profile_sha256=sha(source),
            coefficients=base["coefficients"],
            harness_sha256=sha(Path(__file__)),
            prompts={},
        )
        for name, text in TEXTS.items():
            tokens = tokenizer.encode(text, add_special_tokens=False)
            assert len(tokens) >= 128
            prompt = tokenizer.decode(tokens[:128], skip_special_tokens=False)
            assert len(tokenizer.encode(prompt, add_special_tokens=False)) == 128
            path = directory / f"{name}-prompt.json"
            path.write_text(json.dumps([dict(prompt=prompt)], indent=2) + "\n")
            manifest["prompts"][name] = dict(path=str(path), sha256=sha(path), source=text, tokens=128)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        for name, fixture in manifest["prompts"].items():
            captures = directory / f"{name}-captures"
            os.environ["MLP_CAPTURE_DIR"] = str(captures)
            benchmark(
                fixture["path"],
                directory / f"{name}-capture-run",
                {"dram": {"AUTO_SHARD_ACT_MEM": "dram"}},
                python=str(ROOT / "experiments/placement_throughput/capture_mlp_python.py"),
            )
            os.environ.pop("MLP_CAPTURE_DIR", None)
            env = os.environ.copy()
            env.update(
                PYTHONPATH=str(ROOT),
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONUNBUFFERED="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HOME="/home/corey/.cache/huggingface",
                MESH_DEVICE="N150",
                ARCH_NAME="wormhole_b0",
                TT_METAL_HOME="/home/abhi/tt-metal",
                TT_METAL_RUNTIME_ROOT="/home/abhi/tt-metal",
                TT_METAL_CACHE="/home/corey/.cache/tt-metal-residency",
                TT_CACHE_PATH=f"/home/corey/.cache/tt-placement-throughput/{checkpoint.name}",
            )
            cmd = [
                opts.python,
                str(ROOT / "experiments/placement_throughput/collect_mlp_costs.py"),
                "--checkpoint",
                str(checkpoint),
                "--real-captures",
                str(captures),
                "--output",
                str(directory / f"{name}-real.json"),
            ]
            with (directory / f"{name}-real.log").open("w") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
        manifest["status"] = "captured"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        return
    manifest = json.loads(manifest_path.read_text())
    assert sha(source) == manifest["source_profile_sha256"] and base["coefficients"] == manifest["coefficients"]
    assert sha(Path(__file__)) == manifest["harness_sha256"]
    if opts.mode == "evaluate":
        assert manifest["status"] == "captured"
        reports = {name: json.loads((directory / f"{name}-real.json").read_text()) for name in manifest["prompts"]}
        registry = {c.name: c for c in CANDIDATES}
        eligible = []
        summary = {}
        context = next(iter(reports.values()))["model_context"]
        for name, report in reports.items():
            assert report["status"] == "completed" and len(report["rows"]) == 45
            assert (
                report["model_context"] == context
                and report["execution_sources"] == execution_sources() == base["execution_sources"]
            )
        for name in registry:
            rows = [r for report in reports.values() for r in report["rows"] if r["candidate"] == name]
            assert len(rows) == 27
            admitted = all(r["status"] == "passed" for r in rows)
            summary[name] = dict(
                passed=sum(r["status"] == "passed" for r in rows),
                total=27,
                rejected=sum(r["status"] == "rejected_numerical" for r in rows),
                filtered=sum(r["status"] == "filtered" for r in rows),
            )
            if admitted:
                eligible.append(name)
        errors = []
        winners = []
        for prompt, report in reports.items():
            samples = sorted({r["sample"] for r in report["rows"]})
            assert len(samples) == 9
            for sample in samples:
                cases = [r for r in report["rows"] if r["sample"] == sample and r["candidate"] in eligible]
                best = min(cases, key=lambda r: r["median_ms"])
                for row in cases:
                    assert (
                        row["pcc"] >= 0.999
                        and row["nrmse"] <= 0.05
                        and row["cpu_nrmse_increase"] <= 0.01
                        and row["trace_eager_exact"]
                    )
                    predicted = estimate(
                        registry[row["candidate"]], context["dim"], context["hidden"], base["coefficients"]
                    )
                    errors.append(
                        dict(
                            prompt=prompt,
                            sample=sample,
                            candidate=row["candidate"],
                            measured_ms=row["median_ms"],
                            predicted_ms=predicted,
                            relative_error=abs(predicted - row["median_ms"]) / row["median_ms"],
                        )
                    )
                predicted = min(
                    cases,
                    key=lambda r: estimate(
                        registry[r["candidate"]], context["dim"], context["hidden"], base["coefficients"]
                    ),
                )
                winners.append(
                    dict(
                        prompt=prompt,
                        sample=sample,
                        predicted=predicted["candidate"],
                        measured=best["candidate"],
                        regret=predicted["median_ms"] / best["median_ms"] - 1,
                    )
                )
        passed = (
            {"dram", "l1"}.issubset(eligible)
            and max(r["relative_error"] for r in errors) <= 0.2
            and max(r["regret"] for r in winners) <= 0.01
        )
        evaluation = dict(
            passed=passed,
            max_relative_error=max(r["relative_error"] for r in errors),
            max_selection_regret=max(r["regret"] for r in winners),
            strict_winner_matches=sum(r["predicted"] == r["measured"] for r in winners),
            latency_error_limit=0.2,
            selection_regret_limit=0.01,
            winners=winners,
            rows=errors,
        )
        result = dict(
            status="completed",
            eligible=eligible,
            numerical_summary=summary,
            evaluation=evaluation,
            model_context=context,
            source_profile_sha256=sha(source),
            coefficients_unchanged=True,
            collection_sha256={name: sha(directory / f"{name}-real.json") for name in reports},
        )
        (directory / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
        if passed:
            profile = deepcopy(base)
            profile.update(
                validated_domain=context,
                eligible_qwen_candidates=eligible,
                real_validation_passed=True,
                real_model_evaluation=evaluation,
                real_validation_sha256=sha(directory / "evaluation.json"),
                checkpoint_provenance=manifest["checkpoint_provenance"],
                real_validation_note="Three natural prompts; real weights/inputs for this model. Frozen shared v2 coefficients.",
            )
            (directory / "model-profile.json").write_text(json.dumps(profile, indent=2) + "\n")
        print(
            json.dumps(
                dict(
                    eligible=eligible,
                    numerical_summary=summary,
                    evaluation={k: v for k, v in evaluation.items() if k not in ("rows", "winners")},
                ),
                indent=2,
            )
        )
        return
    evaluation = json.loads((directory / "evaluation.json").read_text())
    assert evaluation["evaluation"]["passed"]
    profile = directory / "model-profile.json"
    for index, (name, fixture) in enumerate(manifest["prompts"].items()):
        variants = {
            "dram": {"AUTO_SHARD_ACT_MEM": "dram"},
            "calibrated_mlp": {"AUTO_SHARD_MLP_COST_MODEL": str(profile)},
        }
        for candidate in CANDIDATES:
            if candidate.name not in evaluation["eligible"] or candidate.name == "dram":
                continue
            env = dict(AUTO_SHARD_ACT_MEM="dram", AUTO_SHARD_MLP_MEM=candidate.memory)
            if candidate.grid:
                env.update(
                    AUTO_SHARD_MLP_LAYOUT="width_sharded",
                    AUTO_SHARD_MLP_CORE_GRID=f"{candidate.grid[0]}x{candidate.grid[1]}",
                    AUTO_SHARD_MLP_GATE_BLOCK_W=str(candidate.gate_block),
                    AUTO_SHARD_MLP_DOWN_BLOCK_W=str(candidate.down_block),
                    AUTO_SHARD_MLP_OUT_SUBBLOCK_W=str(candidate.subblock),
                    AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES=str(candidate.budget),
                )
            variants[f"manual_{candidate.name}"] = env
        benchmark(fixture["path"], directory / f"{name}-integration", variants, repeats=3 if index == 0 else 1)
    manifest["status"] = "integrated"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
