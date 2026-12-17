#!/usr/bin/env python3
"""Prepare and run new real-prompt and held-out-shape checks without refitting."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import run

TEXTS = {
    "science": """A community garden can become a small ecosystem. Soil organisms break down
fallen leaves and release nutrients that plant roots absorb. Roots also help hold
soil in place when rain falls. Flowers provide nectar for bees and other insects,
while birds feed on seeds and insects. Different plants need different amounts
of sunlight and water, so gardeners observe the site before deciding where to
plant. A shaded corner may retain moisture longer than an exposed raised bed.
Compost improves the soil, but adding too much fertilizer can harm nearby streams.
Explain how these relationships affect the decisions a gardener makes over a season.
Include practical examples of observation, adaptation, and responsible water use.""",
    "programming": """A Python service receives temperature readings from several sensors.
Each reading contains a sensor identifier, a timestamp, and a numeric value.
Messages can arrive out of order, and occasionally the same message is delivered
twice. The service should calculate a rolling average for each sensor while
keeping memory use bounded. A reading with an invalid value should be logged
and ignored. Restarting the process should not silently count duplicate readings
again. Describe a design that separates parsing, validation, deduplication, and
aggregation. Discuss how to test the boundary conditions, including empty input,
late arrivals, duplicate timestamps, and a sensor that stops sending readings.
Explain the tradeoffs between keeping all observations and retaining a time window.""",
    "story": """Mara reached the mountain observatory just as the clouds began to part.
She had carried her grandfather's notebook through three days of rain, hoping
the astronomer there could explain its unfamiliar diagrams. Inside, a kettle
whistled beside a stack of star charts. The astronomer listened without interrupting,
then opened the notebook to a page marked with a pressed blue flower. The drawing
showed the same valley Mara had crossed that morning, but the bridge was missing
and the river followed a different course. Outside, the telescope turned slowly
toward the eastern sky. Continue the scene, developing the mystery through the
characters' observations and conversation rather than resolving everything at once.""",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--python", default="/home/abhi/miniforge3/envs/metalium/bin/python")
    opts = parser.parse_args()
    if opts.output_dir.exists():
        raise FileExistsError("Use a fresh output directory")
    opts.output_dir.mkdir(parents=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(opts.checkpoint, local_files_only=True)
    profile = ROOT / "models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v1.json"
    manifest = dict(
        profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
        checkpoint=str(opts.checkpoint.resolve()),
        prompts={},
        events=[],
        purpose="additional validation only; no fitting, no default or domain changes",
    )
    manifest_path = opts.output_dir / "manifest.json"

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    for name, text in TEXTS.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 128:
            raise ValueError(f"{name} needs at least 128 tokens")
        prompt = tokenizer.decode(ids[:128], skip_special_tokens=False)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) != 128:
            raise ValueError("Prompt did not round-trip to exactly 128 tokens")
        path = opts.output_dir / f"{name}-prompt.json"
        path.write_text(json.dumps([dict(prompt=prompt)], indent=2) + "\n")
        manifest["prompts"][name] = dict(
            path=str(path.resolve()), tokens=128, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source=text
        )
    save()
    if opts.prepare_only:
        return

    def collect(output, captures=None):
        env = os.environ.copy()
        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HOME="/home/corey/.cache/huggingface",
            PYTHONPATH=str(ROOT),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            MESH_DEVICE="N150",
            ARCH_NAME="wormhole_b0",
            TT_METAL_HOME="/home/abhi/tt-metal",
            TT_METAL_RUNTIME_ROOT="/home/abhi/tt-metal",
            TT_METAL_CACHE="/home/corey/.cache/tt-metal-residency",
            TT_CACHE_PATH="/home/corey/.cache/tt-placement-throughput/Qwen2.5-7B",
        )
        cmd = [
            opts.python,
            str(ROOT / "experiments/placement_throughput/collect_mlp_costs.py"),
            "--checkpoint",
            str(opts.checkpoint.resolve()),
            "--output",
            str(output),
        ]
        cmd += ["--real-captures", str(captures)] if captures else ["--additional-shapes"]
        with output.with_suffix(".log").open("w") as log:
            subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
        manifest["events"].append(dict(kind="collector", command=cmd, output=str(output)))
        save()

    def benchmark(prompt, output, variants, python=opts.python):
        run.VARIANTS = variants
        sys.argv = [
            "run.py",
            "--checkpoint",
            str(opts.checkpoint.resolve()),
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
            "1",
            "--python",
            python,
        ]
        run.main()
        manifest["events"].append(dict(kind="full-model", output=str(output)))
        save()

    collect(opts.output_dir / "additional-shapes.json")
    for name, prompt in manifest["prompts"].items():
        captures = opts.output_dir / f"{name}-captures"
        os.environ["MLP_CAPTURE_DIR"] = str(captures.resolve())
        benchmark(
            prompt["path"],
            opts.output_dir / f"{name}-capture-run",
            {"dram": {"AUTO_SHARD_ACT_MEM": "dram"}},
            str(ROOT / "experiments/placement_throughput/capture_mlp_python.py"),
        )
        os.environ.pop("MLP_CAPTURE_DIR", None)
        collect(opts.output_dir / f"{name}-real.json", captures)
        benchmark(
            prompt["path"],
            opts.output_dir / f"{name}-integration",
            {
                "dram": {"AUTO_SHARD_ACT_MEM": "dram"},
                "calibrated_mlp": {"AUTO_SHARD_MLP_COST_MODEL": str(profile)},
                "manual_sharded_b2": dict(
                    AUTO_SHARD_ACT_MEM="dram",
                    AUTO_SHARD_MLP_MEM="l1",
                    AUTO_SHARD_MLP_LAYOUT="width_sharded",
                    AUTO_SHARD_MLP_CORE_GRID="8x1",
                    AUTO_SHARD_MLP_GATE_BLOCK_W="2",
                    AUTO_SHARD_MLP_DOWN_BLOCK_W="2",
                    AUTO_SHARD_MLP_OUT_SUBBLOCK_W="2",
                    AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES="524288",
                ),
            },
        )
    assert hashlib.sha256(profile.read_bytes()).hexdigest() == manifest["profile_sha256"]
    manifest["status"] = "completed"
    save()


if __name__ == "__main__":
    main()
