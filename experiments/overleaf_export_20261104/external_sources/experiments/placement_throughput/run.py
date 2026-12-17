#!/usr/bin/env python3
"""Matched full-model auto-shard throughput comparisons; no synthetic weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.activation_residency.synthetic_hardware import idle_lock
from experiments.placement_throughput.checkpoint_files import weight_files

VARIANTS = {
    "dram": {"AUTO_SHARD_ACT_MEM": "dram"},
    "l1_interleaved": {"AUTO_SHARD_ACT_MEM": "l1"},
    "mlp_l1": {"AUTO_SHARD_ACT_MEM": "dram", "AUTO_SHARD_MLP_MEM": "l1"},
    "mlp_sharded": {
        "AUTO_SHARD_ACT_MEM": "dram",
        "AUTO_SHARD_MLP_MEM": "l1",
        "AUTO_SHARD_MLP_LAYOUT": "width_sharded",
        "AUTO_SHARD_MLP_CORE_GRID": "8x2",
    },
    "mlp_residual_sharded": {
        "AUTO_SHARD_ACT_MEM": "dram",
        "AUTO_SHARD_MLP_MEM": "l1",
        "AUTO_SHARD_MLP_LAYOUT": "width_sharded",
        "AUTO_SHARD_MLP_CORE_GRID": "8x2",
        "AUTO_SHARD_RESIDUAL_MEM": "l1",
        "AUTO_SHARD_RESIDUAL_LAYOUT": "width_sharded",
        "AUTO_SHARD_RESIDUAL_CORE_GRID": "8x1",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--python", default="/home/abhi/miniforge3/envs/metalium/bin/python")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--input-prompts", type=Path)
    parser.add_argument("--instruct", type=int, choices=(0, 1), default=1)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--page-block-size", type=int)
    parser.add_argument("--backend", choices=("reference", "optimized"), default="optimized")
    parser.add_argument("--expected-prompt-tokens", type=int)
    opts = parser.parse_args()
    checkpoint = opts.checkpoint.resolve()
    out = opts.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("Use a fresh output directory")
    config = json.loads((checkpoint / "config.json").read_text())
    if opts.repeats < 1 or opts.steps < 2:
        raise ValueError("Need positive repeats and at least2decode steps")
    prompt = (
        opts.input_prompts.resolve()
        if opts.input_prompts
        else ROOT / "models/tt_transformers/demo/sample_prompts/input_data_questions_prefill_128.json"
    )
    argv = [
        opts.python,
        "-m",
        "pytest",
        "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
        "-k",
        "performance and batch-1 and not ci",
        "-q",
        "-s",
        "--color=no",
        "--timeout=900",
        "--batch_size",
        "1",
        "--max_seq_len",
        str(opts.max_seq_len),
        "--max_generated_tokens",
        str(opts.steps),
        "--data_parallel",
        "1",
        "--repeat_batches",
        "1",
        "--stop_at_eos",
        "0",
        "--enable_trace",
        "--input_prompts",
        str(prompt),
        "--instruct",
        str(opts.instruct),
        "--mode",
        "full",
    ]
    if opts.page_block_size:
        pages = (opts.max_seq_len + opts.page_block_size - 1) // opts.page_block_size
        argv += [
            "--page_params",
            json.dumps(dict(page_block_size=opts.page_block_size, page_max_num_blocks_per_dp=pages)),
        ]
    env = os.environ.copy()
    # Freeze relevant placement/timing controls; leave credentials out of artifacts.
    for key in list(env):
        if key.startswith(("AUTO_SHARD_", "FORCE_", "MLP_FF", "ATTN_")) or key in (
            "PAD_MLP_CORES",
            "PYTEST_ADDOPTS",
            "CI",
            "AUTO_DP",
            "MAX_PREFILL_CHUNK_SIZE",
            "TT_MESH_GRAPH_DESC_PATH",
        ):
            env.pop(key, None)
    env.update(
        HF_MODEL=str(checkpoint),
        HF_HOME="/home/corey/.cache/huggingface",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=str(ROOT),
        MESH_DEVICE="N150",
        AUTO_DP="0",
        AUTO_SHARD_OBJECTIVE="memory_first",
        AUTO_SHARD_OPTIMIZED="1" if opts.backend == "optimized" else "0",
        FORCE_HOST_SAMPLING="1",
        TT_METAL_HOME="/home/abhi/tt-metal",
        TT_METAL_RUNTIME_ROOT="/home/abhi/tt-metal",
        TT_METAL_CACHE="/home/corey/.cache/tt-metal-residency",
        TT_CACHE_PATH="/home/corey/.cache/tt-placement-throughput/" + checkpoint.name,
        ARCH_NAME="wormhole_b0",
        LOGURU_LEVEL="INFO",
    )
    sources = list((ROOT / "models/tt_transformers/tt/auto_shard").glob("*.py")) + [
        ROOT / "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
        Path(__file__),
    ]
    manifest = dict(
        checkpoint=str(checkpoint),
        model_config=config,
        checkpoint_provenance=(
            json.loads((checkpoint / "download-provenance.json").read_text())
            if (checkpoint / "download-provenance.json").exists()
            else None
        ),
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
        prompt_sha256=hashlib.sha256(prompt.read_bytes()).hexdigest(),
        command=argv,
        variants=VARIANTS,
        repeats=opts.repeats,
        decode_steps=opts.steps,
        fixed_environment={
            k: env[k]
            for k in [
                "MESH_DEVICE",
                "AUTO_DP",
                "AUTO_SHARD_OBJECTIVE",
                "AUTO_SHARD_OPTIMIZED",
                "FORCE_HOST_SAMPLING",
                "TT_CACHE_PATH",
            ]
        },
        backend=opts.backend,
        instruct=opts.instruct,
        expected_prompt_tokens=opts.expected_prompt_tokens,
        scope="full checkpoint model, all layers, single chip, batch1, trace, fixed prompt, performance precision; compile and first decode step excluded by demo",
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if opts.prepare_only:
        print("Prepared", out)
        return
    for name in weight_files(checkpoint) + ["tokenizer.json", "tokenizer_config.json"]:
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)
    results = []
    for rep in range(opts.repeats):
        names = list(VARIANTS)
        if rep % 2:
            names.reverse()
        for name in names:
            row = dict(variant=name, repetition=rep + 1, status="running", log=f"{name}-rep{rep+1}.log")
            print("START", name, "rep", rep + 1, flush=True)
            run_env = env | VARIANTS[name]
            started = time.monotonic()
            lock = idle_lock()
            try:
                with (out / row["log"]).open("x") as log:
                    p = subprocess.run(argv, cwd=ROOT, env=run_env, stdout=log, stderr=subprocess.STDOUT, timeout=900)
                row["exit_code"] = p.returncode
            except subprocess.TimeoutExpired:
                row.update(exit_code=124, reason="900second timeout")
            finally:
                lock.close()
            row["elapsed_seconds"] = time.monotonic() - started
            log = (out / row["log"]).read_text(errors="replace")
            matches = re.findall(
                r"Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)", log
            )
            lengths = re.findall(r"prompt tokens min=(\d+), max=(\d+)", log)
            prompt_ok = opts.expected_prompt_tokens is None or lengths == [
                (str(opts.expected_prompt_tokens), str(opts.expected_prompt_tokens))
            ]
            if row["exit_code"] == 0 and re.search(r"\b1 passed\b", log) and len(matches) == 1 and prompt_ok:
                tpot, user, total = map(float, matches[0])
                row.update(status="passed", tpot_ms=tpot, tokens_per_second_per_user=user, tokens_per_second=total)
            else:
                row.update(
                    status="failed", reason=row.get("reason", "Expected one passing pytest and one timing summary")
                )
            row["log_sha256"] = hashlib.sha256((out / row["log"]).read_bytes()).hexdigest()
            results.append(row)
            (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            print("FINISH", json.dumps(row), flush=True)
            if row["status"] != "passed":
                print(log[-7000:], flush=True)
                raise SystemExit(1)
    summary = []
    for name in VARIANTS:
        speeds = [r["tokens_per_second"] for r in results if r["variant"] == name]
        summary.append(
            dict(
                variant=name,
                runs=len(speeds),
                median_tokens_per_second=statistics.median(speeds),
                min_tokens_per_second=min(speeds),
                max_tokens_per_second=max(speeds),
            )
        )
    baseline = summary[0]["median_tokens_per_second"]
    for r in summary:
        r["speedup_vs_dram"] = r["median_tokens_per_second"] / baseline
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
