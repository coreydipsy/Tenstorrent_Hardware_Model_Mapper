#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prepare no-DP benchmark inputs and commands. This script never executes commands."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "llama": "meta-llama/Llama-3.1-8B",
    "qwen": "Qwen/Qwen2.5-7B",
    "phi": "microsoft/Phi-3.5-mini-instruct",
}
VARIANTS = ("auto", "1x1", "1x2", "2x2", "1x4")
# Source for tokenizer-specific fixtures. Every written prompt is re-encoded to
# verify its exact token count; cache capacity is kept independent of this count.
SOURCE = "The engineer checked the measurements and carefully recorded the results. " * 8192


@dataclass(frozen=True)
class Case:
    name: str
    prompt_tokens: int
    decode_steps: int
    batch: int = 1

    @property
    def max_seq_len(self):
        # ModelArgs' warmup path requires a power-of-two capped sequence length.
        return 1 << (self.prompt_tokens + self.decode_steps - 1).bit_length()


CORE = (
    Case("short", 128, 128),
    Case("short_long_output", 128, 512),
    Case("medium", 2048, 128),
    Case("long", 8192, 128),
    Case("very_long", 16384, 128),
    Case("long_short_output", 16384, 32),
    Case("batch4", 2048, 128, 4),
)
SMOKE = (CORE[0], CORE[3])

# Child runs must clear these inherited experiment settings before applying environment.
UNSET = (
    "AUTO_SHARD_*",
    "FORCE_*",
    "MAX_PREFILL_CHUNK_SIZE",
    "TT_MESH_GRAPH_DESC_PATH",
    "TT_CACHE_PATH",
    "MESH_DEVICE",
    "AUTO_DP",
    "CI",
    "PYTEST_ADDOPTS",
)


def make_plan(models, cases, repeats, output, python=sys.executable):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    output = Path(output).resolve()
    rows = []
    for repeat in range(1, repeats + 1):
        rotation = (repeat - 1) % len(VARIANTS)
        order = VARIANTS[rotation:] + VARIANTS[:rotation]
        for model in models:
            for case in cases:
                for variant in order:
                    pages = case.batch * ((case.max_seq_len + 63) // 64)
                    environment = {
                        "HF_MODEL": MODELS[model],
                        "MESH_DEVICE": "AUTO",
                        "AUTO_DP": "0",
                        "AUTO_SHARD_OPTIMIZED": "0",
                        "FORCE_HOST_SAMPLING": "1",
                        "TT_CACHE_PATH": str(output / "cache" / model),
                        "PYTHONPATH": str(ROOT),
                        "PYTHONUNBUFFERED": "1",
                        "TOKENIZERS_PARALLELISM": "false",
                        "LOGURU_LEVEL": "INFO",
                    }
                    if variant != "auto":
                        environment["FORCE_MESH"] = variant
                    command = [
                        python,
                        "-m",
                        "pytest",
                        "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
                        "-k",
                        "performance and batch-1 and not ci",
                        "-s",
                        "-v",
                        "--input_prompts",
                        str(output / "prompts" / model / f"{case.prompt_tokens}.json"),
                        "--instruct",
                        "0",
                        "--mode",
                        "full",
                        "--data_parallel",
                        "1",
                        "--batch_size",
                        str(case.batch),
                        "--max_seq_len",
                        str(case.max_seq_len),
                        "--max_generated_tokens",
                        str(case.decode_steps),
                        "--repeat_batches",
                        "1",
                        "--stop_at_eos",
                        "0",
                        "--enable_trace",
                        "--page_params",
                        json.dumps({"page_block_size": 64, "page_max_num_blocks_per_dp": pages}),
                    ]
                    rows.append(
                        {
                            "id": f"{model}_{case.name}_{variant}_r{repeat}",
                            "model": model,
                            "case": asdict(case),
                            "variant": variant,
                            "repeat": repeat,
                            "cwd": str(ROOT),
                            "command": command,
                            "environment": environment,
                            "unset_environment": list(UNSET),
                            "expected": {
                                "data_parallel": 1,
                                "prepared_min_tokens": case.prompt_tokens,
                                "prepared_max_tokens": case.prompt_tokens,
                                "pytest_passed": 1,
                                "timed_decode_steps": case.decode_steps - 1,
                            },
                        }
                    )
    return rows


def prepare_prompts(models, cases, output, tokenizer_factory=None):
    # Tokenizer-only and offline: no ModelArgs, TTNN, model weights or device APIs.
    if tokenizer_factory is None:
        from transformers import AutoTokenizer

        tokenizer_factory = lambda name: AutoTokenizer.from_pretrained(name, local_files_only=True)

    source_lengths, prepared_lengths = {}, {}
    fixtures = []
    for model in models:
        tokenizer = tokenizer_factory(MODELS[model])
        tokens = tokenizer.encode(SOURCE, add_special_tokens=False)
        if len(tokens) < max(case.prompt_tokens for case in cases):
            raise ValueError(f"{model}: fixture is too short ({len(tokens)} tokens)")
        source_lengths[model] = len(tokens)
        prepared_lengths[model] = {}
        for length in sorted({case.prompt_tokens for case in cases}):
            text = tokenizer.decode(tokens[:length], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            actual = len(tokenizer.encode(text, add_special_tokens=False))
            if actual != length:
                raise ValueError(f"{model}: decoded fixture re-encodes to {actual} tokens, expected {length}")
            fixtures.append((Path(output) / "prompts" / model / f"{length}.json", text))
            prepared_lengths[model][length] = actual
    # Verify all models before writing fixtures or replacing a manifest.
    for path, text in fixtures:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([{"prompt": text}]) + "\n")
    return source_lengths, prepared_lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "core"), default="core")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=["llama", "qwen"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "generated")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--prepare-prompts",
        "--verify-tokenizers",
        dest="prepare_prompts",
        action="store_true",
        help="Prepare exact-token prompt fixtures with offline cached tokenizers (CPU only)",
    )
    args = parser.parse_args()
    cases = SMOKE if args.suite == "smoke" else CORE
    rows = make_plan(args.models, cases, args.repeats, args.output, args.python)
    tokenizer_lengths, prepared_lengths = (
        prepare_prompts(args.models, cases, args.output) if args.prepare_prompts else (None, None)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "hardware_runs_executed": 0,
        "tokenizer_source_lengths": tokenizer_lengths,
        "prepared_prompt_lengths": prepared_lengths,
        "tokenizer_verification": (
            "passed" if tokenizer_lengths else "prompts not prepared; run with --prepare-prompts before using commands"
        ),
        "runs": rows,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(rows)} commands; no commands executed. Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
