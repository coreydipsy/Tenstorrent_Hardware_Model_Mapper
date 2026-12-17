#!/usr/bin/env python3
"""Compute a higher-precision teacher-forced reference without saving logits.

The utility is intentionally independent of TTNN. It tokenizes a fixed JSON
list of ``{"prompt": ...}`` records, runs a Hugging Face causal LM in FP32 on
CPU (or a user-selected torch device), and emits one streaming NLL record per
sequence. The output can be paired with ``aggregate_teacher_forced_nll.py``.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.placement_throughput.teacher_forced_nll import NLLAccumulator


def load_prompts(path):
    values = json.loads(Path(path).read_text())
    if not isinstance(values, list) or not values:
        raise ValueError("Prompt file must contain a non-empty JSON list")
    return [str(item["prompt"]) if isinstance(item, dict) else str(item) for item in values]


def score(model, tokenizer, text, max_tokens):
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    input_ids = encoded["input_ids"]
    if input_ids.shape[1] < 2:
        raise ValueError("Each sequence must contain at least two tokens")
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    accumulator = NLLAccumulator(record_token_nll=True)
    for step in range(logits.shape[1]):
        accumulator.update(logits[:, step, :], targets[:, step])
    return accumulator.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.float32, local_files_only=True, low_cpu_mem_usage=True
    ).to(args.device).eval()
    sequences = [score(model, tokenizer, prompt, args.max_tokens) for prompt in load_prompts(args.prompts)]
    pooled_nll = sum(item["nll_sum"] for item in sequences)
    pooled_tokens = sum(item["token_count"] for item in sequences)
    result = {
        "reference": "huggingface-causal-lm-fp32",
        "checkpoint": str(args.checkpoint),
        "sequence_count": len(sequences),
        "sequences": sequences,
        "nll_sum": pooled_nll,
        "token_count": pooled_tokens,
        "average_nll": pooled_nll / pooled_tokens,
        "perplexity": math.exp(pooled_nll / pooled_tokens),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("sequence_count", "token_count", "average_nll", "perplexity")}, indent=2))


if __name__ == "__main__":
    main()
