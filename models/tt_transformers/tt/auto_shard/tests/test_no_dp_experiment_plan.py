# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from experiments.no_dp_workloads.plan import CORE, SMOKE, VARIANTS, make_plan, prepare_prompts


def test_core_matrix_is_complete_and_does_not_enable_dp(tmp_path):
    rows = make_plan(["llama", "qwen"], CORE, 3, tmp_path, "python")
    assert len(rows) == 210
    assert len({row["id"] for row in rows}) == len(rows)
    for row in rows:
        command, env, case = row["command"], row["environment"], row["case"]
        option = lambda key: command[command.index(key) + 1]
        assert env["AUTO_DP"] == "0" and option("--data_parallel") == "1"
        assert option("--mode") == "full" and option("--repeat_batches") == "1"
        assert option("--instruct") == "0" and option("--stop_at_eos") == "0"
        assert "--global_batch_size" not in command
        capacity = int(option("--max_seq_len"))
        assert capacity >= case["prompt_tokens"] + int(option("--max_generated_tokens"))
        assert capacity & (capacity - 1) == 0
        pages = json.loads(option("--page_params"))
        assert pages["page_block_size"] * pages["page_max_num_blocks_per_dp"] >= case["batch"] * int(
            option("--max_seq_len")
        )
        assert Path(option("--input_prompts")).is_absolute()
        assert row["expected"]["timed_decode_steps"] == case["decode_steps"] - 1
        assert ("FORCE_MESH" not in env) if row["variant"] == "auto" else env["FORCE_MESH"] == row["variant"]


def test_variant_order_rotates_between_independent_repeats(tmp_path):
    rows = make_plan(["llama"], SMOKE[:1], 3, tmp_path)
    for repeat in range(1, 4):
        variants = [row["variant"] for row in rows if row["repeat"] == repeat]
        assert variants == list(VARIANTS[repeat - 1 :] + VARIANTS[: repeat - 1])


def test_smoke_suite_is_small(tmp_path):
    assert len(make_plan(["llama"], SMOKE, 1, tmp_path)) == 10


def test_exact_prompt_fixtures_match_manifest_paths(tmp_path):
    # A deterministic tokenizer lets this test exercise preparation without downloads.
    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(text)

        def decode(self, tokens, **kwargs):
            return "".join(tokens)

    _, lengths = prepare_prompts(["llama"], CORE, tmp_path, lambda _: Tokenizer())
    for row in make_plan(["llama"], CORE, 1, tmp_path):
        command = row["command"]
        path = command[command.index("--input_prompts") + 1]
        data = json.loads(Path(path).read_text())
        expected = row["case"]["prompt_tokens"]
        assert len(data[0]["prompt"]) == lengths["llama"][expected] == expected


def test_commands_parse_with_actual_demo_options():
    import argparse
    import importlib.util
    from types import SimpleNamespace
    from experiments.no_dp_workloads.plan import ROOT

    spec = importlib.util.spec_from_file_location("demo_options", ROOT / "models/tt_transformers/demo/conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser = argparse.ArgumentParser()
    module.pytest_addoption(SimpleNamespace(addoption=parser.add_argument))
    for row in make_plan(["llama", "qwen"], CORE, 1, ROOT / "unused-fixtures"):
        command = row["command"]
        parsed = parser.parse_args(command[command.index("--input_prompts") :])
        assert parsed.data_parallel == 1 and parsed.batch_size == row["case"]["batch"]
        assert parsed.mode == "full" and parsed.enable_trace


def test_each_case_satisfies_real_prefill_warmup_constraints(monkeypatch):
    from types import SimpleNamespace
    from models.tt_transformers.tt.model_config import ModelArgs

    monkeypatch.delenv("MAX_PREFILL_CHUNK_SIZE", raising=False)
    for case in CORE:
        for model in ("Llama-3.1-8B", "Qwen2.5-7B"):
            for device in ("N150", "N300", "N150x4"):
                config = SimpleNamespace(
                    base_model_name=model, model_name=model, device_name=device, max_seq_len=case.max_seq_len
                )
                chunk_limit = ModelArgs.get_max_prefill_chunk_size(config)
                config.capped_warmup_seq_len = min(chunk_limit, case.max_seq_len)
                config.trace_prefill_supported_seq_lens = ModelArgs.get_trace_prefill_supported_seq_lens(config)
                config.filter_warmup_seq_lens = lambda values: ModelArgs.filter_warmup_seq_lens(config, values)
                lengths = ModelArgs.get_warmup_prefill_supported_seq_lens(config)
                assert all(length <= case.max_seq_len for length in lengths)
