import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def runner(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("qwen_validation_test_module", Path(__file__).with_name("run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "GENERATED", tmp_path)
    monkeypatch.setattr(module, "DEPENDENCY", tmp_path / "prior.json")
    monkeypatch.setattr(module, "LLAMA_DEPENDENCY", tmp_path / "llama.json")
    monkeypatch.setattr(module, "HARDWARE_LOCK", tmp_path / "hardware.lock")
    return module


def test_default_policy_clears_inherited_sampling_override(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    monkeypatch.setenv("PAD_MLP_CORES", "8")
    item = dict(
        command=["python"],
        unset_environment=list(runner.old_unset()),
        environment=dict(AUTO_DP="1", PYTHONPATH=str(tmp_path)),
    )
    env = runner.backend.environment(item, tmp_path)
    assert "FORCE_HOST_SAMPLING" not in env and "PAD_MLP_CORES" not in env


def test_dp_parser_rejects_wrong_plan_prompt_heartbeat_and_skip(runner):
    item = dict(
        id="qwen_test",
        model="qwen",
        variant="auto",
        repeat=1,
        global_batch=4,
        dp=1,
        micro_batch=4,
        shape="1x2",
        case={"name": "g4"},
        expected={"prompt_lengths": [99, 86, 93, 87]},
    )
    log = "\n".join(
        [
            "auto-shard: prepared DP=1, 1 batches, prompt tokens min=86, max=99, mean=91.25; cost workload prefill_len=91.25, decode_steps=200",
            "auto-mesh: picked (1, 2), data_parallel=1, micro_batch=4, global_batch=4",
            "Average speed: 30.0ms @ 33.33 tok/s/user (133.32 tok/s throughput)",
            "Average Time to First Token (TTFT): 25.0ms",
            "1 passed",
        ]
    )
    row = runner.parse_result(item, log, 0)
    assert row["status"] == "ok" and row["timed_phase_proxy_ms"] == 6070
    for changed in (
        log.replace("min=86", "min=85"),
        log.replace("picked (1, 2)", "picked (2, 2)"),
        log.replace("1 passed", "1 skipped"),
        log + "\nETH core heartbeat check failed",
    ):
        assert runner.parse_result(item, changed, 0)["status"] == "failed"


@pytest.mark.parametrize(
    "state,allowed",
    [("running", False), ("halted", False), ("queued", False), ("waiting_for_model_access", True), ("complete", True)],
)
def test_existing_queues_keep_priority_and_no_halted_state_is_bypassed(runner, state, allowed):
    runner.DEPENDENCY.write_text(json.dumps({"state": "complete"}))
    runner.LLAMA_DEPENDENCY.write_text(json.dumps({"state": state}))
    assert runner.ready()[0] is allowed
    runner.DEPENDENCY.write_text(json.dumps({"state": "running"}))
    assert runner.ready()[0] is False


def test_missing_source_or_modified_input_stops_validation(runner, tmp_path):
    source = tmp_path / "frozen.py"
    source.write_text("original")
    (tmp_path / "source_hashes.json").write_text(json.dumps({str(source): runner.digest(source)}))
    runner.validate_sources()
    source.write_text("changed")
    with pytest.raises(RuntimeError, match="frozen source/input changed"):
        runner.validate_sources()


def test_queue_runs_dp_before_context_and_defers_context_on_bad_validation(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ready", lambda: (True, "ready"))
    monkeypatch.setattr(runner, "validate_sources", lambda: None)
    monkeypatch.setattr(runner, "summarize", lambda suite: [])
    monkeypatch.setattr(runner, "check_dp_validation", lambda stats: True)
    for suite in ("dp", "long_context"):
        (tmp_path / suite).mkdir()
        (tmp_path / suite / "manifest.json").write_text(json.dumps({"runs": []}))
    seen = []
    monkeypatch.setattr(runner.backend, "run", lambda items, manifest, *a: seen.append(manifest.parent.name) or 0)
    assert runner.queue() == 0 and seen == ["dp", "long_context"]
    seen.clear()
    monkeypatch.setattr(runner, "check_dp_validation", lambda stats: False)
    assert runner.queue() == 1 and seen == ["dp"]


def test_no_missing_candidate_may_pass_fresh_dp_validation(runner):
    assert runner.check_dp_validation([]) is False
