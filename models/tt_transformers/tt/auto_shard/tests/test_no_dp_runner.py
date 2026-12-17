# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.no_dp_workloads.plan import SMOKE, make_plan
from experiments.no_dp_workloads import recovery, run as runner
from experiments.no_dp_workloads.run import clear_run_cache, environment, parse_result


def log():
    return "\n".join(
        (
            "auto-shard: prepared DP=1, 1 batches, prompt tokens min=128, max=128, mean=128.00; "
            "cost workload prefill_len=128.0, decode_steps=128",
            "auto-mesh: spread 3.25% -> picked (1, 2) (opens (2, 2))",
            "Average Time to First Token (TTFT): 10.0ms",
            "Average speed: 20.0ms @ 50.0 tok/s/user (50.0 tok/s throughput)",
            "=========== 1 passed, 43 deselected in 1.0s ===========",
        )
    )


def test_success_records_timed_phase_proxy(tmp_path):
    item = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[0]
    row = parse_result(item, log(), 0)
    assert row["status"] == "ok" and row["selected_mesh"] == "1x2"
    assert row["timed_decode_steps"] == 127
    assert row["timed_phase_proxy_ms"] == 2550


def test_skip_wrong_workload_failed_teardown_and_forced_mesh_are_rejected(tmp_path):
    items = make_plan(["llama"], SMOKE[:1], 1, tmp_path)
    assert parse_result(items[0], log().replace("1 passed", "1 skipped"), 0)["status"] == "failed"
    assert parse_result(items[0], log().replace("max=128", "max=129"), 0)["status"] == "failed"
    assert parse_result(items[0], log(), 1)["status"] == "failed"
    assert parse_result(items[1], log(), 0)["status"] == "failed"  # forced 1x1


def test_environment_clears_inherited_experiment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTO_SHARD_PROFILE", "1")
    monkeypatch.setenv("FORCE_MESH", "2x2")
    monkeypatch.setenv("MAX_PREFILL_CHUNK_SIZE", "4096")
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    monkeypatch.setenv("PYTHONPATH", "/existing/runtime")
    item = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[0]
    env = environment(item, tmp_path)
    assert not any(
        key in env for key in ("FORCE_MESH", "MAX_PREFILL_CHUNK_SIZE", "CI", "AUTO_SHARD_PROFILE", "PYTEST_ADDOPTS")
    )
    assert env["AUTO_DP"] == "0" and env["AUTO_SHARD_OPTIMIZED"] == "0"
    assert env["PYTHONPATH"].endswith(":/existing/runtime")
    assert env["TT_METAL_HOME"] == str(tmp_path) and env["HF_HUB_OFFLINE"] == "1"


def test_clear_cache_preserves_weights_and_rejects_paths_outside_experiment(tmp_path):
    item = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[0]
    cache = Path(item["environment"]["TT_CACHE_PATH"])
    cache.mkdir(parents=True)
    (cache / "stale.tensor").write_text("1x4 tensor incompatible with 2x2")
    weights = tmp_path / "huggingface" / "weights"
    weights.parent.mkdir()
    weights.write_text("keep")
    clear_run_cache(item, tmp_path)
    assert not list(cache.iterdir()) and weights.read_text() == "keep"
    for unsafe in (tmp_path, tmp_path / "cache", weights.parent):
        item["environment"]["TT_CACHE_PATH"] = str(unsafe)
        with pytest.raises(ValueError, match="refusing"):
            clear_run_cache(item, tmp_path)
    assert weights.read_text() == "keep"


@pytest.mark.parametrize(
    "failure",
    [
        "ETH core heartbeat check failed on device ASIC ID: 14252384414",
        "Timed out waiting for ETH heartbeat on core e4-0 to advance",
    ],
)
def test_heartbeat_error_rejects_even_a_printed_success(tmp_path, failure):
    item = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[0]
    row = parse_result(item, log() + "\n" + failure, 0)
    assert row["status"] == "failed" and "heartbeat" in row["reason"]


def test_heartbeat_preflight_is_required_to_succeed(monkeypatch, tmp_path):
    item = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[0]
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert not runner.heartbeat_check(item, {}, tmp_path / "no-marker.log")


def test_failed_preflight_resets_and_clears_cache_before_retry(monkeypatch, tmp_path):
    item = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[0]
    (tmp_path / "logs").mkdir()
    cache = Path(item["environment"]["TT_CACHE_PATH"])
    preflights, resets, commands = [], [], []
    monkeypatch.setattr(runner, "devices_idle", lambda: None)

    def preflight(item, env, path):
        assert not list(cache.iterdir())
        preflights.append(path)
        path.write_text("heartbeat")
        return len(preflights) > 1

    def reset(path):
        resets.append(path)
        path.write_text("reset")
        (cache / "stale.tensor").touch()

    def execute_command(command, **kwargs):
        commands.append(command)
        kwargs["stdout"].write(log())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner, "heartbeat_check", preflight)
    monkeypatch.setattr(runner, "reset_devices", reset)
    monkeypatch.setattr(runner.subprocess, "run", execute_command)
    args = SimpleNamespace(runtime_root=tmp_path, max_attempts=3, timeout_minutes=30)
    row = runner.execute(item, tmp_path, args, lambda *a, **kw: None)
    assert row["status"] == "ok" and row["attempt"] == 2
    assert len(resets) == 1 and len(commands) == 1
    assert "--timeout=1800" in commands[0]
    attempts = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]
    assert [row["status"] for row in attempts] == ["failed", "ok"]
    assert all(Path(row["log"]).is_file() for row in attempts)


def test_recovery_failure_stops_before_another_attempt(monkeypatch, tmp_path):
    item = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[0]
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(runner, "devices_idle", lambda: None)
    monkeypatch.setattr(runner, "heartbeat_check", lambda *a: False)

    def busy(path):
        raise RuntimeError("devices are busy")

    monkeypatch.setattr(runner, "reset_devices", busy)
    row = runner.execute(
        item,
        tmp_path,
        SimpleNamespace(runtime_root=tmp_path, max_attempts=3, timeout_minutes=30),
        lambda *a, **kw: None,
    )
    assert row["attempt"] == 1 and "recovery stopped: devices are busy" in row["reason"]


def test_reset_refuses_busy_devices_and_rechecks_before_fallback(monkeypatch, tmp_path):
    for index in (0, 1):
        (tmp_path / str(index)).touch()
    calls = []

    def busy(root):
        raise RuntimeError("devices are busy")

    monkeypatch.setattr(recovery, "devices_idle", busy)
    monkeypatch.setattr(recovery.subprocess, "run", lambda *a, **kw: pytest.fail("must not reset busy devices"))
    with pytest.raises(RuntimeError, match="busy"):
        recovery.reset_devices(tmp_path / "busy.log", tmp_path)

    monkeypatch.setattr(recovery, "devices_idle", lambda root: calls.append("idle"))

    def reset(command, **kwargs):
        assert "PYTHONPATH" not in kwargs["env"]
        calls.append(command)
        return SimpleNamespace(returncode=0 if "--use_luwen" in command else 1)

    monkeypatch.setattr(recovery.subprocess, "run", reset)
    recovery.reset_devices(tmp_path / "fallback.log", tmp_path)
    assert calls[0] == calls[2] == "idle"
    assert "--use_luwen" not in calls[1] and "--use_luwen" in calls[3]


def test_resuming_retries_failed_ids_first_and_preserves_old_results(monkeypatch, tmp_path):
    items = make_plan(["llama"], SMOKE[:1], 1, tmp_path)[:2]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": items}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    (tmp_path / "execution.json").write_text(json.dumps({"manifest_sha256": digest}))
    old = parse_result(items[0], log(), -11)
    (tmp_path / "results.jsonl").write_text(json.dumps(old) + "\n")
    calls = []
    monkeypatch.setattr(runner, "devices_idle", lambda: None)
    monkeypatch.setattr(runner, "reset_devices", lambda path: calls.append("reset"))

    def execute(item, *args):
        calls.append(item["id"])
        return parse_result(item, log().replace("(1, 2)", "(1, 1)"), 0)

    monkeypatch.setattr(runner, "execute", execute)
    args = SimpleNamespace(
        runtime_root=tmp_path, max_attempts=3, timeout_minutes=30, retry_failed=True, reset_before_run=True
    )
    assert runner.run(items, manifest, tmp_path, args) == 0
    assert calls == ["reset", items[0]["id"], items[1]["id"]]
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(row["status"] == "ok" for row in rows)
    backups = list(tmp_path.glob("results.before-recovery-*.jsonl"))
    assert json.loads(backups[0].read_text())["returncode"] == -11
    assert json.loads((tmp_path / "attempts.jsonl").read_text())["legacy_attempt"]
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == digest
