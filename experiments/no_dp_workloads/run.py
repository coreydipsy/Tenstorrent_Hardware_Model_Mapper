#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run a prepared no-DP manifest serially, retaining every result and raw log."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

# Support both direct script execution in tmux and package imports in CPU tests.
if __package__:
    from .recovery import devices_idle, reset_devices
else:
    from recovery import devices_idle, reset_devices


HEARTBEAT_FAILURE = re.compile(
    r"\b(?:ETH|Ethernet)(?: core)? heartbeat\b[^\n]*(?:failed|timed out|stuck)" r"|timed out[^\n]*\bETH heartbeat\b",
    re.IGNORECASE,
)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def environment(item, runtime_root):
    env = os.environ.copy()
    inherited_pythonpath = env.get("PYTHONPATH", "")
    for key in list(env):
        if any(fnmatch.fnmatchcase(key, pattern) for pattern in item["unset_environment"]):
            env.pop(key, None)
    env.update(item["environment"])
    env.update(
        TT_METAL_HOME=str(runtime_root),
        TT_METAL_RUNTIME_ROOT=str(runtime_root),
        ARCH_NAME="wormhole_b0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MPLCONFIGDIR="/tmp/tt-metal-long-context-mpl",
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (env["PYTHONPATH"], inherited_pythonpath)))
    env["PATH"] = str(Path(item["command"][0]).parent) + os.pathsep + env.get("PATH", "")
    return env


def parse_result(item, data, returncode):
    # Pytest skips and logs printed before a failing teardown are not timings.
    data = re.sub(r"\x1b\[[0-9;]*m", "", data)
    speeds = re.findall(r"Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)", data)
    ttfts = re.findall(r"Average Time to First Token \(TTFT\):\s*([\d.]+)ms", data)
    prepared = re.findall(
        r"auto-shard: prepared DP=(\d+), (\d+) batches, prompt tokens min=(\d+), max=(\d+), "
        r"mean=[\d.]+; cost workload prefill_len=[\d.]+, decode_steps=(\d+)",
        data,
    )
    meshes = re.findall(r"auto-mesh: spread [\d.]+% -> picked \((\d+), (\d+)\)", data)
    expected = item["expected"]
    expected_prepared = (
        "1",
        "1",
        str(expected["prepared_min_tokens"]),
        str(expected["prepared_max_tokens"]),
        str(item["case"]["decode_steps"]),
    )
    reasons = []
    if HEARTBEAT_FAILURE.search(data):
        reasons.append("Ethernet heartbeat check failed")
    if returncode != 0:
        reasons.append(f"process exit {returncode}")
    if not re.search(r"\b1 passed\b", data):
        reasons.append("expected one passing pytest case")
    if prepared != [expected_prepared]:
        reasons.append("prepared workload differs from manifest")
    if len(speeds) != 1 or len(ttfts) != 1:
        reasons.append("missing or duplicate timing summary")
    if len(meshes) != 1:
        reasons.append("missing or duplicate selected mesh")
    selected = "x".join(meshes[0]) if len(meshes) == 1 else ""
    if item["variant"] != "auto" and selected != item["variant"]:
        reasons.append("selected mesh differs from forced mesh")
    ms, per_user, total = map(float, speeds[0]) if len(speeds) == 1 else (None, None, None)
    if per_user is not None and (per_user <= 0 or abs(total / per_user - item["case"]["batch"]) > 0.1):
        reasons.append("throughput does not match batch size")
    ttft = float(ttfts[0]) if len(ttfts) == 1 else None
    return dict(
        id=item["id"],
        model=item["model"],
        case=item["case"]["name"],
        variant=item["variant"],
        repeat=item["repeat"],
        batch=item["case"]["batch"],
        prompt_tokens=item["case"]["prompt_tokens"],
        decode_steps=item["case"]["decode_steps"],
        timed_decode_steps=expected["timed_decode_steps"],
        selected_mesh=selected,
        status="failed" if reasons else "ok",
        reason="; ".join(reasons),
        returncode=returncode,
        ttft_ms=ttft,
        decode_ms=ms,
        decode_tok_s_user=per_user,
        decode_tok_s=total,
        timed_phase_proxy_ms=(
            item["case"]["batch"] * ttft + expected["timed_decode_steps"] * ms
            if ttft is not None and ms is not None
            else None
        ),
    )


def clear_run_cache(item, output):
    """Delete only this experiment's tensor cache, preserving HF weights and compiled kernels."""
    cache = Path(item["environment"]["TT_CACHE_PATH"])
    root = (output / "cache").resolve()
    if not cache.resolve().is_relative_to(root) or cache.resolve() == root or cache.is_symlink():
        raise ValueError(f"refusing to clear cache outside the experiment's model cache: {cache}")
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)
    return str(cache)


def heartbeat_check(item, env, log):
    # UMD topology discovery checks the physical Ethernet core heartbeats before
    # model initialization. Use a fresh process so its descriptor is never reused.
    command = [
        "timeout",
        "--signal=TERM",
        "--kill-after=10s",
        "120s",
        item["command"][0],
        "-c",
        "import ttnn; ttnn.cluster.serialize_cluster_descriptor(); print('ETH_HEARTBEAT_CHECK_PASSED')",
    ]
    with log.open("x") as stream:
        rc = subprocess.run(command, cwd=item["cwd"], env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    return rc == 0 and "ETH_HEARTBEAT_CHECK_PASSED" in log.read_text(errors="replace")


def execute(item, output, args, status):
    env = environment(item, args.runtime_root.resolve())
    for attempt in range(1, args.max_attempts + 1):
        devices_idle()
        cache = clear_run_cache(item, output)
        log = output / "logs" / f"{item['id']}.attempt-{time.time_ns()}.log"
        heartbeat_log = log.with_suffix(".heartbeat.log")
        status("checking_ethernet", current=item["id"], attempt=attempt)
        healthy = heartbeat_check(item, env, heartbeat_log)
        # Override pytest's five-minute repository default as well as enforcing
        # the external timeout. Long prefill compilation can take longer.
        command = [
            "timeout",
            "--signal=TERM",
            "--kill-after=30s",
            f"{args.timeout_minutes}m",
            *item["command"],
            f"--timeout={args.timeout_minutes * 60}",
        ]
        with log.open("x") as stream:
            stream.write(
                json.dumps(dict(item, executed_command=command, cleared_cache=cache, heartbeat_log=str(heartbeat_log)))
                + "\n"
            )
            stream.flush()
            if healthy:
                # Check again in case another job acquired devices during discovery.
                devices_idle()
                status("running", current=item["id"], attempt=attempt)
                rc = subprocess.run(
                    command, cwd=item["cwd"], env=env, stdout=stream, stderr=subprocess.STDOUT
                ).returncode
            else:
                stream.write("Ethernet heartbeat preflight failed; model not started.\n")
                rc = 1
        row = parse_result(item, log.read_text(errors="replace"), rc)
        row.update(
            log=str(log),
            heartbeat_log=str(heartbeat_log),
            attempt=attempt,
            ended=datetime.now(timezone.utc).isoformat(),
            cache_policy="clear_before_every_attempt",
        )
        if not healthy:
            row["reason"] = "Ethernet heartbeat preflight failed; " + row["reason"]
        with (output / "attempts.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if row["status"] == "ok":
            return row
        # A failed process may leave firmware running. Reset even after the last
        # attempt, so another case never inherits the failed case's device state.
        if rc != 0 or HEARTBEAT_FAILURE.search(row["reason"]):
            status("recovering", current=item["id"], attempt=attempt, reason=row["reason"])
            print("RECOVERY", item["id"], f"attempt {attempt}/{args.max_attempts}", row["reason"], flush=True)
            try:
                reset_devices(log.with_suffix(".reset.log"))
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                row["reason"] += f"; recovery stopped: {error}"
                return row
        if attempt == args.max_attempts:
            row["reason"] += f"; exhausted {args.max_attempts} attempts"
            return row
    raise AssertionError("unreachable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).parent / "generated/manifest.json")
    parser.add_argument("--runtime-root", type=Path, required=True, help="Existing compiled Metalium checkout")
    parser.add_argument("--timeout-minutes", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-failed", action="store_true", help="Retry failed IDs before unattempted runs")
    parser.add_argument("--reset-before-run", action="store_true", help="Reset idle cards before resuming")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.timeout_minutes < 1 or args.max_attempts < 1:
        parser.error("timeout and max-attempts must be positive")
    manifest = args.manifest.resolve()
    plan = json.loads(manifest.read_text())
    if plan.get("tokenizer_verification") != "passed":
        raise ValueError("prepare and verify prompt fixtures before running")
    items = plan["runs"]
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("duplicate run IDs")
    for item in items:
        command = item["command"]
        if item["environment"]["AUTO_DP"] != "0" or command[command.index("--data_parallel") + 1] != "1":
            raise ValueError("this runner requires DP disabled")
        if not Path(command[command.index("--input_prompts") + 1]).is_file():
            raise ValueError(f"missing prompt fixture for {item['id']}")
    if args.dry_run:
        print(f"Validated {len(items)} prepared commands; no hardware accessed.")
        return 0

    output = manifest.parent
    with Path("/tmp/tt-metal-hardware-experiments.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(items, manifest, output, args)


def run(items, manifest, output, args):
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    metadata_path = output / "execution.json"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text())["manifest_sha256"] != digest:
            raise ValueError("manifest changed; use a new output directory for a different experiment")
    else:
        source = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=items[0]["cwd"])
        (output / "source.patch").write_bytes(source)
        # Include new, untracked implementation files in the execution snapshot.
        untracked = (
            subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=items[0]["cwd"])
            .decode()
            .split("\0")
        )
        import tarfile

        with tarfile.open(output / "source-untracked.tar.gz", "w:gz") as archive:
            for name in filter(None, untracked):
                archive.add(Path(items[0]["cwd"]) / name, arcname=name)
        write_json(
            metadata_path,
            dict(
                manifest_sha256=digest,
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=items[0]["cwd"], text=True).strip(),
                runtime_root=str(args.runtime_root.resolve()),
                started=datetime.now(timezone.utc).isoformat(),
                timeout_minutes=args.timeout_minutes,
            ),
        )
    (output / "logs").mkdir(exist_ok=True)
    results_path = output / "results.jsonl"
    rows = [json.loads(line) for line in results_path.read_text().splitlines()] if results_path.exists() else []
    # Preserve the original result files before replacing any failed canonical
    # row; attempts.jsonl remains an append-only audit of all attempts.
    if args.retry_failed and rows:
        stamp = str(time.time_ns())
        shutil.copy2(results_path, output / f"results.before-recovery-{stamp}.jsonl")
        if (output / "results.csv").exists():
            shutil.copy2(output / "results.csv", output / f"results.before-recovery-{stamp}.csv")
    if not (output / "attempts.jsonl").exists():
        with (output / "attempts.jsonl").open("x") as stream:
            for row in rows:
                stream.write(json.dumps(dict(row, legacy_attempt=True)) + "\n")
    by_id = {row["id"]: row for row in rows}
    rows = list(by_id.values())
    pending = [item for item in items if item["id"] not in by_id]
    if args.retry_failed:
        pending = [item for item in items if item["id"] in by_id and by_id[item["id"]]["status"] != "ok"] + pending
    # Keep the original frozen model/manifest snapshots intact for the queued
    # comparison. Record the changed harness and cache/recovery policy separately.
    stamp = str(time.time_ns())
    harness = Path(__file__).resolve().parent
    for name in ("run.py", "recovery.py"):
        shutil.copy2(harness / name, output / f"{name}.recovery-{stamp}")
    write_json(
        output / f"recovery-{stamp}.json",
        dict(
            started=datetime.now(timezone.utc).isoformat(),
            manifest_sha256=digest,
            cache_policy="clear_before_every_attempt",
            heartbeat_preflight=True,
            max_attempts=args.max_attempts,
            timeout_minutes=args.timeout_minutes,
            retry_failed=args.retry_failed,
            reset_before_run=args.reset_before_run,
            pending=len(pending),
        ),
    )
    status_path = output / "status.json"

    def status(state, **kwargs):
        write_json(
            status_path,
            dict(
                state=state,
                completed=len(rows),
                total=len(items),
                failed=sum(row["status"] != "ok" for row in rows),
                **kwargs,
            ),
        )

    if pending and args.reset_before_run:
        status("recovering", reason="initial reset before resuming")
        try:
            reset_devices(output / "logs" / f"initial-{stamp}.reset.log")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            status("halted", reason=f"initial recovery stopped: {error}")
            print(str(error), flush=True)
            return 1
    failures = 0
    for item in pending:
        try:
            devices_idle()
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            status("halted", current=item["id"], reason=str(error))
            print(str(error), flush=True)
            return 1
        status("running", current=item["id"])
        print(datetime.now(timezone.utc).isoformat(), "START", item["id"], flush=True)
        try:
            row = execute(item, output, args, status)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            status("halted", current=item["id"], reason=str(error))
            print(str(error), flush=True)
            return 1
        by_id[item["id"]] = row
        rows = [by_id[entry["id"]] for entry in items if entry["id"] in by_id]
        temporary = results_path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(result) + "\n" for result in rows))
        temporary.replace(results_path)
        with (output / "results.csv").open("w") as stream:
            fields = list(dict.fromkeys(key for result in rows for key in result))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print("END", item["id"], row["status"], row["reason"], flush=True)
        failures = failures + 1 if row["status"] != "ok" else 0
        if "recovery stopped:" in row["reason"] or failures >= 2:
            status("halted", reason="device recovery stopped or two consecutive cases exhausted retries; inspect logs")
            return 1
    status("complete_with_failures" if any(row["status"] != "ok" for row in rows) else "complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
