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
        attention_placements="; ".join(sorted(set(re.findall(
            r"auto-shard: picked (Placement\([^\n]+?\)) from [^\n]+ for AttentionShapes", data)))),
        mlp_placements="; ".join(sorted(set(re.findall(
            r"auto-shard: picked (Placement\([^\n]+?\)) from [^\n]+ for MLPShapes", data)))),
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


def devices_idle():
    devices = sorted(Path("/dev/tenstorrent").glob("*"))
    if not devices:
        raise RuntimeError("no /dev/tenstorrent device files visible; launch outside the sandbox")
    if shutil.which("fuser") is None:
        raise RuntimeError("fuser is required to check for other device users")
    check = subprocess.run(["fuser", *map(str, devices)], capture_output=True, text=True)
    if check.returncode != 1 or check.stdout.strip() or check.stderr.strip():
        raise RuntimeError(f"devices are busy or fuser failed: {check.stdout.strip()} {check.stderr.strip()}")

