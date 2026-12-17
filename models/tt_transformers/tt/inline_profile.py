# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inline per-section timing -- no profiler build, no CSV to read, table lands on stdout.

Set AUTO_SHARD_PROFILE=1 and a breakdown prints at process exit. Each section synchronizes the
mesh before starting its timer and again before stopping it, so we time the device actually
finishing that section's work instead of the host racing ahead of async dispatch.

That sync is also the caveat: it drains the pipeline at every boundary, so absolute numbers come
out higher than a real run and the total will NOT match your tok/s. Read it for relative
attribution -- matmul vs collective -- not as an absolute latency figure.

Requires trace OFF (pytest --disable_trace). Under trace the decode step is captured once and
replayed on device, so these host timers would only fire during capture and would measure nothing.
"""

import atexit
import os
import time
from collections import defaultdict
from contextlib import contextmanager

import ttnn

ENABLED = os.environ.get("AUTO_SHARD_PROFILE") == "1"

_totals = defaultdict(float)
_counts = defaultdict(int)


@contextmanager
def section(label, mesh_device):
    if not ENABLED:
        yield
        return
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    try:
        yield
    finally:
        ttnn.synchronize_device(mesh_device)
        _totals[label] += time.perf_counter() - start
        _counts[label] += 1


def reset():
    _totals.clear()
    _counts.clear()


_TOTAL = "TOTAL decode step"
_reported = False


@atexit.register
def report():
    global _reported
    if not ENABLED or not _totals or _reported:
        return
    _reported = True

    parts = {k: v for k, v in _totals.items() if k != _TOTAL}
    denom = _totals.get(_TOTAL) or sum(parts.values())

    print("\n=== inline profile (device-synced; relative attribution, not absolute latency) ===")
    print(f"{'section':<36}{'total ms':>10}{'calls':>8}{'ms/call':>10}{'share':>8}")
    for label, total in sorted(parts.items(), key=lambda kv: -kv[1]):
        ms, n = total * 1000.0, _counts[label]
        print(f"{label:<36}{ms:>10.1f}{n:>8}{ms / n:>10.3f}{total / denom:>7.0%}")

    if _TOTAL in _totals:
        rest = denom - sum(parts.values())
        n = _counts[_TOTAL]
        print(f"{'  (unattributed: sdpa/norm/lm_head)':<36}{rest * 1000.0:>10.1f}{'':>8}{'':>10}{rest / denom:>7.0%}")
        print(f"{_TOTAL:<36}{denom * 1000.0:>10.1f}{n:>8}{denom / n * 1000.0:>10.3f}{1:>7.0%}")
