# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Context-dependent attention work. Rates below are explicit, uncalibrated seeds.

The default reference subtraction preserves the old short-context fit and adds the
change in attention work. Set both references to zero after fitting projection-only
constants to use absolute attention times. CPU tests establish scaling, not accuracy.
"""

from dataclasses import dataclass
from math import ceil, isfinite

from .workload import AttentionLayer


@dataclass(frozen=True)
class ContextCalibration:
    prefill_flops_s: float = 5.213e13
    decode_flops_s: float = 5.213e13
    kv_read_bytes_s: float = 1.0e11
    kv_write_bytes_s: float = 1.0e11
    prefill_launch_s: float = 0.0
    decode_launch_s: float = 0.0
    kv_update_launch_s: float = 0.0
    reference_prefill: int = 128
    reference_decode: int = 128
    context_tile: int = 32

    def __post_init__(self):
        for rate in (self.prefill_flops_s, self.decode_flops_s, self.kv_read_bytes_s, self.kv_write_bytes_s):
            if not isfinite(rate) or rate <= 0:
                raise ValueError("context rates must be finite and positive")
        for overhead in (self.prefill_launch_s, self.decode_launch_s, self.kv_update_launch_s):
            if not isfinite(overhead) or overhead < 0:
                raise ValueError("context overheads must be finite and nonnegative")
        for value in (self.reference_prefill, self.reference_decode, self.context_tile):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("context reference lengths and tile must be nonnegative integers")
        if not self.context_tile:
            raise ValueError("context_tile must be positive")


DEFAULT_CALIBRATION = ContextCalibration()


def causal_pairs(length, window=None):
    """Useful causal query/key pairs; no S x S intermediate allocation."""
    if window is None or length <= window:
        return length * (length + 1) // 2
    return window * (window + 1) // 2 + (length - window) * window


def prefill_execution(sequence, chunk_limit):
    """(executed padded tokens, launches), matching the generator's chunk early exit."""
    padded = sequence.prefill_length
    if not padded:
        return 0, 0
    if chunk_limit is None or padded <= chunk_limit:
        return padded, 1
    if chunk_limit % 2048:
        raise ValueError("chunked prefill limit must be a multiple of 2048 tokens")
    # Generator chooses the largest multiple of 2048 dividing the padded sequence.
    chunk = min(padded, chunk_limit) // 2048 * 2048
    while chunk > 0 and padded % chunk:
        chunk -= 2048
    if chunk <= 0:
        raise ValueError("chunked prefill requires a divisor of at least 2048 tokens")
    launches = ceil(sequence.prompt_length / chunk)
    return launches * chunk, launches


def prefill_attention(length, launches, shapes, head_shards, layer=AttentionLayer(), calibration=DEFAULT_CALIBRATION):
    """Attention arithmetic + streaming lower bound and cache fill, per device/layer."""
    if not length:
        return 0.0
    q_heads, kv_heads = shapes.n_heads / head_shards, shapes.n_kv_heads / head_shards
    flops = 4 * q_heads * shapes.head_dim * causal_pairs(length, layer.sliding_window)
    cache_bytes = 2 * kv_heads * shapes.head_dim * length * layer.kv_bytes
    sdpa = max(flops / calibration.prefill_flops_s, cache_bytes / calibration.kv_read_bytes_s)
    return sdpa + cache_bytes / calibration.kv_write_bytes_s + launches * calibration.prefill_launch_s


def decode_attention(contexts, shapes, head_shards, layer=AttentionLayer(), calibration=DEFAULT_CALIBRATION):
    """One batched SDPA + cache update. Query heads set FLOPs; KV heads set bytes."""
    if not contexts:
        return 0.0
    q_heads, kv_heads = shapes.n_heads / head_shards, shapes.n_kv_heads / head_shards
    effective = [min(c, layer.sliding_window) if layer.sliding_window else c for c in contexts]
    history = sum(ceil(c / calibration.context_tile) * calibration.context_tile for c in effective)
    flops = 4 * q_heads * shapes.head_dim * history
    read_bytes = 2 * kv_heads * shapes.head_dim * history * layer.kv_bytes
    write_bytes = 2 * len(contexts) * kv_heads * shapes.head_dim * layer.kv_bytes
    return (
        max(flops / calibration.decode_flops_s, read_bytes / calibration.kv_read_bytes_s)
        + calibration.decode_launch_s
        + write_bytes / calibration.kv_write_bytes_s
        + calibration.kv_update_launch_s
    )
