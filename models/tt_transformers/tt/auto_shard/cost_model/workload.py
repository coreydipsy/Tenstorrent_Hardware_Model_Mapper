# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Immutable execution inputs for host-only cost prediction. No accelerator imports."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Optional


@dataclass(frozen=True)
class AttentionLayer:
    sliding_window: Optional[int] = None
    kv_bytes: float = 1.0625  # bfloat8_b, including block exponents

    def __post_init__(self):
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive")
        if not isfinite(self.kv_bytes) or self.kv_bytes <= 0:
            raise ValueError("kv_bytes must be positive")


@dataclass(frozen=True)
class SequenceWorkload:
    prompt_length: int
    prefill_length: int  # padded execution length; zero when prefill is skipped
    decode_start: int  # current_pos before the first cache update

    def __post_init__(self):
        values = (self.prompt_length, self.prefill_length, self.decode_start)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values):
            raise ValueError("sequence lengths and positions must be nonnegative integers")
        if self.prefill_length and self.prefill_length < self.prompt_length:
            raise ValueError("padded prefill cannot be shorter than the prompt")


@dataclass(frozen=True)
class Workload:
    # Each repeated batch retains global ordering: consecutive slices belong to DP replicas.
    batches: tuple[tuple[SequenceWorkload, ...], ...]
    decode_steps: int
    data_parallel: int = 1
    attention_layers: tuple[AttentionLayer, ...] = (AttentionLayer(),)
    # Per-model-copy device count -> actual ModelArgs prefill chunk limit.
    prefill_chunk_limits: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "batches", tuple(tuple(batch) for batch in self.batches))
        object.__setattr__(self, "attention_layers", tuple(self.attention_layers))
        object.__setattr__(self, "prefill_chunk_limits", tuple(tuple(pair) for pair in self.prefill_chunk_limits))
        if isinstance(self.decode_steps, bool) or not isinstance(self.decode_steps, int) or self.decode_steps < 0:
            raise ValueError("decode_steps must be a nonnegative integer")
        if isinstance(self.data_parallel, bool) or not isinstance(self.data_parallel, int) or self.data_parallel <= 0:
            raise ValueError("data_parallel must be a positive integer")
        if not self.batches or not self.batches[0]:
            raise ValueError("workload needs at least one nonempty batch")
        size = len(self.batches[0])
        if any(len(batch) != size for batch in self.batches) or size % self.data_parallel:
            raise ValueError("repeat batches must have equal size divisible by data_parallel")
        if not self.attention_layers:
            raise ValueError("workload needs attention layer metadata")
        if any(not isinstance(seq, SequenceWorkload) for batch in self.batches for seq in batch):
            raise TypeError("workload batches must contain SequenceWorkload values")
        if any(devices <= 0 or limit <= 0 for devices, limit in self.prefill_chunk_limits):
            raise ValueError("prefill chunk limits must be positive")

    @property
    def batch_size(self):
        return len(self.batches[0]) // self.data_parallel

    @property
    def summary(self):
        sequences = [seq for batch in self.batches for seq in batch]
        prefill = sum(seq.prompt_length if seq.prefill_length else 0 for seq in sequences) / len(sequences)
        return prefill, self.decode_steps

    def for_replica(self, replica):
        if not 0 <= replica < self.data_parallel:
            raise ValueError("replica index is outside this workload")
        start = replica * self.batch_size
        return replace(
            self, batches=tuple(batch[start : start + self.batch_size] for batch in self.batches), data_parallel=1
        )

    def chunk_limit(self, mesh_shape):
        return dict(self.prefill_chunk_limits).get(mesh_shape[0] * mesh_shape[1])


def workload_summary(workload, default):
    return workload.summary if isinstance(workload, Workload) else default if workload is None else workload


def completion_time(costs):
    """Mean repeated-request completion latency, limited by the slowest simultaneous replica."""
    return sum(max(batch) for batch in costs) / len(costs)
