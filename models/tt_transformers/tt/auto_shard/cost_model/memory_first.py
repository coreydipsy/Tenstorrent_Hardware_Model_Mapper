# SPDX-License-Identifier: Apache-2.0
"""Uncalibrated mesh-size baselines; legality and execution stay in Auto-Shard."""
import os


def objective():
    value = os.environ.get("AUTO_SHARD_OBJECTIVE", "analytical")
    if value not in ("analytical", "memory_first", "max_tp", "fixed_mesh_lb"):
        raise ValueError(f"unknown AUTO_SHARD_OBJECTIVE={value}")
    return value


def enabled():
    return objective() != "analytical"


def nominal_bandwidth(shape):
    # Use the same available routing wires before and after device open. These
    # are nominal cable-class assumptions, not measured effective bandwidths.
    from ..utils import _CABLE_BW
    from .mesh_selection import _LINKS

    return [sum(_CABLE_BW[c] for c in wires) * 1e9 if wires else 0.0 for wires in _LINKS[tuple(shape)]]


def communication_cost(p, shapes, mesh_shape, beta, prefill_len=0, decode_steps=0, batch_size=1, workload=None):
    """Collective bytes / nominal bytes per second, with BF16 activations.

    Ring all-reduce volume is 2*(n-1)/n times payload; restoration all-gather
    volume is (n-1)/n times the full output. No launch, compute, sampling,
    SDPA, KV bandwidth, or calibrated throughput/latency parameters enter.
    """
    i = 1 if p.intermediate_axis is None else mesh_shape[p.intermediate_axis]
    m = 1 if p.model_axis is None else mesh_shape[p.model_axis]
    col = shapes.hidden_dim if hasattr(shapes, "hidden_dim") else shapes.qkv_size
    col_reduces = 2 if hasattr(shapes, "hidden_dim") else 1
    per_token = 0.0
    if m > 1:
        per_token += col_reduces * 2 * (m - 1) / m * (col / i) * 2 / beta[p.model_axis]
    if i > 1:
        per_token += 2 * (i - 1) / i * (shapes.dim / m) * 2 / beta[p.intermediate_axis]
    if i > 1 and m > 1:
        per_token += (m - 1) / m * shapes.dim * 2 / beta[p.model_axis]
    if workload is None:
        tokens = batch_size * (prefill_len + decode_steps)
    else:
        tokens = sum(
            sum(s.prefill_length for s in batch) + len(batch) * workload.decode_steps for batch in workload.batches
        ) / len(workload.batches)
    return tokens * per_token


def useful_shards(placement, mesh_shape):
    """Count distinct weight pieces, excluding replicated model copies."""
    intermediate = 1 if placement.intermediate_axis is None else mesh_shape[placement.intermediate_axis]
    model = 1 if placement.model_axis is None else mesh_shape[placement.model_axis]
    return intermediate * model


def select_placement(placements, shapes, mesh_shape, beta, prefill_len=0, decode_steps=0, batch_size=1, workload=None):
    """Choose a legal placement for an uncalibrated objective.

    The fixed-mesh load-balancing rule prioritizes useful shards; both existing
    heuristics continue to minimize communication alone within their mesh.
    """

    def key(placement):
        communication = communication_cost(
            placement, shapes, mesh_shape, beta, prefill_len, decode_steps, batch_size, workload
        )
        if objective() != "fixed_mesh_lb":
            return (communication,)
        return (
            -useful_shards(placement, mesh_shape),
            communication,
            placement.intermediate_axis if placement.intermediate_axis is not None else 2,
            placement.model_axis if placement.model_axis is not None else 2,
        )

    return min(placements, key=key)


def ranking_key(shape, copies, communication):
    if objective() == "max_tp":
        # TP is the size of one model's mesh, not the number of DP replicas.
        # Prefer the 1x4 topology over 2x2 whenever both four-chip plans fit.
        # Placement selection within the chosen mesh still minimizes communication.
        return (-(shape[0] * shape[1]), tuple(shape) != (1, 4), communication, copies, shape)
    return (shape[0] * shape[1] * copies, communication, copies, shape)
