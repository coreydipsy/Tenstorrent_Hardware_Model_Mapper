# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pick the mesh shape a run uses. sharding.py shards weights on a mesh; this picks the mesh.

Must run before any device is opened, since opening one freezes the descriptor path
and fabric config. Constants here come from COST_MODEL_DATA.md.
"""

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Union

from loguru import logger

from models.tt_transformers.tt.auto_shard.cost_model.cost_models import placement_cost, placement_costs
from models.tt_transformers.tt.auto_shard.cost_model.sharding import (
    _BYTES_PER_ELEM,
    AttentionShapes,
    MemoryParams,
    MLPShapes,
    _device_dram_bytes,
    _drop_all_replicated,
    _no_placement_message,
    legal_correct_placements,
    legal_mlp_placements,
)
from models.tt_transformers.tt.auto_shard.cost_model.workload import Workload, completion_time, workload_summary
from models.tt_transformers.tt.params import BATCH, BETA, DECODE_STEPS, PREFILL_LEN

from . import memory_first

_DESCRIPTORS = Path(__file__).resolve().parents[5] / "tt_metal" / "fabric" / "mesh_graph_descriptors"

# The 0<->1 edge has 6 eth channels, the other three have 2, and a descriptor's count applies to the
# whole mesh. So runs confined to 0<->1 can claim 6; anything wider must use 2 or routing setup
# fails on the thin edges (control_plane.cpp:1194).
_COUNT6 = str(_DESCRIPTORS / "n300_2x2_mesh_graph_descriptor.textproto")
_COUNT2 = str(_DESCRIPTORS / "n300_2x2_count2_mesh_graph_descriptor.textproto")


@dataclass(frozen=True)
class MeshPlan:
    """How to bring the machine up for one candidate shape."""

    shape: tuple  # shape the model runs on
    open_shape: Union[tuple, int]  # fixture param; an int opens a line
    descriptor: str  # TT_MESH_GRAPH_DESC_PATH
    submesh: Optional[tuple]  # carve out of the opened mesh, or None for the whole thing
    max_split: int = 1  # copies that fit in the largest line source, i.e. the DP factor; see apply_max_splits
    dp_source: Optional[tuple] = None  # the line those copies come out of, and what dp_plan opens
    micro_batch: Optional[int] = None  # set only when ranking a fixed global batch
    execution_plan: object = None  # opt-in complete plan, pinned before device open


# Fabric must own every device, so sub-machine shapes open the 2x2 and carve. The 1x4 opens as a
# line and comes up as a ring; the 2x2 opens 2D and gets FABRIC_1D (Linear).
PLANS = {
    (1, 1): MeshPlan((1, 1), (2, 2), _COUNT6, (1, 1)),
    (1, 2): MeshPlan((1, 2), (2, 2), _COUNT6, (1, 2)),  # == MESH_DEVICE=N300x1x2
    (2, 2): MeshPlan((2, 2), (2, 2), _COUNT2, None),  # == MESH_DEVICE=N300x2x2
    (1, 4): MeshPlan((1, 4), 4, _COUNT2, None),  # == no MESH_DEVICE
}


def forced_shape():
    """The shape FORCE_MESH pins this run to, e.g. FORCE_MESH=1x4, or None.

    Skips the ranking rather than biasing it: the shape is still costed and DRAM-checked, and still
    brought up from its own plan, so a forced run differs from the auto pick only in which shape wins.
    """
    value = os.environ.get("FORCE_MESH")
    if not value:
        return None
    shape = tuple(int(n) for n in value.lower().split("x"))
    if shape not in PLANS:
        raise ValueError(f"FORCE_MESH={value}: no plan for {shape}, have {list(PLANS)}")
    return shape


def _tiles(small, big):
    """Whether copies of `small` cover `big` exactly, laid out axis-aligned."""
    return small != big and big[0] % small[0] == 0 and big[1] % small[1] == 0


def mesh_splits(shapes=None):
    """For each candidate, the largest candidates it can be carved out of, and how many copies fit.

    A source must be a line. generator.create_submeshes carves DP groups as ttnn.MeshShape(1, N)
    off the parent mesh (the 4x8 galaxy reshape is the one exception, and there is no galaxy here),
    so a 2x2 parent is not something the demo can actually split. That also forces `small` to be a
    line: nothing with two rows divides a one-row source.

    Only maximal sources are kept. A 1x1 tiles a 1x2, but a 1x2 tiles everything a 1x1 does, so a
    1x2 is never worth breaking into 1x1s -- take them out of the 1x4 instead. Concretely a source
    `big` is dropped when it in turn tiles some other source.

    `shapes` defaults to the enabled PLANS; pass _LINKS or an explicit list to reason about shapes
    that are currently commented out.
    """
    shapes = list(shapes if shapes is not None else PLANS)
    splits = {}
    for small in shapes:
        sources = [big for big in shapes if big[0] == 1 and _tiles(small, big)]
        splits[small] = {
            big: (big[0] // small[0]) * (big[1] // small[1])
            for big in sorted(sources)
            if not any(_tiles(big, other) for other in sources)
        }
    return splits


def apply_max_splits(splits, plans=None):
    """Store each shape's best copy count, and the line it comes out of, on its plan.

    4 copies of the 1x1 and 2 of the 1x2, both out of the 1x4. That count is the data-parallel factor
    the shape supports, since create_submeshes hands out one line per DP group; dp_factor reads it back
    off the plan. A shape with no source keeps max_split=1 and dp_source=None -- the 1x4 fills the
    machine, so it runs a single copy. Shapes in `splits` with no plan are skipped, which is what
    happens when mesh_splits ran over _LINKS rather than PLANS.

    Mutates `plans` in place (MeshPlan is frozen, so each entry is rebuilt) because PLANS is what
    select_mesh_plan reads. `plans` resolves at call time, not def time, so it still lands on the
    right dict for a caller that has swapped PLANS out.
    """
    plans = PLANS if plans is None else plans
    for shape, sources in splits.items():
        if shape not in plans:
            continue
        # Most copies wins; sources is built in sorted order, so ties resolve the same way each run.
        source = max(sources, key=sources.get, default=None)
        plans[shape] = replace(plans[shape], max_split=sources[source] if source else 1, dp_source=source)
    return plans


def dp_plan(plan, plans=None):
    """The plan to actually open when `plan` is going to run as max_split DP copies.

    The copies are carved by generator.create_submeshes off one parent mesh, so the parent is what
    has to be opened -- the whole dp_source line -- not the single per-group mesh the plan describes.
    Everything about the open comes from the source's own plan (open_shape, descriptor, submesh), so
    a DP run brings the machine up exactly as a plain run of the source shape would.

    `shape` and `max_split` are left alone: shape is still what one group shards the model on, and
    the caller needs max_split to set the demo's data_parallel to match. A plan that can't split, or
    whose source has no plan of its own, is returned untouched.
    """
    plans = PLANS if plans is None else plans
    if plan.max_split <= 1 or plan.dp_source not in plans:
        return plan
    source = plans[plan.dp_source]
    return replace(plan, open_shape=source.open_shape, descriptor=source.descriptor, submesh=source.submesh)


def auto_dp():
    """Whether mesh_cost credits a shape with the DP copies it could run.

    Off by default, because turning it on rewrites the run: the winner opens the parent line rather
    than its own mesh, and the caller has to set the demo's data_parallel to match (see
    select_mesh_plan). That is the case's own pytest param, so an auto mesh doesn't get to change it
    unasked. Set AUTO_DP=1 when the run really does fan out.
    """
    return os.environ.get("AUTO_DP") == "1"


def dp_factor(shape):
    """Copies of `shape` a run would start: its DP factor.

    Just the geometry -- max_split, the copies mesh_splits found room for. The batch does not cap it,
    because batch_size is the micro batch each copy serves rather than a global to divide up: 4 copies
    at micro batch 1 serve 4 sequences, and that is what the demo runs when data_parallel is set to 4.

    1 when AUTO_DP is off, or for a shape with no plan (nothing knows how to carve it).
    """
    return PLANS[shape].max_split if auto_dp() and shape in PLANS else 1


# MemoryParams before any device exists. from_config reads dtypes off ModelArgs.decoders_optimizations
# and DRAM size off configuration.arch_name, and neither is available at import, so assume the dtype
# the demo usually runs and take the arch from the env.
#
# bfloat8_b matches those runs. A run whose optimizations config asks for bfloat16 weights is therefore
# understated by ~1.9x, on both the attention and MLP terms. Reading the real dtypes off that config is
# what removes the guess; the live path already does, via MemoryParams.from_config.
_DEFAULT_DTYPE = "bfloat8_b"  # TODO: read the real one off the config, see above
_DEFAULT_ARCH = "wormhole_b0"


def default_memory_params(model, batch, max_seq_len):
    """DRAM budget for the candidate filter, at default dtypes.

    Covers a whole layer: attention weights, the KV cache, and -- via the MLP shapes handed to
    MemoryParams -- the reservation is_memory_legal makes for MLP weights. That last term is the one
    that decides wide-ffn models. Gemma-3-27b carries 21.3 GiB of MLP against 4.05 GiB of attention, so
    before it was counted a 1x2 passed this filter and then OOMed on device by 5.4 GiB.

    Still optimistic in two ways: the reservation is the smallest footprint the MLP could take rather
    than the one it picks (see min_mlp_footprint), and activations are covered only by
    MemoryParams.usable_fraction's flat 5% rather than modeled.
    """
    elem = _BYTES_PER_ELEM[_DEFAULT_DTYPE]
    return MemoryParams(
        n_layers=model.n_layers,
        max_seq_len=max_seq_len,
        batch=batch,
        wqkv_bytes=elem,
        wo_bytes=elem,
        kv_bytes=elem,
        dram_bytes_per_device=_device_dram_bytes(os.environ.get("ARCH_NAME", _DEFAULT_ARCH)),
        ff1_3_bytes=elem,
        ff2_bytes=elem,
        mlp=model.mlp,
    )


@dataclass(frozen=True)
class ModelShapes:
    attn: AttentionShapes
    mlp: MLPShapes
    n_layers: int
    vocab_size: int  # picks the sampling path, see fixed_decode_cost
    mlp_padding_cores: int = 0


def model_shapes():
    """Weight shapes for $HF_MODEL, without opening a device.

    ModelArgs needs a mesh_device, and its _set_hf_params just calls AutoConfig on the same env
    var, so read that directly.
    """
    from transformers import AutoConfig

    from models.tt_transformers.tt.common import get_base_model_name
    from models.tt_transformers.tt.mlp_padding import mlp_padding_cores

    name = os.getenv("HF_MODEL")
    if not name:
        raise ValueError("MESH_DEVICE=AUTO needs HF_MODEL set to pick a mesh (e.g. meta-llama/Llama-3.1-8B)")
    c = AutoConfig.from_pretrained(name).to_dict()
    c = {**c.get("text_config", {}), **{k: v for k, v in c.items() if k != "text_config"}}
    model_name = Path(name).name
    for component in Path(name).parts:
        if component.startswith("models--"):
            model_name = component.split("--", 2)[-1]
            break

    dim, n_heads = c["hidden_size"], c["num_attention_heads"]
    n_kv_heads = c.get("num_key_value_heads", n_heads)
    head_dim = c.get("head_dim") or dim // n_heads
    return ModelShapes(
        attn=AttentionShapes(
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dim=dim,
            qkv_size=head_dim * (n_heads + 2 * n_kv_heads),
        ),
        mlp=MLPShapes(dim=dim, hidden_dim=c["intermediate_size"]),
        n_layers=c["num_hidden_layers"],
        vocab_size=c["vocab_size"],
        mlp_padding_cores=mlp_padding_cores(get_base_model_name(model_name)),
    )


# Wires per mesh axis, as cable classes; stands in for fabric_link_report before open. Axis 1
# (columns) crosses cards over QSFP-DD/WARP100, axis 0 (rows) is the intra-card TRACE link, None is
# a size-1 axis that never splits.
#
#   (1,2)  on the fat 0<->1 edge, count-6 descriptor claims all 6 wires
#   (2,2)  one TRACE wire is dispatch-only; columns capped at the thin 3<->2 edge's 2 wires
#   (1,4)  a path across the 2x2 can't use column edges alone, so it crosses a TRACE hop
_LINKS = {
    (1, 1): (None, None),
    (1, 2): (None, ("QSFP_DD",) * 4 + ("WARP100",) * 2),
    (2, 2): (("TRACE",), ("QSFP_DD",) * 2),
    (1, 4): (None, ("TRACE",)),
}


def _beta(shape, plan=None):
    """Mirror the live analytical model's normalization for Boromir's opened fabric.

    These axis reports come from the completed Qwen sweep, not a new device probe.
    The live report includes the parent fabric's inactive axis on carved lines.
    In particular a DP2 1x2 comes from the count-2 ring, not the count-6 mesh
    used by a standalone 1x2. See DP_RANKING.md for provenance and limitations.
    """
    if shape == (1, 1):
        return [BETA, BETA]  # no collectives
    axes = (12.5, 150.0) if shape == (1, 2) else (100.0, 25.0)
    if plan is not None and plan.shape == (1, 2) and plan.dp_source == (1, 4):
        axes = (50.0, 12.5)
    return [BETA * value / max(axes) for value in axes]


# Rounded median matched-plan decode increment in repetition 1 of the Qwen
# default-policy DP sweep. A whole-model host synchronization/readback cost,
# not a per-layer term or a multiplier on device matmuls. Repeats 2/3 are kept
# out of calibration; a fresh hardware sweep validates the revised ranking.
_HOST_EXTRA_REPLICA_S = 3.0e-3
_RANKING_TIE_FRACTION = 0.01


def uses_host_sampling(shape, model):
    devices = shape[0] * shape[1]
    splits = devices if devices > 1 else 2
    return force_host_sampling() or model.vocab_size // splits > _ON_DEVICE_VOCAB_LIMIT or min(shape) > 1


def host_replica_sync_cost(shape, model, copies):
    if copies <= 1 or not uses_host_sampling(shape, model):
        return 0.0
    return (copies - 1) * _HOST_EXTRA_REPLICA_S


def _rank_candidates(ranked):
    """Resolve predictions within 1% using fewer chips, then fewer replicas.

    The sampling calibration alone has residuals above 1%; sub-percent differences
    do not justify additional devices. Costs remain unchanged in the returned rows.
    """
    ordered = sorted(ranked, key=lambda item: item[1])
    cutoff = ordered[0][1] * (1 + _RANKING_TIE_FRACTION)
    close = [item for item in ordered if item[1] <= cutoff]
    rest = [item for item in ordered if item[1] > cutoff]
    return (
        sorted(
            close,
            key=lambda item: (
                item[0].shape[0] * item[0].shape[1] * item[0].max_split,
                item[0].max_split,
                item[1],
                item[0].shape,
            ),
        )
        + rest
    )


# Measured per-decode-token seconds for everything after the last block: final norm, lm_head,
# sampling. Largest mesh-dependent term, and discontinuous, because the mesh shape decides which
# sampling path runs. model.py takes the on-device path only when vocab_size // num_devices <= 64K;
# model_auto_shard forces host on any 2D mesh.
#
# On-device cost is set by the padded TopK width, where doubling costs ~6.5x (issue #40399) and the
# lm_head matmul is noise. Host has no TopK, so lm_head dominates and cost tracks 2*dim*vocab flops.
_SAMPLING_ON_DEVICE_S = {32768: 3.4e-3, 65536: 22.0e-3}
_ON_DEVICE_VOCAB_LIMIT = 64 * 1024

# Host path, three additive terms:
#
#   C = base + PER_FLOP * (2 * dim * vocab)     lm_head matvec + host argmax, every mesh
#     + GATHER                                  logits gather, only when devices > 1
#     + GATHER_2D                               second gather over axis 0, only on a 2D mesh
#
# Least squares over six host measurements (Qwen 1x1/1x2/2x2/1x4, Llama 1x4, Gemma 1x4), worst
# residual 2.1%. Implied lm_head rate is 2.1e11 flop/s, about half TFLOPS_DECODE.
#
# A flat 7.0e-3 fit Llama and Qwen but only by coincidence -- Qwen's smaller dim cancels its larger
# vocab, so their lm_heads are within 4% in flops. Gemma has 2.7x the flops at 15.5 ms, where the
# flat constant was 2.2x low. Vocab alone doesn't fit either (off 10-13% on the 7-8B models).
_SAMPLING_HOST_BASE_S = 2.542e-4
_SAMPLING_HOST_PER_FLOP_S = 4.868e-12
_SAMPLING_HOST_GATHER_S = 1.518e-3
# No measured second gather. This held 1.782e-3 on the strength of a single sample (Qwen 2x2), and
# that sample is the one place the term is confounded with the split-4 MLP credit below: the cost
# model expects a both-dims-split MLP on a 2x2 to buy 0.117 ms/layer over a split-2 one, so on 28
# layers a fitted +1.78 ms fixed penalty is exactly what absorbs a compute win that never arrived.
#
# Three models at host sampling say the penalty is not there. Setting it to zero, each model's 2x2
# per-layer cost lands within 4% of its own 1x2 -- Phi -2.3%, Llama -4.0%, Qwen +2.0% -- across two
# different 2x2 placement structures (Phi splits 2/2, Llama and Qwen split 2/4). That is the
# mechanically expected answer: a split-2 placement puts the same weight bytes on every chip whether
# the mesh is a 1x2 or a 2x2, and batch-1 decode is weight-load bound, so the extra two chips do
# nothing. Keeping 1.78e-3 instead requires believing a 2x2 confers a uniform 6-11% per-layer
# speedup with no mechanism.
#
# It also made the ranking wrong rather than merely imprecise. Phi's 1x2 and 2x2 both shard 2 ways
# for attention and MLP, so their per-layer terms are bit-identical and this constant was the only
# thing separating them -- no value of TFLOPS_DECODE or the split falloff could rank the 2x2 above
# the 1x2, and it came last instead of second.
#
# Restore a nonzero value only against a direct measurement: two layer counts on a 2x2 and a 1x2 of
# the same model, which separates the intercept from the per-layer slope. The runs behind this are
# single-layer-count, so they can only see the sum.
_SAMPLING_HOST_GATHER_2D_S = 0.0


def _next_pow2(x):
    return 1 << (x - 1).bit_length()


def force_host_sampling():
    """Whether the run pins sampling to the host, as FORCE_HOST_SAMPLING=1 makes it.

    model.py and model_auto_shard.py both clear _supports_on_device_sampling on this, so a ranking that
    ignored it would charge the on-device TopK to a run that takes neither. It matters most to the
    single-chip shapes: a 1x1 splits the vocab 2 ways, which lands on the padded 64K width and the
    22 ms entry, against ~5 ms on the host.
    """
    return os.environ.get("FORCE_HOST_SAMPLING") == "1"


def fixed_decode_cost(shape, model):
    """Seconds of per-token work outside the block stack."""
    devices = shape[0] * shape[1]
    # model.py hardcodes a split of 2 on a [1,1] mesh instead of using num_devices.
    sampling_splits = devices if devices > 1 else 2
    per_device_vocab = model.vocab_size // sampling_splits

    # Mirrors model.py's gate, model_auto_shard's 2D override, and the FORCE_HOST_SAMPLING knob both
    # honour. If any of the three moves, this silently ranks meshes on a path they no longer take.
    is_2d = shape[0] > 1 and shape[1] > 1
    if force_host_sampling() or per_device_vocab > _ON_DEVICE_VOCAB_LIMIT or is_2d:
        # lm_head is unsplit here, so it costs the same everywhere; only the gathers vary by shape.
        host = _SAMPLING_HOST_BASE_S + _SAMPLING_HOST_PER_FLOP_S * 2 * model.attn.dim * model.vocab_size
        if devices > 1:
            host += _SAMPLING_HOST_GATHER_S
        if is_2d:
            host += _SAMPLING_HOST_GATHER_2D_S
        return host

    width = _next_pow2(per_device_vocab)
    if width in _SAMPLING_ON_DEVICE_S:
        return _SAMPLING_ON_DEVICE_S[width]
    # The table covers the only two widths our models reach on 4 chips. Falling back to the nearest
    # is a guess, and a bad one given the 6.5x step between entries.
    nearest = min(_SAMPLING_ON_DEVICE_S, key=lambda w: abs(w - width))
    logger.warning(f"auto-mesh: no sampling measurement for width {width}; using the {nearest} entry")
    return _SAMPLING_ON_DEVICE_S[nearest]


def _best_placement(
    shapes, shape, beta, prefill_len, decode_steps, memory_params=None, batch_size=BATCH, workload=None
):
    """Sharding this mesh would actually run for one layer kind, and its cost.

    Same enumerators and cost function as select_sharding, so dry run and live run agree. That
    includes memory_params: the live attention passes MemoryParams.from_config, so leaving it out
    here would let this rank a mesh the run then refuses to shard. MLP is passed None, matching
    mlp_auto_shard -- its weights are still charged, but through the reservation the attention filter
    makes for them (sharding.min_mlp_footprint), so the whole layer is accounted for exactly once.
    """
    attention = isinstance(shapes, AttentionShapes)
    placements = (
        legal_correct_placements(shapes, shape, memory_params=memory_params)
        if attention
        else legal_mlp_placements(shapes, shape)
    )
    placements = _drop_all_replicated(placements, shape)
    if not placements:
        # Names DRAM as the cause when that's what emptied the list, same text the live run raises.
        raise ValueError(_no_placement_message(shapes, shape, memory_params if attention else None))
    objective = memory_first.communication_cost if memory_first.enabled() else placement_cost
    cost = lambda p: objective(
        p, shapes, shape, beta, prefill_len, decode_steps, batch_size, workload=workload
    )  # noqa: E731
    if memory_first.enabled():
        best = memory_first.select_placement(
            placements, shapes, shape, beta, prefill_len, decode_steps, batch_size, workload=workload
        )
    else:
        best = min(placements, key=cost)
    return best, cost(best)


def mesh_cost(
    shape,
    model,
    prefill_len=PREFILL_LEN,
    decode_steps=DECODE_STEPS,
    memory_params=None,
    batch_size=BATCH,
    *,
    normalize_by_dp=True,
    workload=None,
    plan=None,
):
    """Cost of running `model` on `shape`, as t = C + n_layers * P. Host-only.

    Each mesh is scored at its own best sharding, so the comparison is best-vs-best. C is charged
    per decode step, not per layer: per-layer cost barely varies with mesh shape (under 4% across
    these two models) while C alone swings 3.4 -> 22.8 ms.

    Raises ValueError if nothing legal shards on `shape`, which with memory_params includes "the
    weights and KV cache don't fit". Callers ranking candidates should catch that and drop the shape.

    `batch_size` is the micro batch: the sequences *one* model copy serves, which is what every
    per-device term here is sized by. It is the demo's per-DP-group batch_size and the same quantity
    MemoryParams.batch holds, so the global batch is batch_size * dp.

    Under AUTO_DP=1 the result is divided by the shape's dp_factor. Every copy serves a full micro
    batch, so a shape carving dp of them retires dp times the requests in one `total`; dividing turns
    latency into seconds per micro batch and makes a 1x1 at 4-way DP comparable to a 1x4 running one
    copy. Off (the default) every shape scores at dp 1, as do shapes outside PLANS.

    Set normalize_by_dp=False when comparing a fixed global batch. In that mode the caller
    supplies global_batch / candidate_dp as batch_size and compares completion time directly.

    A Workload uses context-dependent SDPA/KV estimates, chooses placements independently
    for each replica, and aggregates whole-model latency at the slowest replica per batch.
    Attention placements optimize the average of the supplied layer types, matching live
    selection, which uses the same placement across that replica's attention stack.

    The batch is deliberately not split across the copies. Batching is close to free on these parts
    (decode is weight-bound, see cost_models._regime) while a copy is a whole extra chip's worth of
    weight bandwidth, so 4 copies at micro batch b really do serve 4b sequences at roughly the latency
    of one copy at b. Splitting a fixed global batch instead would charge the fan-out against a term
    that barely moves and rank DP far below what it measures.

    Not modeled:
      * Device/DRAM contention beyond the selected parent fabric. Host readback/synchronization
        has a calibrated cost per extra replica; other shared-resource contention is not priced.
      * Prefill's fixed cost, so prefill-heavy workloads rank on per-layer terms alone.
        COST_MODEL_DATA.md has the TTFT numbers to fit it.
      * Batch in the fixed term. placement_cost takes batch_size, but fixed_decode_cost is batch 1
        throughout and tt_sampling pads to 32, so the two sampling paths converge as batch rises and
        may swap order. C is the term that separates these meshes, so that is the batch error to fix
        first.
      * Hop count. ALPHA is flat per all-reduce, so a 4-chip reduce costs the same as a 2-chip one.
        Measured comm doesn't grow with mesh size either, so the error is small.
      * The MLP's *chosen* placement in the footprint. Its weights are reserved at the smallest
        footprint any legal placement could take, which is a lower bound rather than the placement
        picked below; see sharding.min_mlp_footprint. This is the one caller that knows both
        placements, so it is where an exact joint check would go.
    """
    if workload is not None:
        return _context_mesh_cost(shape, model, workload, memory_params, batch_size, normalize_by_dp, plan)
    beta = memory_first.nominal_bandwidth(shape) if memory_first.enabled() else _beta(shape, plan)
    chosen, costs = {}, []
    for kind, shapes in (("attn", model.attn), ("mlp", model.mlp)):
        chosen[kind], cost = _best_placement(shapes, shape, beta, prefill_len, decode_steps, memory_params, batch_size)
        costs.append(cost)
    total = sum(costs) * model.n_layers
    copies = plan.max_split if plan is not None else dp_factor(shape) if normalize_by_dp else 1
    if not memory_first.enabled():
        total += decode_steps * (fixed_decode_cost(shape, model) + host_replica_sync_cost(shape, model, copies))
    # Each copy serves its own micro batch, so dp copies retire dp micro batches per `total`. The DRAM
    # check needs no adjustment for the same reason: a copy holds exactly one micro batch's KV cache.
    return total / (dp_factor(shape) if normalize_by_dp and not memory_first.enabled() else 1), chosen


def _context_mesh_cost(shape, model, workload, memory_params, batch_size, normalize_by_dp, plan=None):
    if not isinstance(workload, Workload) or workload.batch_size != batch_size:
        raise ValueError("candidate micro batch disagrees with its context workload")
    if len(workload.attention_layers) != model.n_layers:
        raise ValueError("context layer metadata disagrees with the model's layer count")
    beta = memory_first.nominal_bandwidth(shape) if memory_first.enabled() else _beta(shape, plan)
    replica_times, replica_placements = [], []
    for replica in range(workload.data_parallel):
        group = workload.for_replica(replica)
        prefill_len, decode_steps = group.summary
        chosen = {}
        fixed_cost = (
            0.0
            if memory_first.enabled()
            else decode_steps
            * (fixed_decode_cost(shape, model) + host_replica_sync_cost(shape, model, workload.data_parallel))
        )
        times = [fixed_cost] * len(group.batches)
        for kind, shapes in (("attn", model.attn), ("mlp", model.mlp)):
            chosen[kind], _ = _best_placement(
                shapes, shape, beta, prefill_len, decode_steps, memory_params, batch_size, workload=group
            )
            if memory_first.enabled():
                per_batch = [
                    (
                        memory_first.communication_cost(
                            chosen[kind], shapes, shape, beta, workload=replace(group, batches=(batch,))
                        ),
                    )
                    for batch in group.batches
                ]
            else:
                per_batch = placement_costs(chosen[kind], shapes, shape, beta, group)
            times = [total + cost[0] * model.n_layers for total, cost in zip(times, per_batch)]
        replica_times.append(times)
        replica_placements.append(chosen)
    # Sum attention/MLP/layers first, then take the slowest replica in each request batch.
    total = completion_time(tuple(zip(*replica_times)))
    chosen = dict(replica_placements[0])
    if len(replica_placements) > 1:
        chosen["replicas"] = tuple(replica_placements)
    return total / (workload.data_parallel if normalize_by_dp and not memory_first.enabled() else 1), chosen


def _candidate_model(model, workload, shape=None):
    # A demo can truncate layers without changing its checkpoint's HF config.
    model = (
        replace(model, n_layers=len(workload.attention_layers))
        if isinstance(workload, Workload) and isinstance(model, ModelShapes)
        else model
    )
    if isinstance(model, ModelShapes) and shape is not None:
        from models.tt_transformers.tt.mlp_padding import padded_mlp_width

        width = padded_mlp_width(model.mlp.hidden_dim, model.mlp_padding_cores, shape[0] * shape[1])
        model = replace(model, mlp=replace(model.mlp, hidden_dim=width))
    return model


def global_batch_candidates(global_batch_size):
    """Executable mesh/DP plans that evenly divide a fixed number of requests.

    Include single-copy plans and each line source that can be partitioned into copies of
    the candidate. A smaller DP degree uses its own source plan, so the opened/submesh shape
    really contains exactly that many copies. No dependence on mutable PLANS.max_split.
    """
    if isinstance(global_batch_size, bool) or not isinstance(global_batch_size, int) or global_batch_size <= 0:
        raise ValueError("global_batch_size must be a positive integer")
    # Matches ModelArgs' supported batch sizes; each replica must satisfy that constraint.
    supported_batches = {1, 2, 4, 8, 16, 32}
    for shape, base in PLANS.items():
        sources = [(None, 1)]
        if auto_dp():
            sources += [(source, source[1] // shape[1]) for source in PLANS if source[0] == 1 and _tiles(shape, source)]
        for source, copies in sources:
            if global_batch_size % copies:
                continue
            micro = global_batch_size // copies
            if micro not in supported_batches:
                continue
            plan = replace(base, max_split=copies, dp_source=source, micro_batch=micro)
            yield dp_plan(plan)


def rank_global_batch(global_batch_size, workload=None, max_seq_len=None, model=None, shape=None):
    """Return (plan, predicted completion seconds, placements) in policy order. No device ops.

    Every candidate serves the same global batch. Parent-fabric bandwidth, padded MLP widths,
    and extra host replica synchronization are priced. Batch scaling of the fixed sampling term
    and default weight dtypes remain approximations; fresh runs must validate the predictions.
    """
    candidates = [p for p in global_batch_candidates(global_batch_size) if shape is None or p.shape == shape]
    if not candidates:
        raise ValueError(f"no supported mesh/DP plan for global_batch_size={global_batch_size}, shape={shape}")
    model = model_shapes() if model is None else model
    ranked = []
    for plan in candidates:
        candidate_workload = workload(plan.max_split) if callable(workload) else workload
        if isinstance(candidate_workload, Workload) and candidate_workload.data_parallel != plan.max_split:
            raise ValueError("candidate DP factor disagrees with its context workload")
        candidate_model = _candidate_model(model, candidate_workload, plan.shape)
        prefill_len, decode_steps = workload_summary(candidate_workload, (PREFILL_LEN, DECODE_STEPS))
        context_args = {"workload": candidate_workload} if isinstance(candidate_workload, Workload) else {}
        memory = (
            default_memory_params(candidate_model, plan.micro_batch, max_seq_len) if max_seq_len is not None else None
        )
        if memory is not None and isinstance(candidate_workload, Workload):
            memory = replace(memory, kv_bytes=max(layer.kv_bytes for layer in candidate_workload.attention_layers))
        try:
            cost, chosen = mesh_cost(
                plan.shape,
                candidate_model,
                prefill_len,
                decode_steps,
                memory,
                plan.micro_batch,
                normalize_by_dp=False,
                plan=plan,
                **context_args,
            )
            if memory is not None:
                # The selected MLP can occupy more DRAM than the lower bound used by the
                # attention enumerator. Reject an over-budget pair before opening devices.
                from models.tt_transformers.tt.auto_shard.cost_model.sharding import (
                    attention_footprint,
                    dram_budget,
                    mlp_footprint,
                )

                for selected in chosen.get("replicas", (chosen,)):
                    footprint = attention_footprint(selected["attn"], candidate_model.attn, plan.shape, memory)["total"]
                    footprint += mlp_footprint(selected["mlp"], candidate_model.mlp, plan.shape, memory)
                    if footprint > dram_budget(memory):
                        raise ValueError("chosen attention and MLP placements exceed the DRAM budget")
        except ValueError as error:
            logger.info(f"auto-mesh: {plan.shape} dp{plan.max_split} batch {plan.micro_batch} rejected -- {error}")
            continue
        ranked.append((plan, cost, chosen))
    if not ranked:
        raise ValueError(f"no candidate mesh can hold global_batch_size={global_batch_size}")
    if memory_first.enabled():
        return sorted(ranked, key=lambda item: memory_first.ranking_key(item[0].shape, item[0].max_split, item[1]))
    return _rank_candidates(ranked)


def _select_joint_mesh_plan(workload, memory, global_batch_size, joint_context):
    """Use existing mesh candidates, then rank complete execution plans."""
    from . import joint_selection
    from .joint_selection import load_validated_profiles, rank_complete_plans

    if memory_first.objective() == "fixed_mesh_lb" and (forced_shape() is None or auto_dp()):
        raise ValueError("fixed_mesh_lb joint selection requires FORCE_MESH and AUTO_DP=0")
    if os.environ.get("AUTO_SHARD_BLOCK_COST_MODEL") or os.environ.get("AUTO_SHARD_MLP_COST_MODEL"):
        raise ValueError("Joint selection owns local placement; unset independent local cost-model selectors")
    if global_batch_size is not None:
        plans = [p for p in global_batch_candidates(global_batch_size) if forced_shape() in (None, p.shape)]
    else:
        if auto_dp():
            apply_max_splits(mesh_splits())
        plans = [dp_plan(p) if auto_dp() else p for shape, p in PLANS.items() if forced_shape() in (None, shape)]
    if not plans:
        raise ValueError("No mesh plan satisfies the requested mesh and batch")
    joint_context = joint_context or {}
    index = os.environ.get("AUTO_SHARD_JOINT_PROFILES")
    if index and (joint_context.get("host_args") is None or joint_context.get("options") is None):
        raise ValueError("Joint profiles need prepared host model and demo options")
    profiles = load_validated_profiles(index)
    ranked = rank_complete_plans(
        plans,
        model_shapes(),
        workload,
        memory[1] if memory else None,
        profiles,
        joint_context.get("host_args"),
        joint_context.get("options"),
    )
    selected = ranked[0]
    plan = replace(selected.mesh, execution_plan=selected)
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = plan.descriptor
    if selected.local is None and joint_context.get("host_args") is not None:
        selected_workload = (
            workload(selected.mesh.max_split) if callable(workload) else workload
        )
        reason = joint_selection._local_scope_reason(
            joint_context.get("host_args"), joint_context.get("options"), selected_workload, selected.mesh
        )
        logger.info(
            "auto-mesh: local placement unavailable: {}",
            reason or "DRAM fallback won analytical ranking or all local candidates were infeasible",
        )
    logger.info(
        f"auto-mesh: joint plan {plan.shape} dp{plan.max_split}, attention={selected.attention}, "
        f"MLP={selected.mlp}, local={selected.local.name if selected.local else 'DRAM analytical'}, "
        f"predicted={selected.predicted_seconds * 1e3:.3f} ms"
    )
    return plan


def select_mesh_plan(workload=None, memory=None, global_batch_size=None, *, joint_context=None):
    """Rank feasible meshes; resolve predictions within 1% using fewer chips.

    `workload` is the (prefill_len, decode_steps) the run will actually do, read off the case the
    demo is about to run. It can also be a callable taking a DP factor and returning that
    pair, so each candidate is costed for the prompts its replicas will actually serve.
    Ranking depends on that mix, so the params.py defaults are a fallback.

    `memory` is the (batch, max_seq_len) that run will use, off the same case. Given, candidates
    whose attention can't fit in DRAM are dropped before ranking rather than picked and left to fail
    after the devices are open, and that batch is also what the per-layer cost is charged at. None
    skips the filter and ranks at the params.py batch, which is what a caller that can't tell the
    batch gets -- the old behaviour.

    That batch is the micro batch -- what one copy serves, the demo's per-DP-group batch_size. Under
    AUTO_DP=1 every candidate is costed and DRAM-checked at it, and a shape that carves dp copies is
    credited with serving dp micro batches at once. Nothing rescales the batch, so a DP run and a plain
    run of the same shape shard identically.

    Under AUTO_DP=1 the winner is returned expanded by dp_plan: it opens the whole line its copies
    come out of, and carries the max_split the caller should hand the demo as data_parallel. The
    ranking that produced it already credited those copies, so the two have to move together.

    With global_batch_size, rank each feasible DP degree at global_batch_size / DP instead.
    memory[0] is ignored; memory[1] still sizes each replica's KV cache. Return the selected
    micro_batch as well as max_split so the demo executes the exact workload that was ranked.

    Assigns TT_MESH_GRAPH_DESC_PATH outright rather than setdefault-ing, since toy_problem.utils
    setdefaults it at import and would pin every shape to the count-6 descriptor. Must run before
    the mesh_device fixture opens anything.
    """
    joint_setting = os.environ.get("AUTO_SHARD_JOINT_SELECTION")
    if joint_setting not in (None, "0", "1"):
        raise ValueError("AUTO_SHARD_JOINT_SELECTION must be 0 or 1")
    if (
        joint_setting != "0"
        and (joint_setting == "1" or joint_context is not None)
        and not (joint_context or {}).get("manual")
    ):
        return _select_joint_mesh_plan(workload, memory, global_batch_size, joint_context)
    if memory_first.objective() == "fixed_mesh_lb" and forced_shape() is None:
        raise ValueError("AUTO_SHARD_OBJECTIVE=fixed_mesh_lb requires FORCE_MESH when MESH_DEVICE=AUTO")
    if memory_first.objective() == "fixed_mesh_lb" and auto_dp():
        raise ValueError("AUTO_SHARD_OBJECTIVE=fixed_mesh_lb requires AUTO_DP=0")

    if global_batch_size is not None:
        ranked = rank_global_batch(
            global_batch_size,
            workload,
            memory[1] if memory else None,
            shape=forced_shape(),
        )
        for candidate, cost, _ in ranked:
            logger.info(
                f"auto-mesh: {candidate.shape} dp{candidate.max_split} micro_batch={candidate.micro_batch} "
                f"global_batch={global_batch_size}: {cost * 1e3:.2f} ms per global batch"
            )
        plan = ranked[0][0]
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = plan.descriptor
        logger.info(
            f"auto-mesh: picked {plan.shape}, data_parallel={plan.max_split}, micro_batch={plan.micro_batch}, "
            f"global_batch={global_batch_size} (opens {plan.open_shape}, submesh {plan.submesh})"
        )
        return plan

    model = model_shapes()
    batch_size = memory[0] if memory else BATCH  # micro batch: what one copy serves
    # Fills in max_split/dp_source, which dp_factor then reads. Without this every plan keeps the
    # default max_split=1 and AUTO_DP does nothing at all.
    if auto_dp():
        apply_max_splits(mesh_splits())
    logger.info(
        "auto-mesh: ranking for prepared workload, "
        f"micro_batch={batch_size}, dp={'on' if auto_dp() else 'off'}"
        + (f", max_seq_len={memory[1]}" if memory else ", no DRAM check")
    )

    forced = forced_shape()
    if forced:
        logger.info(f"auto-mesh: FORCE_MESH pins this run to {forced}, ranking is skipped")

    scored = {}
    for shape in [forced] if forced else PLANS:
        candidate_workload = workload(dp_factor(shape)) if callable(workload) else workload
        if isinstance(candidate_workload, Workload) and candidate_workload.data_parallel != dp_factor(shape):
            raise ValueError("candidate DP factor disagrees with its context workload")
        candidate_model = _candidate_model(model, candidate_workload, shape)
        memory_params = default_memory_params(candidate_model, *memory) if memory else None
        if memory_params is not None and isinstance(candidate_workload, Workload):
            memory_params = replace(
                memory_params, kv_bytes=max(layer.kv_bytes for layer in candidate_workload.attention_layers)
            )
        prefill_len, decode_steps = workload_summary(candidate_workload, (PREFILL_LEN, DECODE_STEPS))
        context_args = {"workload": candidate_workload} if isinstance(candidate_workload, Workload) else {}
        logger.info(f"auto-mesh: {shape} prefill_len={prefill_len}, decode_steps={decode_steps}")
        if auto_dp():
            context_args["plan"] = dp_plan(PLANS[shape])
        try:
            scored[shape] = mesh_cost(
                shape, candidate_model, prefill_len, decode_steps, memory_params, batch_size, **context_args
            )
        except ValueError as e:
            logger.info(f"auto-mesh: {str(shape):>6} rejected -- {e}")
    if not scored:
        tried = [forced] if forced else list(PLANS)
        raise ValueError(f"no candidate mesh can run this model: none of {tried} has a legal sharding")

    cheapest = min(cost for cost, _ in scored.values())
    dearest = max(cost for cost, _ in scored.values())
    if memory_first.enabled():
        plan = PLANS[min(scored, key=lambda s: memory_first.ranking_key(s, dp_factor(s), scored[s][0]))]
        if memory_first.objective() == "fixed_mesh_lb":
            logger.info(
                "auto-mesh: objective=fixed_mesh_lb (fixed mesh, useful shards first, nominal communication tie-break)"
            )
        else:
            logger.info(
                f"auto-mesh: objective={memory_first.objective()} (mesh-size priority, nominal communication seconds)"
            )
    else:
        plan = _rank_candidates([(PLANS[s], cost, chosen) for s, (cost, chosen) in scored.items()])[0][0]
    if auto_dp():
        plan = dp_plan(plan)  # open the parent line, not the per-group mesh
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = plan.descriptor

    axes = lambda p: f"i{p.intermediate_axis}/m{p.model_axis}"  # noqa: E731
    for shape, (cost, chosen) in sorted(scored.items(), key=lambda kv: kv[1][0]):
        picked = " ".join(f"{kind}={axes(p)}" for kind, p in chosen.items() if kind != "replicas")
        copies = dp_factor(shape)
        unit = f"ms per micro batch  dp{copies} x batch {batch_size}" if auto_dp() else "ms"
        logger.info(f"auto-mesh: {str(shape):>6} {cost * 1e3:9.1f} {unit}  best sharding {picked}")
    dp = (
        f", data_parallel {plan.max_split} out of the {plan.dp_source}, global batch " f"{batch_size * plan.max_split}"
        if plan.max_split > 1
        else ""
    )
    logger.info(
        f"auto-mesh: spread {((dearest / cheapest - 1) * 100 if cheapest else 0.0):.2f}% -> picked {plan.shape} "
        f"(opens {plan.open_shape}, submesh {plan.submesh}, {os.path.basename(plan.descriptor)}{dp})"
    )
    return plan
