# cost models to pass into sharding.py
#
# The workload is one prefill followed by DECODE_STEPS single-token decodes per layer, for each of
# batch_size sequences. The two regimes cost very differently, so we model them separately:
# total = prefill + DECODE_STEPS * decode. Prefill is throughput-bound, so a split genuinely divides
# the work; decode is latency-bound and falls off more slowly (see DECODE_OP_S).
#
# batch_size is the micro batch: the sequences one model copy serves, i.e. per device group, not the
# global batch a data-parallel run adds up to. It scales the token count of both regimes -- B sequences
# prefill B * prefill_len tokens and then decode B tokens per step -- which is exact for the activation
# and collective payloads. Decode compute is the exception: it is weight-load bound, so batching rides
# for free up to saturation; see _regime. Defaults to params.BATCH (1), which is what every constant
# was measured at.
#
# Constants live in params.py so cost_models and the stack tests stay in sync; re-run
# calibrate_cost_model.py to recalibrate. The ranking depends on the prefill/decode mix, so
# select_sharding forwards the real workload; BATCH/PREFILL_LEN/DECODE_STEPS are fallbacks.
# A Workload additionally carries per-sequence context and layer metadata. Its SDPA/KV
# extension uses explicit uncalibrated seeds, relative to the old short-context fit.

from collections import Counter

from models.tt_transformers.tt.auto_shard.cost_model.context import (
    DEFAULT_CALIBRATION,
    decode_attention,
    prefill_attention,
    prefill_execution,
)
from models.tt_transformers.tt.auto_shard.cost_model.workload import Workload, completion_time
from models.tt_transformers.tt.auto_shard.utils import fabric_link_report
from models.tt_transformers.tt.params import (  # noqa: F401
    ALPHA,
    BATCH,
    BETA,
    BYTES,
    DECODE_OP_S,
    DECODE_STEPS,
    PREFILL_LEN,
    TFLOPS_DECODE,
    TFLOPS_PREFILL,
)

from . import memory_first


def cost_model(
    mesh_device,
    placements,
    shapes=None,
    mesh_shape=None,
    prefill_len=PREFILL_LEN,
    decode_steps=DECODE_STEPS,
    batch_size=BATCH,
    debug=False,
    interconnect_aware=True,
    workload=None,
):
    if memory_first.enabled():
        beta = memory_first.nominal_bandwidth(mesh_shape)
        chosen = memory_first.select_placement(
            placements,
            shapes,
            mesh_shape,
            beta,
            prefill_len,
            decode_steps,
            batch_size,
            workload=workload,
        )
        return chosen
    return cost_model_analytical(
        mesh_device,
        placements,
        shapes,
        mesh_shape,
        prefill_len,
        decode_steps,
        batch_size,
        debug,
        interconnect_aware,
        workload,
    )


def _axis_size(mesh_shape, axis):
    return 1 if axis is None else mesh_shape[axis]


def _flops_and_comm(shapes):
    """Per-token flops and the two collective payloads for one forward pass of a block.

    Attention and MLP have the same shape: a column-parallel matmul feeding a row-parallel one.
    MLP just has two column matmuls (w1, w3), which doubles the column flops and its all-reduce.

    Returns (flops_per_token, col_out, row_out, n_col_reduces, n_matmuls), where col_out/row_out are
    the column and row matmul output widths, n_col_reduces is 1 for attention and 2 for MLP, and
    n_matmuls is how many matmuls the module issues -- what the fixed per-op decode cost is charged
    per, since that cost does not shrink when the weights split.

    n_matmuls counts only the weight matmuls, so a module with extra per-layer ops (Gemma's q/k
    norms, say) is undercharged; see the DECODE_OP_S note in params.py.
    """
    if hasattr(shapes, "hidden_dim"):  # MLP: w1, w3 [dim, hidden_dim]; w2 [hidden_dim, dim]
        flops = 2 * (2 * shapes.dim * shapes.hidden_dim) + 2 * shapes.hidden_dim * shapes.dim
        return flops, shapes.hidden_dim, shapes.dim, 2, 3
    # attention: wqkv [dim, qkv_size]; wo [n_heads*head_dim, dim]
    flops = 2 * shapes.dim * shapes.qkv_size + 2 * shapes.n_heads * shapes.head_dim * shapes.dim
    return flops, shapes.qkv_size, shapes.dim, 1, 2


def placement_cost(
    p,
    shapes,
    mesh_shape,
    beta,
    prefill_len=PREFILL_LEN,
    decode_steps=DECODE_STEPS,
    batch_size=BATCH,
    *,
    workload=None,
    calibration=DEFAULT_CALIBRATION,
):
    """Seconds for one layer under placement `p`, given an explicit per-axis beta (bytes/s). No device.

    The device-free seam: cost_model_analytical reads beta off the live fabric to rank placements
    within a mesh, and mesh_selection.mesh_cost builds beta from a static table pre-open to rank
    whole meshes. Same arithmetic either way, so the two cost models can't drift.

    `batch_size` is the micro batch -- the sequences one copy of the model serves -- so it turns into
    tokens per pass: a prefill covers every sequence's prompt, and one decode step emits one token for
    each. Same quantity the KV cache is sized by in sharding.MemoryParams.

    With a Workload, retain per-sequence lengths, chunking, cache positions and DP groups.
    Attention is averaged over the actual layer types, giving a shared stack placement.
    Legacy numeric callers keep the original projection-only model.

    Per-layer cost only. The fixed per-token work outside the block stack (embedding, final norm,
    lm_head, sampling) doesn't scale with layer count and belongs in
    mesh_selection.fixed_decode_cost, which mesh_cost adds on.
    """
    if workload is not None:
        return completion_time(placement_costs(p, shapes, mesh_shape, beta, workload, calibration))
    prefill = _regime(p, shapes, mesh_shape, batch_size * prefill_len, TFLOPS_PREFILL, latency_bound=False, beta=beta)
    decode = _regime(p, shapes, mesh_shape, batch_size, TFLOPS_DECODE, latency_bound=True, beta=beta)
    return prefill + decode_steps * decode


def placement_costs(p, shapes, mesh_shape, beta, workload, calibration=DEFAULT_CALIBRATION):
    """Costs by repeat batch and replica; retain grouping until whole-model aggregation."""
    if not isinstance(workload, Workload):
        raise TypeError("context costing requires a Workload")
    groups = [workload.for_replica(i) for i in range(workload.data_parallel)]
    return tuple(
        tuple(_batch_cost(p, shapes, mesh_shape, beta, group, batch, calibration) for group in groups)
        for batch in range(len(workload.batches))
    )


def _batch_cost(p, shapes, mesh_shape, beta, workload, batch_index, calibration):
    sequences = workload.batches[batch_index]
    chunk_limit = workload.chunk_limit(mesh_shape)
    execution = [prefill_execution(seq, chunk_limit) for seq in sequences]
    # Sequential prefill projections pay a collective launch for every executed chunk.
    prefill = sum(
        launches * _regime(p, shapes, mesh_shape, length // launches, TFLOPS_PREFILL, False, beta)
        for length, launches in execution
        if launches
    )
    decode = workload.decode_steps * _regime(p, shapes, mesh_shape, len(sequences), TFLOPS_DECODE, True, beta)
    if hasattr(shapes, "hidden_dim"):
        return prefill + decode

    head_shards = _axis_size(mesh_shape, p.intermediate_axis)
    # The model-axis split replicates SDPA/KV state and must not divide these terms.
    additions = []
    for layer, count in Counter(workload.attention_layers).items():
        extra_prefill = 0.0
        for length, launches in execution:
            actual = prefill_attention(length, launches, shapes, head_shards, layer, calibration)
            reference = 0.0
            if calibration.reference_prefill and length:
                reference = (
                    length
                    / calibration.reference_prefill
                    * prefill_attention(calibration.reference_prefill, 1, shapes, head_shards, layer, calibration)
                )
            extra_prefill += max(0.0, actual - reference)
        extra_decode = 0.0
        reference = (
            decode_attention([calibration.reference_decode] * len(sequences), shapes, head_shards, layer, calibration)
            if calibration.reference_decode
            else 0.0
        )
        for step in range(workload.decode_steps):
            actual = decode_attention(
                [seq.decode_start + step + 1 for seq in sequences], shapes, head_shards, layer, calibration
            )
            extra_decode += max(0.0, actual - reference)
        additions.append(count * (extra_prefill + extra_decode))
    return prefill + decode + sum(additions) / len(workload.attention_layers)


def _regime(p, shapes, mesh_shape, tokens, tflops, latency_bound, beta):
    """Seconds for one column + row matmul pass at `tokens` tokens under placement `p`.

    `tokens` is the whole pass across the batch, so the caller folds batch_size in: batch * prefill_len
    for a prefill, batch for a decode step.

    `beta` is a per-axis bandwidth (bytes/s): each all-reduce is charged at the speed of the axis it
    runs on. Pass a uniform beta for the interconnect-agnostic baseline.
    """
    intermediate = _axis_size(mesh_shape, p.intermediate_axis)
    model = _axis_size(mesh_shape, p.model_axis)

    flops_per_token, col_out, row_out, n_col_reduces, n_matmuls = _flops_and_comm(shapes)
    flops = tokens * flops_per_token

    # Product of the two axis sizes, not the chip count: i1/mNone on a 2x2 splits 2 ways and
    # replicates twice.
    split = intermediate * model

    # Prefill's split genuinely divides the work. Decode is bound by streaming the weights in, which
    # the split divides, plus a fixed cost per matmul, which it does not -- so decode falls off more
    # slowly than prefill, and how much more slowly depends on the module's size rather than on a
    # shared exponent. See the DECODE_OP_S note in params.py for why that beat a power law.
    #
    # Decode is also where batch stops being linear. The weight-streaming term is per pass, not per
    # token -- the weights cost the same whatever the batch, so extra sequences ride along for free.
    # That holds until the batch is wide enough to saturate the cores, past which the pass is
    # throughput-bound and prices like prefill. Take whichever is slower; at batch 1 the floor always
    # wins.
    #
    # Nothing has been measured above batch 1, so the saturated branch is a roofline, not a fit.
    if latency_bound:
        weight_bound = flops_per_token / (split * tflops) + n_matmuls * DECODE_OP_S
        compute = max(weight_bound, flops / split / TFLOPS_PREFILL)
    else:
        compute = flops / split / tflops

    # 0, 1, or 2 all-reduces: one per axis the split contracts over, each at that axis's speed.
    # A pass with no tokens runs no collectives, so it must not pay ALPHA -- otherwise costing a
    # decode-only workload (prefill_len=0) charges a phantom prefill's launch latency, up to
    # 0.2 ms/layer, which is ~28% of a 2x2 layer.
    comm = 0.0
    if tokens > 0:
        if model > 1:  # column matmuls contract over the model axis
            comm += n_col_reduces * (
                ALPHA + 2 * (model - 1) / model * tokens * (col_out / intermediate) * BYTES / beta[p.model_axis]
            )
        if intermediate > 1:  # row matmul contracts over the intermediate axis
            comm += (
                ALPHA
                + 2 * (intermediate - 1) / intermediate * tokens * (row_out / model) * BYTES / beta[p.intermediate_axis]
            )
        if intermediate > 1 and model > 1:
            # Splitting both dims leaves the row matmul's output sharded over the model axis as well
            # as reduced over the intermediate one, so it takes a further gather to put the
            # activation back before the next module reads it. One extra collective, charged on the
            # model axis.
            #
            # Size checks out against the one independent measurement of this: two gemma-3-27b runs
            # at the same split count, 1D on a 1x4 against 2D on a 2x2, differ by 8-11% per layer
            # (results.md). That run has both attention and MLP 2D, so 2 * ALPHA = 0.10 ms against a
            # 1.084 ms layer is 9.3% -- mid-range. Calibrated on neither Llama nor Qwen.
            #
            # It matters because without it a both-dims-split MLP looks worth taking on a 2x2 and
            # measurably is not: with the term, Llama and Qwen both prefer a split-2 MLP there, which
            # is what their 2x2 per-layer costs say (each within 4% of the same model's 1x2, despite
            # the runs having taken the split-4 placement).
            comm += ALPHA + 2 * (model - 1) / model * tokens * (row_out / model) * BYTES / beta[p.model_axis]

    return compute + comm


def cost_model_analytical(
    mesh_device,
    placements,
    shapes=None,
    mesh_shape=None,
    prefill_len=PREFILL_LEN,
    decode_steps=DECODE_STEPS,
    batch_size=BATCH,
    debug=False,
    interconnect_aware=True,
    workload=None,
):
    report = fabric_link_report(mesh_device)
    axis_bw = [report["axes"][a]["bandwidth"] for a in range(len(mesh_shape))]  # GB/s per axis
    axis_wires = [report["axes"][a]["wires"] for a in range(len(mesh_shape))]  # used wires per axis
    faster_axis = report["faster_axis"]

    # axis_bw is relative, not absolute, so scale the calibrated BETA by each axis's share of the
    # fastest. A linkless axis falls back to BETA, but a split over it never fires a comm term
    # anyway. Calibrating _CABLE_BW in real bytes/s would let this go absolute.
    ref = max(axis_bw) or 1.0
    beta = [BETA * bw / ref if bw > 0 else BETA for bw in axis_bw]
    if debug:
        print(
            f"per-axis wires={axis_wires} bandwidth={axis_bw} beta={beta} faster_axis={faster_axis} interconnect_aware={interconnect_aware}"
        )

    # Interconnect-aware charges each all-reduce at its axis's bandwidth; the agnostic baseline
    # uses one global BETA everywhere.
    beta_used = beta if interconnect_aware else [BETA] * len(mesh_shape)

    def regime(p, tokens, tflops, latency_bound):
        return _regime(p, shapes, mesh_shape, tokens, tflops, latency_bound, beta_used)

    def cost(p):
        return placement_cost(
            p, shapes, mesh_shape, beta_used, prefill_len, decode_steps, batch_size, workload=workload
        )

    if debug:
        print(
            f"cost model ranking on mesh {mesh_shape} (prefill_len={prefill_len}, decode_steps={decode_steps}, "
            f"batch_size={batch_size}):"
        )
        for p in sorted(placements, key=cost):
            if workload is not None:
                print(
                    f"  placement={p} context-aware total={cost(p)*1e3:.3f} ms/request batch (uncalibrated extension)"
                )
                continue
            prefill = regime(p, batch_size * prefill_len, TFLOPS_PREFILL, latency_bound=False)
            decode = regime(p, batch_size, TFLOPS_DECODE, latency_bound=True)
            print(
                f"  intermediate={str(p.intermediate_axis):>4} model={str(p.model_axis):>4}  "
                f"prefill={prefill*1e3:7.3f} ms + {decode_steps}*decode={decode_steps*decode*1e3:7.3f} ms  "
                f"= {cost(p)*1e3:7.3f} ms/step"
            )

    return min(placements, key=cost)
