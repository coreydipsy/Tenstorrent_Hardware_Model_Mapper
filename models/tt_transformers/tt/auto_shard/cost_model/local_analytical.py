"""Profile-free local activation estimate for the opt-in joint search.

The cross-chip model already includes the DRAM decoder's compute and collective
costs.  This module changes only activation traffic relative to that baseline.
It is a first-order roofline estimate, not a measured TPOT or a correctness
certificate.  Numerical admission is an independent support boundary below.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path

from models.tt_transformers.tt.params import BYTES

from ..attention_local_layout import AttentionLayoutError, plan_attention, select_attention_plan
from ..local_layout import residual_grid_cost, select_residual_core_grid, shard_geometry
from ..mlp_local_layout import MLPLayoutError, plan_mlp, select_mlp_plan, tile_bytes
from ..width_shard_cost import (
    DEFAULT_RATES as WIDTH_SHARD_RATES,
    _layout_exchange,
    attention_grid_cost,
    matmul_op_cost,
    mlp_grid_cost,
    ttnn_default_matmul_mapping,
)
from . import block_execution


# Wormhole interleaved DRAM read rate reported in the installed Metalium
# tech_reports/LLMs/llms.md, section 4.6.1 ("A matmul can expect to read around
# 190 GB/s on a Wormhole like this"). Device-level architectural constant, not fitted.
DRAM_INTERLEAVED_BYTES_PER_SECOND = 190e9
UNFITTED_DRAM_ACT_BYTES_PER_SECOND = DRAM_INTERLEAVED_BYTES_PER_SECOND
# Wormhole L1 NoC bisection bandwidth documented in TTNN's OpPerformanceModelGeneral
# (ttnn/core/operation.cpp: "WH L1 Bisection bandwidth: 512 B/cycle = sqrt(64) * 32 B/cycle * 2;
# 512 * 1.0 GHz = 512 GB/s"). Hardware-grounded architectural constant, not fitted.
UNFITTED_L1_NOC_BYTES_PER_SECOND = 512e9
# Traced op-to-op dispatch latency bound from tech_reports/LLMs/llms.md §4.5 / §4.5.5
# ("lower limit of device dispatches are single-digit microseconds" and "tracing reduces
# the OP-to-OP gap below 6us"). Using the [0, 6] us midpoint; sensitivity-checked.
UNFITTED_DISPATCH_SECONDS = 3.0e-6
UNFITTED_DISPATCH_RANGE_SECONDS = (0.0, 6.0e-6)

# Separately preserved D/I-calibrated hardware baseline (2-param OLS fit strictly on
# 7 D/I calibration datasets; never used as the default unfitted unified model).
CALIBRATED_DRAM_ACT_BYTES_PER_SECOND = 122.4e9
CALIBRATED_L1_NOC_BYTES_PER_SECOND = 1_000e9
CALIBRATED_DISPATCH_SECONDS = 2.62e-6

# Analytical per-chip execution cost for interleaved_l1_qkv_program:
# its 2D-multicast config maps M=32 across grid.y=8 rows, leaving 7/8 rows
# idle (8 active cores) with 1-tile blocking (~5 TFLOP/s effective).
DIRECT_QKV_SECONDS_PER_CHIP_FLOP = 2.0e-13
PREOPEN_WORKER_GRID = (8, 8)  # N300 Wormhole compute-with-storage grid
PREOPEN_L1_BYTES = 1_465_568  # installed Wormhole runtime's unreserved worker L1

DEFAULT_COST_COEFFICIENTS = {
    "dram_bytes_per_second": DRAM_INTERLEAVED_BYTES_PER_SECOND,
    # Until a local-NoC rate is calibrated, preserve the existing conservative
    # DRAM-rate proxy for layout transfers. This is explicitly a provisional
    # coefficient, not a measured L1/NoC bandwidth.
    "local_bytes_per_second": DRAM_INTERLEAVED_BYTES_PER_SECOND,
    "attention_l1_kernel_seconds_per_layer_step": 0.0,
    "direct_qkv_kernel_seconds_per_flop": DIRECT_QKV_SECONDS_PER_CHIP_FLOP,
    "attention_l1_launch_sync_seconds_per_layer_step": 0.0,
    "direct_qkv_launch_sync_seconds_per_layer_step": 0.0,
    # Geometry terms are intentionally zero until matched hardware data is
    # available.  Their explicit features let a future profile rank retained
    # grids/program tuples without changing the DRAM baseline or double
    # counting traffic already represented above.
    "active_core_seconds_per_core_layer_step": 0.0,
    "program_geometry_seconds_per_unit": 0.0,
}


def canonical_model_name(model):
    """Map common Hugging Face repository spellings to profile family names.

    Profiles are keyed by decoder family, while runtime ``base_model_name``
    may be a repository path or include an instruction/revision suffix.  The
    mapping is explicit so aliases cannot accidentally enable an unimplemented
    architecture.
    """
    raw = str(model or "").replace("_", "-").lower().rsplit("/", 1)[-1]
    aliases = (
        ("qwen2.5-7b", "Qwen2.5-7B"),
        ("qwen2.5-1.5b", "Qwen2.5-1.5B"),
        ("qwen3-8b", "Qwen3-8B"),
        ("mistral-7b", "Mistral-7B-Instruct-v0.3"),
        ("llama-3.1-8b", "Llama-3.1-8B"),
        ("llama-3.2-1b", "Llama-3.2-1B"),
        ("phi-3.5-mini", "Phi-3.5-mini-instruct"),
        ("gemma-3-27b", "Gemma-3-27B"),
    )
    for marker, canonical in aliases:
        if marker in raw:
            return canonical
    return model


@dataclass(frozen=True)
class LocalCostTerms:
    """Signed local cost difference from the same DRAM execution plan."""

    dram_bytes_delta: int
    local_layout_bytes: int
    local_l1_bytes: int
    qkv_flops: int
    dram_transfer_seconds: float
    local_transfer_seconds: float
    attention_kernel_seconds: float
    direct_qkv_kernel_seconds: float
    launch_sync_seconds: float
    active_core_count: int = 0
    program_geometry_units: int = 0
    geometry_seconds: float = 0.0
    width_shard_seconds: float = 0.0
    width_shard_reference_seconds: float = 0.0
    width_shard_delta_seconds: float = 0.0

    @property
    def total_seconds(self):
        return sum((
            self.dram_transfer_seconds,
            self.local_transfer_seconds,
            self.attention_kernel_seconds,
            self.direct_qkv_kernel_seconds,
            self.launch_sync_seconds,
            self.geometry_seconds,
            self.width_shard_delta_seconds,
        ))

    def as_dict(self):
        return {
            "dram_bytes_delta": self.dram_bytes_delta,
            "local_layout_bytes": self.local_layout_bytes,
            "local_l1_bytes": self.local_l1_bytes,
            "qkv_flops": self.qkv_flops,
            "dram_transfer_seconds": self.dram_transfer_seconds,
            "local_transfer_seconds": self.local_transfer_seconds,
            "attention_kernel_seconds": self.attention_kernel_seconds,
            "direct_qkv_kernel_seconds": self.direct_qkv_kernel_seconds,
            "launch_sync_seconds": self.launch_sync_seconds,
            "active_core_count": self.active_core_count,
            "program_geometry_units": self.program_geometry_units,
            "geometry_seconds": self.geometry_seconds,
            "width_shard_seconds": self.width_shard_seconds,
            "width_shard_reference_seconds": self.width_shard_reference_seconds,
            "width_shard_delta_seconds": self.width_shard_delta_seconds,
            "total_seconds": self.total_seconds,
        }


def _cost_coefficients(coefficients=None, bandwidth=None, local_bandwidth=None):
    result = dict(DEFAULT_COST_COEFFICIENTS)
    if coefficients is not None:
        unknown = set(coefficients) - set(result)
        if unknown:
            raise ValueError(f"Unknown local cost coefficients: {sorted(unknown)}")
        result.update(coefficients)
    if bandwidth is not None:
        result["dram_bytes_per_second"] = bandwidth
    if local_bandwidth is not None:
        result["local_bytes_per_second"] = local_bandwidth
    for name, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Local cost coefficient {name} must be finite numeric")
        if name.endswith("bytes_per_second") and value <= 0:
            raise ValueError(f"Local cost coefficient {name} must be positive")
    return result


def resolve_shape_driven_candidate(candidate, identity, attention, mlp):
    """Resolve every ``auto`` S role to an explicit grid and TTNN program.

    This runs before device construction.  It uses the same shape planners as
    execution, but takes dimensions from the selected cross-chip weight
    partitions.  The returned policy is frozen into the complete plan so the
    runtime does not make a second, potentially different choice.
    """
    policy = candidate.policy
    mesh = tuple(identity["mesh"])
    dim, hidden = identity["dim"], identity["hidden"]
    hardware_grid = tuple(identity["worker_grid"])
    capacity = identity["l1_capacity"]
    rows = max(32, ((int(identity.get("batch", 1)) + 31) // 32) * 32)
    updates = {}

    if policy.residual_layout == "width_sharded" and policy.residual_core_grid == "auto":
        res_width = _local_residual_in_width(identity, attention, mlp)
        shape = (1, 1, rows, res_width)
        updates["residual_core_grid"] = select_residual_core_grid(
            shape, "width_sharded", hardware_grid, capacity,
        )

    if policy.attention_layout == "width_sharded" and policy.attention_core_grid == "auto":
        i = mesh[attention.intermediate_axis] if attention.intermediate_axis is not None else 1
        m = mesh[attention.model_axis] if attention.model_axis is not None else 1
        if identity["dim"] % m or identity["n_heads"] % i or identity["n_kv_heads"] % i:
            raise ValueError("Attention weight partition does not produce integral local projection shapes")
        local_dim = dim // m
        heads = identity["n_heads"] // i
        kv_heads = identity["n_kv_heads"] // i
        qkv_width = (heads + 2 * kv_heads) * identity["head_dim"]
        plan = select_attention_plan(
            (1, 1, rows, local_dim),
            (1, 1, local_dim, qkv_width),
            (1, 1, heads * identity["head_dim"], local_dim),
            hardware_grid=hardware_grid,
            input_dtype="bfloat16",
            projection_dtype="bfloat16",
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=identity["head_dim"],
            budget=policy.attention_l1_tensor_budget_bytes,
            capacity=capacity,
            qkv_sharded=policy.attention_qkv_memory == "attention",
        )
        updates.update(
            attention_core_grid=plan.grid,
            attention_qkv_block_w=plan.qkv_block_w,
            attention_output_block_w=plan.output_block_w,
            attention_out_subblock_w=plan.out_subblock_w,
        )

    if policy.mlp_layout == "width_sharded" and policy.mlp_core_grid == "auto":
        i = mesh[mlp.intermediate_axis] if mlp.intermediate_axis is not None else 1
        m = mesh[mlp.model_axis] if mlp.model_axis is not None else 1
        if dim % m or hidden % i:
            raise ValueError("MLP weight partition does not produce integral local projection shapes")
        local_input, local_hidden = dim // m, hidden // i
        shapes = (
            (1, 1, rows, local_input),
            (1, 1, local_input, local_hidden),
            (1, 1, local_hidden, local_input),
        )
        row_reduce = _mlp_row_reduce_factor(mlp, mesh)
        plan = select_mlp_plan(
            *shapes,
            hardware_grid=hardware_grid,
            input_dtype="bfloat16",
            projection_dtype="bfloat8_b",
            product_dtype="bfloat8_b",
            budget=policy.mlp_l1_tensor_budget_bytes,
            capacity=capacity,
            row_reduce_factor=row_reduce,
        )
        updates.update(
            mlp_core_grid=plan.grid,
            mlp_gate_block_w=plan.gate_block_w,
            mlp_down_block_w=plan.down_block_w,
            mlp_out_subblock_w=plan.out_subblock_w,
        )
    return replace(candidate, policy=replace(policy, **updates))


def _width_shard_costs(candidate, identity, attention, mlp):
    """Return S execution cost and an all-worker interleaved roofline reference.

    The reference is intentionally an optimistic hardware lower bound: it uses
    the full physical worker rectangle, shared matrix/L1 rates, and no S layout
    redistribution.  It lets the joint model add only the S-specific delta to
    the existing cross-chip estimate, avoiding a second charge for baseline
    matrix work and DRAM weight streaming.
    """
    policy = candidate.policy
    mesh = tuple(identity["mesh"])
    workers = math.prod(identity["worker_grid"])
    dim, hidden = identity["dim"], identity["hidden"]
    rows = max(32, ((int(identity.get("batch", 1)) + 31) // 32) * 32)
    seconds = reference = 0.0
    details = {}

    def add(role, cost, *, includes_kernel=True):
        nonlocal seconds, reference
        ref_compute = cost.flops / (workers * WIDTH_SHARD_RATES.matmul_flops_per_core_s) if includes_kernel else 0.0
        ref_dram = cost.dram_bytes / WIDTH_SHARD_RATES.dram_bytes_per_s if includes_kernel else 0.0
        ref_l1 = cost.local_l1_bytes / (workers * WIDTH_SHARD_RATES.l1_bytes_per_core_s)
        ref = max(ref_compute, ref_dram, ref_l1)
        seconds += cost.predicted_seconds
        reference += ref
        details[role] = dict(
            selected_grid_seconds=cost.predicted_seconds,
            interleaved_lower_bound_seconds=ref,
            correction_seconds=cost.predicted_seconds - ref,
            selected_grid=list(cost.grid),
            active_cores=cost.active_cores,
            storage_cores=cost.storage_cores,
            utilization=cost.utilization,
            flops=cost.flops,
            dram_bytes=cost.dram_bytes,
            local_l1_bytes=cost.local_l1_bytes,
            remote_l1_bytes=cost.remote_l1_bytes,
            multicast_link_bytes=cost.multicast_link_bytes,
            layout_link_bytes=cost.layout_link_bytes,
        )

    if policy.residual_layout == "width_sharded":
        res_width = _local_residual_in_width(identity, attention, mlp)
        shape = (1, 1, rows, res_width)
        cost = residual_grid_cost(shape, policy.residual_core_grid)
        add("residual", cost, includes_kernel=False)

    if policy.mlp_layout == "width_sharded":
        i = mesh[mlp.intermediate_axis] if mlp.intermediate_axis is not None else 1
        m = mesh[mlp.model_axis] if mlp.model_axis is not None else 1
        local_input, local_hidden = dim // m, hidden // i
        shapes = (
            (1, 1, rows, local_input),
            (1, 1, local_input, local_hidden),
            (1, 1, local_hidden, local_input),
        )
        cost = mlp_grid_cost(
            *shapes,
            policy.mlp_core_grid,
            input_dtype_bytes=tile_bytes("bfloat16") / 1024,
            projection_dtype_bytes=tile_bytes("bfloat8_b") / 1024,
            product_dtype_bytes=tile_bytes("bfloat8_b") / 1024,
            gate_block_w=policy.mlp_gate_block_w,
            down_block_w=policy.mlp_down_block_w,
            out_subblock_w=policy.mlp_out_subblock_w,
        )
        add("mlp", cost)

    if policy.attention_layout == "width_sharded":
        i = mesh[attention.intermediate_axis] if attention.intermediate_axis is not None else 1
        m = mesh[attention.model_axis] if attention.model_axis is not None else 1
        heads = identity["n_heads"] // i
        kv_heads = identity["n_kv_heads"] // i
        local_dim = dim // m
        qkv_width = (heads + 2 * kv_heads) * identity["head_dim"]
        qkv_sharded = policy.attention_qkv_memory == "attention"
        cost = attention_grid_cost(
            (1, 1, 32, local_dim),
            (1, 1, local_dim, qkv_width),
            (1, 1, heads * identity["head_dim"], local_dim),
            policy.attention_core_grid,
            input_dtype_bytes=tile_bytes("bfloat16") / 1024,
            projection_dtype_bytes=tile_bytes("bfloat16") / 1024,
            qkv_block_w=policy.attention_qkv_block_w,
            output_block_w=policy.attention_output_block_w,
            out_subblock_w=policy.attention_out_subblock_w,
            qkv_sharded=qkv_sharded,
        )
        add("attention", cost)

    return seconds, reference, details


def coefficients_for(model, mesh):
    """Load only a held-out-validated, exact-source local cost profile.

    With no profile configured, return the existing profile-free byte-model
    defaults. A fitted kernel term is never silently extrapolated to a model,
    topology, runtime binary, or execution-source snapshot outside its
    declared validation domain.
    """
    path = os.environ.get("AUTO_SHARD_LOCAL_COST_PROFILE")
    if not path:
        return dict(DEFAULT_COST_COEFFICIENTS)
    data = json.loads(Path(path).read_text())
    if data.get("schema") != "local_placement_cost_v1" or data.get("validated") is not True:
        raise ValueError("Local cost profile is not a validated local_placement_cost_v1 profile")
    identity = data.get("identity", {})
    requested_mesh = list(mesh)
    model = canonical_model_name(model)
    if model not in identity.get("models", ()) or requested_mesh not in identity.get("mesh_shapes", ()):
        raise ValueError("Local cost profile does not cover this model and mesh")
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if identity.get("local_model_source_sha256") != source_sha:
        raise ValueError("Local cost profile was fitted against a different local estimator source")
    if identity.get("execution_sources") != block_execution.execution_sources():
        raise ValueError("Local cost profile execution source identity does not match this checkout")
    from .mlp_execution import runtime_identity

    runtime_sha, arch = runtime_identity()
    if identity.get("runtime_sha256") != runtime_sha or identity.get("arch") != arch:
        raise ValueError("Local cost profile runtime identity does not match")
    coefficients = _cost_coefficients(data.get("coefficients"))
    return coefficients


_INTERLEAVED_NON_DRAM = frozenset(
    {
        f"r_{residual}__a_{attn}__m_{ff}"
        for residual in ("dram", "l1")
        for attn in ("dram", "l1")
        for ff in ("dram", "l1")
    }
    - {"r_dram__a_dram__m_dram"}
)
_QWEN3_MISTRAL_2X2 = frozenset({
    "r_dram__a_dram__m_l1",
    "r_dram__a_l1__m_dram",
    "r_l1__a_dram__m_dram",
    "r_l1__a_dram__m_l1",
    "r_l1__a_l1__m_l1",
})
_QWEN3_MISTRAL_1X4 = frozenset({
    "r_dram__a_l1__m_dram",
    "r_dram__a_wo_w4__m_dram",
    "r_dram__a_wo_w8__m_dram",
})

# First-sweep strict-admission allow-list for the paper models.  These are the
# ordinary interleaved residency choices that passed execution, placement,
# eager/trace, and the unchanged DRAM-relative gate in every tested mesh cell
# for that model.  Width-sharded and quality-tolerant candidates stay out of
# this profile-free production path until their exact candidate/mesh evidence
# is promoted separately.
_PAPER_STANDARD = {
    "Llama-3.1-8B": frozenset({
        "r_dram__a_l1__m_dram", "r_dram__a_l1__m_l1",
        "r_l1__a_dram__m_dram", "r_l1__a_dram__m_l1",
        "r_l1__a_l1__m_dram", "r_l1__a_l1__m_l1",
    }),
    "Llama-3.2-1B": frozenset({
        "r_dram__a_dram__m_l1", "r_dram__a_l1__m_dram",
        "r_dram__a_l1__m_l1", "r_l1__a_dram__m_dram",
        "r_l1__a_dram__m_l1", "r_l1__a_l1__m_dram",
        "r_l1__a_l1__m_l1",
    }),
    "Qwen2.5-7B": frozenset({
        "r_dram__a_dram__m_l1", "r_dram__a_l1__m_dram",
        "r_dram__a_l1__m_l1", "r_l1__a_dram__m_dram",
        "r_l1__a_dram__m_l1", "r_l1__a_l1__m_dram",
        "r_l1__a_l1__m_l1",
    }),
    "Phi-3.5-mini-instruct": frozenset({
        "r_dram__a_dram__m_l1", "r_dram__a_l1__m_dram",
        "r_dram__a_l1__m_l1", "r_l1__a_dram__m_dram",
        "r_l1__a_dram__m_l1", "r_l1__a_l1__m_dram",
        "r_l1__a_l1__m_l1",
    }),
    # Gemma's Auto-Shard decoder has a separate dispatch path, but its
    # paper-matched 1x4 interleaved residency matrix passed the same strict
    # execution/placement/eager-trace gates.  Keep this exact identity
    # available to automatic selection; the 2x2 paper pair is handled below
    # because it uses a different weight-axis pair.
    "Gemma-3-27B": frozenset({
        "r_dram__a_dram__m_dram", "r_dram__a_dram__m_l1",
        "r_dram__a_l1__m_dram", "r_dram__a_l1__m_l1",
        "r_l1__a_dram__m_dram", "r_l1__a_dram__m_l1",
        "r_l1__a_l1__m_dram", "r_l1__a_l1__m_l1",
    }),
}


def _placement_pair(placement):
    if placement is None:
        return None
    return (placement.intermediate_axis, placement.model_axis)


def _supported_names_base(model, mesh, attention, mlp):
    """Return candidates admitted for this exact model, mesh, and weight pair.

    Every candidate outside this admitted set remains excluded from automatic
    selection until it passes its hardware numerical, layout, and trace gates.
    """
    model = canonical_model_name(model)
    mesh_shape = tuple(mesh) if mesh is not None else None
    attn = _placement_pair(attention)
    ff = _placement_pair(mlp)
    if model in _PAPER_STANDARD:
        # The matrix has exact evidence for N150, N150x4, and N300x1x4.  Keep
        # the weight placement key explicit; a candidate admitted for one
        # TP/DP placement must not be inferred for another.
        if mesh_shape in ((1, 1), (1, 4), (2, 2)):
            if model == "Gemma-3-27B" and mesh_shape != (1, 4):
                return frozenset()
            expected = (None, None) if mesh_shape == (1, 1) else (1, None)
            if attn == expected and ff == expected:
                names = _PAPER_STANDARD[model]
                if (
                    model == "Qwen2.5-7B"
                    and os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") == "1"
                ):
                    # This candidate executed in the Qwen cells but retained
                    # a strict DRAM-relative miss. Keep it opt-in only.
                    names = names | {"r_dram__a_l1_qkv_l1__m_dram"}
                return names
        return frozenset()
    if model == "Qwen2.5-1.5B":
        if mesh_shape == (1, 4) and attn == (None, 1) and ff in ((1, None), (None, 1)):
            return _INTERLEAVED_NON_DRAM | {"r_dram__a_l1_qkv_l1__m_dram"}
        if mesh_shape == (2, 2):
            if attn == (1, None) and ff == (1, None):
                return _INTERLEAVED_NON_DRAM
            if attn == (0, None) and ff == (0, None):
                return frozenset({"r_dram__a_l1__m_dram", "r_dram__a_l1_qkv_l1__m_dram"})
        if mesh_shape == (1, 1) and attn == (None, None) and ff == (None, None):
            return frozenset({
                "r_dram__a_dram__m_l1",
                "r_dram__a_l1__m_dram",
                "r_l1__a_dram__m_dram",
                "r_l1__a_dram__m_l1",
                "r_dram__a_l1_qkv_l1__m_dram",
            })
        return frozenset()
    if model == "Qwen2.5-7B":
        if mesh_shape == (1, 4) and attn == (1, None) and ff == (1, None):
            return frozenset({
                "r_dram__a_dram__m_l1",
                "r_dram__a_l1__m_dram",
                "r_dram__a_l1__m_l1",
                "r_l1__a_dram__m_dram",
                "r_l1__a_dram__m_l1",
                "r_dram__a_dram__m_sharded_4_b2",
                "r_dram__a_l1__m_sharded_4_b2",
                "r_dram__a_l1_qkv_l1__m_dram",
            })
        if mesh_shape == (2, 2):
            if attn == (1, None) and ff == (1, None):
                return _INTERLEAVED_NON_DRAM | {"r_dram__a_dram__m_sharded_4_b2"}
            if attn == (0, None) and ff == (1, 0):
                return frozenset({"r_dram__a_l1__m_dram", "r_dram__a_l1_qkv_l1__m_dram"})
        if mesh_shape == (1, 1) and attn == (None, None) and ff == (None, None):
            return frozenset({
                "r_dram__a_dram__m_l1",
                "r_l1__a_dram__m_dram",
                "r_l1__a_dram__m_l1",
            })
        return frozenset()
    if model in ("Qwen3-8B", "Mistral-7B", "Mistral-7B-Instruct-v0.3"):
        if mesh_shape == (1, 4) and attn == (1, None) and ff == (1, None):
            return _QWEN3_MISTRAL_1X4
        if mesh_shape == (2, 2) and attn == (1, None) and ff == (1, None):
            return _QWEN3_MISTRAL_2X2
        return frozenset()
    if model in ("Llama-3.2-1B", "Llama-3.1-8B"):
        if mesh_shape == (2, 2) and attn == (1, None) and ff == (1, None):
            names = {
                "r_dram__a_dram__m_l1",
                "r_l1__a_dram__m_dram",
                "r_l1__a_dram__m_l1",
                "r_l1__a_l1__m_l1",
            }
            if model == "Llama-3.2-1B":
                names.add("r_dram__a_l1__m_dram")
            return frozenset(names)
        return frozenset()
    return frozenset()


# ``dram`` is interleaved DRAM, ``l1`` is interleaved L1, and ``auto`` is the
# shape-driven L1 core-sharded policy.  Keep the full Cartesian role set in the
# selector so a feasible mixed plan is not silently discarded before runtime
# geometry checks.
_SHAPE_DRIVEN_NAMES = frozenset(
    f"r_{residual}__a_{attention}__m_{mlp}"
    for residual in ("dram", "l1", "auto")
    for attention in ("dram", "l1", "auto")
    for mlp in ("dram", "l1", "auto")
    if "auto" in (residual, attention, mlp)
)
_DIRECT_QKV_NAME = "r_dram__a_l1_qkv_l1__m_dram"
_SHAPE_DRIVEN_QKV_NAME = "r_dram__a_auto_qkv_l1__m_dram"
_DIRECT_QKV_NAMES = frozenset({_DIRECT_QKV_NAME, _SHAPE_DRIVEN_QKV_NAME})


def supported_names(model, mesh, attention, mlp, *, include_shape_driven=False):
    """Return exact-admission names, optionally adding shape-driven plans.

    Shape-driven candidates are profile-free and remain opt-in for the joint
    selector.  They are added only when the underlying model/mesh/weight pair
    already has local-placement scope; no new model-specific admission is
    inferred by this flag.
    """
    names = _supported_names_base(model, mesh, attention, mlp)
    # Shape-driven candidates are structural plans, not model-specific
    # admissions. Once explicitly enabled, retain them for any named decoder
    # with a valid mesh/weight-placement identity; rejection() performs the
    # dimension, tile, and L1 checks. Historical strict-admission names remain
    # unchanged.
    shape_identity = (
        isinstance(model, str) and bool(model)
        and isinstance(mesh, (tuple, list)) and len(mesh) == 2
        and all(isinstance(value, int) and value > 0 for value in mesh)
        and attention is not None and mlp is not None
    )
    if include_shape_driven and shape_identity:
        # Structural search is an explicit capability opt-in.  Include the
        # seven non-baseline interleaved combinations as well as every
        # shape-driven combination, yielding the complete 3^3 product when
        # the analytical DRAM baseline is added by joint_selection.
        names = names | _INTERLEAVED_NON_DRAM | _SHAPE_DRIVEN_NAMES
        # The Gemma paper 2x2 weight pair has no historical interleaved
        # admission entry, but its ordinary DRAM/L1 policies are structural
        # candidates and must reach rejection() for shape/capacity checking.
        # Keep this scoped to the exact paper pair; it does not promote a
        # numerical result or alter strict admission for other pairs.
        if (
            canonical_model_name(model) == "Gemma-3-27B"
            and tuple(mesh) == (2, 2)
            and _placement_pair(attention) == (0, 1)
            and _placement_pair(mlp) == (1, 0)
        ):
            names = names | _INTERLEAVED_NON_DRAM
        # Direct-L1 QKV uses a different projection kernel and therefore keeps
        # the explicit quality-tolerance opt-in.  Its availability is still a
        # structural candidate, not an allowlist entry for one model family;
        # rejection() decides whether the actual dimensions and L1 envelope
        # can support it.
        if os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") == "1":
            names = names | _DIRECT_QKV_NAMES
    return names


def estimate_cost_terms(
    candidate,
    dim,
    layers,
    decode_steps,
    qkv_size=None,
    *,
    attention=None,
    mlp=None,
    mesh=None,
    coefficients=None,
    bandwidth=None,
    local_bandwidth=None,
    identity=None,
):
    """Decompose candidate-minus-DRAM costs into transfer and kernel terms.

    The cross-chip analytical baseline already contains model computation and
    collectives. These terms account only for changes introduced by local
    placement. Kernel and launch coefficients remain zero until fitted from a
    source-matched hardware study.
    """
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (layers, decode_steps)):
        raise ValueError("layers and decode_steps must be nonnegative integers")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError("dim must be a positive integer")
    coeff = _cost_coefficients(coefficients, bandwidth, local_bandwidth)
    policy = candidate.policy
    states = (policy.residual, policy.attention, policy.mlp, policy.residual)
    local_dims = [dim, dim, dim]
    if mesh is not None and attention is not None and mlp is not None:
        attn_model = mesh[attention.model_axis] if attention.model_axis is not None else 1
        mlp_model = mesh[mlp.model_axis] if mlp.model_axis is not None else 1
        if dim % attn_model or dim % mlp_model:
            raise ValueError("Cross-chip model-axis partition does not divide activation width")
        local_dims[1] = dim // attn_model
        local_dims[2] = dim // mlp_model
    role_bytes = [32 * width * BYTES for width in (*local_dims, local_dims[0])]
    saved = 2 * sum(role_bytes[index] for index, state in enumerate(states[:3]) if state == "l1")
    crossing_bytes = sum(
        max(role_bytes[index], role_bytes[index + 1])
        for index, (left, right) in enumerate(zip(states, states[1:]))
        if left != right
    )
    # S layout redistribution is estimated by the shared width-shard model
    # below; do not charge its conversion bytes a second time here.
    timed_layer_steps = layers * decode_steps
    dram_bytes_delta = (crossing_bytes - saved) * timed_layer_steps
    # D and I use TTNN's default interleaved compute mapping.  There is no
    # extra layout redistribution term for these policies; S conversion and
    # routed traffic are represented by _width_shard_costs below.
    local_layout_bytes = 0
    local_l1_bytes = 2 * sum(
        role_bytes[index]
        for index, role in enumerate(("residual", "attention", "mlp"))
        if states[index] == "l1" and getattr(policy, f"{role}_layout") != "width_sharded"
    )
    qkv_flops = 0
    if policy.attention == "l1" and policy.attention_qkv_memory in ("dram", "attention"):
        if qkv_size is None or type(qkv_size) is not int or qkv_size <= 0:
            raise ValueError("QKV traffic estimate requires the padded projection width")
        i_shards = (
            mesh[attention.intermediate_axis]
            if attention is not None and mesh is not None and attention.intermediate_axis is not None
            else 1
        )
        if qkv_size % i_shards:
            raise ValueError("Cross-chip intermediate partition does not divide local QKV width")
        local_qkv_size = qkv_size // i_shards
        # Width-sharded projection costs include QKV input/output and weight
        # traffic directly, so do not charge staging a second time here.
        if policy.attention_layout != "width_sharded":
            qkv_staging_bytes = 2 * 32 * (local_dims[1] + local_qkv_size) * BYTES
            dram_bytes_delta += qkv_staging_bytes * timed_layer_steps * (
                1 if policy.attention_qkv_memory == "dram" else -1
            )
            if policy.attention_qkv_memory == "attention":
                local_l1_bytes += qkv_staging_bytes
        if policy.attention_qkv_memory == "attention" and policy.attention_layout != "width_sharded":
            qkv_flops = 2 * 32 * local_dims[1] * local_qkv_size * timed_layer_steps

    attention_kernel_seconds = (
        coeff["attention_l1_kernel_seconds_per_layer_step"] * timed_layer_steps
        if policy.attention == "l1" else 0.0
    )
    direct_qkv_kernel_seconds = coeff["direct_qkv_kernel_seconds_per_flop"] * qkv_flops
    launch_sync_seconds = timed_layer_steps * (
        coeff["attention_l1_launch_sync_seconds_per_layer_step"]
        if policy.attention == "l1" else 0.0
    )
    if policy.attention == "l1" and policy.attention_qkv_memory == "attention":
        launch_sync_seconds += (
            coeff["direct_qkv_launch_sync_seconds_per_layer_step"] * timed_layer_steps
        )

    # Keep geometry as explicit features rather than baking a largest-grid
    # preference into feasibility.  ``auto`` is unresolved before device
    # construction and is represented conservatively as one active core.
    def core_count(value):
        return math.prod(value) if isinstance(value, tuple) else 1

    active_core_count = max(
        core_count(getattr(policy, f"{role}_core_grid"))
        for role in ("residual", "mlp", "attention")
        if getattr(policy, f"{role}") == "l1"
    ) if any(getattr(policy, role) == "l1" for role in ("residual", "mlp", "attention")) else 0
    program_geometry_units = sum(
        int(getattr(policy, field, 1))
        for field in (
            "mlp_gate_block_w", "mlp_down_block_w", "mlp_out_subblock_w",
            "attention_qkv_block_w", "attention_output_block_w", "attention_out_subblock_w",
        )
    )
    geometry_seconds = timed_layer_steps * (
        coeff["active_core_seconds_per_core_layer_step"] * active_core_count
        + coeff["program_geometry_seconds_per_unit"] * program_geometry_units
    )

    width_shard_seconds = width_shard_reference_seconds = 0.0
    if identity is not None and any(
        getattr(policy, f"{role}_layout") == "width_sharded"
        for role in ("residual", "attention", "mlp")
    ):
        if attention is None or mlp is None:
            raise ValueError("Shape-driven width-sharded correction requires both weight placements")
        resolved = resolve_shape_driven_candidate(candidate, identity, attention, mlp)
        if resolved.policy != policy:
            raise ValueError("Joint S cost requires an explicitly resolved grid and program")
        width_shard_seconds, width_shard_reference_seconds, _ = _width_shard_costs(
            resolved, identity, attention, mlp
        )
    width_shard_delta_seconds = (
        width_shard_seconds - width_shard_reference_seconds
    ) * timed_layer_steps

    return LocalCostTerms(
        dram_bytes_delta=dram_bytes_delta,
        local_layout_bytes=local_layout_bytes,
        local_l1_bytes=local_l1_bytes * timed_layer_steps,
        qkv_flops=qkv_flops,
        dram_transfer_seconds=dram_bytes_delta / coeff["dram_bytes_per_second"],
        local_transfer_seconds=(local_layout_bytes + local_l1_bytes * timed_layer_steps) / coeff["local_bytes_per_second"],
        attention_kernel_seconds=attention_kernel_seconds,
        direct_qkv_kernel_seconds=direct_qkv_kernel_seconds,
        launch_sync_seconds=launch_sync_seconds,
        active_core_count=active_core_count,
        program_geometry_units=program_geometry_units,
        geometry_seconds=geometry_seconds,
        width_shard_seconds=width_shard_seconds * timed_layer_steps,
        width_shard_reference_seconds=width_shard_reference_seconds * timed_layer_steps,
        width_shard_delta_seconds=width_shard_delta_seconds,
    )


def execution_geometry(candidate):
    """Return the complete local geometry carried by a candidate policy.

    This metadata is intentionally separate from the latency correction: all
    legal grids and matmul tuples remain enumerable for later measurement or
    ranking, while the current analytical model can continue using its
    profile-free traffic estimate.
    """
    policy = candidate.policy

    def encode(value):
        if value is None or value == "auto":
            return value
        return list(value) if isinstance(value, tuple) else value

    return {
        "residual_layout": policy.residual_layout,
        "residual_core_grid": encode(policy.residual_core_grid),
        "mlp_layout": policy.mlp_layout,
        "mlp_core_grid": encode(policy.mlp_core_grid),
        "mlp_gate_block_w": policy.mlp_gate_block_w,
        "mlp_down_block_w": policy.mlp_down_block_w,
        "mlp_out_subblock_w": policy.mlp_out_subblock_w,
        "attention_layout": policy.attention_layout,
        "attention_core_grid": encode(policy.attention_core_grid),
        "attention_qkv_block_w": policy.attention_qkv_block_w,
        "attention_output_block_w": policy.attention_output_block_w,
        "attention_out_subblock_w": policy.attention_out_subblock_w,
        "attention_qkv_memory": policy.attention_qkv_memory,
    }


def estimate_delta_seconds(
    candidate,
    dim,
    layers,
    decode_steps,
    qkv_size=None,
    bandwidth=None,
    *,
    attention=None,
    mlp=None,
    mesh=None,
    coefficients=None,
    local_bandwidth=None,
    identity=None,
):
    """Return the decomposed local correction as one signed latency delta."""
    return estimate_cost_terms(
        candidate, dim, layers, decode_steps, qkv_size,
        attention=attention, mlp=mlp, mesh=mesh,
        coefficients=coefficients, bandwidth=bandwidth, local_bandwidth=local_bandwidth,
        identity=identity,
    ).total_seconds


def shape_driven_enabled():
    """Whether profile-free shape-driven plans are exposed to automatic search.

    The explicit flag remains useful for the standalone local selector.  The
    joint selector is itself an explicit opt-in, so requiring a second flag
    there made the advertised joint search silently omit the shape-driven
    capability.  Keep legacy independent selection unchanged while making the
    joint path self-contained.
    """
    return (
        os.environ.get("AUTO_SHARD_INCLUDE_SHAPE_DRIVEN") == "1"
        or os.environ.get("AUTO_SHARD_JOINT_SELECTION") == "1"
    )


def candidates(model, mesh, attention, mlp, *, include_shape_driven=None):
    if include_shape_driven is None:
        include_shape_driven = shape_driven_enabled()
    names = supported_names(model, mesh, attention, mlp, include_shape_driven=include_shape_driven)
    if os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") != "1":
        names -= _DIRECT_QKV_NAMES
    registry = block_execution.registry(include_shape_driven=include_shape_driven)
    return tuple(registry[name] for name in sorted(names))


def preopen_identity(host_args, mesh, hidden):
    """Conservative geometry for Wormhole before any mesh device is opened."""
    return dict(
        dim=host_args.dim, hidden=hidden,
        n_heads=host_args.n_heads, n_kv_heads=host_args.n_kv_heads,
        head_dim=host_args.head_dim, mesh=list(mesh),
        worker_grid=list(PREOPEN_WORKER_GRID), l1_capacity=PREOPEN_L1_BYTES,
        norm_per_module_residual=bool(getattr(host_args, "rms_norm_add_unit_offset", False)),
    )


def rejection(candidate, identity, attention, mlp):
    """Apply the same core/shape bounds to host ranking and pinned execution."""
    reason = candidate.rejection_for_identity(identity)
    if reason:
        return reason
    reason = candidate.rejection_for_weight_placement(identity, asdict(mlp))
    if reason:
        return reason
    policy = candidate.policy
    from .sharding import AttentionShapes, MLPShapes, is_correct, is_legal, mlp_is_legal

    mesh = tuple(identity["mesh"])
    attention_shapes = AttentionShapes(
        identity["n_heads"], identity["n_kv_heads"], identity["head_dim"],
        identity["dim"],
        (identity["n_heads"] + 2 * identity["n_kv_heads"]) * identity["head_dim"],
    )
    if not is_legal(attention, attention_shapes, mesh):
        return "Attention weight sharding is incompatible with model dimensions on this mesh"
    if not is_correct(attention, mesh):
        return "Attention weight sharding is incompatible with the KV-cache path"
    mlp_shapes = MLPShapes(identity["dim"], identity["hidden"])
    if not mlp_is_legal(mlp, mlp_shapes, mesh):
        return "MLP weight sharding is incompatible with model dimensions on this mesh"
    rows = max(32, ((int(identity.get("batch", 1)) + 31) // 32) * 32)
    res_grid = policy.residual_core_grid
    if policy.residual_layout == "width_sharded" and res_grid and res_grid != "auto":
        res_width = _local_residual_in_width(identity, attention, mlp)
        try:
            shard_geometry((1, 1, rows, res_width), policy.residual_layout, res_grid)
        except ValueError as error:
            return str(error)
    mesh = identity["mesh"]
    i = mesh[attention.intermediate_axis] if attention.intermediate_axis is not None else 1
    m = mesh[attention.model_axis] if attention.model_axis is not None else 1
    heads, kv, dim = identity["n_heads"], identity["n_kv_heads"], identity["dim"]
    if heads % i or kv % i or dim % m:
        return "Attention weight placement does not divide local heads/dimension"
    heads //= i
    kv //= i
    input_width = dim // m
    qkv_width = (heads + 2 * kv) * identity["head_dim"]
    grid = policy.attention_core_grid
    if grid:
        try:
            if grid == "auto":
                plan = select_attention_plan(
                    (1, 1, rows, input_width), (1, 1, input_width, qkv_width),
                    (1, 1, heads * identity["head_dim"], input_width),
                    hardware_grid=tuple(identity["worker_grid"]),
                    input_dtype="bfloat16", projection_dtype="bfloat16",
                    num_heads=heads, num_kv_heads=kv, head_dim=identity["head_dim"],
                    budget=policy.attention_l1_tensor_budget_bytes,
                    capacity=identity["l1_capacity"],
                    qkv_sharded=policy.attention_qkv_memory == "attention",
                )
            else:
                plan = plan_attention(
                    (1, 1, rows, input_width), (1, 1, input_width, qkv_width),
                    (1, 1, heads * identity["head_dim"], input_width), grid,
                    "bfloat16", "bfloat16", heads, kv, identity["head_dim"],
                    policy.attention_l1_tensor_budget_bytes,
                    policy.attention_qkv_block_w, policy.attention_output_block_w,
                    policy.attention_out_subblock_w,
                )
        except AttentionLayoutError as error:
            return str(error)
        if plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes > identity["l1_capacity"]:
            return "Attention envelope plus workspace exceeds worker L1"

    mlp_grid = policy.mlp_core_grid
    if mlp_grid:
        intermediate = mesh[mlp.intermediate_axis] if mlp.intermediate_axis is not None else 1
        model_shards = mesh[mlp.model_axis] if mlp.model_axis is not None else 1
        local_input = identity["dim"] // model_shards
        local_hidden = identity["hidden"] // intermediate
        row_reduce = _mlp_row_reduce_factor(mlp, tuple(mesh))
        shapes = (
            (1, 1, rows, local_input),
            (1, 1, local_input, local_hidden),
            (1, 1, local_hidden, local_input),
        )
        try:
            if mlp_grid == "auto":
                mlp_plan = select_mlp_plan(
                    *shapes, hardware_grid=tuple(identity["worker_grid"]),
                    input_dtype="bfloat16", projection_dtype="bfloat8_b",
                    product_dtype="bfloat8_b", budget=policy.mlp_l1_tensor_budget_bytes,
                    capacity=identity["l1_capacity"], row_reduce_factor=row_reduce,
                )
            else:
                mlp_plan = plan_mlp(
                    *shapes, mlp_grid, "bfloat16", "bfloat8_b", "bfloat8_b",
                    policy.mlp_l1_tensor_budget_bytes, row_reduce_factor=row_reduce,
                    gate_block_w=policy.mlp_gate_block_w,
                    down_block_w=policy.mlp_down_block_w,
                    out_subblock_w=policy.mlp_out_subblock_w,
                )
        except MLPLayoutError as error:
            return str(error)
        if mlp_plan.tensor_peak_bytes_per_core + mlp_plan.workspace_reserve_bytes > identity["l1_capacity"]:
            return "MLP envelope plus workspace exceeds worker L1"
    return None


def validate_pinned(args, mesh, plan, identity):
    """Recheck a profile-free choice after opening devices, without reranking."""
    if identity["arch"] != "wormhole_b0":
        raise ValueError("Analytical local placement is supported only on Wormhole B0")
    page_ok = (
        (identity["max_seq_len"], identity["page_size"], identity["pages"]) in ((1024, 64, 16), (4096, 64, 64))
        if identity["batch"] == 1
        else (identity["max_seq_len"] in (1024, 4096) and identity["page_size"] == 64 and identity["pages"] >= 16)
    )
    if (
        plan.mesh.max_split != 1 or identity["batch"] < 1
        or not page_ok
        or not identity["host_sampling"]
        or not identity["trace"] or identity["backend"] != "reference"
        or identity["use_hf_rope"]
        or (not identity["use_qk_fused"]
            and not block_execution.supports_nonfused_local_attention(identity.get("model")))
    ):
        raise ValueError("Analytical local placement is outside the validated execution scope")
    block_execution.timed_histories(args.auto_shard_workload)
    # A complete plan is itself evidence that the joint selector was active;
    # this covers the default AUTO-mesh path where no environment flag is
    # needed to enter joint selection.
    include_shape_driven = shape_driven_enabled() or getattr(args, "auto_shard_joint_plan", None) is not None
    names = supported_names(
        args.base_model_name, mesh.shape, plan.attention, plan.mlp,
        include_shape_driven=include_shape_driven,
    )
    # Shape-driven candidates are structural and intentionally profile-free;
    # do not turn a checkpoint-name spelling difference into a numerical
    # admission failure after the complete plan has already been selected.
    gemma_paper_structural = (
        canonical_model_name(args.base_model_name) == "Gemma-3-27B"
        and tuple(mesh.shape) == (2, 2)
        and _placement_pair(plan.attention) == (0, 1)
        and _placement_pair(plan.mlp) == (1, 0)
        and plan.local.name in _INTERLEAVED_NON_DRAM
    )
    # In joint/profile-free mode, all ordinary DRAM/L1 interleaved tuples and
    # shape-driven tuples are structural candidates.  Exact admission lists
    # are still useful for measured profile lookup, but must not prevent a
    # legal local plan from executing with a new weight-sharding pair.  The
    # separate direct-L1-QKV quality opt-in below remains enforced.
    profile_free_structural = include_shape_driven and (
        plan.local.name in _INTERLEAVED_NON_DRAM or plan.local.name in _SHAPE_DRIVEN_NAMES
    )
    if plan.local.name not in names and not (profile_free_structural or gemma_paper_structural):
        raise ValueError("Analytical local candidate lacks numerical admission for this model/weight pair")
    if (
        plan.local.name == "r_dram__a_l1_qkv_l1__m_dram"
        and os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") != "1"
    ):
        raise ValueError("Direct-L1 QKV requires explicit quality opt-in")
    candidate = block_execution.registry(
        include_shape_driven=include_shape_driven
    )[plan.local.name]
    resolved = resolve_shape_driven_candidate(candidate, identity, plan.attention, plan.mlp)
    if resolved.policy != plan.local.policy:
        raise ValueError("Pinned analytical local policy differs from its shape-derived mapping")
    candidate = resolved
    reason = rejection(candidate, identity, plan.attention, plan.mlp)
    if reason:
        raise ValueError(f"Pinned analytical local placement is infeasible: {reason}")


def local_cost_model_mode():
    """Select the active local analytical model: 'unified' (default), 'calibrated_di', or 'legacy'."""
    mode = os.environ.get("AUTO_SHARD_LOCAL_COST_MODEL", "unified").strip().lower()
    if mode not in ("unified", "op_level", "calibrated_di", "legacy"):
        raise ValueError(
            f"Unknown AUTO_SHARD_LOCAL_COST_MODEL {mode!r}; "
            "expected 'unified', 'calibrated_di', or 'legacy'"
        )
    return "unified" if mode == "op_level" else mode


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _ceil_tiles(width, tile=32):
    return ((width + tile - 1) // tile) * tile


def _output_axis_for(placement, mesh_shape):
    if placement is None:
        return None
    if placement.model_axis is not None and mesh_shape[placement.model_axis] > 1:
        return placement.model_axis
    if 1 in mesh_shape and placement.intermediate_axis is not None and mesh_shape[placement.intermediate_axis] > 1:
        return placement.intermediate_axis
    return None


def _hidden_shard_axis_for(mesh_shape):
    for axis in reversed(range(len(mesh_shape))):
        if mesh_shape[axis] > 1:
            return axis
    return None


def _mlp_row_reduce_factor(mlp, mesh_shape):
    """Return TTNN row-collective shard factor applied after MLP w2."""
    if mlp is None or mlp.intermediate_axis is None or 1 not in mesh_shape:
        return 1
    return mesh_shape[mlp.intermediate_axis]


def _residual_fuse_and_fracture(mesh_shape, attention, mlp, norm_per_module_residual=False):
    """Return ``(fuse_axis, stack_fractured)`` matching ``local_operation_shapes``."""
    fuse_axis = None
    if not norm_per_module_residual and attention is not None and mlp is not None and attention == mlp:
        out_a = _output_axis_for(attention, mesh_shape)
        out_m = _output_axis_for(mlp, mesh_shape)
        if out_a is not None and out_a == mlp.model_axis and out_a == out_m:
            fuse_axis = out_a
    stack_fractured = fuse_axis is not None and fuse_axis == _hidden_shard_axis_for(mesh_shape)
    return fuse_axis, stack_fractured


def _local_residual_in_width(identity, attention, mlp):
    """Return exact per-chip padded residual input width for shard selection."""
    mesh = tuple(identity["mesh"])
    dim = identity["dim"]
    fuse_axis, stack_fractured = _residual_fuse_and_fracture(
        mesh,
        attention,
        mlp,
        norm_per_module_residual=bool(identity.get("norm_per_module_residual", False)),
    )
    return _ceil_tiles(dim // mesh[fuse_axis]) if stack_fractured else _ceil_tiles(dim)


@dataclass(frozen=True)
class LocalOperationShapes:
    """Actual per-chip padded operation shapes derived from one inter-chip plan."""

    layers: int
    decode_steps: int
    batch: int
    mesh_shape: tuple[int, int]
    global_dim: int
    residual_in_width: int
    residual_mid_width: int
    attention_in_width: int
    attention_head_width: int
    attention_qkv_width: int
    attention_dense_width: int
    attention_out_width: int
    mlp_in_width: int
    mlp_hidden_width: int
    mlp_dense_width: int
    mlp_out_width: int
    attn_splits: tuple[int, int] = (1, 1)
    mlp_splits: tuple[int, int] = (1, 1)
    residual_fused: bool = False
    stack_fractured: bool = False
    attn_requires_gather: bool = False
    mlp_requires_gather: bool = False
    norm_per_module_residual: bool = False

    @property
    def row_tiles(self):
        return _ceil_tiles(self.batch)


@dataclass(frozen=True)
class TensorDtypeSpec:
    """Activation bytes-per-element at each decoder role boundary."""

    residual_bytes: float = float(BYTES)
    ccl_bytes: float = 1.0625
    mlp_product_bytes: float = 1.0625
    qkv_bytes: float = 1.0625


@dataclass(frozen=True)
class HardwareResources:
    """Shared device-level hardware parameters (default: unfitted doc/microbenchmark constants)."""

    dram_act_bytes_per_second: float = UNFITTED_DRAM_ACT_BYTES_PER_SECOND
    l1_noc_bytes_per_second: float = UNFITTED_L1_NOC_BYTES_PER_SECOND
    dispatch_seconds: float = UNFITTED_DISPATCH_SECONDS
    ccl_dram_bytes_per_second: float | None = None
    direct_qkv_seconds_per_chip_flop: float = DIRECT_QKV_SECONDS_PER_CHIP_FLOP
    worker_grid: tuple[int, int] = PREOPEN_WORKER_GRID
    l1_capacity_bytes: int = PREOPEN_L1_BYTES

    @classmethod
    def calibrated(cls):
        """Return the separately retained 2-param D/I-calibrated hardware baseline."""
        return cls(
            dram_act_bytes_per_second=CALIBRATED_DRAM_ACT_BYTES_PER_SECOND,
            l1_noc_bytes_per_second=CALIBRATED_L1_NOC_BYTES_PER_SECOND,
            dispatch_seconds=CALIBRATED_DISPATCH_SECONDS,
        )


@dataclass(frozen=True)
class ResolvedModuleMapping:
    """Resolved execution plan supplied for S (or left None for D/I TTNN defaults).

    All deltas and conversion counts/bytes are per layer, per decode step, for one chip.
    When ``required_layout_conversions`` and ``conversion_bytes`` are both ``None``,
    conservative default S transition costs are retained; supplying either (including ``0``)
    supersedes default S transitions for that role.
    """

    storage_grid: tuple[int, int] | None = None
    compute_grid: tuple[int, int] | None = None
    active_cores: int | None = None
    program_config: dict | None = None
    estimated_compute_seconds_delta: float = 0.0
    estimated_noc_seconds_delta: float = 0.0
    required_layout_conversions: int | None = None
    conversion_bytes: float | None = None
    width_shard_seconds: float = 0.0
    width_shard_reference_seconds: float = 0.0


@dataclass(frozen=True)
class ResolvedExecutionMapping:
    """Per-module resolved mappings consumed by estimate_local_cost."""

    residual: ResolvedModuleMapping | None = None
    attention: ResolvedModuleMapping | None = None
    mlp: ResolvedModuleMapping | None = None


def is_role_mapping_resolved(role_map):
    """Return True iff an S module mapping specifies resolved execution geometry."""
    return role_map is not None and (
        role_map.storage_grid is not None
        or role_map.compute_grid is not None
        or role_map.active_cores is not None
        or role_map.program_config is not None
    )


def unresolved_s_roles(placement_policy, resolved_execution_mapping=None):
    """Return role names using width-sharded S without a resolved execution mapping."""
    unresolved = []
    for role in ("residual", "attention", "mlp"):
        needs_s = (
            getattr(placement_policy, f"{role}_layout") != "interleaved"
            or getattr(placement_policy, f"{role}_core_grid") == "auto"
        )
        if not needs_s:
            continue
        role_map = getattr(resolved_execution_mapping, role, None) if resolved_execution_mapping is not None else None
        if not is_role_mapping_resolved(role_map):
            unresolved.append(role)
    return tuple(unresolved)


@dataclass(frozen=True)
class LayoutTransition:
    """Explicit activation memory or shard conversion between operations."""

    src_memory: str
    src_layout: str
    dst_memory: str
    dst_layout: str
    padded_width: int
    bytes_per_element: float
    count: int = 1
    reason: str = ""


@dataclass(frozen=True)
class LocalCostBreakdown:
    """Exact op-level local execution cost and DDD-relative delta breakdown."""

    dram_act_bytes: float
    ccl_dram_bytes: float
    l1_noc_bytes: float
    dispatch_ops: int
    total_seconds: float
    dram_act_bytes_delta: float
    ccl_dram_bytes_delta: float
    l1_noc_bytes_delta: float
    dispatch_ops_delta: int
    dram_act_seconds_delta: float
    ccl_dram_seconds_delta: float
    l1_noc_seconds_delta: float
    dispatch_seconds_delta: float
    s_compute_seconds_delta: float
    s_noc_seconds_delta: float
    direct_qkv_kernel_seconds_delta: float
    total_delta_seconds: float
    width_shard_seconds: float = 0.0
    width_shard_reference_seconds: float = 0.0
    width_shard_delta_seconds: float = 0.0
    unresolved_s_roles: tuple[str, ...] = ()


def local_operation_shapes(
    dim,
    hidden_dim,
    n_heads,
    n_kv_heads,
    head_dim,
    layers,
    decode_steps,
    mesh=(1, 1),
    attention=None,
    mlp=None,
    *,
    batch=1,
    norm_per_module_residual=False,
):
    """Derive exact per-chip padded operation shapes for one cross-chip plan."""
    mesh_shape = (int(mesh[0]), int(mesh[1]))
    is_1d = 1 in mesh_shape
    a_i = mesh_shape[attention.intermediate_axis] if attention is not None and attention.intermediate_axis is not None else 1
    a_m = mesh_shape[attention.model_axis] if attention is not None and attention.model_axis is not None else 1
    m_i = mesh_shape[mlp.intermediate_axis] if mlp is not None and mlp.intermediate_axis is not None else 1
    m_m = mesh_shape[mlp.model_axis] if mlp is not None and mlp.model_axis is not None else 1

    fuse_axis, stack_fractured = _residual_fuse_and_fracture(
        mesh_shape, attention, mlp, norm_per_module_residual=norm_per_module_residual,
    )

    global_dim = _ceil_tiles(dim)
    res_in = _ceil_tiles(dim // mesh_shape[fuse_axis]) if stack_fractured else global_dim
    res_mid = _ceil_tiles(dim // mesh_shape[fuse_axis]) if fuse_axis is not None else global_dim
    attn_in = _ceil_tiles(dim // a_m)
    attn_head = _ceil_tiles((n_heads // a_i) * head_dim)
    attn_qkv = _ceil_tiles(((n_heads // a_i) + 2 * (n_kv_heads // a_i)) * head_dim)
    attn_dense = attn_in
    attn_out = _ceil_tiles(dim // (a_m * a_i)) if (is_1d and a_i > 1) else attn_dense
    mlp_in = _ceil_tiles(dim // m_m)
    mlp_hidden = _ceil_tiles(hidden_dim // m_i)
    mlp_dense = mlp_in
    mlp_out = _ceil_tiles(dim // (m_m * m_i)) if (is_1d and m_i > 1) else mlp_dense

    attn_out_axis = _output_axis_for(attention, mesh_shape)
    mlp_out_axis = _output_axis_for(mlp, mesh_shape)
    attn_requires_gather = bool(
        fuse_axis is None and (attn_out < global_dim or attn_out_axis is not None)
    )
    mlp_requires_gather = bool(
        fuse_axis is None and (mlp_out < global_dim or mlp_out_axis is not None)
    )
    return LocalOperationShapes(
        layers=int(layers),
        decode_steps=int(decode_steps),
        batch=int(batch),
        mesh_shape=mesh_shape,
        global_dim=global_dim,
        residual_in_width=res_in,
        residual_mid_width=res_mid,
        attention_in_width=attn_in,
        attention_head_width=attn_head,
        attention_qkv_width=attn_qkv,
        attention_dense_width=attn_dense,
        attention_out_width=attn_out,
        mlp_in_width=mlp_in,
        mlp_hidden_width=mlp_hidden,
        mlp_dense_width=mlp_dense,
        mlp_out_width=mlp_out,
        attn_splits=(a_i, a_m),
        mlp_splits=(m_i, m_m),
        residual_fused=fuse_axis is not None,
        stack_fractured=stack_fractured,
        attn_requires_gather=attn_requires_gather,
        mlp_requires_gather=mlp_requires_gather,
        norm_per_module_residual=bool(norm_per_module_residual),
    )


def _matmul_op_from_cfg(
    m,
    k,
    n,
    cfg,
    *,
    in0_bpe,
    weight_bpe,
    out_bpe,
    in0_mem,
    out_mem,
    fp32_dest_acc_en,
    rates,
    dram_bw,
    l1_noc_bw,
):
    return matmul_op_cost(
        m,
        k,
        n,
        in0_bpe=in0_bpe,
        weight_bpe=weight_bpe,
        out_bpe=out_bpe,
        in0_mem=in0_mem,
        out_mem=out_mem,
        grid=cfg["grid"],
        active_cores=cfg["active_cores"],
        per_core_m=cfg["per_core_m"],
        per_core_n=cfg["per_core_n"],
        in0_block_w=cfg["in0_block_w"],
        out_subblock_w=cfg["out_subblock_w"],
        mcast_in0=cfg["mcast_in0"],
        is_in0_sharded=cfg["is_in0_sharded"],
        fp32_dest_acc_en=fp32_dest_acc_en,
        rates=rates,
        dram_bytes_per_s=dram_bw,
        l1_noc_bytes_per_s=l1_noc_bw,
    )


def resolved_execution_mapping_for(
    candidate_or_policy,
    local_shapes,
    tensor_dtypes=None,
    hardware_resources=None,
    *,
    rates=WIDTH_SHARD_RATES,
):
    """Bridge resolved S grid/program plans from width_shard_cost into ResolvedExecutionMapping.

    Computes each S module's cost alongside a fair TTNN-default interleaved L1
    reference on identical tensor shapes and hardware resources so ``width_shard_seconds``
    and ``width_shard_reference_seconds`` compare like-for-like execution paths.
    Setting ``conversion_bytes=0.0`` lets routed S layout-redistribution traffic own
    NoC/L1 conversion movement without duplicating flat ``required_layout_transitions_for``
    byte moves, while ``required_layout_conversions`` retains dispatch count accounting.
    """
    policy = getattr(candidate_or_policy, "policy", candidate_or_policy)
    if not any(
        getattr(policy, f"{role}_layout") == "width_sharded"
        for role in ("residual", "attention", "mlp")
    ):
        return None
    if tensor_dtypes is None:
        tensor_dtypes = TensorDtypeSpec()
    if hardware_resources is None:
        hardware_resources = HardwareResources()
    workers = math.prod(hardware_resources.worker_grid)
    wgrid = tuple(hardware_resources.worker_grid)
    rows = local_shapes.row_tiles
    mt = _ceil_div(rows, 32)
    dram_bw = hardware_resources.dram_act_bytes_per_second
    l1_noc_bw = hardware_resources.l1_noc_bytes_per_second
    Db = tensor_dtypes.residual_bytes
    Cb = tensor_dtypes.ccl_bytes
    Pb = tensor_dtypes.mlp_product_bytes
    Qb = tensor_dtypes.qkv_bytes

    def _module_map(cost, ref_total, ref_kernel, *, conversions, program_config=None):
        ref_noc = ref_total - ref_kernel
        s_kernel = max(cost.compute_seconds, cost.dram_seconds, cost.local_l1_seconds)
        s_noc = cost.predicted_seconds - s_kernel
        return ResolvedModuleMapping(
            storage_grid=tuple(cost.storage_grid),
            compute_grid=tuple(cost.compute_grid),
            active_cores=int(cost.active_cores),
            program_config=program_config,
            estimated_compute_seconds_delta=s_kernel - ref_kernel,
            estimated_noc_seconds_delta=s_noc - ref_noc,
            required_layout_conversions=int(conversions),
            conversion_bytes=0.0,
            width_shard_seconds=cost.predicted_seconds,
            width_shard_reference_seconds=ref_total,
        )

    res_map = attn_map = mlp_map = None
    if policy.residual_layout == "width_sharded":
        grid = policy.residual_core_grid
        if grid != "auto" and grid is not None:
            cost = residual_grid_cost(
                (1, 1, rows, local_shapes.residual_in_width),
                grid,
                dtype_bytes=Db,
                rates=rates,
            )
            res_bytes = float(rows * local_shapes.residual_in_width) * Db
            ref_kernel = (6.0 * res_bytes) / (workers * rates.l1_bytes_per_core_s)
            ref_total = ref_kernel + (6.0 * res_bytes) / l1_noc_bw
            res_map = _module_map(cost, ref_total, ref_kernel, conversions=4)

    if policy.attention_layout == "width_sharded":
        grid = policy.attention_core_grid
        if grid != "auto" and grid is not None:
            qkv_sharded = policy.attention_qkv_memory == "attention"
            cost = attention_grid_cost(
                (1, 1, rows, local_shapes.attention_in_width),
                (1, 1, local_shapes.attention_in_width, local_shapes.attention_qkv_width),
                (1, 1, local_shapes.attention_head_width, local_shapes.attention_dense_width),
                grid,
                input_dtype_bytes=Db,
                projection_dtype_bytes=Db,
                qkv_block_w=policy.attention_qkv_block_w,
                output_block_w=policy.attention_output_block_w,
                out_subblock_w=policy.attention_out_subblock_w,
                qkv_sharded=qkv_sharded,
                fp32_dest_acc_en=True,
                rates=rates,
                dram_bytes_per_s=dram_bw,
                l1_noc_bytes_per_s=l1_noc_bw,
            )
            ref_ops = []
            if qkv_sharded:
                qkv_ref_cfg = ttnn_default_matmul_mapping(
                    rows, local_shapes.attention_in_width, local_shapes.attention_qkv_width,
                    "l1", "l1", wgrid, fp32_dest_acc_en=True,
                )
                ref_ops.append(_matmul_op_from_cfg(
                    rows, local_shapes.attention_in_width, local_shapes.attention_qkv_width,
                    qkv_ref_cfg, in0_bpe=Db, weight_bpe=Db, out_bpe=Qb,
                    in0_mem="l1", out_mem="l1", fp32_dest_acc_en=True,
                    rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
                ))
            wo_ref_cfg = ttnn_default_matmul_mapping(
                rows, local_shapes.attention_head_width, local_shapes.attention_dense_width,
                "l1", "l1", wgrid, fp32_dest_acc_en=True,
            )
            ref_ops.append(_matmul_op_from_cfg(
                rows, local_shapes.attention_head_width, local_shapes.attention_dense_width,
                wo_ref_cfg, in0_bpe=Db, weight_bpe=Db, out_bpe=Cb,
                in0_mem="l1", out_mem="l1", fp32_dest_acc_en=True,
                rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
            ))
            ref_total = sum(op["predicted_seconds"] for op in ref_ops)
            ref_kernel = sum(
                max(op["compute_seconds"], op["dram_seconds"], op["local_l1_seconds"])
                for op in ref_ops
            )
            attn_convs = 4 if qkv_sharded else 2
            attn_map = _module_map(
                cost,
                ref_total,
                ref_kernel,
                conversions=attn_convs,
                program_config={
                    "qkv_block_w": policy.attention_qkv_block_w,
                    "output_block_w": policy.attention_output_block_w,
                    "out_subblock_w": policy.attention_out_subblock_w,
                },
            )

    if policy.mlp_layout == "width_sharded":
        grid = policy.mlp_core_grid
        if grid != "auto" and grid is not None:
            m_i, m_m = local_shapes.mlp_splits
            cost = mlp_grid_cost(
                (1, 1, rows, local_shapes.mlp_in_width),
                (1, 1, local_shapes.mlp_in_width, local_shapes.mlp_hidden_width),
                (1, 1, local_shapes.mlp_hidden_width, local_shapes.mlp_dense_width),
                grid,
                input_dtype_bytes=Db,
                projection_dtype_bytes=Cb,
                product_dtype_bytes=Pb,
                gate_block_w=policy.mlp_gate_block_w,
                down_block_w=policy.mlp_down_block_w,
                out_subblock_w=policy.mlp_out_subblock_w,
                rates=rates,
                dram_bytes_per_s=dram_bw,
                l1_noc_bytes_per_s=l1_noc_bw,
            )
            gate_cfg = ttnn_default_matmul_mapping(
                rows, local_shapes.mlp_in_width, local_shapes.mlp_hidden_width,
                "l1", "l1", wgrid, fp32_dest_acc_en=False,
            )
            gate_ref = _matmul_op_from_cfg(
                rows, local_shapes.mlp_in_width, local_shapes.mlp_hidden_width,
                gate_cfg, in0_bpe=Db, weight_bpe=Cb, out_bpe=Cb,
                in0_mem="l1", out_mem="l1", fp32_dest_acc_en=False,
                rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
            )
            down_cfg = ttnn_default_matmul_mapping(
                rows, local_shapes.mlp_hidden_width, local_shapes.mlp_dense_width,
                "l1", "l1", wgrid, fp32_dest_acc_en=False,
            )
            down_ref = _matmul_op_from_cfg(
                rows, local_shapes.mlp_hidden_width, local_shapes.mlp_dense_width,
                down_cfg, in0_bpe=Pb, weight_bpe=Cb, out_bpe=Cb,
                in0_mem="l1", out_mem="l1", fp32_dest_acc_en=False,
                rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
            )
            mul_noc = float(rows * local_shapes.mlp_hidden_width) * (2.0 * Cb + Pb) / l1_noc_bw
            ref_kernel = (
                2.0 * max(gate_ref["compute_seconds"], gate_ref["dram_seconds"], gate_ref["local_l1_seconds"])
                + max(down_ref["compute_seconds"], down_ref["dram_seconds"], down_ref["local_l1_seconds"])
            )
            ref_total = 2.0 * gate_ref["predicted_seconds"] + down_ref["predicted_seconds"] + mul_noc
            mlp_convs = 2 + (4 if m_m > 1 else 0) + (2 if m_i > 1 else 0)
            mlp_map = _module_map(
                cost,
                ref_total,
                ref_kernel,
                conversions=mlp_convs,
                program_config={
                    "gate_block_w": policy.mlp_gate_block_w,
                    "down_block_w": policy.mlp_down_block_w,
                    "out_subblock_w": policy.mlp_out_subblock_w,
                },
            )

    return ResolvedExecutionMapping(residual=res_map, attention=attn_map, mlp=mlp_map)


def required_layout_transitions_for(
    local_shapes,
    tensor_dtypes,
    placement_policy,
    resolved_execution_mapping=None,
):
    """Derive explicit memory/layout transitions per layer for one placement policy."""
    transitions = []
    R = placement_policy.residual
    A = placement_policy.attention
    M = placement_policy.mlp
    r_s = placement_policy.residual_layout != "interleaved"
    a_s = placement_policy.attention_layout != "interleaved"
    m_s = placement_policy.mlp_layout != "interleaved"
    if resolved_execution_mapping is not None:
        def _has_override(role_map):
            return role_map is not None and (
                role_map.conversion_bytes is not None or role_map.required_layout_conversions is not None
            )

        if _has_override(resolved_execution_mapping.residual):
            r_s = False
        if _has_override(resolved_execution_mapping.attention):
            a_s = False
        if _has_override(resolved_execution_mapping.mlp):
            m_s = False
    qkv_dram = placement_policy.attention_qkv_memory == "dram"
    Db = tensor_dtypes.residual_bytes
    Cb = tensor_dtypes.ccl_bytes
    Qb = tensor_dtypes.qkv_bytes
    a_i, a_m = local_shapes.attn_splits
    m_i, m_m = local_shapes.mlp_splits

    if r_s:
        transitions.append(LayoutTransition("l1", "width_sharded", "l1", "interleaved", local_shapes.residual_in_width, Db, 1, "interleaved_residual_attn"))
        transitions.append(LayoutTransition("l1", "width_sharded", "l1", "interleaved", local_shapes.residual_mid_width, Db, 1, "interleaved_residual_ffn"))
        transitions.append(LayoutTransition("l1", "interleaved", "l1", "width_sharded", local_shapes.residual_mid_width, Cb, 1, "ensure_residual_layout_attn"))
        transitions.append(LayoutTransition("l1", "interleaved", "l1", "width_sharded", local_shapes.residual_in_width, Cb, 1, "ensure_residual_layout_mlp"))

    if A == "l1" and qkv_dram:
        transitions.append(LayoutTransition("l1", "interleaved", "dram", "interleaved", local_shapes.attention_in_width, Db, 1, "qkv_input_to_dram"))
    if a_s and not qkv_dram:
        transitions.append(LayoutTransition("l1", "interleaved", "l1", "width_sharded", local_shapes.attention_in_width, Db, 1, "qkv_width_shard"))
        transitions.append(LayoutTransition("l1", "width_sharded", "l1", "interleaved", local_shapes.attention_qkv_width, Qb, 1, "qkv_width_unshard"))

    transitions.append(LayoutTransition("l1", "height_sharded", A, "interleaved", local_shapes.attention_head_width, Db, 1, "attn_output_to_act_mem"))
    if a_s:
        transitions.append(LayoutTransition("l1", "interleaved", "l1", "width_sharded", local_shapes.attention_head_width, Db, 1, "wo_width_shard"))
        transitions.append(LayoutTransition("l1", "width_sharded", "l1", "interleaved", local_shapes.attention_dense_width, Cb, 1, "wo_width_unshard"))

    if not local_shapes.norm_per_module_residual and not local_shapes.attn_requires_gather and A != R:
        transitions.append(LayoutTransition(A, "interleaved", R, "interleaved", local_shapes.attention_out_width, Cb, 1, "attn_to_residual_residency"))

    if m_s:
        transitions.append(LayoutTransition("l1", "interleaved", "l1", "width_sharded", local_shapes.mlp_in_width, Db, 1, "mlp_in_width_shard"))
        if m_m > 1:
            transitions.append(LayoutTransition("l1", "width_sharded", "l1", "interleaved", local_shapes.mlp_hidden_width, Cb, 2, "mlp_col_reduce_unshard"))
            transitions.append(LayoutTransition("l1", "interleaved", "l1", "width_sharded", local_shapes.mlp_hidden_width, Cb, 2, "mlp_col_reduce_reshard"))
        if m_i > 1:
            transitions.append(LayoutTransition("l1", "width_sharded", "l1", "interleaved", local_shapes.mlp_dense_width, Cb, 1, "mlp_row_reduce_unshard"))
            transitions.append(LayoutTransition("l1", "interleaved", "l1", "width_sharded", local_shapes.mlp_out_width, Cb, 1, "mlp_row_reduce_reshard"))
        transitions.append(LayoutTransition("l1", "width_sharded", "l1", "interleaved", local_shapes.mlp_out_width, Cb, 1, "mlp_out_unshard"))

    if not local_shapes.norm_per_module_residual and not local_shapes.mlp_requires_gather and M != R:
        transitions.append(LayoutTransition(M, "interleaved", R, "interleaved", local_shapes.mlp_out_width, Cb, 1, "mlp_to_residual_residency"))

    return tuple(transitions)


def _operation_totals(
    local_shapes,
    tensor_dtypes,
    placement_policy,
    required_layout_transitions=None,
    resolved_execution_mapping=None,
):
    """Count exact per-step non-CCL DRAM, CCL DRAM, L1/NoC bytes, and dispatch ops."""
    R = placement_policy.residual
    A = placement_policy.attention
    M = placement_policy.mlp
    a_i, a_m = local_shapes.attn_splits
    m_i, m_m = local_shapes.mlp_splits
    is_1d = 1 in local_shapes.mesh_shape
    rows = local_shapes.row_tiles
    Db = tensor_dtypes.residual_bytes
    Cb = tensor_dtypes.ccl_bytes
    Pb = tensor_dtypes.mlp_product_bytes
    Qb = tensor_dtypes.qkv_bytes
    qkv_dram = placement_policy.attention_qkv_memory == "dram"

    dram_bytes = 0.0
    ccl_dram_bytes = 0.0
    l1_bytes = 0.0
    disp_ops = 0

    def access(mem, width, bpe, count=1, is_ccl=False):
        nonlocal dram_bytes, ccl_dram_bytes, l1_bytes
        b = float(rows * width) * bpe * count
        if mem == "dram":
            if is_ccl:
                ccl_dram_bytes += b
            else:
                dram_bytes += b
        else:
            l1_bytes += b

    # 1. Residual reads of x:
    if local_shapes.stack_fractured:
        access(R, local_shapes.residual_in_width, Db, 3)
    elif local_shapes.residual_fused:
        access(R, local_shapes.residual_in_width, Db, 2)
        access(R, local_shapes.residual_mid_width, Db, 2)
    else:
        access(R, local_shapes.residual_in_width, Db, 2)

    # 2. attention_norm -> (partition) -> attn_in -> wqkv (+ optional xqkv_fused).
    access(A, local_shapes.residual_in_width, Db, 1)
    if not local_shapes.stack_fractured and a_m > 1:
        access(A, local_shapes.residual_in_width, Db, 1)
        access(A, local_shapes.attention_in_width, Db, 1)
    if A == "l1" and qkv_dram:
        access("dram", local_shapes.attention_in_width, Db, 1)
    elif A == "dram":
        access("dram", local_shapes.attention_in_width, Db, 1)
    else:
        access("l1", local_shapes.attention_in_width, Db, 1)

    if qkv_dram or A == "dram":
        access("dram", local_shapes.attention_qkv_width, Qb, 2)
        if a_m > 1:
            access("dram", local_shapes.attention_qkv_width, Qb, 2, is_ccl=True)
            access("dram", _ceil_tiles(local_shapes.attention_qkv_width // a_m), Qb, 2, is_ccl=True)
    else:
        access("l1", local_shapes.attention_qkv_width, Qb, 2)
        if a_m > 1:
            access("l1", local_shapes.attention_qkv_width, Qb, 2, is_ccl=True)
            access("l1", _ceil_tiles(local_shapes.attention_qkv_width // a_m), Qb, 2, is_ccl=True)

    # 3. attn_output_cat (L1 height-sharded) -> Wo -> dense_out -> all_reduce.
    access("l1", local_shapes.attention_head_width, Db, 1)
    access(A, local_shapes.attention_head_width, Db, 1)
    access(A, local_shapes.attention_dense_width, Cb, 1)
    if a_i > 1:
        access(A, local_shapes.attention_dense_width, Cb, 1, is_ccl=True)
        if is_1d:
            access(A, local_shapes.attention_out_width, Cb, 1, is_ccl=True)
        else:
            access(A, local_shapes.attention_out_width, Cb, 2, is_ccl=True)
            access(A, local_shapes.attention_dense_width, Cb, 1, is_ccl=True)

    # 4. Attention -> Residual boundary + residual_add_1.
    if local_shapes.norm_per_module_residual:
        if local_shapes.attn_requires_gather:
            access(A, local_shapes.attention_out_width, Cb, 1, is_ccl=True)
            access(A, local_shapes.global_dim, Cb, 1, is_ccl=True)
        access(A, local_shapes.global_dim, Cb, 1)
        access(R, local_shapes.global_dim, Db, 1)
        access(R, local_shapes.global_dim, Db, 1)
    else:
        if local_shapes.attn_requires_gather:
            access(A, local_shapes.attention_out_width, Cb, 1, is_ccl=True)
            access(R, local_shapes.global_dim, Cb, 1, is_ccl=True)
        access(R, local_shapes.residual_mid_width, Cb, 1)
    access(R, local_shapes.residual_mid_width, Db, 1)

    # 5. hidden_states reads (ff_norm/pre_ff_norm + residual_add_2).
    access(R, local_shapes.residual_mid_width, Db, 2 + (1 if local_shapes.residual_fused else 0))

    # 6. ff_norm/pre_ff_norm -> (partition) -> w1, w3.
    access(M, local_shapes.residual_mid_width, Db, 1)
    if not local_shapes.residual_fused and m_m > 1:
        access(M, local_shapes.global_dim, Db, 1)
        access(M, local_shapes.mlp_in_width, Db, 1)
    access(M, local_shapes.mlp_in_width, Db, 2)

    # 7. MLP intermediates w1_out, w3_out, w2_in (width mlp_hidden_width).
    access(M, local_shapes.mlp_hidden_width, Cb, 2)
    if m_m > 1:
        access(M, local_shapes.mlp_hidden_width, Cb, 4, is_ccl=True)
        access(M, _ceil_tiles(local_shapes.mlp_hidden_width // m_m), Cb, 4, is_ccl=True)
    access(M, local_shapes.mlp_hidden_width, Cb, 2)
    access(M, local_shapes.mlp_hidden_width, Pb, 2)

    # 8. w2_out -> all_reduce(row) -> decoder all_gather -> residual_add_2.
    access(M, local_shapes.mlp_dense_width, Cb, 1)
    if m_i > 1:
        access(M, local_shapes.mlp_dense_width, Cb, 1, is_ccl=True)
        if is_1d:
            access(M, local_shapes.mlp_out_width, Cb, 1, is_ccl=True)
        else:
            access(M, local_shapes.mlp_out_width, Cb, 2, is_ccl=True)
            access(M, local_shapes.mlp_dense_width, Cb, 1, is_ccl=True)
    if local_shapes.norm_per_module_residual:
        if local_shapes.mlp_requires_gather:
            access(M, local_shapes.mlp_out_width, Cb, 1, is_ccl=True)
            access(M, local_shapes.global_dim, Cb, 1, is_ccl=True)
        access(M, local_shapes.global_dim, Cb, 1)
        access(R, local_shapes.residual_in_width, Db, 1)
        access(R, local_shapes.residual_in_width, Db, 1)
        access(R, local_shapes.residual_in_width, Db, 1)
    else:
        if local_shapes.mlp_requires_gather:
            access(M, local_shapes.mlp_out_width, Cb, 1, is_ccl=True)
            access(R, local_shapes.global_dim, Cb, 1, is_ccl=True)
        access(R, local_shapes.residual_mid_width, Cb, 1)
        access(R, local_shapes.residual_mid_width, Db, 1)
        if local_shapes.residual_fused and not local_shapes.stack_fractured:
            access(R, local_shapes.residual_mid_width, Db, 1, is_ccl=True)
            access(R, local_shapes.residual_in_width, Db, 1, is_ccl=True)

    # 9. Explicit layout/memory transition reads/writes and dispatch ops.
    trans_dram_bytes = 0.0
    trans_l1_bytes = 0.0
    trans_disp_ops = 0

    def record_transition_access(mem, b):
        nonlocal dram_bytes, l1_bytes, trans_dram_bytes, trans_l1_bytes
        if mem == "dram":
            dram_bytes += b
            trans_dram_bytes += b
        else:
            l1_bytes += b
            trans_l1_bytes += b

    if required_layout_transitions is not None:
        transitions = required_layout_transitions
        apply_role_overrides = False
    else:
        transitions = required_layout_transitions_for(
            local_shapes, tensor_dtypes, placement_policy, resolved_execution_mapping
        )
        apply_role_overrides = True

    for t in transitions:
        if t.src_memory != t.dst_memory or t.src_layout != t.dst_layout:
            b = float(rows * t.padded_width) * t.bytes_per_element * t.count
            record_transition_access(t.src_memory, b)
            record_transition_access(t.dst_memory, b)
            disp_ops += t.count
            trans_disp_ops += t.count

    if apply_role_overrides and resolved_execution_mapping is not None:
        for role_map in (
            resolved_execution_mapping.residual,
            resolved_execution_mapping.attention,
            resolved_execution_mapping.mlp,
        ):
            if role_map is not None and (
                role_map.conversion_bytes is not None or role_map.required_layout_conversions is not None
            ):
                conv_b = float(role_map.conversion_bytes or 0.0)
                conv_n = int(role_map.required_layout_conversions or 0)
                l1_bytes += conv_b
                trans_l1_bytes += conv_b
                disp_ops += conv_n
                trans_disp_ops += conv_n

    factor = float(local_shapes.layers * local_shapes.decode_steps)
    step_factor = local_shapes.layers * local_shapes.decode_steps
    return (
        dram_bytes * factor,
        ccl_dram_bytes * factor,
        l1_bytes * factor,
        disp_ops * step_factor,
        trans_dram_bytes * factor,
        trans_l1_bytes * factor,
        trans_disp_ops * step_factor,
    )


def _resolved_s_grid_and_config(role, policy, resolved_execution_mapping):
    """Return resolved S ``(grid, program_config)`` or ``(None, None)``."""
    role_map = getattr(resolved_execution_mapping, role, None) if resolved_execution_mapping is not None else None
    grid = getattr(role_map, "storage_grid", None)
    if grid is None:
        raw_grid = getattr(policy, f"{role}_core_grid", None)
        if raw_grid not in (None, "auto"):
            grid = tuple(raw_grid)
    pc = dict(role_map.program_config) if (role_map is not None and role_map.program_config is not None) else {}
    return (tuple(grid) if grid is not None else None), pc


def _evaluate_sequential_layer(
    local_shapes,
    tensor_dtypes,
    hardware_resources,
    placement_policy,
    resolved_execution_mapping=None,
    required_layout_transitions=None,
    *,
    rates=WIDTH_SHARD_RATES,
):
    """Evaluate one decoder layer's sequential per-op time identically across D, I, and S."""
    rows = local_shapes.row_tiles
    mt = _ceil_div(rows, 32)
    Db = tensor_dtypes.residual_bytes
    Cb = tensor_dtypes.ccl_bytes
    Pb = tensor_dtypes.mlp_product_bytes
    Qb = tensor_dtypes.qkv_bytes
    R = placement_policy.residual
    A = placement_policy.attention
    M = placement_policy.mlp
    a_i, a_m = local_shapes.attn_splits
    m_i, m_m = local_shapes.mlp_splits
    is_1d = 1 in local_shapes.mesh_shape
    wgrid = tuple(hardware_resources.worker_grid)
    dram_bw = hardware_resources.dram_act_bytes_per_second
    l1_noc_bw = hardware_resources.l1_noc_bytes_per_second
    qkv_dram = placement_policy.attention_qkv_memory == "dram"

    res_grid, _ = _resolved_s_grid_and_config("residual", placement_policy, resolved_execution_mapping)
    attn_grid, attn_pc = _resolved_s_grid_and_config("attention", placement_policy, resolved_execution_mapping)
    mlp_grid, mlp_pc = _resolved_s_grid_and_config("mlp", placement_policy, resolved_execution_mapping)

    r_s = placement_policy.residual_layout != "interleaved" and res_grid is not None
    a_s = placement_policy.attention_layout != "interleaved" and attn_grid is not None
    m_s = placement_policy.mlp_layout != "interleaved" and mlp_grid is not None

    # ---- Sequential Op 1..5: Matmul projections ----
    qkv_in_mem = "dram" if qkv_dram else A
    qkv_out_mem = "dram" if qkv_dram else A
    direct_2d_qkv = False
    if a_s and not qkv_dram:
        c = math.prod(attn_grid)
        qkv_cfg = {
            "grid": attn_grid,
            "active_cores": c,
            "per_core_m": mt,
            "per_core_n": _ceil_div(_ceil_div(local_shapes.attention_qkv_width, 32), c),
            "in0_block_w": attn_pc.get("qkv_block_w", placement_policy.attention_qkv_block_w),
            "out_subblock_w": min(4, attn_pc.get("out_subblock_w", placement_policy.attention_out_subblock_w)),
            "mcast_in0": True,
            "is_in0_sharded": True,
        }
    else:
        direct_2d_qkv = (
            placement_policy.attention_layout == "interleaved"
            and A == "l1"
            and placement_policy.attention_qkv_memory == "attention"
        )
        qkv_cfg = ttnn_default_matmul_mapping(
            rows, local_shapes.attention_in_width, local_shapes.attention_qkv_width,
            qkv_in_mem, qkv_out_mem, wgrid, fp32_dest_acc_en=True, direct_2d_qkv=direct_2d_qkv,
        )
    qkv_op = _matmul_op_from_cfg(
        rows, local_shapes.attention_in_width, local_shapes.attention_qkv_width,
        qkv_cfg, in0_bpe=Db, weight_bpe=Db, out_bpe=Qb,
        in0_mem=qkv_in_mem, out_mem=qkv_out_mem, fp32_dest_acc_en=True,
        rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
    )
    direct_qkv_delta_per_layer = 0.0
    if direct_2d_qkv:
        dram_qkv_cfg = ttnn_default_matmul_mapping(
            rows, local_shapes.attention_in_width, local_shapes.attention_qkv_width,
            "dram", "dram", wgrid, fp32_dest_acc_en=True,
        )
        dram_qkv_op = _matmul_op_from_cfg(
            rows, local_shapes.attention_in_width, local_shapes.attention_qkv_width,
            dram_qkv_cfg, in0_bpe=Db, weight_bpe=Db, out_bpe=Qb,
            in0_mem="dram", out_mem="dram", fp32_dest_acc_en=True,
            rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
        )
        direct_qkv_delta_per_layer = qkv_op["predicted_seconds"] - dram_qkv_op["predicted_seconds"]

    if a_s:
        c = math.prod(attn_grid)
        wo_cfg = {
            "grid": attn_grid,
            "active_cores": c,
            "per_core_m": mt,
            "per_core_n": _ceil_div(_ceil_div(local_shapes.attention_dense_width, 32), c),
            "in0_block_w": attn_pc.get("output_block_w", placement_policy.attention_output_block_w),
            "out_subblock_w": min(4, attn_pc.get("out_subblock_w", placement_policy.attention_out_subblock_w)),
            "mcast_in0": True,
            "is_in0_sharded": True,
        }
    else:
        wo_cfg = ttnn_default_matmul_mapping(
            rows, local_shapes.attention_head_width, local_shapes.attention_dense_width,
            A, A, wgrid, fp32_dest_acc_en=True,
        )
    wo_op = _matmul_op_from_cfg(
        rows, local_shapes.attention_head_width, local_shapes.attention_dense_width,
        wo_cfg, in0_bpe=Db, weight_bpe=Db, out_bpe=Cb,
        in0_mem=A, out_mem=A, fp32_dest_acc_en=True,
        rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
    )

    if m_s:
        c = math.prod(mlp_grid)
        w1_cfg = {
            "grid": mlp_grid,
            "active_cores": c,
            "per_core_m": mt,
            "per_core_n": _ceil_div(_ceil_div(local_shapes.mlp_hidden_width, 32), c),
            "in0_block_w": mlp_pc.get("gate_block_w", placement_policy.mlp_gate_block_w),
            "out_subblock_w": mlp_pc.get("out_subblock_w", placement_policy.mlp_out_subblock_w),
            "mcast_in0": True,
            "is_in0_sharded": True,
        }
        w2_cfg = {
            "grid": mlp_grid,
            "active_cores": c,
            "per_core_m": mt,
            "per_core_n": _ceil_div(_ceil_div(local_shapes.mlp_dense_width, 32), c),
            "in0_block_w": mlp_pc.get("down_block_w", placement_policy.mlp_down_block_w),
            "out_subblock_w": mlp_pc.get("out_subblock_w", placement_policy.mlp_out_subblock_w),
            "mcast_in0": True,
            "is_in0_sharded": True,
        }
    else:
        w1_cfg = ttnn_default_matmul_mapping(
            rows, local_shapes.mlp_in_width, local_shapes.mlp_hidden_width,
            M, M, wgrid, fp32_dest_acc_en=False,
        )
        w2_cfg = ttnn_default_matmul_mapping(
            rows, local_shapes.mlp_hidden_width, local_shapes.mlp_dense_width,
            M, M, wgrid, fp32_dest_acc_en=False,
        )
    w1_op = _matmul_op_from_cfg(
        rows, local_shapes.mlp_in_width, local_shapes.mlp_hidden_width,
        w1_cfg, in0_bpe=Db, weight_bpe=Cb, out_bpe=Cb,
        in0_mem=M, out_mem=M, fp32_dest_acc_en=False,
        rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
    )
    w2_op = _matmul_op_from_cfg(
        rows, local_shapes.mlp_hidden_width, local_shapes.mlp_dense_width,
        w2_cfg, in0_bpe=Pb, weight_bpe=Cb, out_bpe=Cb,
        in0_mem=M, out_mem=M, fp32_dest_acc_en=False,
        rates=rates, dram_bw=dram_bw, l1_noc_bw=l1_noc_bw,
    )
    matmul_s = qkv_op["predicted_seconds"] + wo_op["predicted_seconds"] + 2.0 * w1_op["predicted_seconds"] + w2_op["predicted_seconds"]

    # ---- Non-matmul ops (residual adds, norms, partition, mul, create_qkv_heads read, collectives) ----
    non_mm_dram = 0.0
    non_mm_ccl_dram = 0.0
    non_mm_l1 = 0.0
    non_mm_local_l1_s = 0.0

    def add_mem(mem, width, bpe, count=1, is_ccl=False):
        nonlocal non_mm_dram, non_mm_ccl_dram, non_mm_l1
        b = float(rows * width) * bpe * count
        if mem == "dram":
            if is_ccl:
                non_mm_ccl_dram += b
            else:
                non_mm_dram += b
        else:
            non_mm_l1 += b

    if r_s:
        res_cores = math.prod(res_grid)
        # On width-sharded residual, the two residual_add ops read/write locally
        # on res_grid cores while norms read the interleaved copies emitted by
        # interleaved_residual_{attn,ffn} (already accounted in s_layout_s).
        add1_bytes = float(rows * (2 * local_shapes.residual_mid_width * Db + local_shapes.residual_mid_width * Cb))
        add2_bytes = float(rows * (2 * local_shapes.residual_in_width * Db + local_shapes.residual_in_width * Cb))
        non_mm_local_l1_s += (add1_bytes + add2_bytes) / (res_cores * rates.l1_bytes_per_core_s)
        add_mem("l1", local_shapes.residual_in_width, Db, 1)
        add_mem("l1", local_shapes.residual_mid_width, Db, 1)
    elif local_shapes.stack_fractured:
        add_mem(R, local_shapes.residual_in_width, Db, 3)
    elif local_shapes.residual_fused:
        add_mem(R, local_shapes.residual_in_width, Db, 2)
        add_mem(R, local_shapes.residual_mid_width, Db, 2)
    else:
        add_mem(R, local_shapes.residual_in_width, Db, 2)

    add_mem(A, local_shapes.residual_in_width, Db, 1)
    if not local_shapes.stack_fractured and a_m > 1:
        add_mem(A, local_shapes.residual_in_width, Db, 1)
        add_mem(A, local_shapes.attention_in_width, Db, 1)
    # create_qkv_heads read + optional QKV all_gather (wqkv write itself is in qkv_op)
    qkv_mem_eff = "dram" if (qkv_dram or A == "dram") else "l1"
    add_mem(qkv_mem_eff, local_shapes.attention_qkv_width, Qb, 1)
    if a_m > 1:
        add_mem(qkv_mem_eff, local_shapes.attention_qkv_width, Qb, 2, is_ccl=True)
        add_mem(qkv_mem_eff, _ceil_tiles(local_shapes.attention_qkv_width // a_m), Qb, 2, is_ccl=True)

    # attn_output_cat height-sharded write + Wo collective
    add_mem("l1", local_shapes.attention_head_width, Db, 1)
    if a_i > 1:
        add_mem(A, local_shapes.attention_dense_width, Cb, 1, is_ccl=True)
        if is_1d:
            add_mem(A, local_shapes.attention_out_width, Cb, 1, is_ccl=True)
        else:
            add_mem(A, local_shapes.attention_out_width, Cb, 2, is_ccl=True)
            add_mem(A, local_shapes.attention_dense_width, Cb, 1, is_ccl=True)

    if local_shapes.norm_per_module_residual:
        if local_shapes.attn_requires_gather:
            add_mem(A, local_shapes.attention_out_width, Cb, 1, is_ccl=True)
            add_mem(A, local_shapes.global_dim, Cb, 1, is_ccl=True)
        add_mem(A, local_shapes.global_dim, Cb, 1)
        if not r_s:
            add_mem(R, local_shapes.global_dim, Db, 2)
    else:
        if local_shapes.attn_requires_gather:
            add_mem(A, local_shapes.attention_out_width, Cb, 1, is_ccl=True)
            add_mem(R, local_shapes.global_dim, Cb, 1, is_ccl=True)
        if not r_s:
            add_mem(R, local_shapes.residual_mid_width, Cb, 1)
    if not r_s:
        add_mem(R, local_shapes.residual_mid_width, Db, 1)
        add_mem(R, local_shapes.residual_mid_width, Db, 2 + (1 if local_shapes.residual_fused else 0))

    add_mem(M, local_shapes.residual_mid_width, Db, 1)
    if not local_shapes.residual_fused and m_m > 1:
        add_mem(M, local_shapes.global_dim, Db, 1)
        add_mem(M, local_shapes.mlp_in_width, Db, 1)

    if m_m > 1:
        add_mem(M, local_shapes.mlp_hidden_width, Cb, 4, is_ccl=True)
        add_mem(M, _ceil_tiles(local_shapes.mlp_hidden_width // m_m), Cb, 4, is_ccl=True)
    if m_s:
        mul_bytes = float(rows * local_shapes.mlp_hidden_width) * (2.0 * Cb + Pb)
        non_mm_local_l1_s += mul_bytes / (math.prod(mlp_grid) * rates.l1_bytes_per_core_s)
    else:
        add_mem(M, local_shapes.mlp_hidden_width, Cb, 2)
        add_mem(M, local_shapes.mlp_hidden_width, Pb, 1)

    if m_i > 1:
        add_mem(M, local_shapes.mlp_dense_width, Cb, 1, is_ccl=True)
        if is_1d:
            add_mem(M, local_shapes.mlp_out_width, Cb, 1, is_ccl=True)
        else:
            add_mem(M, local_shapes.mlp_out_width, Cb, 2, is_ccl=True)
            add_mem(M, local_shapes.mlp_dense_width, Cb, 1, is_ccl=True)
    if local_shapes.norm_per_module_residual:
        if local_shapes.mlp_requires_gather:
            add_mem(M, local_shapes.mlp_out_width, Cb, 1, is_ccl=True)
            add_mem(M, local_shapes.global_dim, Cb, 1, is_ccl=True)
        add_mem(M, local_shapes.global_dim, Cb, 1)
        if not r_s:
            add_mem(R, local_shapes.residual_in_width, Db, 3)
    else:
        if local_shapes.mlp_requires_gather:
            add_mem(M, local_shapes.mlp_out_width, Cb, 1, is_ccl=True)
            add_mem(R, local_shapes.global_dim, Cb, 1, is_ccl=True)
        if not r_s:
            add_mem(R, local_shapes.residual_mid_width, Cb, 1)
            add_mem(R, local_shapes.residual_mid_width, Db, 1)
        if local_shapes.residual_fused and not local_shapes.stack_fractured:
            add_mem(R, local_shapes.residual_mid_width, Db, 1, is_ccl=True)
            add_mem(R, local_shapes.residual_in_width, Db, 1, is_ccl=True)

    # ---- Layout / memory conversions (producer-consumer + routed S conversions) ----
    trans_dram = 0.0
    trans_l1 = 0.0
    trans_disp = 0
    s_layout_s = 0.0

    def add_s_redistrib(width, bpe, grid, count=1):
        nonlocal s_layout_s, trans_disp
        tensor_b = int(rows * width * bpe)
        _, _, max_link, _ = _layout_exchange(tensor_b, grid)
        noc_t = max_link / rates.noc_effective_payload_bytes_per_s
        l1_t = (2.0 * tensor_b) / (math.prod(grid) * rates.l1_bytes_per_core_s)
        s_layout_s += max(noc_t, l1_t) * count
        trans_disp += count

    if required_layout_transitions is not None:
        for t in required_layout_transitions:
            if t.src_memory == t.dst_memory and t.src_layout == t.dst_layout:
                continue
            b = float(rows * t.padded_width) * t.bytes_per_element * t.count
            if t.src_memory == "dram":
                trans_dram += b
            else:
                trans_l1 += b
            if t.dst_memory == "dram":
                trans_dram += b
            else:
                trans_l1 += b
            trans_disp += t.count
    else:
        for t in required_layout_transitions_for(
            local_shapes, tensor_dtypes, placement_policy, resolved_execution_mapping=None,
        ):
            if t.src_memory == t.dst_memory and t.src_layout == t.dst_layout:
                continue
            if "width_sharded" in (t.src_layout, t.dst_layout):
                reason = t.reason
                target_grid = None
                if "residual" in reason and r_s:
                    target_grid = res_grid
                elif ("qkv" in reason or "wo_" in reason) and a_s:
                    target_grid = attn_grid
                elif "mlp" in reason and m_s:
                    target_grid = mlp_grid
                if target_grid is not None:
                    add_s_redistrib(t.padded_width, t.bytes_per_element, target_grid, t.count)
                    continue
            b = float(rows * t.padded_width) * t.bytes_per_element * t.count
            if t.src_memory == "dram":
                trans_dram += b
            else:
                trans_l1 += b
            if t.dst_memory == "dram":
                trans_dram += b
            else:
                trans_l1 += b
            trans_disp += t.count

    # Honor synthetic test overrides where ResolvedModuleMapping passes manual
    # compute/NoC deltas without width_shard_seconds or program_config.
    manual_s_delta = 0.0
    if resolved_execution_mapping is not None:
        for role_map in (
            resolved_execution_mapping.residual,
            resolved_execution_mapping.attention,
            resolved_execution_mapping.mlp,
        ):
            if (
                role_map is not None
                and role_map.program_config is None
                and role_map.width_shard_seconds == 0.0
                and (role_map.estimated_compute_seconds_delta != 0.0 or role_map.estimated_noc_seconds_delta != 0.0)
            ):
                manual_s_delta += role_map.estimated_compute_seconds_delta + role_map.estimated_noc_seconds_delta

    ccl_s = (
        non_mm_ccl_dram / hardware_resources.ccl_dram_bytes_per_second
        if hardware_resources.ccl_dram_bytes_per_second
        else 0.0
    )
    non_mm_s = (
        (non_mm_dram + trans_dram) / dram_bw
        + ccl_s
        + (non_mm_l1 + trans_l1) / l1_noc_bw
        + non_mm_local_l1_s
        + s_layout_s
        + trans_disp * hardware_resources.dispatch_seconds
        + manual_s_delta
    )
    return matmul_s + non_mm_s, direct_qkv_delta_per_layer


def estimate_local_cost(
    local_operation_shapes_val,
    tensor_dtypes,
    hardware_resources,
    placement_policy,
    resolved_execution_mapping=None,
    required_layout_transitions=None,
    *,
    allow_unresolved_s: bool = False,
):
    """Evaluate unified sequential per-op intra-chip cost and delta vs DDD on identical shapes."""
    unresolved = unresolved_s_roles(placement_policy, resolved_execution_mapping)
    if unresolved and not allow_unresolved_s:
        raise ValueError(
            "Unresolved S execution mapping for role(s): "
            f"{', '.join(unresolved)}. Provide ResolvedExecutionMapping entries or set allow_unresolved_s=True."
        )

    dram_b, ccl_b, l1_b, disp, trans_dram_b, trans_l1_b, trans_disp = _operation_totals(
        local_operation_shapes_val,
        tensor_dtypes,
        placement_policy,
        required_layout_transitions=required_layout_transitions,
        resolved_execution_mapping=resolved_execution_mapping,
    )
    ddd_policy = block_execution.ActivationResidency("dram")
    base_dram_b, base_ccl_b, base_l1_b, base_disp, _, _, _ = _operation_totals(
        local_operation_shapes_val,
        tensor_dtypes,
        ddd_policy,
        required_layout_transitions=None,
        resolved_execution_mapping=None,
    )

    dram_delta = dram_b - base_dram_b
    ccl_delta = ccl_b - base_ccl_b
    l1_delta = l1_b - base_l1_b
    disp_delta = disp - base_disp

    dram_s = dram_delta / hardware_resources.dram_act_bytes_per_second
    ccl_s = (
        ccl_delta / hardware_resources.ccl_dram_bytes_per_second
        if hardware_resources.ccl_dram_bytes_per_second
        else 0.0
    )
    l1_s = l1_delta / hardware_resources.l1_noc_bytes_per_second
    disp_s = disp_delta * hardware_resources.dispatch_seconds

    factor = float(local_operation_shapes_val.layers * local_operation_shapes_val.decode_steps)
    s_comp_s = 0.0
    s_noc_s = 0.0
    width_shard_s = 0.0
    width_shard_ref_s = 0.0
    if resolved_execution_mapping is not None:
        for role_map in (
            resolved_execution_mapping.residual,
            resolved_execution_mapping.attention,
            resolved_execution_mapping.mlp,
        ):
            if role_map is not None:
                s_comp_s += role_map.estimated_compute_seconds_delta * factor
                s_noc_s += role_map.estimated_noc_seconds_delta * factor
                width_shard_s += role_map.width_shard_seconds * factor
                width_shard_ref_s += role_map.width_shard_reference_seconds * factor

    layer_s, direct_qkv_per_layer = _evaluate_sequential_layer(
        local_operation_shapes_val,
        tensor_dtypes,
        hardware_resources,
        placement_policy,
        resolved_execution_mapping=resolved_execution_mapping,
        required_layout_transitions=required_layout_transitions,
    )
    base_layer_s, _ = _evaluate_sequential_layer(
        local_operation_shapes_val,
        tensor_dtypes,
        hardware_resources,
        ddd_policy,
        resolved_execution_mapping=None,
        required_layout_transitions=None,
    )

    direct_qkv_s = direct_qkv_per_layer * factor
    base_total_s = base_layer_s * factor
    total_delta = (layer_s - base_layer_s) * factor
    if unresolved:
        trans_floor = (
            trans_dram_b / hardware_resources.dram_act_bytes_per_second
            + trans_l1_b / hardware_resources.l1_noc_bytes_per_second
            + trans_disp * hardware_resources.dispatch_seconds
        )
        conservative_floor = max(trans_floor, hardware_resources.dispatch_seconds * max(factor, 1.0))
        if total_delta < conservative_floor:
            total_delta = conservative_floor
    total_s = base_total_s + total_delta
    return LocalCostBreakdown(
        dram_act_bytes=dram_b,
        ccl_dram_bytes=ccl_b,
        l1_noc_bytes=l1_b,
        dispatch_ops=disp,
        total_seconds=total_s,
        dram_act_bytes_delta=dram_delta,
        ccl_dram_bytes_delta=ccl_delta,
        l1_noc_bytes_delta=l1_delta,
        dispatch_ops_delta=disp_delta,
        dram_act_seconds_delta=dram_s,
        ccl_dram_seconds_delta=ccl_s,
        l1_noc_seconds_delta=l1_s,
        dispatch_seconds_delta=disp_s,
        s_compute_seconds_delta=s_comp_s,
        s_noc_seconds_delta=s_noc_s,
        direct_qkv_kernel_seconds_delta=direct_qkv_s,
        total_delta_seconds=total_delta,
        width_shard_seconds=width_shard_s,
        width_shard_reference_seconds=width_shard_ref_s,
        width_shard_delta_seconds=s_comp_s + s_noc_s,
        unresolved_s_roles=unresolved,
    )
