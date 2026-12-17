# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in shared decoder placement. Importing this module needs no TT runtime.

Geometry filters are not whole-model memory proofs. Profile-backed candidates
need an exact validated hardware profile; profile-free analytical candidates
must pass the exact model, mesh, weight-placement, and runtime support list in
local_analytical, then are rechecked after device open.
"""

import hashlib
import itertools
import json
import math
import os
import socket
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from ..act_layout import ActivationResidency
from ..attention_local_layout import enumerate_attention_plans
from ..local_layout import legal_residual_core_grids, shard_geometry
from ..mlp_local_layout import enumerate_mlp_plans, plan_mlp
from .mlp_execution import CANDIDATES as MLP_CANDIDATES, MLPCandidate
from .workload import Workload


# The 1x4 Qwen1.5 MLP has 35 hidden tiles per two-core shard, so its
# contraction and output subblocks must be one tile wide.
BLOCK_MLP_CANDIDATES = MLP_CANDIDATES + (MLPCandidate("sharded_2_b1", "l1", (2, 1), 1, 1, 1, 524288),)

SCHEMA = "block_execution_v1"
# Decoder families for which the current block-placement execution scope has
# been implemented and exercised.  This is shared with the pre-device joint
# selector so a plan cannot be admitted in one phase and rejected in another.
SUPPORTED_LOCAL_PLACEMENT_MODELS = frozenset(
    {
        "Qwen2.5-7B",
        "Qwen2.5-1.5B",
        "Qwen3-8B",
        "Mistral-7B",
        "Mistral-7B-Instruct-v0.3",
        "Llama-3.1-8B",
        "Llama-3.2-1B",
        "Phi-3.5-mini-instruct",
        "Gemma-3-27B",
        # HF AutoConfig returns this canonical lowercase name for local
        # `gemma-3-27b-it` checkpoints. Keep the display-name spelling above
        # for existing profiles while accepting the runtime identity too.
        "gemma-3-27b",
        "gemma-3-27b-it",
    }
)


def supports_local_placement_model(model_name):
    """Return whether the decoder family has the implemented local path.

    ModelArgs and HF checkpoints use both display names (``Gemma-3-27B``)
    and canonical repository names (``gemma-3-27b``). This predicate keeps
    that representation detail out of selector/runtime scope checks.
    """
    if model_name in SUPPORTED_LOCAL_PLACEMENT_MODELS:
        return True
    raw = str(model_name or "").replace("_", "-").lower()
    normalized = raw.rsplit("/", 1)[-1]
    if normalized in {name.lower() for name in SUPPORTED_LOCAL_PLACEMENT_MODELS}:
        return True
    # Checkpoint repositories commonly add an organization prefix, an
    # ``-Instruct``/revision suffix, or a quantization tag to the family
    # name.  Local placement is keyed by decoder family, not by that
    # repository spelling.  Keep this list deliberately explicit so a new
    # architecture cannot enter the runtime scope without an implementation
    # and hardware evidence review.
    family_markers = (
        "qwen2.5-7b",
        "qwen2.5-1.5b",
        "qwen3-8b",
        "mistral-7b",
        "llama-3.1-8b",
        "llama-3.2-1b",
        "phi-3.5-mini",
        "gemma-3-27b",
    )
    return any(marker in normalized for marker in family_markers)


def supports_nonfused_local_attention(model_name):
    """Whether the model's validated decoder path may omit fused QK.

    Gemma-3 uses the existing non-fused paged-cache update and has separate
    local-placement capability evidence. Other families retain the original
    fused-QK scope guard until their non-fused path is admitted independently.
    """
    normalized = str(model_name or "").replace("_", "-").lower().rsplit("/", 1)[-1]
    return "gemma-3-27b" in normalized
TIMER = "end_to_end_tpot_ms_excluding_decode_iteration_zero"
ROOT = Path(__file__).resolve().parents[5]
MANUAL_ENV = (
    "AUTO_SHARD_ACT_MEM",
    "AUTO_SHARD_RESIDUAL_MEM",
    "AUTO_SHARD_ATTENTION_MEM",
    "AUTO_SHARD_MLP_MEM",
    "AUTO_SHARD_RESIDUAL_LAYOUT",
    "AUTO_SHARD_RESIDUAL_CORE_GRID",
    "AUTO_SHARD_MLP_LAYOUT",
    "AUTO_SHARD_MLP_CORE_GRID",
    "AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES",
    "AUTO_SHARD_MLP_GATE_BLOCK_W",
    "AUTO_SHARD_MLP_DOWN_BLOCK_W",
    "AUTO_SHARD_MLP_OUT_SUBBLOCK_W",
    "AUTO_SHARD_ATTENTION_LAYOUT",
    "AUTO_SHARD_ATTENTION_CORE_GRID",
    "AUTO_SHARD_ATTENTION_L1_TENSOR_BUDGET_BYTES",
    "AUTO_SHARD_ATTENTION_QKV_BLOCK_W",
    "AUTO_SHARD_ATTENTION_OUTPUT_BLOCK_W",
    "AUTO_SHARD_ATTENTION_OUT_SUBBLOCK_W",
    "AUTO_SHARD_ATTENTION_QKV_DTYPE",
    "AUTO_SHARD_ATTENTION_QKV_MEMORY",
)


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def digest(value):
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def manual_requested(value=None, explicit=None):
    """Call before normalizing an unspecified policy into its default object."""
    return (value is not None if explicit is None else bool(explicit)) or any(k in os.environ for k in MANUAL_ENV)


@dataclass(frozen=True)
class BlockCandidate:
    name: str
    policy: ActivationResidency

    def as_dict(self):
        # ActivationResidency.as_dict intentionally omits layout/program fields.
        return canonical(dict(name=self.name, policy=asdict(self.policy)))

    def rejection_for_identity(self, identity):
        reason = self.rejection(
            identity["dim"], identity["hidden"], identity["worker_grid"], identity["l1_capacity"],
            identity.get("n_heads"), identity.get("n_kv_heads"), identity.get("head_dim"),
        )
        # A global hidden width is not the per-chip MLP width on a TP mesh.
        # The exact check needs the recorded weight placement below.
        if (
            (reason == "MLP geometry or tensor envelope" or (isinstance(reason, str) and reason.startswith("Local padded shape")))
            and math.prod(identity["mesh"]) > 1
        ):
            # Global model dimensions are not the post-collective local
            # dimensions.  Recheck these shape constraints after device
            # sharding has established the actual padded tensor shape.
            return None
        return reason

    def rejection_for_weight_placement(self, identity, placement):
        """Check the actual per-chip MLP shapes, including the row collective."""
        if self.policy.mlp_layout != "width_sharded":
            return None
        from ..mlp_local_layout import plan_mlp

        mesh = identity["mesh"]
        intermediate = placement["intermediate_axis"]
        model = placement["model_axis"]
        i = mesh[intermediate] if intermediate is not None else 1
        m = mesh[model] if model is not None else 1
        dim, hidden = identity["dim"], identity["hidden"]
        if dim % m or hidden % i:
            return "MLP weight placement does not divide model dimensions"
        if self.policy.mlp_core_grid == "auto":
            # The post-sharding padded dimensions and TTNN worker capacity are
            # authoritative for an auto plan; defer this check until runtime
            # has materialized the local tensors.
            return None
        try:
            plan = plan_mlp(
                (1, 1, 32, dim // m), (1, 1, dim // m, hidden // i),
                (1, 1, hidden // i, dim // m), self.policy.mlp_core_grid,
                "bfloat16", "bfloat8_b", "bfloat8_b", self.policy.mlp_l1_tensor_budget_bytes,
                row_reduce_factor=i if intermediate is not None and 1 in mesh else 1,
                gate_block_w=self.policy.mlp_gate_block_w,
                down_block_w=self.policy.mlp_down_block_w,
                out_subblock_w=self.policy.mlp_out_subblock_w,
            )
        except ValueError as exc:
            return str(exc)
        if plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes > identity["l1_capacity"]:
            return "MLP tensor envelope plus workspace reserve exceeds worker L1"
        return None

    def rejection(self, dim, hidden, worker_grid, capacity, n_heads=None, n_kv_heads=None, head_dim=None):
        if self.name == "r_dram__a_l1_qkv_l1__m_dram":
            if (
                not all(type(v) is int and v > 0 for v in (dim, n_heads, n_kv_heads, head_dim))
                or n_heads % n_kv_heads
                or head_dim % 32
                or dim % 32
                or n_heads * head_dim != dim
                or any(type(v) is not int or v <= 0 for v in worker_grid)
            ):
                return "direct L1 QKV needs tiled, grouped-head decode geometry"
            qkv_width = (n_heads + 2 * n_kv_heads) * head_dim
            # Interleaved banking is runtime-managed. Bound the full live
            # activation copies per core, rather than assuming a shard split.
            envelope = 4 * 32 * (dim + qkv_width) + 256 * 1024
            if envelope > capacity:
                return "direct L1 QKV tensor envelope exceeds worker L1"
        attention_grid = self.policy.attention_core_grid
        if attention_grid and attention_grid != "auto" and any(a > b for a, b in zip(attention_grid, worker_grid)):
            return "attention grid exceeds device"
        grid = self.policy.residual_core_grid
        if grid and grid != "auto":
            if any(a > b for a, b in zip(grid, worker_grid)):
                return "residual grid exceeds device"
            try:
                shard_geometry((1, 1, 32, dim), self.policy.residual_layout, grid)
            except ValueError as exc:
                return str(exc)
        if self.policy.mlp_layout == "width_sharded":
            grid = self.policy.mlp_core_grid
            if grid == "auto":
                return None
            if grid is None or any(a > b for a, b in zip(grid, worker_grid)):
                return "MLP grid exceeds device"
            try:
                plan = plan_mlp(
                    (1, 1, 32, dim), (1, 1, dim, hidden), (1, 1, hidden, dim), grid,
                    "bfloat16", "bfloat8_b", "bfloat8_b",
                    self.policy.mlp_l1_tensor_budget_bytes,
                    gate_block_w=self.policy.mlp_gate_block_w,
                    down_block_w=self.policy.mlp_down_block_w,
                    out_subblock_w=self.policy.mlp_out_subblock_w,
                )
            except ValueError:
                return "MLP geometry or tensor envelope"
            if plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes > capacity:
                return "MLP tensor envelope plus workspace reserve exceeds worker L1"
            return None
        if self.policy.mlp_core_grid == "auto":
            # Shape-driven MLP planning is performed after local tensor
            # creation, where padded widths, row-reduction factors, and the
            # actual L1 capacity are known.
            return None
        for candidate in BLOCK_MLP_CANDIDATES:
            if candidate.policy(ActivationResidency("dram")) == self.policy_for_mlp():
                if candidate.grid and any(a > b for a, b in zip(candidate.grid, worker_grid)):
                    return "MLP grid exceeds device"
                return None if candidate.feasible(dim, hidden, capacity) else "MLP geometry or tensor envelope"
        return "unknown MLP program"

    def policy_for_mlp(self):
        data = asdict(self.policy)
        data.update(
            memory="dram",
            residual="dram",
            attention="dram",
            attention_layout="interleaved",
            attention_core_grid=None,
            residual_layout="interleaved",
            residual_core_grid=None,
            attention_qkv_block_w=1,
            attention_output_block_w=1,
            attention_out_subblock_w=1,
            attention_qkv_dtype="ccl",
            attention_qkv_memory="attention",
        )
        return ActivationResidency(**data)


def candidates(
    include_shards=False,
    include_experimental=False,
    include_direct_l1=False,
    include_shape_driven=False,
    *,
    residual_shape=None,
    residual_hardware_grid=(8, 8),
    residual_l1_capacity=None,
):
    residuals = [("dram", "interleaved", None), ("l1", "interleaved", None)]
    if include_shards:
        residuals += [("l1", "width_sharded", (n, 1)) for n in (2, 4, 8)]
        if include_shape_driven:
            residuals.append(("l1", "width_sharded", "auto"))
        if residual_shape is not None:
            # Shape-driven candidates are additive for compatibility: the
            # historical entries remain available while all legal 2-D grids
            # for the actual padded local tensor can be considered.
            residuals += [
                ("l1", "width_sharded", grid)
                for grid in legal_residual_core_grids(
                    residual_shape,
                    "width_sharded",
                    residual_hardware_grid,
                    l1_capacity=residual_l1_capacity,
                )
                if grid not in {(n, 1) for n in (2, 4, 8)}
            ]
    result = []
    for (memory, layout, grid), attention, mlp in itertools.product(
        residuals, ("dram", "l1"), BLOCK_MLP_CANDIDATES if include_shards else BLOCK_MLP_CANDIDATES[:2]
    ):
        base = ActivationResidency(
            residual=memory,
            attention=attention,
            residual_layout=layout,
            residual_core_grid=grid,
            # The validated attention-L1 path keeps the QKV projection in its
            # existing DRAM-oriented layout. Fully width-sharded attention is
            # intentionally not part of automatic block candidates yet.
            attention_qkv_memory="dram" if attention == "l1" else "attention",
        )
        if grid is None:
            residual_name = memory
        elif isinstance(grid, tuple):
            residual_name = "w" + (str(grid[0]) if grid[1] == 1 else "x".join(map(str, grid)))
        else:
            residual_name = str(grid)
        name = f"r_{residual_name}__a_{attention}__m_{mlp.name}"
        result.append(BlockCandidate(name, mlp.policy(base)))
    if include_experimental:
        # This candidate is admitted only by an explicitly opted-in profile.
        # It retains the validated QKV-in-DRAM path while exposing the
        # width-sharded attention activation to latency ranking.
        for mlp in MLP_CANDIDATES[:2]:
            policy = mlp.policy(
                ActivationResidency(
                    residual="dram",
                    attention="l1",
                    attention_layout="width_sharded",
                    attention_core_grid=(2, 1),
                    attention_qkv_memory="dram",
                )
            )
            result.append(BlockCandidate(f"r_dram__a_l1w2__m_{mlp.name}", policy))
    if include_direct_l1:
        name = "r_dram__a_l1_qkv_l1__m_dram"
        result.append(BlockCandidate(name, ActivationResidency(
            residual="dram", attention="l1", mlp="dram",
            attention_layout="interleaved", attention_qkv_memory="attention",
        )))
    result.sort(key=lambda c: c.policy.residual_layout != "interleaved" or c.policy.mlp_layout != "interleaved")
    if include_shape_driven:
        # Expose the complete 3^3 role space.  Each role independently chooses
        # one of: DRAM-interleaved (``dram``), L1-interleaved (``l1``), or
        # shape-driven L1 core-sharded (``auto``).  The latter retains the
        # deterministic feasible-grid policy for now; all legal alternatives
        # remain available through program_candidates() for later ranking.
        auto_roles = []
        for residual in ("dram", "l1", "auto"):
            for attention in ("dram", "l1", "auto"):
                for mlp in ("dram", "l1", "auto"):
                    def role_policy(role):
                        value = {"dram": "dram", "l1": "l1", "auto": "l1"}[role]
                        layout = "width_sharded" if role == "auto" else "interleaved"
                        return value, layout, ("auto" if role == "auto" else None)

                    r_mem, r_layout, r_grid = role_policy(residual)
                    a_mem, a_layout, a_grid = role_policy(attention)
                    m_mem, m_layout, m_grid = role_policy(mlp)
                    policy = ActivationResidency(
                        residual=r_mem, residual_layout=r_layout, residual_core_grid=r_grid,
                        attention=a_mem, attention_layout=a_layout, attention_core_grid=a_grid,
                        attention_qkv_memory="dram" if a_mem == "l1" else "attention",
                        mlp=m_mem, mlp_layout=m_layout, mlp_core_grid=m_grid,
                    )
                    name = f"r_{residual}__a_{attention}__m_{mlp}"
                    auto_roles.append((name, policy))
        # Keep the QKV-in-L1 variant separate: it uses a different projection
        # kernel and is admitted only under the explicit quality policy.  Do
        # not expose it merely because the structural shape-driven registry is
        # enabled; callers must opt in to this quality-tolerant candidate.
        if os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") == "1":
            auto_roles.append(("r_dram__a_auto_qkv_l1__m_dram", ActivationResidency(
                residual="dram", attention="l1", attention_layout="width_sharded",
                attention_core_grid="auto", attention_qkv_memory="attention",
            )))
        result.extend(BlockCandidate(name, policy) for name, policy in auto_roles)
    return tuple(result)


def program_candidates(
    *,
    mlp_shapes=None,
    attention_shapes=None,
    hardware_grid=(8, 8),
    mlp_budget=262144,
    attention_budget=262144,
    capacity=None,
    input_dtype="bfloat16",
    projection_dtype="bfloat8_b",
    product_dtype="bfloat8_b",
    num_heads=1,
    num_kv_heads=1,
    head_dim=32,
    optimized=False,
    row_reduce_factor=1,
):
    """Enumerate shape-valid local grid/program candidates for ranking.

    This is deliberately separate from :func:`candidates`: the eight
    residency policies and the deterministic ``auto`` policy remain unchanged,
    while callers that have materialized local tensor shapes can retain every
    legal grid/block tuple for future measurement and cost-model ranking.
    The pure geometry helpers do not claim hardware admission; runtime
    execution must still validate each selected tuple.
    """
    result = []
    if mlp_shapes is not None:
        input_shape, col_shape, row_shape = mlp_shapes
        plans = enumerate_mlp_plans(
            input_shape, col_shape, row_shape, hardware_grid=hardware_grid,
            input_dtype=input_dtype, projection_dtype=projection_dtype,
            product_dtype=product_dtype, budget=mlp_budget, capacity=capacity,
            optimized=optimized, row_reduce_factor=row_reduce_factor,
        )
        for plan in plans:
            x, y = plan.grid
            name = (
                f"r_dram__a_dram__m_l1__grid_{x}x{y}"
                f"__blocks_{plan.gate_block_w}x{plan.down_block_w}x{plan.out_subblock_w}"
            )
            result.append(BlockCandidate(name, ActivationResidency(
                residual="dram", attention="dram", mlp="l1",
                mlp_layout="width_sharded", mlp_core_grid=plan.grid,
                mlp_gate_block_w=plan.gate_block_w,
                mlp_down_block_w=plan.down_block_w,
                mlp_out_subblock_w=plan.out_subblock_w,
            )))
    if attention_shapes is not None:
        input_shape, qkv_shape, output_shape = attention_shapes
        plans = enumerate_attention_plans(
            input_shape, qkv_shape, output_shape, hardware_grid=hardware_grid,
            input_dtype=input_dtype, projection_dtype=projection_dtype,
            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
            budget=attention_budget, capacity=capacity,
        )
        for plan in plans:
            x, y = plan.grid
            name = (
                f"r_dram__a_l1__m_dram__grid_{x}x{y}"
                f"__blocks_{plan.qkv_block_w}x{plan.output_block_w}x{plan.out_subblock_w}"
            )
            result.append(BlockCandidate(name, ActivationResidency(
                residual="dram", attention="l1", mlp="dram",
                attention_layout="width_sharded", attention_core_grid=plan.grid,
                attention_qkv_block_w=plan.qkv_block_w,
                attention_output_block_w=plan.output_block_w,
                attention_out_subblock_w=plan.out_subblock_w,
                attention_qkv_memory="dram",
            )))
    # Different factor combinations can produce the same policy; retain one
    # deterministic descriptor per policy so ranking never double-counts it.
    unique = {}
    for candidate in result:
        unique.setdefault(json.dumps(candidate.as_dict(), sort_keys=True), candidate)
    return tuple(sorted(unique.values(), key=lambda candidate: candidate.name))


def registry(include_experimental=False, include_shape_driven=False):
    result = {c.name: c for c in candidates(True, include_shape_driven=include_shape_driven)}
    for cores in (4, 8):
        name = f"r_dram__a_wo_w{cores}__m_dram"
        result[name] = BlockCandidate(name, ActivationResidency(
            residual="dram", attention="l1", mlp="dram",
            attention_layout="width_sharded", attention_core_grid=(cores, 1),
            attention_qkv_memory="dram", attention_output_block_w=2,
        ))
    if include_experimental:
        result.update({c.name: c for c in candidates(False, True) if "a_l1w2" in c.name})
    # Accuracy-recovery candidate. Keep it out of automatic selection until it
    # has passed hardware admission and received calibrated timing terms.
    name = "r_dram__a_l1_bf16__m_dram"
    result[name] = BlockCandidate(
        name,
        ActivationResidency(residual="dram", attention="l1", mlp="dram", attention_qkv_dtype="bfloat16"),
    )
    name = "r_dram__a_l1_qkv_dram__m_dram"
    result[name] = BlockCandidate(
        name,
        ActivationResidency(residual="dram", attention="l1", mlp="dram", attention_qkv_memory="dram"),
    )
    direct = candidates(include_direct_l1=True)[-1]
    result[direct.name] = direct
    return result


def timed_histories(workload):
    if not isinstance(workload, Workload) or workload.batch_size < 1 or workload.data_parallel != 1:
        raise ValueError("Block placement requires a structured DP-1 workload")
    if workload.decode_steps < 2 or len(workload.batches) != 1:
        raise ValueError("Block placement requires one batch and at least two decode iterations")
    sequence = workload.batches[0][0]
    if not sequence.prefill_length or sequence.decode_start != sequence.prompt_length:
        raise ValueError("Block placement v1 requires a complete prefilled prompt, not decode-only or resumed input")
    start = sequence.decode_start
    return tuple(start + i + 1 for i in range(1, workload.decode_steps))


def history_feature(workload, n_kv_heads, head_dim):
    histories = timed_histories(workload)
    layers = workload.attention_layers
    total = 0.0
    for history in histories:
        for layer in layers:
            effective = min(history, layer.sliding_window) if layer.sliding_window else history
            total += 2 * n_kv_heads * head_dim * math.ceil(effective / 32) * 32 * layer.kv_bytes
    return total / len(histories) / 1e6  # summed layer KV-history MB, an empirical feature


def execution_sources():
    directory = ROOT / "models/tt_transformers/tt/auto_shard"
    paths = (
        list(directory.glob("*.py"))
        + list((directory / "cost_model").glob("*.py"))
        + [
            Path(__file__),
            ROOT / "models/tt_transformers/tt/model.py",
            ROOT / "models/tt_transformers/tt/model_config.py",
            ROOT / "models/tt_transformers/tt/generator.py",
            ROOT / "models/tt_transformers/tt/common.py",
            ROOT / "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
        ]
    )
    return {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(set(paths))}


@lru_cache(maxsize=4)
def _checkpoint_hashes(path, signatures):
    return {name: file_sha(Path(path) / name) for name, *_ in signatures}


def checkpoint_identity(path):
    """Hash real weights once per process; this startup work is outside decode timing."""
    path = Path(path).resolve()
    indexes = sorted(path.glob("*.index.json"))
    if indexes:
        weights = sorted({name for p in indexes for name in json.loads(p.read_text()).get("weight_map", {}).values()})
    else:
        weights = sorted(p.name for pattern in ("*.safetensors", "pytorch_model*.bin") for p in path.glob(pattern))
    if not weights or not (path / "config.json").is_file():
        raise ValueError("Block profiles require a local HuggingFace checkpoint with config and weights")
    names = sorted(set(weights + ["config.json"] + [p.name for p in indexes]))
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
        raise ValueError("Checkpoint index contains a nonlocal weight path")
    signatures = tuple((n, (path / n).stat().st_size, (path / n).stat().st_mtime_ns) for n in names)
    return _checkpoint_hashes(str(path), signatures)


def runtime_context(args, mesh, page_config):
    import ttnn

    from .mlp_execution import runtime_identity
    from .workload_config import attention_layers_from_config

    runtime, arch = runtime_identity()
    grid = mesh.compute_with_storage_grid_size()
    return canonical(
        dict(
            model=args.base_model_name,
            checkpoint=checkpoint_identity(args.CKPT_DIR),
            dim=args.dim,
            hidden=args.hidden_dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            head_dim=args.head_dim,
            use_hf_rope=args.use_hf_rope,
            use_qk_fused=args.use_qk_fused,
            mapping_objective=os.environ.get("AUTO_SHARD_OBJECTIVE", "analytical"),
            precision=precision_identity(args),
            attention_layers=[asdict(layer) for layer in attention_layers_from_config(args)],
            mesh=list(mesh.shape),
            device_ids=list(mesh.get_device_ids()),
            host=socket.gethostname(),
            worker_grid=[grid.x, grid.y],
            arch=arch,
            runtime_sha256=runtime,
            l1_capacity=ttnn.get_max_worker_l1_unreserved_size(),
            max_seq_len=args.max_seq_len,
            batch=args.max_batch_size,
            backend="optimized" if os.environ.get("AUTO_SHARD_OPTIMIZED") == "1" else "reference",
            page_size=getattr(page_config, "block_size", None),
            pages=getattr(page_config, "max_num_blocks", None),
            host_sampling=os.environ.get("FORCE_HOST_SAMPLING") == "1",
            trace=bool(args._enable_program_trace),
            timer=TIMER,
            execution_sources=execution_sources(),
        )
    )


def precision_identity(args, n_layers=None):
    """The profile's decoder precision signature, available before device open."""
    from models.tt_transformers.tt.model_config import OpGroup, TensorGroup

    precision = []
    for layer in range(args.n_layers if n_layers is None else n_layers):
        tensors = {item.name: str(args.decoders_optimizations.get_tensor_dtype(layer, item)) for item in TensorGroup}
        kernels = {}
        for item in OpGroup:
            if item.name == "ACCURACY":  # configuration sentinel, not a kernel
                continue
            kernel = args.decoders_optimizations.get_math_fidelity(layer, item, args)
            kernels[item.name] = {
                key: str(getattr(kernel, key, None))
                for key in ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc")
            }
        precision.append(dict(tensors=tensors, kernels=kernels))
    return precision


def validate_identity(identity):
    fields = {
        "model",
        "checkpoint",
        "dim",
        "hidden",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "head_dim",
        "use_hf_rope",
        "use_qk_fused",
        "mapping_objective",
        "precision",
        "attention_layers",
        "mesh",
        "device_ids",
        "host",
        "worker_grid",
        "arch",
        "runtime_sha256",
        "l1_capacity",
        "max_seq_len",
        "batch",
        "backend",
        "page_size",
        "pages",
        "host_sampling",
        "trace",
        "timer",
        "execution_sources",
    }
    if set(identity) != fields:
        raise ValueError("Incomplete or unknown block execution identity fields")
    for name in (
        "dim",
        "hidden",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "head_dim",
        "l1_capacity",
        "max_seq_len",
        "batch",
        "page_size",
        "pages",
    ):
        if type(identity[name]) is not int or identity[name] <= 0:
            raise ValueError(f"Invalid identity {name}")
    if len(identity["precision"]) != identity["n_layers"] or len(identity["attention_layers"]) != identity["n_layers"]:
        raise ValueError("Block identity needs precision and attention metadata for every layer")
    if identity["timer"] != TIMER:
        raise ValueError("Block identity uses a different timing boundary")


def load_profile(path, require_validated=True):
    try:
        data = json.loads(Path(path).read_text())
        if data["schema"] != SCHEMA or not isinstance(data["identity"], dict):
            raise ValueError("Unsupported block profile schema")
        validate_identity(data["identity"])
        if type(data["include_shards"]) is not bool:
            raise ValueError("include_shards must be boolean")
        if "experimental_candidates" in data and type(data["experimental_candidates"]) is not bool:
            raise ValueError("experimental_candidates must be boolean")
        if "direct_l1_candidates" in data and type(data["direct_l1_candidates"]) is not bool:
            raise ValueError("direct_l1_candidates must be boolean")
        allowed = candidates(data["include_shards"], data.get("experimental_candidates", False), data.get("direct_l1_candidates", False))
        if data["candidate_registry"] != [c.as_dict() for c in allowed]:
            raise ValueError("Block candidate registry differs from this implementation")
        quality_tolerant = data.get("quality_tolerant_candidates", [])
        if (
            not isinstance(quality_tolerant, list)
            or any(type(name) is not str for name in quality_tolerant)
            or len(set(quality_tolerant)) != len(quality_tolerant)
            or not set(quality_tolerant) <= {c.name for c in allowed}
            or not set(quality_tolerant) <= {"r_dram__a_l1_qkv_l1__m_dram"}
        ):
            raise ValueError("Profile has an unsupported quality-tolerant candidate")
        if "weight_placements" in data:
            placements = data["weight_placements"]
            if not isinstance(placements, dict) or set(placements) != {"attention", "mlp"}:
                raise ValueError("Invalid recorded block weight placements")
            for placement in placements.values():
                if not isinstance(placement, dict) or set(placement) != {"intermediate_axis", "model_axis"}:
                    raise ValueError("Invalid recorded block weight placement")
                axes = list(placement.values())
                if any(axis is not None and (type(axis) is not int or axis not in (0, 1)) for axis in axes):
                    raise ValueError("Invalid recorded block weight placement axis")
                if axes[0] is not None and axes[0] == axes[1]:
                    raise ValueError("One mesh axis cannot shard both block weight dimensions")
        coefficients = data["coefficients"]
        if (
            not isinstance(coefficients, dict)
            or not coefficients
            or not set(coefficients) <= {c.name for c in allowed}
            or "r_dram__a_dram__m_dram" not in coefficients
        ):
            raise ValueError("Block profile requires eligible candidates including the DRAM baseline")
        for terms in coefficients.values():
            if (
                set(terms) != {"intercept_ms", "ms_per_mb"}
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in terms.values())
                or terms["intercept_ms"] <= 0
            ):
                raise ValueError("Invalid block latency coefficients")
        bounds = data["history_bounds"]
        if len(bounds) != 2 or any(type(v) is not int or v <= 0 for v in bounds) or bounds[0] > bounds[1]:
            raise ValueError("Invalid block history bounds")
        if data["timer"] != TIMER or data["admission_passed"] is not True:
            raise ValueError("Block profile lacks hardware admission")
        if data.get("synthetic") is not False:
            raise ValueError("Synthetic/test profiles cannot select production placement")
        if require_validated and data.get("evaluation", {}).get("passed") is not True:
            raise ValueError("Block profile has not passed held-out hardware validation")
        return data
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load block placement profile {path}: {exc}") from exc


def choose(profile, identity, workload):
    if canonical(identity) != profile["identity"]:
        return None, "execution identity differs from validated profile"
    histories = timed_histories(workload)
    if canonical([asdict(layer) for layer in workload.attention_layers]) != identity.get("attention_layers"):
        return None, "workload attention-layer/KV metadata differs from the model"
    if len(workload.attention_layers) != identity["n_layers"]:
        return None, "workload layer count differs from the model"
    lo, hi = profile["history_bounds"]
    if min(histories) < lo or max(histories) > hi:
        return None, "workload outside validated history range"
    feature = history_feature(workload, identity["n_kv_heads"], identity["head_dim"])
    allow_experimental = os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") == "1"
    quality_tolerant = set(profile.get("quality_tolerant_candidates", ()))
    valid = []
    for name, terms in profile["coefficients"].items():
        if (
            name.startswith("r_dram__a_l1w2__")
            or name in quality_tolerant
            or name in {"r_dram__a_l1_qkv_l1__m_dram", "r_dram__a_auto_qkv_l1__m_dram"}
        ) and not allow_experimental:
            continue
        candidate = registry(profile.get("experimental_candidates", False))[name]
        if not candidate.rejection_for_identity(identity) and not (
            profile.get("weight_placements") and candidate.rejection_for_weight_placement(
                identity, profile["weight_placements"]["mlp"]
            )
        ):
            valid.append((terms["intercept_ms"] + terms["ms_per_mb"] * feature, name))
    if not valid:
        return None, "no admitted candidate passes current geometry checks"
    latency, name = min(valid)
    return registry(profile.get("experimental_candidates", False))[name], dict(candidate=name, estimated_tpot_ms=latency, feature_mb=feature)


def validate_selected(profile, identity, workload, name):
    """Recheck a pre-device joint choice without selecting a different candidate."""
    if canonical(identity) != profile["identity"]:
        raise ValueError("Joint placement execution identity differs from its validated profile")
    histories = timed_histories(workload)
    if canonical([asdict(layer) for layer in workload.attention_layers]) != identity["attention_layers"]:
        raise ValueError("Joint placement attention metadata differs from its validated profile")
    lo, hi = profile["history_bounds"]
    if min(histories) < lo or max(histories) > hi:
        raise ValueError("Joint placement history is outside its validated profile")
    if name not in profile["coefficients"]:
        raise ValueError("Joint placement candidate is absent from its validated profile")
    if (
        name.startswith("r_dram__a_l1w2__")
        or name in {"r_dram__a_l1_qkv_l1__m_dram", "r_dram__a_auto_qkv_l1__m_dram"}
        or name in set(profile.get("quality_tolerant_candidates", ()))
    ) and os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") != "1":
        raise ValueError("Joint experimental attention requires explicit quality opt-in")
    candidate = registry(profile.get("experimental_candidates", False))[name]
    reason = candidate.rejection_for_identity(identity)
    if not reason and profile.get("weight_placements"):
        reason = candidate.rejection_for_weight_placement(identity, profile["weight_placements"]["mlp"])
    if reason:
        raise ValueError(f"Joint placement candidate is infeasible: {reason}")
    return candidate


def scope_rejection(args, mesh, page_config, profile=None):
    """Reject unsupported models/settings before hashing checkpoints or inspecting kernels."""
    # A profile is bound to its measured mesh by the exact identity check in
    # choose().  Use that recorded mesh here so validated multi-chip profiles
    # can reach selection without widening a profile to any other topology.
    expected_mesh = tuple(profile["identity"]["mesh"]) if profile is not None else (1, 1)
    if (
        tuple(getattr(mesh, "shape", ())) != expected_mesh
        or os.environ.get("AUTO_SHARD_OPTIMIZED") == "1"
        or getattr(args, "max_batch_size", None) != 1
        or not supports_local_placement_model(getattr(args, "base_model_name", None))
        or (
            getattr(args, "max_seq_len", None),
            getattr(page_config, "block_size", None),
            getattr(page_config, "max_num_blocks", None),
        ) not in ((1024, 64, 16), (4096, 64, 64))
        or os.environ.get("FORCE_HOST_SAMPLING") != "1"
        or not getattr(args, "_enable_program_trace", False)
        or getattr(args, "prefetcher", None) is not None
        or getattr(args, "use_hf_rope", False)
        or (not getattr(args, "use_qk_fused", False)
            and not supports_nonfused_local_attention(getattr(args, "base_model_name", None)))
        or os.environ.get("AUTO_SHARD_OBJECTIVE") not in ("memory_first", "analytical")
    ):
        return "outside block placement v1 execution scope"
    if len(args.auto_shard_workload.attention_layers) != getattr(args, "n_layers", None):
        return "workload layer count differs from the model"
    return None


def unvalidated_overrides(extra_allowed=()):
    allowed_auto = {
        "AUTO_SHARD_OBJECTIVE",
        "AUTO_SHARD_OPTIMIZED",
        "AUTO_SHARD_BLOCK_COST_MODEL",
        "AUTO_SHARD_LOCAL_COST_PROFILE",
        "AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY",
        "AUTO_SHARD_INCLUDE_SHAPE_DRIVEN",  # opt-in profile-free shape/capacity candidates
        "AUTO_SHARD_JOINT_SELECTION",  # selector routing only; =0 keeps independent placement available
        "AUTO_SHARD_LOCAL_COST_MODEL",  # analytical local selector: unified (default), calibrated_di, or legacy
        *extra_allowed,
    }
    overrides = [
        key
        for key in os.environ
        if key.startswith(("MLP_FF", "ATTN_", "FORCE_ATTN", "FORCE_MLP"))
        or key.startswith("AUTO_SHARD_") and key not in allowed_auto
    ]
    overrides += [
        key
        for key in ("AUTO_SHARD_NO_CCL", "AUTO_SHARD_FUSE_RS", "PAD_MLP_CORES", "TT_METAL_DEVICE_PROFILER")
        if os.environ.get(key, "0") != "0"
    ]
    return sorted(set(overrides))


def maybe_select(args, mesh, page_config):
    path = os.environ.get("AUTO_SHARD_BLOCK_COST_MODEL")
    if not path:
        return
    if os.environ.get("AUTO_SHARD_MLP_COST_MODEL"):
        raise ValueError("Choose AUTO_SHARD_BLOCK_COST_MODEL or AUTO_SHARD_MLP_COST_MODEL, not both")
    if getattr(args, "_block_execution_resolved", False):
        raise ValueError("Block placement is frozen; construct a new model for another workload")
    args._block_execution_resolved = True

    def skipped(reason):
        args.block_execution_decision = dict(reason=reason)
        print(f"auto-shard: block placement skipped: {reason}")

    if manual_requested(
        getattr(args, "auto_shard_residency", None), getattr(args, "auto_shard_residency_explicit", None)
    ):
        skipped("explicit manual placement")
        return
    profile = load_profile(path)
    try:
        timed_histories(getattr(args, "auto_shard_workload", None))
    except ValueError as exc:
        skipped(str(exc))
        return
    reason = scope_rejection(args, mesh, page_config, profile)
    if reason:
        skipped(reason)
        return
    overrides = unvalidated_overrides()
    if overrides:
        skipped(f"unvalidated execution overrides: {sorted(overrides)}")
        return
    identity = runtime_context(args, mesh, page_config)
    if identity["arch"] != "wormhole_b0":
        skipped("block placement v1 requires Wormhole hardware")
        return
    candidate, decision = choose(profile, identity, args.auto_shard_workload)
    if candidate is None:
        skipped(decision)
        return
    args.auto_shard_residency = candidate.policy
    args.block_execution_decision = decision
    print(f"auto-shard: block placement {candidate.name}, estimated TPOT {decision['estimated_tpot_ms']:.4f} ms")
