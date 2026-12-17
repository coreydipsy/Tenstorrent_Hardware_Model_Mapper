"""Explicit decode attention projection sharding; independent of model names.

Head creation, rotary, SDPA and cache kernels retain their required layouts.
This candidate selects actual QKV/Wo matmul programs and stages their outputs.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import ceil, prod
from loguru import logger

from .mlp_local_layout import WORKSPACE_RESERVE, local_shape, tile_bytes, width_config
from .width_shard_cost import attention_grid_cost, record_program_execution


class AttentionLayoutError(ValueError):
    """Unsupported manual geometry/capacity; safe candidate rejection."""


def _is_l1_circular_buffer_overlap(error):
    """Return true only for TTNN's deterministic static-CB/L1 overlap error."""
    message = str(error).lower()
    return "statically allocated circular buffers" in message and "clash with l1 buffers" in message


def _divisors(value, limit=None):
    if type(value) is not int or value <= 0:
        return ()
    limit = value if limit is None else min(value, limit)
    return tuple(i for i in range(1, limit + 1) if value % i == 0)


def legal_attention_core_grids(widths, hardware_grid=(8, 8), tile=32):
    """Enumerate rectangular grids compatible with actual local projections."""
    if len(hardware_grid) != 2 or any(type(v) is not int or v <= 0 for v in hardware_grid):
        raise AttentionLayoutError("Invalid hardware core grid")
    if not widths or any(type(v) is not int or v <= 0 for v in widths):
        raise AttentionLayoutError("Attention widths must be positive integers")
    max_cores = min(widths) // tile
    grids = []
    for x in range(1, hardware_grid[0] + 1):
        for y in range(1, hardware_grid[1] + 1):
            cores = x * y
            if cores <= max_cores and all(width % (cores * tile) == 0 for width in widths):
                grids.append((x, y))
    return tuple(grids)


def enumerate_attention_plans(
    input_shape,
    qkv_shape,
    output_shape,
    hardware_grid=(8, 8),
    input_dtype="bfloat16",
    projection_dtype="bfloat8_b",
    num_heads=1,
    num_kv_heads=1,
    head_dim=32,
    budget=262144,
    capacity=None,
):
    """Return geometry-valid attention projection plans for local tensor shapes.

    This enumerates legal grid and block factors only.  TTNN program-resource
    feasibility remains a separate hardware validation step.
    """
    k, n = qkv_shape[-2:]
    h, o = output_shape[-2:]
    grids = legal_attention_core_grids((k, n, h, o), hardware_grid)
    plans = []
    for grid in grids:
        cores = prod(grid)
        qkv_tiles = k // (cores * 32)
        output_tiles = h // (cores * 32)
        out_tiles = o // (cores * 32)
        for qkv_block in _divisors(qkv_tiles, 8):
            for output_block in _divisors(output_tiles, 8):
                for subblock in _divisors(min(output_tiles, out_tiles), 8):
                    try:
                        plan = plan_attention(
                            input_shape,
                            qkv_shape,
                            output_shape,
                            grid,
                            input_dtype,
                            projection_dtype,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            budget,
                            qkv_block,
                            output_block,
                            subblock,
                        )
                    except AttentionLayoutError:
                        continue
                    if capacity is not None and plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes > capacity:
                        continue
                    plans.append(plan)
    return tuple(plans)


def select_attention_plan(
    input_shape,
    qkv_shape,
    output_shape,
    hardware_grid=(8, 8),
    input_dtype="bfloat16",
    projection_dtype="bfloat8_b",
    num_heads=1,
    num_kv_heads=1,
    head_dim=32,
    budget=262144,
    capacity=None,
    qkv_sharded=True,
    fp32_dest_acc_en=True,
):
    """Select the lowest modeled-cost feasible grid and existing matmul program."""
    return _select_attention_plan_cached(
        tuple(input_shape), tuple(qkv_shape), tuple(output_shape), tuple(hardware_grid),
        input_dtype, projection_dtype, num_heads, num_kv_heads, head_dim,
        budget, capacity, qkv_sharded, fp32_dest_acc_en,
    )


@lru_cache(maxsize=512)
def _select_attention_plan_cached(
    input_shape, qkv_shape, output_shape, hardware_grid, input_dtype,
    projection_dtype, num_heads, num_kv_heads, head_dim, budget, capacity,
    qkv_sharded, fp32_dest_acc_en=True,
):
    plans = enumerate_attention_plans(
        input_shape, qkv_shape, output_shape, hardware_grid, input_dtype,
        projection_dtype, num_heads, num_kv_heads, head_dim, budget, capacity,
    )
    if not plans:
        raise AttentionLayoutError("No feasible attention core grid/program plan")
    if fp32_dest_acc_en:
        filtered = tuple(plan for plan in plans if plan.out_subblock_w <= 4)
        if filtered:
            plans = filtered
    rated = []
    for plan in plans:
        estimate = attention_grid_cost(
            input_shape,
            qkv_shape,
            output_shape,
            plan.grid,
            input_dtype_bytes=tile_bytes(input_dtype) / 1024,
            projection_dtype_bytes=tile_bytes(projection_dtype) / 1024,
            qkv_block_w=plan.qkv_block_w,
            output_block_w=plan.output_block_w,
            out_subblock_w=plan.out_subblock_w,
            qkv_sharded=qkv_sharded,
            fp32_dest_acc_en=fp32_dest_acc_en,
        )
        rated.append((
            estimate.predicted_seconds,
            estimate.noc_seconds,
            estimate.local_l1_seconds,
            -(plan.qkv_block_w + plan.output_block_w),
            -plan.out_subblock_w,
            plan.grid,
            plan.tensor_peak_bytes_per_core,
            plan,
        ))
    return min(rated, key=lambda row: row[:-1])[-1]


def qkv_dtype(module):
    """Resolve the explicit QKV precision policy without changing other collectives."""
    import ttnn

    return ttnn.bfloat16 if module.residency.attention_qkv_dtype == "bfloat16" else module.ccl_dtype


def interleaved_l1_qkv_program(module, x, weight):
    """Pin the supported decode QKV matmul program for direct interleaved L1.

    On Wormhole, TTNN's automatic L1 choice produced different raw QKV values
    from the DRAM baseline. The same explicit 2D multicast program
    produced matching first-block tensors with DRAM and L1 on Qwen2.5-1.5B.
    This is a program choice, not a claim of universal numerical admission.
    """
    import ttnn

    grid = module.mesh_device.compute_with_storage_grid_size()
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=max(1, ceil(x.shape[-2] / 32 / grid.y)),
        per_core_N=max(1, ceil(weight.shape[-1] / 32 / grid.x)),
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


@dataclass(frozen=True)
class AttentionPlan:
    grid: tuple
    input_width: int
    qkv_width: int
    head_width: int
    output_width: int
    tensor_peak_bytes_per_core: int
    tensor_budget_bytes: int
    stages: tuple
    workspace_reserve_bytes: int = WORKSPACE_RESERVE
    qkv_block_w: int = 1
    output_block_w: int = 1
    out_subblock_w: int = 1

    def as_dict(self):
        return asdict(self)


def plan_attention(
    input_shape,
    qkv_shape,
    output_shape,
    grid,
    input_dtype,
    projection_dtype,
    num_heads,
    num_kv_heads,
    head_dim,
    budget,
    qkv_block_w=1,
    output_block_w=1,
    out_subblock_w=1,
):
    """Check local padded geometry and an estimated live activation envelope.

    No timing coefficients or model identifiers enter eligibility. Workspace is
    heuristic headroom; external allocations and fragmentation remain runtime
    constraints, just as for the existing MLP candidate.
    """
    if not isinstance(grid, (tuple, list)) or len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid):
        raise AttentionLayoutError("Invalid attention core grid")
    if type(budget) is not int or budget <= 0:
        raise AttentionLayoutError("Invalid attention tensor budget")
    if any(type(v) is not int or v <= 0 for v in (num_heads, num_kv_heads, head_dim)):
        raise AttentionLayoutError("Attention head geometry must contain positive integers")
    if num_heads % num_kv_heads or head_dim % 32:
        raise AttentionLayoutError("Attention requires grouped/MHA heads and tile-aligned head width")
    if min(len(input_shape), len(qkv_shape), len(output_shape)) < 2:
        raise AttentionLayoutError("Attention local shapes require at least two dimensions")
    height = prod(input_shape[:-1])
    if height <= 0 or height % 32 or prod(qkv_shape[:-2]) != 1 or prod(output_shape[:-2]) != 1:
        raise AttentionLayoutError("Sharded attention requires tile-aligned local height and unbatched weights")
    m_tiles = height // 32
    k, n = qkv_shape[-2:]
    h, o = output_shape[-2:]
    if input_shape[-1] != k or n != (num_heads + 2 * num_kv_heads) * head_dim or h != num_heads * head_dim:
        raise AttentionLayoutError("Attention input/weight/head contractions do not match")
    cores = prod(grid)
    if any(w <= 0 or w % (cores * 32) for w in (k, n, h, o)):
        raise AttentionLayoutError("Attention local projection widths must divide the core grid in whole tiles")
    if any(type(v) is not int or v <= 0 for v in (qkv_block_w, output_block_w, out_subblock_w)):
        raise AttentionLayoutError("Attention program blocks must be positive integers")
    if out_subblock_w > 8 or n // (cores * 32) % out_subblock_w or o // (cores * 32) % out_subblock_w:
        raise AttentionLayoutError(
            "Attention output subblock must divide each output shard and use at most eight tiles"
        )
    if k // (cores * 32) % qkv_block_w or h // (cores * 32) % output_block_w:
        raise AttentionLayoutError("Attention contraction block must divide each input shard in tiles")
    i = m_tiles * (k // (cores * 32)) * tile_bytes(input_dtype)
    qkv = m_tiles * (n // (cores * 32)) * tile_bytes(projection_dtype)
    qkv_bf16 = m_tiles * (n // (cores * 32)) * tile_bytes("bfloat16")
    heads = m_tiles * (h // (cores * 32)) * tile_bytes("bfloat16")
    out = m_tiles * (o // (cores * 32)) * tile_bytes(projection_dtype)
    # Include converted input/output overlap and mandatory BF16 head staging.
    stages = (
        ("qkv", 2 * i + 2 * qkv),
        ("head_staging", qkv + 2 * qkv_bf16),
        ("output_projection", 2 * heads + 2 * out),
        ("output_staging", 3 * out),
    )
    peak = max(v for _, v in stages)
    if peak > budget:
        raise AttentionLayoutError(f"Attention tensor envelope {peak} bytes/core exceeds budget {budget}")
    return AttentionPlan(
        tuple(grid), k, n, h, o, peak, budget, stages,
        WORKSPACE_RESERVE, qkv_block_w, output_block_w, out_subblock_w,
    )


def validate_scope(module, optimized=False):
    if module.residency.attention_layout == "interleaved":
        return
    if optimized:
        raise AttentionLayoutError("Core-sharded attention projections currently require the reference backend")
    bounds = module.mesh_device.compute_with_storage_grid_size()
    grid = module.residency.attention_core_grid
    if grid == "auto":
        return
    if grid[0] > bounds.x or grid[1] > bounds.y:
        raise AttentionLayoutError(f"Attention grid {grid} exceeds physical grid {(bounds.x, bounds.y)}")


def projection(module, x, weight, kernel, bias=None, output=False):
    """Run an explicit width-sharded matmul, returning L1 interleaved staging.

    Borrowed input/weight/bias are never freed here. Temporary conversions are
    owned by this function. Existing attention handles head and collective stages.
    """
    import ttnn

    validate_scope(module)
    policy = module.residency
    grid = policy.attention_core_grid
    # Preserve the explicit policy diagnostic before geometry validation.  The
    # FP32 destination accumulator has a stricter subblock limit than the
    # generic matmul geometry, and callers rely on this being reported as a
    # precision/program constraint rather than an incidental divisibility
    # failure.  Auto plans are filtered below and checked again after choice.
    if grid != "auto" and getattr(kernel, "fp32_dest_acc_en", False) and policy.attention_out_subblock_w > 4:
        raise AttentionLayoutError("FP32 attention accumulation requires an output subblock of at most four tiles")
    if not output or not hasattr(module, "attention_local_layout_plan"):
        input_shape = local_shape(x) if not output else (1, 1, 32, local_shape(module.wqkv)[-2])
        bounds = module.mesh_device.compute_with_storage_grid_size()
        capacity = ttnn.get_max_worker_l1_unreserved_size()
        if grid == "auto":
            plan = select_attention_plan(
                input_shape,
                local_shape(module.wqkv),
                local_shape(module.wo),
                hardware_grid=(bounds.x, bounds.y),
                input_dtype=x.dtype if not output else ttnn.bfloat16,
                projection_dtype=qkv_dtype(module),
                num_heads=module.n_local_heads,
                num_kv_heads=module.n_local_kv_heads,
                head_dim=module.head_dim,
                budget=policy.attention_l1_tensor_budget_bytes,
                capacity=capacity,
                qkv_sharded=policy.attention_qkv_memory == "attention",
            )
            grid = plan.grid
            logger.info(
                "auto-shard attention grid: input_shape={} qkv_shape={} output_shape={} "
                "selected={} estimated_bytes_per_core={} capacity={} blocks=({}, {}, {})",
                input_shape, local_shape(module.wqkv), local_shape(module.wo), plan.grid,
                plan.tensor_peak_bytes_per_core, capacity, plan.qkv_block_w,
                plan.output_block_w, plan.out_subblock_w,
            )
        else:
            if grid[0] > bounds.x or grid[1] > bounds.y:
                raise AttentionLayoutError(f"Attention grid {grid} exceeds physical grid {(bounds.x,bounds.y)}")
            plan = plan_attention(
                input_shape,
                local_shape(module.wqkv),
                local_shape(module.wo),
                grid,
                x.dtype if not output else ttnn.bfloat16,
                qkv_dtype(module),
                module.n_local_heads,
                module.n_local_kv_heads,
                module.head_dim,
                policy.attention_l1_tensor_budget_bytes,
                policy.attention_qkv_block_w,
                policy.attention_output_block_w,
                policy.attention_out_subblock_w,
            )
        if plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes > capacity:
            raise AttentionLayoutError("Attention tensor envelope plus workspace reserve exceeds unreserved L1")
        module.attention_local_layout_plan = plan
    else:
        grid = module.attention_local_layout_plan.grid
    plan = module.attention_local_layout_plan
    if getattr(kernel, "fp32_dest_acc_en", False) and plan.out_subblock_w > 4:
        raise AttentionLayoutError("FP32 attention accumulation requires an output subblock of at most four tiles")
    shape = local_shape(x)
    weight_shape = local_shape(weight)
    height = prod(shape[:-1])
    if height <= 0 or height % 32 or shape[-1] != weight_shape[-2] or shape[-1] % (prod(grid) * 32):
        raise AttentionLayoutError("Attention projection input is incompatible with the requested shard grid")
    m_tiles = height // 32
    config = width_config(shape, grid)
    sharded = ttnn.to_memory_config(x, config)
    n = weight_shape[-1]
    out_config = width_config((height, n), grid)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=plan.output_block_w if output else plan.qkv_block_w,
        out_subblock_h=1,
        out_subblock_w=plan.out_subblock_w,
        per_core_M=m_tiles,
        per_core_N=n // (32 * prod(grid)),
        fuse_batch=True,
        mcast_in0=True,
    )
    fallback = False
    try:
        result = ttnn.linear(
            sharded,
            weight,
            bias=bias,
            dtype=module.ccl_dtype if output else qkv_dtype(module),
            compute_kernel_config=kernel,
            program_config=pc,
            memory_config=out_config,
        )
    except Exception as error:
        # Preserve the explicit geometry when it works, but use TTNN's
        # native program selection for static CB/L1 conflicts.  Unrelated
        # kernel and allocator failures remain visible to the caller.
        if not _is_l1_circular_buffer_overlap(error):
            raise
        fallback = True
        result = ttnn.linear(
            sharded,
            weight,
            bias=bias,
            dtype=module.ccl_dtype if output else qkv_dtype(module),
            compute_kernel_config=kernel,
            program_config=None,
            memory_config=out_config,
        )
        fallback_error = error
    else:
        fallback_error = None
    record_program_execution(
        module,
        stage="output_projection" if output else "qkv_projection",
        requested_grid=grid,
        program_config=pc,
        output_width_tiles=n // 32,
        fallback=fallback,
        error=fallback_error,
    )
    if result.memory_config() != out_config:
        raise RuntimeError("Attention projection ignored the requested shard layout")
    staged = ttnn.to_memory_config(result, ttnn.L1_MEMORY_CONFIG)
    if staged is not result:
        ttnn.deallocate(result)
    if sharded is not x:
        ttnn.deallocate(sharded)
    return staged
