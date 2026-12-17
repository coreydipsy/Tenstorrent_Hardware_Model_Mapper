# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Supported local decode MLP candidate; independent of mesh placement/ranking."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import prod
from loguru import logger
from .width_shard_cost import mlp_grid_cost, record_program_execution

WORKSPACE_RESERVE = 1024 * 1024  # Heuristic headroom, not a measured CB requirement.


class MLPLayoutError(ValueError):
    """Unsupported manual geometry/capacity; safe candidate rejection."""


def _is_l1_circular_buffer_overlap(error):
    """Return true only for TTNN's deterministic static-CB/L1 overlap error."""
    return "statically allocated circular buffers" in str(error).lower() and "clash with l1 buffers" in str(error).lower()


def _divisors(value, limit=None):
    """Return positive divisors in ascending order without importing TTNN."""
    if type(value) is not int or value <= 0:
        return ()
    limit = value if limit is None else min(value, limit)
    return tuple(i for i in range(1, limit + 1) if value % i == 0)


def legal_core_grids(widths, hardware_grid=(8, 8), tile=32):
    """Enumerate rectangular core grids compatible with local width tiles.

    ``widths`` are the actual per-device widths, not global model dimensions.
    Both grid orientation and all factor counts within the physical compute
    grid are considered.  This is deliberately a pure geometry helper; L1
    capacity and program-resource checks remain in ``plan_mlp``.
    """
    if len(hardware_grid) != 2 or any(type(v) is not int or v <= 0 for v in hardware_grid):
        raise MLPLayoutError("Invalid hardware core grid")
    if not widths or any(type(v) is not int or v <= 0 for v in widths):
        raise MLPLayoutError("MLP widths must be positive integers")
    max_cores = min(widths) // tile
    grids = []
    for x in range(1, hardware_grid[0] + 1):
        for y in range(1, hardware_grid[1] + 1):
            cores = x * y
            if cores <= max_cores and all(width % (cores * tile) == 0 for width in widths):
                grids.append((x, y))
    return tuple(grids)


def _block_factors(local_tiles, maximum):
    return tuple(i for i in _divisors(local_tiles, maximum) if i > 0)


def enumerate_mlp_plans(
    input_shape,
    col_shape,
    row_shape,
    hardware_grid=(8, 8),
    input_dtype="bfloat16",
    projection_dtype="bfloat8_b",
    product_dtype="bfloat8_b",
    budget=262144,
    capacity=None,
    optimized=False,
    row_reduce_factor=1,
    workspace_reserve=WORKSPACE_RESERVE,
):
    """Return all geometry-valid MLP plans for the supplied local tensors.

    The returned plans are candidates for later hardware probing; this helper
    does not claim that a TTNN program will compile.  ``capacity`` optionally
    filters the conservative tensor-plus-workspace estimate, while leaving the
    caller free to retain plans rejected only by that estimate for diagnostics.
    """
    if len(input_shape) < 1 or len(col_shape) < 2 or len(row_shape) < 2:
        raise MLPLayoutError("MLP shapes must have rank and matrix dimensions")
    k, n, o = input_shape[-1], col_shape[-1], row_shape[-1]
    h = n // 2 if optimized else n
    grids = legal_core_grids((k, h, o), hardware_grid)
    plans = []
    for grid in grids:
        cores = prod(grid)
        gate_tiles = k // (cores * 32)
        down_tiles = h // (cores * 32)
        out_tiles = o // (cores * 32)
        for gate_block in _block_factors(gate_tiles, 8):
            for down_block in _block_factors(down_tiles, 8):
                for subblock in _block_factors(min(n // (cores * 32), out_tiles), 8):
                    try:
                        plan = plan_mlp(
                            input_shape,
                            col_shape,
                            row_shape,
                            grid,
                            input_dtype,
                            projection_dtype,
                            product_dtype,
                            budget,
                            optimized,
                            row_reduce_factor,
                            gate_block,
                            down_block,
                            subblock,
                        )
                    except MLPLayoutError:
                        continue
                    if capacity is not None and plan.tensor_peak_bytes_per_core + workspace_reserve > capacity:
                        continue
                    plans.append(plan)
    return tuple(plans)


def select_mlp_plan(
    input_shape,
    col_shape,
    row_shape,
    hardware_grid=(8, 8),
    input_dtype="bfloat16",
    projection_dtype="bfloat8_b",
    product_dtype="bfloat8_b",
    budget=262144,
    capacity=None,
    optimized=False,
    row_reduce_factor=1,
    workspace_reserve=WORKSPACE_RESERVE,
):
    """Select the lowest modeled-cost feasible grid and existing matmul program.

    ``enumerate_mlp_plans`` remains the source of legal choices.  Every plan is
    ranked from the shared analytical execution model; timing observations are
    deliberately not inputs to this decision.
    """
    # Joint enumeration can ask for the same local MLP mapping for several
    # residual/attention policies. Cache the shape-only result so the complete
    # search does not repeat identical divisor and roofline calculations.
    return _select_mlp_plan_cached(
        tuple(input_shape), tuple(col_shape), tuple(row_shape), tuple(hardware_grid),
        input_dtype, projection_dtype, product_dtype, budget, capacity, optimized,
        row_reduce_factor, workspace_reserve,
    )


@lru_cache(maxsize=512)
def _select_mlp_plan_cached(
    input_shape, col_shape, row_shape, hardware_grid, input_dtype,
    projection_dtype, product_dtype, budget, capacity, optimized,
    row_reduce_factor, workspace_reserve,
):
    plans = enumerate_mlp_plans(
        input_shape, col_shape, row_shape, hardware_grid, input_dtype,
        projection_dtype, product_dtype, budget, capacity, optimized,
        row_reduce_factor, workspace_reserve,
    )
    if not plans:
        raise MLPLayoutError("No feasible MLP core grid/program plan")
    rated = []
    for plan in plans:
        estimate = mlp_grid_cost(
            input_shape,
            col_shape,
            row_shape,
            plan.grid,
            input_dtype_bytes=tile_bytes(input_dtype) / 1024,
            projection_dtype_bytes=tile_bytes(projection_dtype) / 1024,
            product_dtype_bytes=tile_bytes(product_dtype) / 1024,
            optimized=optimized,
            gate_block_w=plan.gate_block_w,
            down_block_w=plan.down_block_w,
            out_subblock_w=plan.out_subblock_w,
        )
        rated.append((
            estimate.predicted_seconds,
            estimate.noc_seconds,
            estimate.local_l1_seconds,
            -(plan.gate_block_w + plan.down_block_w),
            -plan.out_subblock_w,
            plan.grid,
            plan.tensor_peak_bytes_per_core,
            plan,
        ))
    return min(rated, key=lambda row: row[:-1])[-1]



def tile_bytes(dtype):
    name = str(dtype).rsplit(".", 1)[-1].lower()
    sizes = {"bfloat16": 2048, "bf16": 2048, "bfloat8_b": 1088, "bf8": 1088, "bfloat4_b": 576, "bf4": 576}
    if name not in sizes:
        raise MLPLayoutError(f"Unsupported MLP local-layout dtype {dtype}")
    return sizes[name]


@dataclass(frozen=True)
class MLPPlan:
    grid: tuple
    input_width: int
    hidden_width: int
    output_width: int
    result_width: int
    optimized: bool
    tensor_peak_bytes_per_core: int
    tensor_budget_bytes: int
    stages: tuple
    workspace_reserve_bytes: int = WORKSPACE_RESERVE
    gate_block_w: int = 1
    down_block_w: int = 1
    out_subblock_w: int = 1

    def as_dict(self):
        return asdict(self)


def plan_mlp(
    input_shape,
    col_shape,
    row_shape,
    grid,
    input_dtype,
    projection_dtype,
    product_dtype,
    budget,
    optimized=False,
    row_reduce_factor=1,
    gate_block_w=1,
    down_block_w=1,
    out_subblock_w=1,
):
    """Pure candidate geometry and conservative live-tensor envelope, per core.

    Interleaved staging is pessimistically charged as if spread over only the
    selected compute cores. Each stage sums potentially overlapping allocations.
    External live buffers/fragmentation are excluded; runtime remains authoritative.
    """
    if len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid):
        raise MLPLayoutError("Invalid MLP core grid")
    if type(budget) is not int or budget <= 0:
        raise MLPLayoutError("Invalid MLP tensor budget")
    height = prod(input_shape[:-1])
    k = input_shape[-1]
    n = col_shape[-1]
    h = n // 2 if optimized else n
    o = row_shape[-1]
    if height <= 0 or height % 32 or prod(col_shape[:-2]) != 1 or prod(row_shape[:-2]) != 1:
        raise MLPLayoutError("Core-sharded MLP requires tile-aligned local height and unbatched weights")
    m_tiles = height // 32
    if col_shape[-2] != k or row_shape[-2] != h or optimized and n % 2:
        raise MLPLayoutError("MLP local weight/input contractions do not match")
    if type(row_reduce_factor) is not int or row_reduce_factor <= 0:
        raise MLPLayoutError("Invalid MLP row-reduction factor")
    cores = prod(grid)
    if o % (row_reduce_factor * cores * 32):
        raise MLPLayoutError("Post-reduce-scatter MLP width cannot use requested core grid")
    if any(w <= 0 or w % (cores * 32) for w in (k, h, o)):
        raise MLPLayoutError("MLP local input/hidden/output widths must divide the grid in whole tiles")
    if any(type(v) is not int or v <= 0 for v in (gate_block_w, down_block_w, out_subblock_w)):
        raise MLPLayoutError("MLP program blocks must be positive integers")
    if out_subblock_w > 8:
        raise MLPLayoutError("MLP output subblock exceeds eight tiles")
    if k // (cores * 32) % gate_block_w or h // (cores * 32) % down_block_w:
        raise MLPLayoutError("MLP contraction block must divide each input shard in tiles")
    if n // (cores * 32) % out_subblock_w or o // (cores * 32) % out_subblock_w:
        raise MLPLayoutError("MLP output subblock must divide each output shard in tiles")
    i = m_tiles * (k // (cores * 32)) * tile_bytes(input_dtype)
    gate = m_tiles * (h // (cores * 32)) * tile_bytes(projection_dtype)
    product = m_tiles * (h // (cores * 32)) * tile_bytes(product_dtype)
    out = m_tiles * (o // (cores * 32)) * tile_bytes(projection_dtype)
    stages = [
        ("input_conversion", 2 * i),
        ("gate_up", i + 2 * gate),
        ("product", 2 * gate + product),
        ("down", product + 2 * out),
        ("output_staging", 3 * out),
    ]
    if optimized:
        stages.append(("fused_split_staging", 6 * gate))
    # Active collectives may need a source, interleaved send/result and reshared output.
    stages.append(("collective_staging", 4 * max(gate, out)))
    peak = max(v for _, v in stages)
    if peak > budget:
        raise MLPLayoutError(f"MLP local tensor envelope {peak} bytes/core exceeds budget {budget}; stages={stages}")
    return MLPPlan(
        tuple(grid), k, h, o, o // row_reduce_factor, optimized, peak, budget, tuple(stages),
        WORKSPACE_RESERVE, gate_block_w, down_block_w, out_subblock_w,
    )


def local_shape(tensor):
    import ttnn

    shapes = {tuple(t.padded_shape) for t in ttnn.get_device_tensors(tensor)}
    if len(shapes) != 1:
        raise MLPLayoutError("MLP local layout requires identical padded device shapes")
    return shapes.pop()


def width_config(shape, grid):
    import ttnn

    return ttnn.create_sharded_memory_config(
        (prod(shape[:-1]), shape[-1] // prod(grid)),
        core_grid=ttnn.CoreGrid(x=grid[0], y=grid[1]),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def execute(module, x, optimized=False):
    """Run actual sharded linears/product, staging only at unsupported boundaries."""
    import ttnn
    from models.tt_transformers.tt.auto_shard.ccl_auto_shard import all_reduce

    policy = module.residency
    bounds = module.mesh_device.compute_with_storage_grid_size()
    col = module.w1_w3 if optimized else module.w1
    shape = local_shape(x)
    col_shape = local_shape(col)
    row_shape = local_shape(module.w2)
    if not optimized and local_shape(module.w3) != col_shape:
        raise MLPLayoutError("MLP gate/up local shapes differ")
    product_dtype = module.activation_dtype or ttnn.bfloat8_b
    mesh_shape = tuple(module.mesh_device.shape)
    row_axis = module.sharding.reduce_row_over
    row_reduce_factor = mesh_shape[row_axis] if row_axis is not None and 1 in mesh_shape else 1
    capacity = ttnn.get_max_worker_l1_unreserved_size()
    grid = policy.mlp_core_grid
    if grid == "auto":
        plan = select_mlp_plan(
            shape,
            col_shape,
            row_shape,
            hardware_grid=(bounds.x, bounds.y),
            input_dtype=x.dtype,
            projection_dtype=module.ccl_dtype,
            product_dtype=product_dtype,
            budget=policy.mlp_l1_tensor_budget_bytes,
            capacity=capacity,
            optimized=optimized,
            row_reduce_factor=row_reduce_factor,
        )
        grid = plan.grid
        logger.info(
            "auto-shard MLP grid: input_shape={} col_shape={} row_shape={} "
            "selected={} estimated_bytes_per_core={} capacity={} blocks=({}, {}, {})",
            shape, col_shape, row_shape, plan.grid, plan.tensor_peak_bytes_per_core,
            capacity, plan.gate_block_w, plan.down_block_w, plan.out_subblock_w,
        )
    else:
        if grid[0] > bounds.x or grid[1] > bounds.y:
            raise MLPLayoutError(f"MLP grid {grid} exceeds physical grid {(bounds.x,bounds.y)}")
        plan = plan_mlp(
            shape,
            col_shape,
            row_shape,
            grid,
            x.dtype,
            module.ccl_dtype,
            product_dtype,
            policy.mlp_l1_tensor_budget_bytes,
            optimized,
            row_reduce_factor=row_reduce_factor,
            gate_block_w=policy.mlp_gate_block_w,
            down_block_w=policy.mlp_down_block_w,
            out_subblock_w=policy.mlp_out_subblock_w,
        )
    if plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes > capacity:
        raise MLPLayoutError(f"MLP tensor envelope plus workspace reserve exceeds unreserved L1 ({capacity} bytes/core)")
    module.local_layout_plan = plan
    gate_block_w = plan.gate_block_w
    down_block_w = plan.down_block_w
    out_subblock_w = plan.out_subblock_w

    def move_owned(tensor, config):
        if tensor.memory_config() == config:
            return tensor
        moved = ttnn.to_memory_config(tensor, config)
        ttnn.deallocate(tensor)
        return moved

    def shard(tensor):
        shape = local_shape(tensor)
        if prod(shape[:-1]) <= 0 or prod(shape[:-1]) % 32 or shape[-1] % (prod(grid) * 32):
            raise MLPLayoutError(f"Post-collective MLP shape {shape} is incompatible with grid {grid}")
        return move_owned(tensor, width_config(shape, grid))

    def linear(tensor, weight, kernel, down=False):
        t_shape = local_shape(tensor)
        m_tiles = prod(t_shape[:-1]) // 32
        n = local_shape(weight)[-1]
        pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=grid,
            in0_block_w=down_block_w if down else gate_block_w,
            out_subblock_h=1,
            out_subblock_w=out_subblock_w,
            per_core_M=m_tiles,
            per_core_N=n // (32 * prod(grid)),
            fuse_batch=True,
            mcast_in0=True,
        )
        config = width_config((prod(t_shape[:-1]), n), grid)
        fallback = False
        try:
            result = ttnn.linear(
                tensor,
                weight,
                dtype=module.ccl_dtype,
                compute_kernel_config=kernel,
                program_config=pc,
                memory_config=config,
            )
        except Exception as error:
            # Let TTNN choose a legal matmul program when the explicit 1-D
            # program's static circular buffers overlap the requested L1
            # output.  Do not mask unrelated kernel or allocator failures.
            if not _is_l1_circular_buffer_overlap(error):
                raise
            fallback = True
            result = ttnn.linear(
                tensor,
                weight,
                dtype=module.ccl_dtype,
                compute_kernel_config=kernel,
                program_config=None,
                memory_config=config,
            )
            fallback_error = error
        else:
            fallback_error = None
        record_program_execution(
            module,
            stage="down" if down else ("gate_up_fused" if optimized else "gate_or_up"),
            requested_grid=grid,
            program_config=pc,
            output_width_tiles=n // 32,
            fallback=fallback,
            error=fallback_error,
        )
        if result.memory_config() != config:
            raise RuntimeError("MLP matmul ignored requested shard layout")
        return result

    def reduce(tensor, axis, replicate, label):
        if axis is None or module.mesh_device.shape[axis] == 1:
            return tensor
        tensor = move_owned(tensor, ttnn.L1_MEMORY_CONFIG)
        reduced = all_reduce(
            tensor,
            module.mesh_device,
            axis,
            replicate=replicate,
            dtype=module.ccl_dtype,
            topology=module.ccl_topology,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            label=label,
        )
        # CCL may return its input (explicit diagnostic no-CCL mode).
        if reduced is not tensor:
            ttnn.deallocate(tensor)
        return shard(reduced)

    # The legacy MLP owns its prepared input and frees it after its projections.
    # Preserve that convention, but a memory conversion itself never force-frees aliases.
    owned_x = x
    owns_original = x.memory_config() == ttnn.L1_MEMORY_CONFIG
    x = ttnn.to_memory_config(x, width_config(shape, grid)) if x.memory_config() != width_config(shape, grid) else x
    if owned_x is not x and owns_original:
        ttnn.deallocate(owned_x)

    def release_input():
        if x is not owned_x or owns_original:
            ttnn.deallocate(x)

    if optimized:
        full = linear(x, col, module.li_ff1_3_compute_kernel_cfg)
        release_input()
        full = reduce(full, module.sharding.reduce_col_over, True, "MLP local gate_up")
        full = move_owned(full, ttnn.L1_MEMORY_CONFIG)
        shape = list(full.shape)
        half = shape[-1] // 2
        gate = ttnn.slice(full, [0] * len(shape), shape[:-1] + [half])
        up = ttnn.slice(full, [0] * (len(shape) - 1) + [half], shape)
        ttnn.deallocate(full)
        gate, up = shard(gate), shard(up)
    else:
        gate = linear(x, module.w1, module.li_ff1_3_compute_kernel_cfg)
        up = linear(x, module.w3, module.li_ff1_3_compute_kernel_cfg)
        release_input()
        gate = reduce(gate, module.sharding.reduce_col_over, True, "MLP local gate")
        up = reduce(up, module.sharding.reduce_col_over, True, "MLP local up")
    product = ttnn.mul(
        gate,
        up,
        input_tensor_a_activations=[module.activation_type],
        dtype=product_dtype,
        memory_config=gate.memory_config(),
    )
    ttnn.deallocate(gate)
    ttnn.deallocate(up)
    result = linear(product, module.w2, module.li_ff2_compute_kernel_cfg, down=True)
    ttnn.deallocate(product)
    result = reduce(result, module.sharding.reduce_row_over, False, "MLP local down")
    return move_owned(result, ttnn.L1_MEMORY_CONFIG)
