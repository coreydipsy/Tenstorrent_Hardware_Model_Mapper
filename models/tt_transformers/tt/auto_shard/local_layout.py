# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Local core layouts for decode residuals; mesh distribution is preserved."""

from math import prod
from loguru import logger

from models.tt_transformers.tt.auto_shard.act_layout import execution_phase
from models.tt_transformers.tt.auto_shard.width_shard_cost import residual_grid_cost


def shard_geometry(shape, layout, grid):
    """Exact, tile-aligned local matrix shards, in row-major core order."""
    height, width = prod(shape[:-1]), shape[-1]
    x, y = grid
    if layout == "width_sharded":
        rows, cols = 1, x * y
    elif layout == "height_sharded":
        rows, cols = x * y, 1
    elif layout == "block_sharded":
        rows, cols = y, x
    else:
        raise ValueError(f"Unknown core-sharded layout {layout!r}")
    if height % rows or width % cols or (height // rows) % 32 or (width // cols) % 32:
        raise ValueError(
            f"Local padded shape {tuple(shape)} cannot use {layout} on grid {grid}: "
            "each exact shard dimension must be a multiple of 32"
        )
    return height // rows, width // cols


def residual_l1_bytes(shape, layout, grid, *, dtype_bytes=2, live_tensors=2, workspace_bytes=0):
    """Estimate simultaneous residual storage for one worker core.

    This is a feasibility bound, not a latency model.  ``shape`` must be the
    padded *local* device shape; callers may pass the measured allocator
    capacity and workspace reservation to filter the result.
    """
    if type(dtype_bytes) is not int or dtype_bytes <= 0:
        raise ValueError("Residual dtype bytes must be positive")
    if type(live_tensors) is not int or live_tensors <= 0:
        raise ValueError("Residual live tensor count must be positive")
    if type(workspace_bytes) is not int or workspace_bytes < 0:
        raise ValueError("Residual workspace must be non-negative")
    height, width = shard_geometry(shape, layout, grid)
    return height * width * dtype_bytes * live_tensors + workspace_bytes


def legal_residual_core_grids(
    shape,
    layout="width_sharded",
    hardware_grid=(8, 8),
    *,
    tile=32,
    l1_capacity=None,
    dtype_bytes=2,
    live_tensors=2,
    workspace_bytes=0,
):
    """Enumerate capacity-feasible rectangular residual grids.

    Grid selection is derived from the actual padded local tensor dimensions;
    no fixed 2/4/8-core list is used.  Results are ordered by descending core
    count solely to choose a deterministic maximum-capacity layout when the
    caller requests ``auto``.  Performance ranking belongs to the cost model.
    """
    if layout not in ("width_sharded", "height_sharded", "block_sharded"):
        raise ValueError(f"Unknown residual layout {layout!r}")
    if len(hardware_grid) != 2 or any(type(v) is not int or v <= 0 for v in hardware_grid):
        raise ValueError("Invalid physical core grid")
    if type(tile) is not int or tile <= 0:
        raise ValueError("Residual tile must be positive")
    if l1_capacity is not None and (type(l1_capacity) is not int or l1_capacity <= 0):
        raise ValueError("Residual L1 capacity must be positive")
    height, width = prod(shape[:-1]), shape[-1]
    if any(type(v) is not int or v <= 0 for v in (height, width)):
        raise ValueError("Residual shape must contain positive integers")
    grids = []
    for x in range(1, hardware_grid[0] + 1):
        for y in range(1, hardware_grid[1] + 1):
            grid = (x, y)
            try:
                shard_geometry(shape, layout, grid)
            except ValueError:
                continue
            if l1_capacity is not None and residual_l1_bytes(
                shape, layout, grid, dtype_bytes=dtype_bytes,
                live_tensors=live_tensors, workspace_bytes=workspace_bytes
            ) > l1_capacity:
                continue
            grids.append(grid)
    return tuple(sorted(grids, key=lambda g: (-prod(g), -g[0], -g[1])))


def select_residual_core_grid(shape, layout, hardware_grid, l1_capacity, **kwargs):
    """Select the lowest modeled-cost legal grid for an ``auto`` policy."""
    grids = legal_residual_core_grids(shape, layout, hardware_grid, l1_capacity=l1_capacity, **kwargs)
    if not grids:
        raise ValueError(f"No capacity-feasible residual grid for local shape {tuple(shape)}")
    if layout != "width_sharded":
        # The analytical model currently covers the S width-sharded path only.
        return grids[0]
    dtype_bytes = kwargs.get("dtype_bytes", 2)
    return min(grids, key=lambda grid: (residual_grid_cost(shape, grid, dtype_bytes=dtype_bytes).predicted_seconds, grid))


def enabled(mode, policy):
    return execution_phase(mode) == "decode" and policy.residual_layout != "interleaved"


def residual_memory_config(tensor, mode, policy, mesh_device):
    if not enabled(mode, policy):
        return policy.memory_config(mode, "residual")
    import ttnn

    bounds = mesh_device.compute_with_storage_grid_size()
    local = ttnn.get_device_tensors(tensor)
    shapes = {tuple(t.padded_shape) for t in local}
    if len(shapes) != 1:
        raise ValueError("Residual local layout requires identical padded shapes on all devices")
    shape = shapes.pop()
    grid = policy.residual_core_grid
    if grid == "auto":
        capacity = ttnn.get_max_worker_l1_unreserved_size()
        legal = legal_residual_core_grids(shape, policy.residual_layout, (bounds.x, bounds.y), l1_capacity=capacity)
        grid = select_residual_core_grid(
            shape, policy.residual_layout, (bounds.x, bounds.y), capacity
        )
        selected_cost = residual_grid_cost(shape, grid)
        if not getattr(mesh_device, "_shape_driven_residual_logged", False):
            logger.info(
                "auto-shard residual grid: shape={} hardware_grid={} legal_grids={} selected={} "
                "estimated_bytes_per_core={} capacity={} predicted_cost_us={} compute_us={} layout_us={}",
                shape, (bounds.x, bounds.y), len(legal), grid,
                residual_l1_bytes(shape, policy.residual_layout, grid), capacity,
                selected_cost.predicted_seconds * 1e6,
                selected_cost.compute_seconds * 1e6,
                selected_cost.layout_seconds * 1e6,
            )
            try:
                mesh_device._shape_driven_residual_logged = True
            except Exception:
                pass
    if grid[0] > bounds.x or grid[1] > bounds.y:
        raise ValueError(f"Residual core grid {grid} exceeds device grid {(bounds.x, bounds.y)}")
    shard_shape = shard_geometry(shape, policy.residual_layout, grid)
    strategy = getattr(ttnn.ShardStrategy, policy.residual_layout.removesuffix("_sharded").upper())
    return ttnn.create_sharded_memory_config(
        shard_shape,
        core_grid=ttnn.CoreGrid(x=grid[0], y=grid[1]),
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def ensure_residual_layout(tensor, mode, policy, mesh_device):
    if execution_phase(mode) != "decode":
        return tensor
    import ttnn

    target = residual_memory_config(tensor, mode, policy, mesh_device)
    return tensor if tensor.memory_config() == target else ttnn.to_memory_config(tensor, target)


def interleaved_residual(tensor, mode, policy):
    """Borrow an interleaved view/copy before norms or mesh collectives."""
    if not enabled(mode, policy):
        return tensor
    import ttnn

    target = policy.memory_config(mode, "residual")
    return tensor if tensor.memory_config() == target else ttnn.to_memory_config(tensor, target)


def residual_add(left, right, *, mode, policy, mesh_device, **kwargs):
    import ttnn

    if enabled(mode, policy):
        left = ensure_residual_layout(left, mode, policy, mesh_device)
        right = ensure_residual_layout(right, mode, policy, mesh_device)
        if left.memory_config() != right.memory_config():
            raise ValueError("Residual operands require identical local shard geometry")
        kwargs["memory_config"] = left.memory_config()
    return ttnn.add(left, right, **kwargs)
