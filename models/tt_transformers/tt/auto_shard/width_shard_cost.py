# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Analytical decode costs for the existing L1 width-sharded paths.

This ranks already-feasible mappings; it does not generate geometry or change
TTNN matmul programs.  Communication is derived from the data ownership and
the consumers of each activation.  For multicast, each source shard is routed
to the compute rectangle using deterministic shortest x-then-y paths; the
union of those paths models link sharing.  It is an approximation of TTNN's
hardware multicast tree, not a cycle-level router model.

The estimator uses a roofline-style lower bound for each matmul:
``max(compute work / active-core rate, DRAM bytes / DRAM rate,
local-L1 bytes / local-L1 service rate, bottleneck NoC bytes / NoC rate)``.
Serialized layout redistribution is added around that kernel bound. The
residual path omits vector compute time because no applicable SFPU rate is
available; its score is explicitly a movement-only lower bound. Rates are
shared hardware/kernel parameters, never fitted to decoder latency, candidate
grid timings, rank correlation, or measured winners. Logical routing and the
L1 service ceiling remain documented approximations, not measured properties
of these decoder kernels.
"""

from dataclasses import asdict, dataclass
from math import ceil, prod


@dataclass(frozen=True)
class WidthShardRates:
    # Wormhole HiFi2 matrix-engine peak (tech_reports/GEMM_FLOPS/GEMM_FLOPS.md).
    matmul_flops_per_core_s: float = 2.0e12
    # Wormhole interleaved DRAM rate used by the existing local analytical
    # model (tech_reports/LLMs/llms.md); this is a device-level reported rate.
    dram_bytes_per_s: float = 190.0e9
    # Analytical per-core service ceiling proxy: TTNN's OpPerformanceModel
    # documents 32 B/cycle per core as the contribution to Wormhole L1
    # bisection bandwidth (ttnn/core/operation.cpp). At the 1 GHz reference
    # clock this is 32 GB/s. It is not a measurement of this exact kernel.
    l1_bytes_per_core_s: float = 32.0e9
    # Affine payload term derived from the installed Wormhole B0 NoC estimator
    # row (L1 MULTICAST/ONE_TO_ALL, 4 subordinates, same_axis, no loopback):
    # 64 B -> 450 cycles; 4096 B -> 616 cycles at the 1 GHz reference clock.
    # (4096-64)/(616-450) = 24.289 B/cycle. This is the estimator's effective
    # multicast payload rate, applied to modeled bottleneck-link bytes as an
    # approximation; it is not decoder- or grid-timing fitted.
    noc_effective_payload_bytes_per_s: float = 24.289156626506023e9
    # Intercept of that same two-point affine estimator curve: 447.365 cycles
    # at 1 GHz. Kept separate so payload time is not counted twice.
    noc_startup_s: float = 4.4736507936507934e-7

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Width-shard hardware rate {key} must be numeric")
            if value <= 0:
                raise ValueError(f"Width-shard hardware rate {key} must be positive")


DEFAULT_RATES = WidthShardRates()


def record_program_execution(module, *, stage, requested_grid, program_config,
                             output_width_tiles=None, fallback=False, error=None):
    """Record the actual explicit-versus-fallback decision for an S matmul.

    A fallback to ``program_config=None`` intentionally reports the actual
    compute grid as unknown: TTNN selects that configuration internally and
    the output storage shard grid is not proof of the compute worker grid.
    Counts are aggregated per stage so decode loops do not retain per-token
    events.
    """
    observations = getattr(module, "width_shard_program_observations", None)
    if observations is None:
        observations = {}
        module.width_shard_program_observations = observations
    if program_config is None:
        config = None
        active_compute_cores = None
    else:
        grid = program_config.compute_with_storage_grid_size
        grid_xy = (grid.x, grid.y) if hasattr(grid, "x") else tuple(grid)
        config = {
            "compute_with_storage_grid_size": [int(grid_xy[0]), int(grid_xy[1])],
            "in0_block_w": int(getattr(program_config, "in0_block_w", 0)),
            "out_subblock_h": int(getattr(program_config, "out_subblock_h", 0)),
            "out_subblock_w": int(getattr(program_config, "out_subblock_w", 0)),
            "per_core_M": int(getattr(program_config, "per_core_M", 0)),
            "per_core_N": int(getattr(program_config, "per_core_N", 0)),
            "mcast_in0": bool(getattr(program_config, "mcast_in0", False)),
            "gather_in0": bool(getattr(program_config, "gather_in0", False)),
        }
        per_core_n = config["per_core_N"]
        active_compute_cores = (
            min(_validate_grid(requested_grid), (output_width_tiles + per_core_n - 1) // per_core_n)
            if output_width_tiles is not None and per_core_n > 0 else None
        )
    row = observations.setdefault(stage, {
        "requested_grid": list(requested_grid),
        "requested_program_config": config,
        "storage_core_count": _validate_grid(requested_grid),
        "explicit_program_count": 0,
        "fallback_count": 0,
        "fallback_reasons": [],
    })
    if fallback:
        row["fallback_count"] += 1
        row["actual_compute_grid"] = None
        row["actual_mapping"] = "ttnn_default_unobserved"
        row["active_compute_cores"] = None
        reason = str(error).splitlines()[0] if error is not None else "unspecified"
        if reason not in row["fallback_reasons"]:
            row["fallback_reasons"].append(reason)
    else:
        row["explicit_program_count"] += 1
        if row["fallback_count"]:
            row["actual_compute_grid"] = None
            row["actual_mapping"] = "mixed_explicit_and_ttnn_default_unobserved"
            row["active_compute_cores"] = None
        else:
            row["actual_compute_grid"] = list(requested_grid)
            row["actual_mapping"] = "explicit_program_config"
            row["active_compute_cores"] = active_compute_cores


@dataclass(frozen=True)
class GridCost:
    grid: tuple
    storage_grid: tuple
    compute_grid: tuple
    role: str
    predicted_seconds: float
    compute_seconds: float
    dram_seconds: float
    local_l1_seconds: float
    noc_seconds: float
    layout_l1_seconds: float
    layout_seconds: float
    flops: int
    dram_bytes: int
    local_l1_bytes: int
    layout_l1_bytes: int
    remote_l1_bytes: int
    multicast_link_bytes: int
    layout_link_bytes: int
    storage_cores: int
    compute_grid_cores: int
    active_cores: int
    available_cores: int
    utilization: float
    per_core_flops: float
    mean_route_hops: float
    per_core_tile_work: float

    def as_dict(self):
        return asdict(self)


def _validate_grid(grid):
    if len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid):
        raise ValueError(f"Invalid core grid {grid!r}")
    return grid[0] * grid[1]


def _shortest_path_edges(src, dst):
    """Return a deterministic logical-grid path, with x traversed before y."""
    x, y = src
    tx, ty = dst
    edges = []
    while x != tx:
        nx = x + (1 if tx > x else -1)
        edges.append(((x, y), (nx, y)))
        x = nx
    while y != ty:
        ny = y + (1 if ty > y else -1)
        edges.append(((x, y), (x, ny)))
        y = ny
    return edges


def _rect_route_load(grid, bytes_per_source, *, include_self=False):
    """Route byte shards between all sources/consumers on a rectangular grid.

    Returns aggregate link byte-hops, max bytes on any logical link, and mean
    source/consumer Manhattan distance. Broadcast paths are unioned per source,
    so shared multicast prefixes are charged once rather than once per receiver.
    """
    x_size, y_size = grid
    nodes = [(x, y) for y in range(y_size) for x in range(x_size)]
    edge_load = {}
    distance_sum = 0
    pair_count = 0
    for src in nodes:
        used_edges = set()
        for dst in nodes:
            if src == dst and not include_self:
                continue
            path = _shortest_path_edges(src, dst)
            distance_sum += len(path)
            pair_count += 1
            used_edges.update(tuple(sorted(edge)) for edge in path)
        # A source performs one multicast along the union tree; link sharing is
        # represented by charging a source shard only once per traversed link.
        for edge in used_edges:
            edge_load[edge] = edge_load.get(edge, 0) + bytes_per_source
    mean_hops = distance_sum / pair_count if pair_count else 0.0
    return sum(edge_load.values()), max(edge_load.values(), default=0), mean_hops


def _redistribution_route_load(tensor_bytes, grid):
    """Estimate a balanced ownership-changing all-to-all for layout conversion."""
    x_size, y_size = grid
    nodes = [(x, y) for y in range(y_size) for x in range(x_size)]
    per_pair = tensor_bytes / (len(nodes) * len(nodes))
    edge_load = {}
    distance_sum = 0
    pair_count = 0
    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            path = _shortest_path_edges(src, dst)
            distance_sum += len(path)
            pair_count += 1
            for edge in path:
                key = tuple(sorted(edge))
                edge_load[key] = edge_load.get(key, 0) + per_pair
    mean_hops = distance_sum / pair_count if pair_count else 0.0
    return sum(edge_load.values()), max(edge_load.values(), default=0), mean_hops


def _layout_exchange(tensor_bytes, grid):
    """Approximate interleaved<->width-sharded redistribution traffic."""
    cores = _validate_grid(grid)
    # Interleaved L1 banks are treated as uniformly owned by the participating
    # rectangle.  A width shard remains local with probability 1/C; the rest
    # crosses the on-chip NoC.  This is a source/destination ownership estimate.
    remote = tensor_bytes * (cores - 1) / cores
    link_bytes, max_link_bytes, mean_hops = _redistribution_route_load(tensor_bytes, grid)
    return int(remote), int(link_bytes), int(max_link_bytes), mean_hops


def _mcast_input(tensor_bytes, grid):
    """Estimate width-sharded K input delivery to all 1D-matmul workers."""
    cores = _validate_grid(grid)
    remote = tensor_bytes * (cores - 1) / cores
    # TTNN's sharded MCAST_IN0 path has shard-owning sender cores; each source
    # sends its shard once through a shared multicast tree to the compute grid.
    per_source = tensor_bytes / cores
    link_bytes, max_link_bytes, mean_hops = _rect_route_load(grid, per_source)
    return int(remote), int(link_bytes), int(max_link_bytes), mean_hops


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _choose_subblock_w(per_core_n, fp32_dest_acc_en):
    """Mirror TTNN bmm_op_utils::get_matmul_subblock_params for per_core_M == 1."""
    limit = 4 if fp32_dest_acc_en else 8
    for width in range(min(limit, per_core_n), 0, -1):
        if per_core_n % width == 0:
            return width
    return 1


def ttnn_default_matmul_mapping(
    m,
    k,
    n,
    in0_mem,
    out_mem,
    hardware_grid=(8, 8),
    *,
    fp32_dest_acc_en=True,
    direct_2d_qkv=False,
):
    """Mirror TTNN create_simple_matmul_program_config / 2D-mcast QKV mapping.

    Returns the actual core grid, active worker count, per-core tile load,
    K-block width, output subblock width, and multicast mode used when
    ``program_config=None`` (or ``interleaved_l1_qkv_program``) runs.
    """
    _validate_grid(hardware_grid)
    mt = _ceil_div(m, 32)
    kt = _ceil_div(k, 32)
    nt = _ceil_div(n, 32)
    workers = hardware_grid[0] * hardware_grid[1]

    if direct_2d_qkv:
        # interleaved_l1_qkv_program uses MatmulMultiCoreReuseMultiCastProgramConfig
        # across full worker grid with in0_block_w=1, out_subblock_w=1, so for
        # Mt=1 (M=32) only the top row (up to grid.x cores) executes tiles.
        per_core_n = _ceil_div(nt, hardware_grid[0])
        active = _ceil_div(nt, per_core_n)
        return {
            "kind": "i_2d_qkv",
            "grid": tuple(hardware_grid),
            "active_cores": active,
            "per_core_m": mt,
            "per_core_n": per_core_n,
            "in0_block_w": 1,
            "out_subblock_w": 1,
            "mcast_in0": True,
            "is_in0_sharded": False,
        }

    all_dram = in0_mem == "dram" and out_mem == "dram"
    height = mt * 32
    width = nt * 32
    ratio = (width // height) if width >= height else (height // width)
    is_narrow = (ratio > 8) or (all_dram and (height <= 32 or width <= 32))
    is_wide = is_narrow and (width > height)

    if is_wide:
        # TTNN get_mcast_1d_config(mcast_in0=True)
        per_core_m = mt
        per_core_n = _ceil_div(nt, workers)
        active = _ceil_div(nt, per_core_n)
        in0_block_w = 2 if (kt % 2 == 0) else 1
        return {
            "kind": "mcast_1d",
            "grid": tuple(hardware_grid),
            "active_cores": active,
            "per_core_m": per_core_m,
            "per_core_n": per_core_n,
            "in0_block_w": in0_block_w,
            "out_subblock_w": _choose_subblock_w(per_core_n, fp32_dest_acc_en),
            "mcast_in0": True,
            "is_in0_sharded": False,
        }

    # Narrow/non-DRAM fallback when num_blocks_x=1, num_blocks_y=1 -> MatmulMultiCoreProgramConfig
    total_tiles = mt * nt
    active = min(workers, total_tiles)
    per_core_n = _ceil_div(total_tiles, active)
    return {
        "kind": "multicore_reuse_none",
        "grid": tuple(hardware_grid),
        "active_cores": active,
        "per_core_m": 1,
        "per_core_n": per_core_n,
        "in0_block_w": 1,
        "out_subblock_w": _choose_subblock_w(per_core_n, fp32_dest_acc_en),
        "mcast_in0": False,
        "is_in0_sharded": False,
    }


def matmul_op_cost(
    m,
    k,
    n,
    *,
    in0_bpe,
    weight_bpe,
    out_bpe,
    in0_mem,
    out_mem,
    grid,
    active_cores,
    per_core_m,
    per_core_n,
    in0_block_w,
    out_subblock_w,
    mcast_in0,
    is_in0_sharded,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
    rates=DEFAULT_RATES,
    dram_bytes_per_s=None,
    l1_noc_bytes_per_s=None,
):
    """Unified single-operation decode matmul roofline for D, I, and S.

    Captures bottleneck worst-core compute (per_core_M * per_core_N * Kt),
    DRAM streaming (weights + DRAM activations), per-core L1 circular-buffer
    unpack/spill/write bandwidth derived from ``bmm_large_block_zm``, and
    interleaved-vs-sharded multicast / bank NoC traffic.
    """
    kt = _ceil_div(k, 32)
    flops = 2 * m * k * n
    worst_core_flops = 2.0 * (per_core_m * 32) * (per_core_n * 32) * (kt * 32)
    compute_s = worst_core_flops / rates.matmul_flops_per_core_s

    dram_bw = dram_bytes_per_s if dram_bytes_per_s is not None else rates.dram_bytes_per_s
    l1_bisection_bw = l1_noc_bytes_per_s if l1_noc_bytes_per_s is not None else 512.0e9

    weight_bytes = k * n * weight_bpe
    in0_bytes = m * k * in0_bpe
    out_bytes = m * n * out_bpe
    dram_act_bytes = (in0_bytes if in0_mem == "dram" else 0.0) + (out_bytes if out_mem == "dram" else 0.0)
    dram_s = (weight_bytes + dram_act_bytes) / dram_bw

    num_blocks = _ceil_div(kt, in0_block_w)
    num_subblocks = _ceil_div(per_core_n, out_subblock_w)
    in0_cb_reads = per_core_m * kt * num_subblocks * 1024 * in0_bpe
    in1_cb_reads = per_core_n * kt * 1024 * weight_bpe
    out_cb_writes = per_core_m * per_core_n * 1024 * out_bpe
    interm_bpe = 4.0 if fp32_dest_acc_en else 2.0
    if num_blocks > 1:
        partial_passes = num_blocks if packer_l1_acc else (2 * (num_blocks - 1))
        partial_bytes = partial_passes * per_core_m * per_core_n * 1024 * interm_bpe
    else:
        partial_bytes = 0.0
    local_l1_bytes_per_core = in0_cb_reads + in1_cb_reads + out_cb_writes + partial_bytes
    local_l1_s = local_l1_bytes_per_core / rates.l1_bytes_per_core_s

    remote_l1_bytes = 0
    mcast_link_bytes = 0
    mcast_max_link = 0
    hops = 0.0
    if mcast_in0 and active_cores > 1:
        if is_in0_sharded:
            remote_l1_bytes, mcast_link_bytes, mcast_max_link, hops = _mcast_input(int(in0_bytes), grid)
            bank_noc_bytes = 0.0
        else:
            remote_l1_bytes = int(in0_bytes)
            mcast_link_bytes = int(in0_bytes)
            mcast_max_link = int(in0_bytes)
            bank_noc_bytes = (
                (in0_bytes if in0_mem == "l1" else 0.0)
                + (out_bytes if out_mem == "l1" else 0.0)
            )
        noc_s = (
            mcast_max_link / rates.noc_effective_payload_bytes_per_s
            + bank_noc_bytes / l1_bisection_bw
            + num_blocks * rates.noc_startup_s
        )
    elif not mcast_in0:
        l1_bank_reads = active_cores * in0_bytes if in0_mem == "l1" else 0.0
        l1_bank_writes = out_bytes if out_mem == "l1" else 0.0
        noc_s = (l1_bank_reads + l1_bank_writes) / l1_bisection_bw
    else:
        bank_noc_bytes = (
            (in0_bytes if in0_mem == "l1" else 0.0)
            + (out_bytes if out_mem == "l1" else 0.0)
        )
        noc_s = bank_noc_bytes / l1_bisection_bw

    predicted_s = max(compute_s, dram_s, local_l1_s, noc_s)
    return {
        "predicted_seconds": predicted_s,
        "compute_seconds": compute_s,
        "dram_seconds": dram_s,
        "local_l1_seconds": local_l1_s,
        "noc_seconds": noc_s,
        "flops": int(flops),
        "dram_bytes": int(weight_bytes + dram_act_bytes),
        "dram_act_bytes": int(dram_act_bytes),
        "local_l1_bytes": int(local_l1_bytes_per_core * active_cores),
        "remote_l1_bytes": int(remote_l1_bytes),
        "multicast_link_bytes": int(mcast_link_bytes),
        "multicast_max_link_bytes": int(mcast_max_link),
        "mean_hops": hops,
    }


def _cost(role, grid, *, flops, dram_bytes, local_l1_bytes, remote_l1_bytes,
          multicast_link_bytes, multicast_max_link_bytes, layout_link_bytes,
          layout_max_link_bytes, layout_l1_bytes, mean_hops, tile_work=0,
          compute_rate_per_core_s=None,
          multicast_count=1, rates=DEFAULT_RATES, active_cores=None):
    available = _validate_grid(grid)
    active = available if active_cores is None else min(available, active_cores)
    utilization = active / available
    compute = (
        flops / (compute_rate_per_core_s * active)
        if flops and compute_rate_per_core_s is not None else 0.0
    )
    dram = dram_bytes / rates.dram_bytes_per_s if dram_bytes else 0.0
    local = local_l1_bytes / (rates.l1_bytes_per_core_s * active) if local_l1_bytes else 0.0
    # Dataflow overlaps reads/NoC with matrix work.  Use the bottleneck bound
    # for each matmul's aggregate phases; conversions and elementwise phases are
    # serialized around those operations in the current Python execution path.
    noc = multicast_max_link_bytes / rates.noc_effective_payload_bytes_per_s
    layout_noc = layout_max_link_bytes / rates.noc_effective_payload_bytes_per_s
    layout_l1 = layout_l1_bytes / (rates.l1_bytes_per_core_s * active) if layout_l1_bytes else 0.0
    layout = max(layout_noc, layout_l1)
    if multicast_link_bytes:
        noc += multicast_count * rates.noc_startup_s
    # Conversion fixed dispatch/kernel startup is omitted until independently
    # measured; NoC multicast startup is not a valid proxy for to_memory_config.
    total = max(compute, dram, local, noc) + layout
    grid = tuple(grid)
    return GridCost(
        grid=grid,
        storage_grid=grid,
        compute_grid=grid,
        role=role,
        predicted_seconds=total,
        compute_seconds=compute,
        dram_seconds=dram,
        local_l1_seconds=local,
        noc_seconds=noc,
        layout_l1_seconds=layout_l1,
        layout_seconds=layout,
        flops=int(flops),
        dram_bytes=int(dram_bytes),
        local_l1_bytes=int(local_l1_bytes),
        layout_l1_bytes=int(layout_l1_bytes),
        remote_l1_bytes=int(remote_l1_bytes),
        multicast_link_bytes=int(multicast_link_bytes),
        layout_link_bytes=int(layout_link_bytes),
        storage_cores=available,
        compute_grid_cores=available,
        active_cores=active,
        available_cores=available,
        utilization=utilization,
        per_core_flops=flops / active if active else 0.0,
        mean_route_hops=mean_hops,
        per_core_tile_work=tile_work / active if active else 0.0,
    )


def residual_grid_cost(shape, grid, *, dtype_bytes=2, rates=DEFAULT_RATES):
    """Cost the two residual adds plus their surrounding L1 layout changes."""
    cores = _validate_grid(grid)
    elements = prod(shape)
    tensor_bytes = elements * dtype_bytes
    remote, link_bytes, max_link, hops = _layout_exchange(tensor_bytes, grid)
    # Two norm boundaries convert S back to interleaved; the attention and MLP
    # outputs each convert from interleaved to S. The residual skip already
    # remains S between the two additions.
    conversions = 4
    layout_bytes = link_bytes * conversions
    layout_max = max_link * conversions
    # Two vector adds perform two arithmetic ops per element. TTNN does not
    # expose an SFPU throughput constant for this path, so do not divide these
    # ops by the unrelated matrix-engine peak; the L1 traffic is a lower bound.
    flops = elements * 2
    local_bytes = elements * dtype_bytes * 6
    return _cost(
        "residual", grid, flops=flops, dram_bytes=0, local_l1_bytes=local_bytes,
        remote_l1_bytes=remote * conversions, multicast_link_bytes=0,
        multicast_max_link_bytes=0, layout_link_bytes=layout_bytes,
        layout_max_link_bytes=layout_max, layout_l1_bytes=tensor_bytes * 2 * conversions,
        mean_hops=hops, tile_work=elements / 1024, rates=rates,
    )


def mlp_grid_cost(input_shape, col_shape, row_shape, grid, *, input_dtype_bytes=2,
                  projection_dtype_bytes=1.0625, product_dtype_bytes=1.0625,
                  optimized=False, gate_block_w=1, down_block_w=1,
                  out_subblock_w=1, rates=DEFAULT_RATES,
                  dram_bytes_per_s=None, l1_noc_bytes_per_s=None,
                  packer_l1_acc=True):
    """Cost the sequential gate/up, product, down, and staging operations per op."""
    cores = _validate_grid(grid)
    m, k = input_shape[-2:]
    _, n = col_shape[-2:]
    _, o = row_shape[-2:]
    hidden = n // 2 if optimized else n
    count_gate = 1 if optimized else 2
    mt = _ceil_div(m, 32)
    nt_gate = _ceil_div(n if optimized else hidden, 32)
    nt_down = _ceil_div(o, 32)

    gate_op = matmul_op_cost(
        m, k, (n if optimized else hidden),
        in0_bpe=input_dtype_bytes,
        weight_bpe=projection_dtype_bytes,
        out_bpe=projection_dtype_bytes,
        in0_mem="l1",
        out_mem="l1",
        grid=grid,
        active_cores=cores,
        per_core_m=mt,
        per_core_n=_ceil_div(nt_gate, cores),
        in0_block_w=gate_block_w,
        out_subblock_w=out_subblock_w,
        mcast_in0=True,
        is_in0_sharded=True,
        fp32_dest_acc_en=False,
        packer_l1_acc=packer_l1_acc,
        rates=rates,
        dram_bytes_per_s=dram_bytes_per_s,
        l1_noc_bytes_per_s=l1_noc_bytes_per_s,
    )
    down_op = matmul_op_cost(
        m, hidden, o,
        in0_bpe=product_dtype_bytes,
        weight_bpe=projection_dtype_bytes,
        out_bpe=projection_dtype_bytes,
        in0_mem="l1",
        out_mem="l1",
        grid=grid,
        active_cores=cores,
        per_core_m=mt,
        per_core_n=_ceil_div(nt_down, cores),
        in0_block_w=down_block_w,
        out_subblock_w=out_subblock_w,
        mcast_in0=True,
        is_in0_sharded=True,
        fp32_dest_acc_en=False,
        packer_l1_acc=packer_l1_acc,
        rates=rates,
        dram_bytes_per_s=dram_bytes_per_s,
        l1_noc_bytes_per_s=l1_noc_bytes_per_s,
    )

    activation_bytes = m * k * input_dtype_bytes
    hidden_bytes = m * hidden * product_dtype_bytes
    result_bytes = m * o * projection_dtype_bytes
    mul_l1_bytes = float(m * hidden) * (2.0 * projection_dtype_bytes + product_dtype_bytes)
    mul_seconds = mul_l1_bytes / (cores * rates.l1_bytes_per_core_s)

    conversion_remote = conversion_link = 0
    layout_l1_seconds = 0.0
    layout_seconds = 0.0
    conversion_hops = []
    for payload in (activation_bytes, result_bytes):
        r, l, ml, h = _layout_exchange(payload, grid)
        conversion_remote += r
        conversion_link += l
        conversion_hops.append(h)
        lay_noc = ml / rates.noc_effective_payload_bytes_per_s
        lay_l1 = (2.0 * payload) / (cores * rates.l1_bytes_per_core_s)
        layout_l1_seconds += lay_l1
        layout_seconds += max(lay_noc, lay_l1)

    total_flops = count_gate * gate_op["flops"] + down_op["flops"]
    compute_s = count_gate * gate_op["compute_seconds"] + down_op["compute_seconds"]
    dram_s = count_gate * gate_op["dram_seconds"] + down_op["dram_seconds"]
    local_s = count_gate * gate_op["local_l1_seconds"] + down_op["local_l1_seconds"] + mul_seconds
    noc_s = count_gate * gate_op["noc_seconds"] + down_op["noc_seconds"]
    total = count_gate * gate_op["predicted_seconds"] + mul_seconds + down_op["predicted_seconds"] + layout_seconds
    total_dram_bytes = count_gate * gate_op["dram_bytes"] + down_op["dram_bytes"]
    total_local_bytes = count_gate * gate_op["local_l1_bytes"] + down_op["local_l1_bytes"] + int(mul_l1_bytes)
    total_remote = count_gate * gate_op["remote_l1_bytes"] + down_op["remote_l1_bytes"] + conversion_remote
    total_mcast_links = count_gate * gate_op["multicast_link_bytes"] + down_op["multicast_link_bytes"]
    route_hops = [gate_op["mean_hops"], down_op["mean_hops"]]
    grid = tuple(grid)
    return GridCost(
        grid=grid,
        storage_grid=grid,
        compute_grid=grid,
        role="mlp",
        predicted_seconds=total,
        compute_seconds=compute_s,
        dram_seconds=dram_s,
        local_l1_seconds=local_s,
        noc_seconds=noc_s,
        layout_l1_seconds=layout_l1_seconds,
        layout_seconds=layout_seconds,
        flops=int(total_flops),
        dram_bytes=int(total_dram_bytes),
        local_l1_bytes=int(total_local_bytes),
        layout_l1_bytes=int(2 * (activation_bytes + result_bytes)),
        remote_l1_bytes=int(total_remote),
        multicast_link_bytes=int(total_mcast_links),
        layout_link_bytes=int(conversion_link),
        storage_cores=cores,
        compute_grid_cores=cores,
        active_cores=cores,
        available_cores=cores,
        utilization=1.0,
        per_core_flops=total_flops / cores,
        mean_route_hops=max(route_hops + conversion_hops),
        per_core_tile_work=(total_flops / (2 * 32 * 32)) / cores,
    )


def attention_grid_cost(input_shape, qkv_shape, output_shape, grid, *, input_dtype_bytes=2,
                        projection_dtype_bytes=2, qkv_block_w=1, output_block_w=1,
                        out_subblock_w=1, qkv_sharded=True, fp32_dest_acc_en=True,
                        packer_l1_acc=True, rates=DEFAULT_RATES,
                        dram_bytes_per_s=None, l1_noc_bytes_per_s=None):
    """Cost sequential QKV (when sharded) and Wo projections plus boundaries."""
    cores = _validate_grid(grid)
    m, k = input_shape[-2:]
    kq, qkv_n = qkv_shape[-2:]
    ko, output_n = output_shape[-2:]
    if k != kq:
        raise ValueError("Attention cost model received incompatible local shapes")
    mt = _ceil_div(m, 32)
    eff_subblock_w = min(4, out_subblock_w) if fp32_dest_acc_en else out_subblock_w

    ops = []
    payloads = []
    q_in_bytes = m * k * input_dtype_bytes
    q_out_bytes = m * qkv_n * projection_dtype_bytes if qkv_sharded else 0
    o_in_bytes = m * ko * input_dtype_bytes
    o_out_bytes = m * output_n * projection_dtype_bytes
    if qkv_sharded:
        ops.append(matmul_op_cost(
            m, k, qkv_n,
            in0_bpe=input_dtype_bytes,
            weight_bpe=projection_dtype_bytes,
            out_bpe=projection_dtype_bytes,
            in0_mem="l1",
            out_mem="l1",
            grid=grid,
            active_cores=cores,
            per_core_m=mt,
            per_core_n=_ceil_div(_ceil_div(qkv_n, 32), cores),
            in0_block_w=qkv_block_w,
            out_subblock_w=eff_subblock_w,
            mcast_in0=True,
            is_in0_sharded=True,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=packer_l1_acc,
            rates=rates,
            dram_bytes_per_s=dram_bytes_per_s,
            l1_noc_bytes_per_s=l1_noc_bytes_per_s,
        ))
        payloads.extend((q_in_bytes, q_out_bytes))

    ops.append(matmul_op_cost(
        m, ko, output_n,
        in0_bpe=input_dtype_bytes,
        weight_bpe=projection_dtype_bytes,
        out_bpe=projection_dtype_bytes,
        in0_mem="l1",
        out_mem="l1",
        grid=grid,
        active_cores=cores,
        per_core_m=mt,
        per_core_n=_ceil_div(_ceil_div(output_n, 32), cores),
        in0_block_w=output_block_w,
        out_subblock_w=eff_subblock_w,
        mcast_in0=True,
        is_in0_sharded=True,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=packer_l1_acc,
        rates=rates,
        dram_bytes_per_s=dram_bytes_per_s,
        l1_noc_bytes_per_s=l1_noc_bytes_per_s,
    ))
    payloads.extend((o_in_bytes, o_out_bytes))

    remote_c = link_c = 0
    layout_l1_seconds = 0.0
    layout_seconds = 0.0
    conversion_hops = []
    for payload in payloads:
        remote, link, max_link, hops = _layout_exchange(payload, grid)
        remote_c += remote
        link_c += link
        conversion_hops.append(hops)
        lay_noc = max_link / rates.noc_effective_payload_bytes_per_s
        lay_l1 = (2.0 * payload) / (cores * rates.l1_bytes_per_core_s)
        layout_l1_seconds += lay_l1
        layout_seconds += max(lay_noc, lay_l1)

    total_flops = sum(op["flops"] for op in ops)
    grid = tuple(grid)
    return GridCost(
        grid=grid,
        storage_grid=grid,
        compute_grid=grid,
        role="attention",
        predicted_seconds=sum(op["predicted_seconds"] for op in ops) + layout_seconds,
        compute_seconds=sum(op["compute_seconds"] for op in ops),
        dram_seconds=sum(op["dram_seconds"] for op in ops),
        local_l1_seconds=sum(op["local_l1_seconds"] for op in ops),
        noc_seconds=sum(op["noc_seconds"] for op in ops),
        layout_l1_seconds=layout_l1_seconds,
        layout_seconds=layout_seconds,
        flops=int(total_flops),
        dram_bytes=int(sum(op["dram_bytes"] for op in ops)),
        local_l1_bytes=int(sum(op["local_l1_bytes"] for op in ops)),
        layout_l1_bytes=int(2 * sum(payloads)),
        remote_l1_bytes=int(sum(op["remote_l1_bytes"] for op in ops) + remote_c),
        multicast_link_bytes=int(sum(op["multicast_link_bytes"] for op in ops)),
        layout_link_bytes=int(link_c),
        storage_cores=cores,
        compute_grid_cores=cores,
        active_cores=cores,
        available_cores=cores,
        utilization=1.0,
        per_core_flops=total_flops / cores,
        mean_route_hops=max([op["mean_hops"] for op in ops] + conversion_hops),
        per_core_tile_work=(total_flops / (2 * 32 * 32)) / cores,
    )


def choose_cost_min(plans, estimator):
    """Choose lowest modeled cost, retaining deterministic tie-breaking."""
    plans = tuple(plans)
    if not plans:
        raise ValueError("Cannot select from an empty feasible-plan set")
    ranked = [(estimator(plan), plan) for plan in plans]
    return min(ranked, key=lambda row: (row[0].predicted_seconds, tuple(row[0].grid), repr(row[1])))
