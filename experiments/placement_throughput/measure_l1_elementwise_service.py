#!/usr/bin/env python3
"""Measure existing TTNN elementwise read/write service by memory layout.

This is a hardware-property microbenchmark, not a decoder timing fit. It uses
TTNN's existing add kernel on a single Wormhole chip and records both the
requested and observed output memory configurations.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.activation_residency.synthetic_hardware import idle_lock


def _bench(ttnn, torch, mesh, shape, memory_name, memory_config, *, core_grid, reps, iterations):
    count = math.prod(shape)
    host_lhs = torch.randn(shape, dtype=torch.bfloat16)
    host_rhs = torch.randn(shape, dtype=torch.bfloat16)
    mapper = ttnn.ReplicateTensorToMesh(mesh)
    lhs = ttnn.from_torch(
        host_lhs, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config, mesh_mapper=mapper,
    )
    rhs = ttnn.from_torch(
        host_rhs, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config, mesh_mapper=mapper,
    )

    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
    output = ttnn.add(lhs, rhs, memory_config=memory_config)
    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
    observed_memory = str(output.memory_config())
    if memory_name == "dram":
        expected = "BufferType::DRAM"
    else:
        expected = "BufferType::L1"
    if expected not in observed_memory:
        raise RuntimeError(f"Requested {memory_name}, observed {observed_memory}")
    if memory_name == "width_sharded_l1" and "WIDTH_SHARDED" not in observed_memory:
        raise RuntimeError(f"Requested width-sharded L1, observed {observed_memory}")

    # Warm the captured program and validate the captured arithmetic before
    # collecting rates. Trace replay repeatedly writes the same output buffer.
    for _ in range(5):
        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
    actual = ttnn.to_torch(ttnn.get_device_tensors(output)[0]).float()
    torch.testing.assert_close(actual, host_lhs.float() + host_rhs.float(), rtol=0.01, atol=0.02)
    del actual

    elapsed = []
    for _ in range(reps):
        start = time.perf_counter()
        for _ in range(iterations):
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        elapsed.append(time.perf_counter() - start)
    per_iteration = [seconds / iterations for seconds in elapsed]
    bytes_per_add = count * 2 * 3  # two bf16 reads and one bf16 write
    rates = [bytes_per_add / seconds for seconds in per_iteration]
    ttnn.release_trace(mesh, trace_id)
    ttnn.deallocate(output)
    ttnn.deallocate(lhs)
    ttnn.deallocate(rhs)
    return {
        "shape": list(shape),
        "elements": count,
        "memory": memory_name,
        "requested_memory_config": str(memory_config),
        "observed_output_memory_config": observed_memory,
        "logical_bytes_per_add": bytes_per_add,
        "repetitions": reps,
        "trace_iterations_per_repetition": iterations,
        "median_iteration_seconds": statistics.median(per_iteration),
        "median_aggregate_gb_per_second": statistics.median(rates) / 1e9,
        "median_per_core_gb_per_second": statistics.median(rates) / 1e9 / math.prod(core_grid),
        "iteration_seconds": per_iteration,
        "aggregate_gb_per_second": [rate / 1e9 for rate in rates],
        "correctness": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--shapes", default="512x512,1024x1024,2048x1024")
    args = parser.parse_args()
    if args.reps < 3 or args.iterations < 10:
        parser.error("use at least three repetitions and ten trace replays")

    root = Path("/opt/tt-metal")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    shapes = [tuple(int(axis) for axis in item.split("x")) for item in args.shapes.split(",")]
    result = {
        "status": "running",
        "scope": "single-chip TTNN add effective traffic rate, not decoder cost fit",
        "runtime_root": str(root),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "reps": args.reps,
        "iterations": args.iterations,
        "results": [],
    }

    def save():
        output.write_text(json.dumps(result, indent=2) + "\n")

    save()
    lock = None
    mesh = None
    try:
        lock = idle_lock()
        import torch
        import ttnn

        worker_grid = ttnn.CoreGrid(x=8, y=8)
        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0], trace_region_size=2_000_000
        )
        mesh.enable_program_cache()
        result.update(
            runtime_module=ttnn.__file__,
            arch=str(mesh.get_device(0).arch()),
            mesh=list(mesh.shape),
            physical_device_ids=list(mesh.get_device_ids()),
            core_grid=[8, 8],
        )
        placements = (
            ("dram", ttnn.DRAM_MEMORY_CONFIG),
            ("interleaved_l1", ttnn.L1_MEMORY_CONFIG),
        )
        for height, width in shapes:
            shape = (1, 1, height, width)
            if height % 32 or width % 32:
                raise ValueError(f"Shape must be tile aligned: {shape}")
            sharded = ttnn.create_sharded_memory_config(
                shape, core_grid=worker_grid, strategy=ttnn.ShardStrategy.WIDTH
            )
            for memory_name, memory_config in (*placements, ("width_sharded_l1", sharded)):
                print(f"benchmarking {shape} {memory_name}", flush=True)
                row = _bench(
                    ttnn, torch, mesh, shape, memory_name, memory_config,
                    core_grid=(8, 8), reps=args.reps, iterations=args.iterations,
                )
                result["results"].append(row)
                save()
                print(json.dumps({key: row[key] for key in (
                    "memory", "shape", "median_iteration_seconds",
                    "median_aggregate_gb_per_second", "median_per_core_gb_per_second",
                )}), flush=True)
        result["status"] = "passed"
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if mesh is not None:
            mesh.close()
        if lock is not None:
            lock.close()
        save()
    print(output)


if __name__ == "__main__":
    main()
