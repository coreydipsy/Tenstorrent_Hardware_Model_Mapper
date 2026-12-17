#!/usr/bin/env python3
"""Production MLP trace controls and isolated native device-counter attribution."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.activation_residency.synthetic_hardware import idle_lock

PAIRS = ((128, 4096), (256, 2048), (1024, 512), (512, 2048), (512, 1024), (1024, 4096))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--profiled", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    for key in ("TT_METAL_DEVICE_PROFILER", "TT_METAL_PROFILER_MID_RUN_DUMP", "TT_METAL_PROFILER_CPP_POST_PROCESS"):
        assert (os.environ.get(key) == "1") == opts.profiled, (key, "must match --profiled")
    os.environ["HF_MODEL"] = str(opts.checkpoint.resolve())
    os.environ["AUTO_SHARD_OBJECTIVE"] = "memory_first"
    os.environ.pop("AUTO_SHARD_MLP_COST_MODEL", None)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = dict(
        status="running",
        profiled=opts.profiled,
        reverse=opts.reverse,
        pairs=PAIRS,
        rows=[],
        source_sha256=sha(Path(__file__)),
        checkpoint=str(opts.checkpoint.resolve()),
        profiler_environment={
            k: v for k, v in os.environ.items() if k.startswith("TT_METAL_PROFILER") or k == "TT_METAL_DEVICE_PROFILER"
        },
    )
    save = lambda: opts.output.write_text(json.dumps(report, indent=2) + "\n")
    save()
    lock = idle_lock()
    mesh = None
    try:
        import torch, ttnn
        from models.tt_transformers.tt.model_config import ModelArgs, DecodersPrecision
        from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
        from models.tt_transformers.tt.auto_shard.cost_model.mlp_execution import (
            CANDIDATES,
            execution_sources,
            runtime_identity,
        )
        from models.tt_transformers.tt.common import Mode

        torch.set_num_threads(8)
        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0], trace_region_size=4000000
        )
        mesh.enable_program_cache()
        args = ModelArgs(
            mesh,
            instruct=False,
            dummy_weights=False,
            max_batch_size=1,
            max_seq_len=256,
            max_generated_tokens=128,
            optimizations=lambda conf: DecodersPrecision.performance(conf.n_layers, conf.model_name),
        )
        args.auto_shard_residency = ActivationResidency("dram")
        args.auto_shard_workload = (128, 128)
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        capacity = ttnn.get_max_worker_l1_unreserved_size()
        runtime, arch = runtime_identity()
        report.update(
            execution_sources=execution_sources(),
            runtime_sha256=runtime,
            arch=arch,
            capacity=capacity,
            worker_grid=[mesh.compute_with_storage_grid_size().x, mesh.compute_with_storage_grid_size().y],
            candidates=[asdict(c) for c in CANDIDATES],
        )
        seen = set()

        def drain():
            if not opts.profiled:
                return []
            ttnn.ReadDeviceProfiler(mesh)
            records = []
            for chip, programs in ttnn._ttnn.profiler.get_latest_programs_perf_data().items():
                for program in programs:
                    uid = program.program_execution_uid
                    key = (chip, uid.runtime_id, uid.trace_id, uid.trace_id_counter)
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append(
                        dict(
                            chip=chip,
                            runtime_id=uid.runtime_id,
                            trace_id=uid.trace_id,
                            trace_counter=uid.trace_id_counter,
                            cores=program.core_count,
                            available_cores=program.num_available_cores,
                            analyses={
                                name: dict(
                                    start_cycle=value.start_timestamp,
                                    end_cycle=value.end_timestamp,
                                    duration_ns=value.duration,
                                )
                                for name, value in program.program_analyses_results.items()
                            },
                        )
                    )
            return records

        def download(t):
            return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()[:, :, :1]

        def error(a, b):
            return float(((a - b).square().mean() / b.square().mean()).sqrt())

        pairs = tuple(reversed(PAIRS)) if opts.reverse else PAIRS
        candidates = (CANDIDATES[0], *reversed(CANDIDATES[1:])) if opts.reverse else CANDIDATES
        for dim, hidden in pairs:
            args.dim = dim
            args.hidden_dim = hidden
            torch.manual_seed(dim + hidden)
            state = {
                f"mlp.{name}.weight": (torch.randn(rows, cols) / math.sqrt(cols)).bfloat16()
                for name, rows, cols in (("w1", hidden, dim), ("w3", hidden, dim), ("w2", dim, hidden))
            }
            module = MLP(
                mesh, None, args, state, None, 0, ttnn.bfloat8_b, args.get_model_config(), state_dict_prefix="mlp"
            )
            torch.manual_seed(3101)
            host = torch.zeros(1, 1, 32, dim, dtype=torch.bfloat16)
            host[:, :, 0] = torch.randn(1, 1, dim).bfloat16()
            x = ttnn.from_torch(
                host,
                device=mesh,
                mesh_mapper=mapper,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            z = host[:, :, :1].float()
            cpu = torch.nn.functional.linear(
                torch.nn.functional.silu(torch.nn.functional.linear(z, state["mlp.w1.weight"].float()))
                * torch.nn.functional.linear(z, state["mlp.w3.weight"].float()),
                state["mlp.w2.weight"].float(),
            )
            baseline = baseline_error = None
            for candidate in candidates:
                row = dict(dim=dim, hidden=hidden, candidate=candidate.name)
                report["rows"].append(row)
                if not candidate.feasible(dim, hidden, capacity):
                    row["status"] = "filtered"
                    save()
                    continue
                module.residency = candidate.policy(ActivationResidency("dram"))

                def run():
                    return module(ttnn.clone(x, memory_config=ttnn.DRAM_MEMORY_CONFIG), Mode.DECODE)

                output = run()
                actual = download(output)
                ttnn.deallocate(output)
                if candidate.name == "dram":
                    baseline = actual.clone()
                    baseline_error = error(actual, cpu)
                row.update(
                    pcc=float(torch.corrcoef(torch.stack((actual.flatten(), baseline.flatten())))[0, 1]),
                    nrmse=error(actual, baseline),
                    cpu_nrmse_increase=error(actual, cpu) - baseline_error,
                )
                if not (
                    torch.isfinite(actual).all()
                    and row["pcc"] >= 0.999
                    and row["nrmse"] <= 0.05
                    and row["cpu_nrmse_increase"] <= 0.01
                ):
                    row["status"] = "rejected_numerical"
                    save()
                    continue
                warm = run()
                ttnn.deallocate(warm)
                ttnn.synchronize_device(mesh)
                drain()
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                traced = run()
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.synchronize_device(mesh)
                drain()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                torch.testing.assert_close(download(traced), actual, rtol=0, atol=0)
                drain()
                row["trace_eager_exact"] = True
                if opts.profiled:
                    row["profiled_traces"] = []
                    for _ in range(3):
                        ttnn.synchronize_device(mesh)
                        start = time.perf_counter()
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        elapsed = (time.perf_counter() - start) * 1000
                        row["profiled_traces"].append(dict(wall_ms=elapsed, programs=drain()))
                    assert all(r["programs"] for r in row["profiled_traces"]), "Missing native trace counter data"
                else:
                    row["trace_bursts"] = {}
                    for count in (1, 50, 200):
                        samples = []
                        for _ in range(5):
                            ttnn.synchronize_device(mesh)
                            start = time.perf_counter()
                            for _ in range(count):
                                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                            ttnn.synchronize_device(mesh)
                            samples.append((time.perf_counter() - start) * 1000 / count)
                        row["trace_bursts"][str(count)] = dict(samples_ms=samples, median_ms=statistics.median(samples))
                ttnn.release_trace(mesh, tid)
                ttnn.deallocate(traced)
                row["isolated_stages"] = []
                for repeat in range(3):
                    stages = []
                    counts = {}

                    def wrap(name, operation):
                        def measured(*inputs, **kwargs):
                            counts[name] = counts.get(name, 0) + 1
                            metadata = dict(
                                operation=name,
                                index=counts[name],
                                inputs=[
                                    dict(shape=list(t.padded_shape), dtype=str(t.dtype), memory=str(t.memory_config()))
                                    for t in inputs
                                    if hasattr(t, "padded_shape")
                                ],
                                program_config=str(kwargs.get("program_config")),
                                requested_memory=str(kwargs.get("memory_config")),
                            )
                            ttnn.synchronize_device(mesh)
                            drain()
                            start = time.perf_counter()
                            result = operation(*inputs, **kwargs)
                            ttnn.synchronize_device(mesh)
                            elapsed = (time.perf_counter() - start) * 1000
                            metadata.update(wall_ms=elapsed, programs=drain())
                            stages.append(metadata)
                            return result

                        return measured

                    with ExitStack() as stack:
                        for name in ("clone", "to_memory_config", "linear", "mul"):
                            stack.enter_context(patch.object(ttnn, name, wrap(name, getattr(ttnn, name))))
                        output = run()
                    torch.testing.assert_close(download(output), actual, rtol=0, atol=0)
                    ttnn.deallocate(output)
                    drain()
                    row["isolated_stages"].append(stages)
                row["status"] = "passed"
                save()
                print("PASSED", dim, hidden, candidate.name, flush=True)
            ttnn.deallocate(x)
            for weight in (module.w1, module.w3, module.w2):
                ttnn.deallocate(weight)
        report["status"] = "completed"
        save()
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        save()
        raise
    finally:
        if mesh is not None:
            ttnn.close_mesh_device(mesh)
        lock.close()


if __name__ == "__main__":
    main()
