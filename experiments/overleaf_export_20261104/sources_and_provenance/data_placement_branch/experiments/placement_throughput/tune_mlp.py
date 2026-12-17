#!/usr/bin/env python3
"""Single-layer Qwen MLP study; experimental programs never alter production code."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.activation_residency.synthetic_hardware import idle_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2401)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError("Use a fresh output file")
    if opts.replays < 1 or opts.repeats < 3:
        raise ValueError("Need positive replays and at least three timing repetitions")
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_MODEL"] = str(opts.checkpoint.resolve())
    os.environ["AUTO_SHARD_OBJECTIVE"] = "memory_first"
    report = dict(
        status="running",
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoint=str(opts.checkpoint.resolve()),
        replays=opts.replays,
        repeats=opts.repeats,
        seed=opts.seed,
        scope="layer 0 real weights, seeded synthetic normalized input, one chip, reference performance precision",
        correctness_thresholds=dict(pcc_min=0.999, nrmse_max=0.05, cpu_nrmse_increase_max=0.01),
        results=[],
    )

    def save():
        opts.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    mesh = None
    lock = idle_lock()
    try:
        import torch
        import ttnn
        from safetensors import safe_open
        from models.tt_transformers.tt.model_config import ModelArgs, DecodersPrecision
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
        from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
        from models.tt_transformers.tt.auto_shard.mlp_local_layout import plan_mlp
        from models.tt_transformers.tt.common import Mode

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
        index = json.loads((opts.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        state = {}
        for local, hf in [("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")]:
            key = f"model.layers.0.mlp.{hf}.weight"
            with safe_open(str(opts.checkpoint / index[key]), framework="pt", device="cpu") as f:
                state[f"mlp.{local}.weight"] = f.get_tensor(key)
        module = MLP(mesh, None, args, state, None, 0, ttnn.bfloat8_b, args.get_model_config(), state_dict_prefix="mlp")
        report.update(
            shape=dict(dim=args.dim, hidden=args.hidden_dim),
            dtypes=dict(projection=str(module.ccl_dtype), product=str(module.activation_dtype)),
            l1_unreserved=ttnn.get_max_worker_l1_unreserved_size(),
            checkpoint_provenance=json.loads((opts.checkpoint / "download-provenance.json").read_text()),
        )
        torch.manual_seed(opts.seed)
        host = torch.zeros(1, 1, 32, args.dim, dtype=torch.bfloat16)
        host[:, :, 0] = torch.randn(1, 1, args.dim).bfloat16()
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        persistent = ttnn.from_torch(
            host,
            device=mesh,
            mesh_mapper=mapper,
            dtype=module.ccl_dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        quantized_host = ttnn.to_torch(ttnn.get_device_tensors(persistent)[0]).float()
        z = quantized_host[:, :, 0]
        gate = torch.nn.functional.linear(z, state["mlp.w1.weight"].float())
        up = torch.nn.functional.linear(z, state["mlp.w3.weight"].float())
        cpu = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, state["mlp.w2.weight"].float())
        baseline = None
        cpu_baseline_error = None
        program_factory = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig
        candidates = [
            ("dram", None, 1, 1, 262144),
            ("l1", None, 1, 1, 262144),
            ("sharded_8x2", (8, 2), 1, 1, 262144),
            ("sharded_4x4", (4, 4), 1, 1, 262144),
            ("sharded_8x2_gateblock7", (8, 2), (7, 1), 1, 262144),
            ("sharded_8x2_downblock37", (8, 2), (1, 37), 1, 262144),
            ("sharded_8x2_blocks7_37", (8, 2), (7, 37), 1, 262144),
            ("sharded_8x1", (8, 1), 1, 1, 262144),
            ("sharded_8x1_budget512k", (8, 1), 1, 1, 524288),
            ("sharded_8x1_block2", (8, 1), 2, 2, 524288),
        ]
        for name, grid, block, subblock, budget in candidates:
            row = dict(name=name, grid=grid, in0_block_w=block, out_subblock_w=subblock, tensor_budget=budget)
            report["results"].append(row)
            if grid:
                try:
                    plan = plan_mlp(
                        (1, 1, 32, args.dim),
                        (1, 1, args.dim, args.hidden_dim),
                        (1, 1, args.hidden_dim, args.dim),
                        grid,
                        persistent.dtype,
                        module.ccl_dtype,
                        module.activation_dtype or ttnn.bfloat8_b,
                        budget,
                    )
                    if plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes > report["l1_unreserved"]:
                        raise ValueError("Tensor envelope plus workspace reserve exceeds unreserved L1")
                    # For this width-sharded program, contraction blocks and output
                    # subblocks must divide each participating shard's tile count.
                    blocks = block if isinstance(block, tuple) else (block, block)
                    if any((w // (32 * grid[0] * grid[1])) % b for w, b in zip((args.dim, args.hidden_dim), blocks)):
                        raise ValueError("Contraction block does not divide shard tiles")
                    if any((w // (32 * grid[0] * grid[1])) % subblock for w in (args.dim, args.hidden_dim)):
                        raise ValueError("Output subblock does not divide output shard tiles")
                    row["plan"] = plan.as_dict()
                except ValueError as exc:
                    row.update(status="filtered", reason=str(exc))
                    save()
                    continue
            module.residency = ActivationResidency(
                "dram" if name == "dram" else "l1",
                mlp_layout="width_sharded" if grid else "interleaved",
                mlp_core_grid=grid,
                mlp_l1_tensor_budget_bytes=budget,
            )

            def factory(**kw):
                chosen = block
                if isinstance(block, tuple):
                    chosen = block[0] if kw["per_core_N"] == args.hidden_dim // (32 * grid[0] * grid[1]) else block[1]
                kw.update(in0_block_w=chosen, out_subblock_w=subblock)
                return program_factory(**kw)

            def pipeline():
                # Production reference MLP consumes its input; keep the uploaded
                # seed persistent and include the same clone in every measurement.
                x = ttnn.clone(persistent, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                return module(x, Mode.DECODE)

            with patch.object(ttnn, "MatmulMultiCoreReuseMultiCast1DProgramConfig", factory):
                print("START", name, flush=True)
                eager = pipeline()
                actual = ttnn.to_torch(ttnn.get_device_tensors(eager)[0]).float()[:, :, 0]
                ttnn.deallocate(eager)
                cpu_error = float(torch.sqrt(torch.mean((actual - cpu) ** 2)) / torch.sqrt(torch.mean(cpu**2)))
                if baseline is None:
                    baseline = actual.clone()
                    cpu_baseline_error = cpu_error
                pcc = float(torch.corrcoef(torch.stack((actual.flatten(), baseline.flatten())))[0, 1])
                nrmse = float(torch.sqrt(torch.mean((actual - baseline) ** 2)) / torch.sqrt(torch.mean(baseline**2)))
                accepted = (
                    torch.isfinite(actual).all()
                    and pcc >= 0.999
                    and nrmse <= 0.05
                    and cpu_error - cpu_baseline_error <= 0.01
                )
                row["correctness"] = dict(
                    pcc=pcc, nrmse=nrmse, cpu_nrmse=cpu_error, cpu_nrmse_increase=cpu_error - cpu_baseline_error
                )
                if not accepted:
                    row.update(status="rejected_numerical", reason="Predeclared numerical thresholds failed")
                    print("REJECT", name, row["correctness"], flush=True)
                    save()
                    continue
                # Isolate each warmed operation in its own trace while its input
                # buffers are still alive. These are diagnostic measurements;
                # their sum need not equal the uninstrumented pipeline timing.
                operations = []

                def instrument(op, original):
                    def wrapped(*a, **kw):
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        result = original(*a, **kw)
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        samples = []
                        for _ in range(3):
                            ttnn.synchronize_device(mesh)
                            start = time.perf_counter()
                            for _ in range(opts.replays):
                                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                            ttnn.synchronize_device(mesh)
                            samples.append(1000 * (time.perf_counter() - start) / opts.replays)
                        ttnn.release_trace(mesh, tid)
                        ttnn.synchronize_device(mesh)
                        operations.append(dict(op=op, trace_ms=samples, median_ms=statistics.median(samples)))
                        return result

                    return wrapped

                with ExitStack() as stack:
                    for op in ("clone", "linear", "mul", "to_memory_config"):
                        stack.enter_context(patch.object(ttnn, op, instrument(op, getattr(ttnn, op))))
                    diagnostic = pipeline()
                ttnn.deallocate(diagnostic)
                row["isolated_operation_traces"] = operations
                warm = pipeline()
                ttnn.deallocate(warm)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                traced = pipeline()
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                trace_actual = ttnn.to_torch(ttnn.get_device_tensors(traced)[0]).float()[:, :, 0]
                torch.testing.assert_close(trace_actual, actual, rtol=0, atol=0)
                samples = []
                for _ in range(opts.repeats):
                    ttnn.synchronize_device(mesh)
                    start = time.perf_counter()
                    for _ in range(opts.replays):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    samples.append(1000 * (time.perf_counter() - start) / opts.replays)
                row.update(
                    status="passed",
                    trace_eager_exact=True,
                    trace_ms=samples,
                    median_trace_ms=statistics.median(samples),
                )
                ttnn.release_trace(mesh, tid)
                ttnn.deallocate(traced)
                print("FINISH", name, row["median_trace_ms"], flush=True)
            save()
        report["status"] = "passed"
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
