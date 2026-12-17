#!/usr/bin/env python3
"""Equal-work, unprofiled MLP calibration in two explicit trace contexts."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.activation_residency.synthetic_hardware import idle_lock
from experiments.placement_throughput.mlp_context_model import CONTEXTS

DEV = (
    (512, 2048),
    (512, 4096),
    (768, 4096),
    (1024, 4096),
    (1024, 8192),
    (1536, 8960),
    (2048, 8192),
    (2560, 10240),
    (3072, 10240),
    (3584, 18944),
    (3840, 15360),
    (4096, 18432),
)
FRESH = (
    (640, 3840),
    (896, 5120),
    (1280, 6400),
    (1792, 10240),
    (2304, 9216),
    (2560, 16384),
    (3328, 11264),
    (4096, 17408),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "fresh"), required=True)
    parser.add_argument("--session", type=int, choices=(0, 1), required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    assert os.environ.get("TT_METAL_DEVICE_PROFILER", "0") == "0", "Calibration requires unprofiled execution"
    os.environ.update(HF_MODEL=str(opts.checkpoint.resolve()), AUTO_SHARD_OBJECTIVE="memory_first")
    os.environ.pop("AUTO_SHARD_MLP_COST_MODEL", None)
    pairs = DEV if opts.split == "development" else FRESH
    report = dict(
        status="running",
        split=opts.split,
        session=opts.session,
        pairs=pairs,
        rows=[],
        total_mlps_per_block=50,
        context_definitions=CONTEXTS,
        seed_values=[3101, 3102],
        timing_blocks=5,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        profiled=False,
    )
    save = lambda: opts.output.write_text(json.dumps(report, indent=2) + "\n")
    save()
    mesh = lock = None
    try:
        lock = idle_lock()
        import torch, ttnn
        from models.tt_transformers.tt.model_config import ModelArgs, DecodersPrecision
        from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
        from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model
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
        runtime, arch = model.runtime_identity()
        report.update(capacity=capacity, execution_sources=model.execution_sources(), runtime_sha256=runtime, arch=arch)
        candidates = model.CANDIDATES
        contexts = list(CONTEXTS)
        if opts.session:
            pairs = tuple(reversed(pairs))
            candidates = (candidates[0], *reversed(candidates[1:]))
            contexts.reverse()
        report["execution_order"] = dict(pairs=pairs, candidates=[c.name for c in candidates], contexts=contexts)

        def download(t):
            return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()[:, :, :1]

        def error(a, b):
            return float(((a - b).square().mean() / b.square().mean()).sqrt())

        for dim, hidden in pairs:
            args.dim = dim
            args.hidden_dim = hidden
            torch.manual_seed(dim + hidden)
            state = {
                f"mlp.{name}.weight": (torch.randn(n, k) / math.sqrt(k)).bfloat16()
                for name, n, k in (("w1", hidden, dim), ("w3", hidden, dim), ("w2", dim, hidden))
            }
            module = MLP(
                mesh, None, args, state, None, 0, ttnn.bfloat8_b, args.get_model_config(), state_dict_prefix="mlp"
            )
            identity = dict(
                runtime_sha256=runtime,
                arch=arch,
                worker_grid=[mesh.compute_with_storage_grid_size().x, mesh.compute_with_storage_grid_size().y],
                mesh=[1, 1],
                batch=1,
                input_dtype=str(ttnn.bfloat16),
                weight_dtypes=[str(w.dtype) for w in (module.w1, module.w3, module.w2)],
                projection_dtype=str(module.ccl_dtype),
                product_dtype=str(module.activation_dtype or ttnn.bfloat8_b),
                kernel=model.kernel_signature(module),
                execution_sources=model.execution_sources(),
                candidate_registry=[asdict(c) for c in model.CANDIDATES],
                phase="decode",
                padded_height=32,
            )
            if "identity" in report:
                assert report["identity"] == identity
            else:
                report["identity"] = identity
            for seed in (3101, 3102):
                torch.manual_seed(seed)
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
                    feasible = candidate.feasible(dim, hidden, capacity)
                    if feasible:
                        module.residency = candidate.policy(ActivationResidency("dram"))

                        def run(count=1):
                            for i in range(count):
                                result = module(ttnn.clone(x, memory_config=ttnn.DRAM_MEMORY_CONFIG), Mode.DECODE)
                                if i + 1 < count:
                                    ttnn.deallocate(result)
                            return result

                        output = run()
                        actual = download(output)
                        ttnn.deallocate(output)
                        if candidate.name == "dram":
                            baseline = actual.clone()
                            baseline_error = error(actual, cpu)
                        metrics = dict(
                            pcc=float(torch.corrcoef(torch.stack((actual.flatten(), baseline.flatten())))[0, 1]),
                            nrmse=error(actual, baseline),
                            cpu_nrmse_increase=error(actual, cpu) - baseline_error,
                        )
                        numerical = bool(
                            torch.isfinite(actual).all()
                            and metrics["pcc"] >= 0.999
                            and metrics["nrmse"] <= 0.05
                            and metrics["cpu_nrmse_increase"] <= 0.01
                        )
                    for context in contexts:
                        row = dict(dim=dim, hidden=hidden, seed=seed, candidate=candidate.name, context=context)
                        report["rows"].append(row)
                        if not feasible:
                            row["status"] = "filtered"
                            save()
                            continue
                        row.update(metrics)
                        if not numerical:
                            row["status"] = "rejected_numerical"
                            save()
                            continue
                        pack = CONTEXTS[context]
                        warm = run(pack)
                        torch.testing.assert_close(download(warm), actual, rtol=0, atol=0)
                        ttnn.deallocate(warm)
                        ttnn.synchronize_device(mesh)
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        traced = run(pack)
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        torch.testing.assert_close(download(traced), actual, rtol=0, atol=0)
                        samples = []
                        counts = []
                        for _ in range(5):
                            ttnn.synchronize_device(mesh)
                            start = time.perf_counter()
                            launches = 0
                            for _ in range(50 // pack):
                                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                                launches += 1
                            ttnn.synchronize_device(mesh)
                            samples.append((time.perf_counter() - start) * 1000 / 50)
                            counts.append(launches)
                        assert all(c * pack == 50 for c in counts)
                        ttnn.release_trace(mesh, tid)
                        ttnn.deallocate(traced)
                        row.update(
                            status="passed",
                            trace_eager_exact=True,
                            mlps_per_trace=pack,
                            launches_per_block=counts,
                            measured_total_mlps=[c * pack for c in counts],
                            timing_ms=samples,
                            median_ms=statistics.median(samples),
                        )
                        save()
                        print(
                            opts.split,
                            opts.session,
                            dim,
                            hidden,
                            seed,
                            candidate.name,
                            context,
                            row["median_ms"],
                            flush=True,
                        )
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
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
