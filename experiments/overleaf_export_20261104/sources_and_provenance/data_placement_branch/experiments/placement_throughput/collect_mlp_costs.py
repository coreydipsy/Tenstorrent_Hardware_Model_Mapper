#!/usr/bin/env python3
"""Collect shape calibration or replay real captures using production candidates."""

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
from experiments.placement_throughput.checkpoint_files import weight_map

SHAPES = (
    ("qwen05", 896, 4864, "fit"),
    ("qwen15", 1536, 8960, "fit"),
    ("qwen7", 3584, 18944, "fit"),
    ("phi35", 3072, 8192, "fit"),
    ("qwen3", 2048, 11008, "heldout"),
    ("llama8", 4096, 14336, "heldout"),
)

# Deliberately excluded from v1 fitting and its original held-out evaluation.
# These are engineering probe geometries, not claims about particular models.
ADDITIONAL_SHAPES = (
    ("probe1024_4096", 1024, 4096, "additional_heldout"),
    ("probe2560_13824", 2560, 13824, "additional_heldout"),
    ("probe4096_11008", 4096, 11008, "additional_heldout"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-captures", type=Path)
    parser.add_argument("--additional-shapes", action="store_true")
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError("Use a fresh output")
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_MODEL"] = str(opts.checkpoint.resolve())
    os.environ["AUTO_SHARD_OBJECTIVE"] = "memory_first"
    os.environ.pop("AUTO_SHARD_MLP_COST_MODEL", None)
    report = dict(
        status="running",
        scope=(
            "real captured Qwen replay"
            if opts.real_captures
            else "synthetic dense weights, actual model geometries; fixed Qwen performance precision"
        ),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shapes=ADDITIONAL_SHAPES if opts.additional_shapes else SHAPES,
        thresholds=dict(pcc_min=0.999, nrmse_max=0.05, cpu_nrmse_increase_max=0.01),
        rows=[],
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
        from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
        from models.tt_transformers.tt.auto_shard.cost_model.mlp_execution import (
            CANDIDATES,
            execution_sources,
            kernel_signature,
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
            capacity=capacity,
            execution_sources=execution_sources(),
            runtime_sha256=runtime,
            arch=arch,
            candidates=[asdict(c) for c in CANDIDATES],
        )
        if opts.real_captures:
            capture_manifest = json.loads((opts.real_captures / "manifest.json").read_text())
            assert (
                hashlib.sha256((opts.real_captures / "samples.pt").read_bytes()).hexdigest()
                == capture_manifest["samples_sha256"]
            )
            captures = torch.load(opts.real_captures / "samples.pt", map_location="cpu", weights_only=True)
            report["captures"] = capture_manifest
            cases = [
                (f"{args.model_name}_layer{layer}", args.dim, args.hidden_dim, "real", layer)
                for layer in capture_manifest["layers"]
            ]
        else:
            cases = [(*shape, 0) for shape in (ADDITIONAL_SHAPES if opts.additional_shapes else SHAPES)]
        for name, dim, hidden, split, layer in cases:
            args.dim = dim
            args.hidden_dim = hidden
            state = {}
            if opts.real_captures:
                index = weight_map(opts.checkpoint)
                for local, hf in [("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")]:
                    key = f"model.layers.{layer}.mlp.{hf}.weight"
                    with safe_open(str(opts.checkpoint / index[key]), framework="pt", device="cpu") as f:
                        state[f"mlp.{local}.weight"] = f.get_tensor(key)
            else:
                torch.manual_seed(dim + hidden)
                for local, rows, cols in [("w1", hidden, dim), ("w3", hidden, dim), ("w2", dim, hidden)]:
                    state[f"mlp.{local}.weight"] = (torch.randn(rows, cols) / math.sqrt(cols)).bfloat16()
            module = MLP(
                mesh, None, args, state, None, layer, ttnn.bfloat8_b, args.get_model_config(), state_dict_prefix="mlp"
            )
            context = dict(
                model=args.model_name,
                dim=dim,
                hidden=hidden,
                mesh=[1, 1],
                batch=1,
                input_dtype=str(ttnn.bfloat16),
                weight_dtypes=[str(w.dtype) for w in (module.w1, module.w3, module.w2)],
                projection_dtype=str(module.ccl_dtype),
                product_dtype=str(module.activation_dtype),
                kernel=kernel_signature(module),
                runtime_sha256=runtime,
                arch=arch,
                worker_grid=[mesh.compute_with_storage_grid_size().x, mesh.compute_with_storage_grid_size().y],
            )
            if name == "qwen7" or opts.real_captures:
                report["qwen_context"] = context
                report["model_context"] = context
            if opts.real_captures:
                inputs = [
                    (key, sample["input"], sample["output"])
                    for key, sample in captures.items()
                    if sample["layer"] == layer
                ]
            else:
                inputs = []
                for seed in (3101, 3102):
                    torch.manual_seed(seed)
                    host = torch.zeros(1, 1, 32, dim, dtype=torch.bfloat16)
                    host[:, :, 0] = torch.randn(1, 1, dim).bfloat16()
                    inputs.append((str(seed), host, None))
            for sample, host, captured in inputs:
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
                baseline = None
                baseline_error = None

                def download(t):
                    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()[:, :, :1]

                def error(a, b):
                    return float(((a - b).square().mean() / b.square().mean()).sqrt())

                for candidate in CANDIDATES:
                    row = dict(shape=name, dim=dim, hidden=hidden, split=split, sample=sample, candidate=candidate.name)
                    report["rows"].append(row)
                    if not candidate.feasible(dim, hidden, capacity):
                        row.update(status="filtered", reason="geometry, program divisibility or L1 envelope")
                        save()
                        continue
                    module.residency = candidate.policy(ActivationResidency("dram"))

                    def run():
                        return module(ttnn.clone(x, memory_config=ttnn.DRAM_MEMORY_CONFIG), Mode.DECODE)

                    output = run()
                    actual = download(output)
                    ttnn.deallocate(output)
                    cpu_error = error(actual, cpu)
                    if candidate.name == "dram":
                        baseline = actual.clone()
                        baseline_error = cpu_error
                        if captured is not None:
                            torch.testing.assert_close(actual, captured[:, :, :1], rtol=0, atol=0)
                    pcc = float(torch.corrcoef(torch.stack((actual.flatten(), baseline.flatten())))[0, 1])
                    nrmse = error(actual, baseline)
                    row.update(pcc=pcc, nrmse=nrmse, cpu_nrmse_increase=cpu_error - baseline_error)
                    if not (
                        torch.isfinite(actual).all()
                        and pcc >= 0.999
                        and nrmse <= 0.05
                        and cpu_error - baseline_error <= 0.01
                    ):
                        row["status"] = "rejected_numerical"
                        save()
                        continue
                    warm = run()
                    ttnn.deallocate(warm)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    traced = run()
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    torch.testing.assert_close(download(traced), actual, rtol=0, atol=0)
                    times = []
                    for _ in range(5):
                        ttnn.synchronize_device(mesh)
                        start = time.perf_counter()
                        for _ in range(50):
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                        ttnn.synchronize_device(mesh)
                        times.append((time.perf_counter() - start) * 1000 / 50)
                    ttnn.release_trace(mesh, tid)
                    ttnn.deallocate(traced)
                    row.update(
                        status="passed", trace_eager_exact=True, trace_ms=times, median_ms=statistics.median(times)
                    )
                    print(name, sample, candidate.name, row["median_ms"], flush=True)
                    save()
                ttnn.deallocate(x)
            for w in (module.w1, module.w3, module.w2):
                ttnn.deallocate(w)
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
