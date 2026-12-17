#!/usr/bin/env python3
"""Validate MLP candidates using captured hardware decode activations."""

import argparse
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
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing-replays", type=int, default=1)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--grid", default="4x4", help="width-shard storage/compute grid WxH")
    parser.add_argument("--block-w", type=int, default=1)
    parser.add_argument("--subblock-w", type=int, default=1)
    parser.add_argument("--budget-bytes", type=int, default=262144)
    opts = parser.parse_args()
    try:
        grid = tuple(int(v) for v in opts.grid.lower().split("x"))
    except ValueError as exc:
        raise ValueError("--grid must be WxH") from exc
    if len(grid) != 2 or min(grid) < 1:
        raise ValueError("--grid must be WxH with positive dimensions")
    if min(opts.block_w, opts.subblock_w, opts.budget_bytes) < 1:
        raise ValueError("block, subblock, and budget must be positive")
    if opts.timing_replays < 1 or opts.timing_repeats < 3:
        raise ValueError("Need positive replays and at least three timing repetitions")
    if opts.output.exists():
        raise FileExistsError("Use a fresh output file")
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_MODEL"] = str(opts.checkpoint.resolve())
    os.environ["AUTO_SHARD_OBJECTIVE"] = "memory_first"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    capture_manifest = json.loads((opts.captures / "manifest.json").read_text())
    assert capture_manifest["status"] == "complete"
    assert sha(opts.captures / "samples.pt") == capture_manifest["samples_sha256"]
    report = dict(
        status="running",
        harness_sha256=sha(Path(__file__)),
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        captures=capture_manifest,
        capture_path=str(opts.captures),
        thresholds=dict(pcc_min=0.999, nrmse_max=0.05, cpu_nrmse_increase_max=0.01),
        timing_replays=opts.timing_replays,
        timing_repeats=opts.timing_repeats,
        candidate_config={"grid": list(grid), "in0_block_w": opts.block_w, "out_subblock_w": opts.subblock_w, "budget_bytes": opts.budget_bytes},
        scope="nine captured DRAM-baseline inputs; isolated reference MLP, three real layers, fixed performance precision",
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
        from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
        from models.tt_transformers.tt.common import Mode

        samples = torch.load(opts.captures / "samples.pt", map_location="cpu", weights_only=True)
        assert sorted(samples) == capture_manifest["samples"]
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
        report["l1_unreserved_bytes"] = ttnn.get_max_worker_l1_unreserved_size()
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        index = json.loads((opts.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        program_factory = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig

        def download(tensor):
            return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]).float()[:, :, :1]

        def nrmse(a, b):
            return float(torch.sqrt(torch.mean((a - b) ** 2)) / torch.sqrt(torch.mean(b**2)))

        for layer in capture_manifest["layers"]:
            state = {}
            for local, hf in [("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")]:
                key = f"model.layers.{layer}.mlp.{hf}.weight"
                with safe_open(str(opts.checkpoint / index[key]), framework="pt", device="cpu") as f:
                    state[f"mlp.{local}.weight"] = f.get_tensor(key)
            module = MLP(
                mesh, None, args, state, None, layer, ttnn.bfloat8_b, args.get_model_config(), state_dict_prefix="mlp"
            )
            for key, sample in samples.items():
                if sample["layer"] != layer:
                    continue
                input_dtype = getattr(ttnn, sample["input_dtype"].rsplit(".", 1)[-1].lower())
                host = sample["input"]
                input_sha256 = hashlib.sha256(host.float().contiguous().numpy().tobytes()).hexdigest()
                persistent = ttnn.from_torch(
                    host,
                    device=mesh,
                    mesh_mapper=mapper,
                    dtype=input_dtype,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                uploaded = ttnn.to_torch(ttnn.get_device_tensors(persistent)[0]).float()
                torch.testing.assert_close(uploaded, host, rtol=0, atol=0)
                z = host[:, :, :1]
                cpu = torch.nn.functional.linear(
                    torch.nn.functional.silu(torch.nn.functional.linear(z, state["mlp.w1.weight"].float()))
                    * torch.nn.functional.linear(z, state["mlp.w3.weight"].float()),
                    state["mlp.w2.weight"].float(),
                )
                baseline = None
                baseline_cpu_error = None
                for name in ("dram", "sharded_candidate"):
                    program_records = []
                    sharded = name.startswith("sharded")
                    module.residency = ActivationResidency(
                        "dram" if name == "dram" else "l1",
                        mlp_layout="width_sharded" if sharded else "interleaved",
                        mlp_core_grid=grid if name == "sharded_candidate" else None,
                        mlp_l1_tensor_budget_bytes=opts.budget_bytes if name == "sharded_candidate" else 262144,
                    )

                    def factory(**kw):
                        if name == "sharded_candidate":
                            kw.update(in0_block_w=opts.block_w, out_subblock_w=opts.subblock_w)
                            program_records.append(
                                {
                                    key: (list(value) if isinstance(value, tuple) else value)
                                    if isinstance(value, (tuple, int, float, bool, str))
                                    else repr(value)
                                    for key, value in kw.items()
                                }
                            )
                        return program_factory(**kw)

                    def pipeline():
                        return module(ttnn.clone(persistent, memory_config=ttnn.DRAM_MEMORY_CONFIG), Mode.DECODE)

                    with patch.object(ttnn, "MatmulMultiCoreReuseMultiCast1DProgramConfig", factory):
                        output = pipeline()
                        actual = download(output)
                        ttnn.deallocate(output)
                        cpu_error = nrmse(actual, cpu)
                        if name == "dram":
                            torch.testing.assert_close(actual, sample["output"][:, :, :1], rtol=0, atol=0)
                            baseline = actual.clone()
                            baseline_cpu_error = cpu_error
                        pcc = float(torch.corrcoef(torch.stack((actual.flatten(), baseline.flatten())))[0, 1])
                        error = nrmse(actual, baseline)
                        accepted = bool(
                            torch.isfinite(actual).all()
                            and pcc >= 0.999
                            and error <= 0.05
                            and cpu_error - baseline_cpu_error <= 0.01
                        )
                        row = dict(
                            sample=key,
                            layer=layer,
                            position=sample["position"],
                            candidate=name,
                            pcc=pcc,
                            nrmse=error,
                            cpu_nrmse=cpu_error,
                            cpu_nrmse_increase=cpu_error - baseline_cpu_error,
                            numerical_status="accepted" if accepted else "rejected",
                            input_dtype=str(input_dtype),
                            input_sha256=input_sha256,
                            output_sha256=hashlib.sha256(actual.contiguous().numpy().tobytes()).hexdigest(),
                            weights=[str(w.dtype) for w in (module.w1, module.w3, module.w2)],
                            baseline_exact_capture_match=name == "dram",
                        )
                        # Trace validation is independent of numerical acceptance.
                        # Record it even for rejected candidates; an exact replay
                        # does not imply that their numerical error is acceptable.
                        warm = pipeline()
                        ttnn.deallocate(warm)
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        traced = pipeline()
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        for _ in range(3):
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                            torch.testing.assert_close(download(traced), actual, rtol=0, atol=0)
                        row["trace_eager_exact"] = True
                        if accepted:
                            measurements = []
                            for _ in range(opts.timing_repeats):
                                ttnn.synchronize_device(mesh)
                                start = time.perf_counter()
                                for _ in range(opts.timing_replays):
                                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                                ttnn.synchronize_device(mesh)
                                measurements.append(1000 * (time.perf_counter() - start) / opts.timing_replays)
                            row["trace_ms"] = measurements
                            row["median_trace_ms"] = statistics.median(measurements)
                        ttnn.release_trace(mesh, tid)
                        ttnn.deallocate(traced)
                        if sharded:
                            row["l1_plan"] = module.local_layout_plan.as_dict()
                            row["actual_matmul_program_configs"] = program_records
                        report["results"].append(row)
                        print(
                            key, name, row["numerical_status"], pcc, error, cpu_error - baseline_cpu_error, flush=True
                        )
                        save()
                ttnn.deallocate(persistent)
            for tensor in (module.w1, module.w3, module.w2):
                ttnn.deallocate(tensor)
        report["summary"] = {
            name: dict(
                accepted=sum(r["numerical_status"] == "accepted" for r in report["results"] if r["candidate"] == name),
                total=sum(r["candidate"] == name for r in report["results"]),
            )
            for name in ("dram", "sharded_candidate")
        }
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
