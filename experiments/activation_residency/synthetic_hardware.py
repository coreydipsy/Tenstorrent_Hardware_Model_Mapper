#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Real-hardware component checks without pretrained checkpoints.

Exercises production auto-shard RMSNorm and reference/optimized MLP with the real
placement selector, plus a residual addition. This is not full-model/attention
validation or a performance benchmark. Run in a configured TTNN environment.
"""

import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch


class HardwareBusy(RuntimeError):
    """Confirmed device owners; waiting is safe without hiding setup failures."""


def idle_lock():
    lock_path = Path("/tmp/tt-metal-hardware-experiments.lock")
    # Existing shared lock may belong to another user. flock works on a read FD.
    lock = lock_path.open("r") if lock_path.exists() else lock_path.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = sorted(str(p) for p in Path("/dev/tenstorrent").glob("*") if p.name.isdigit())
        if not devices:
            raise RuntimeError("No visible Tenstorrent device nodes")
        owners = subprocess.run(["fuser", *devices], capture_output=True, text=True, timeout=10)
        if owners.returncode == 0 and owners.stdout.strip():
            raise HardwareBusy(f"Devices have active owners: {owners.stdout} {owners.stderr}")
        if owners.returncode != 1 or owners.stdout.strip() or owners.stderr.strip():
            raise RuntimeError(f"Device ownership check failed: {owners.stdout} {owners.stderr}")
    except BaseException:
        lock.close()
        raise
    return lock


def correlation(a, b):
    import torch

    a, b = a.float().flatten(), b.float().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), "Nonfinite output"
    return float(torch.corrcoef(torch.stack((a, b)))[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--objective", choices=("memory_first", "analytical"), default="memory_first")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    # A one-chip mesh has one legal placement; memory-first avoids unrelated
    # fabric-link discovery in the analytical selector when fabric is disabled.
    os.environ["AUTO_SHARD_OBJECTIVE"] = opts.objective
    report = dict(
        status="running",
        scope="single-chip synthetic RMSNorm/MLP/residual components",
        dim=opts.dim,
        hidden=opts.hidden,
        objective=opts.objective,
        results=[],
    )

    def save():
        opts.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    lock = None
    mesh = None
    try:
        lock = idle_lock()
        import torch
        import ttnn
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency, ensure_activation_residency
        from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
        from models.tt_transformers.tt.auto_shard.mlp_auto_shard_optimized import MLP as OptimizedMLP
        from models.tt_transformers.tt.auto_shard.rmsnorm_auto_shard import RMSNorm
        from models.tt_transformers.tt.common import Mode

        report.update(
            torch_version=torch.__version__,
            runtime_module=ttnn.__file__,
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        )
        print("Opening one chip, without fabric or device reset", flush=True)
        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0], trace_region_size=1000000
        )
        report["mesh"] = list(mesh.shape)
        report["device_ids"] = list(mesh.get_device_ids())
        mesh.enable_program_cache()
        mapper = ttnn.ReplicateTensorToMesh(mesh)

        def upload(x, memory=ttnn.DRAM_MEMORY_CONFIG):
            return ttnn.from_torch(
                x, device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=memory, mesh_mapper=mapper
            )

        def download(x):
            return ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()

        simple = upload(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16))
        probe = ttnn.add(simple, simple)
        torch.testing.assert_close(download(probe), torch.full((1, 1, 32, 32), 2.0))
        ttnn.deallocate(simple)
        ttnn.deallocate(probe)
        report["device_probe"] = "passed"
        save()
        print("Device open and add kernel passed", flush=True)
        if opts.probe_only:
            report["status"] = "passed"
            return

        torch.manual_seed(20261028)
        dim, hidden = opts.dim, opts.hidden
        state = {
            "mlp.w1.weight": (torch.randn(hidden, dim) / math.sqrt(dim)).bfloat16(),
            "mlp.w3.weight": (torch.randn(hidden, dim) / math.sqrt(dim)).bfloat16(),
            "mlp.w2.weight": (torch.randn(dim, hidden) / math.sqrt(hidden)).bfloat16(),
            "norm.weight": (1 + 0.05 * torch.randn(dim)).bfloat16(),
        }
        compute = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        precision = SimpleNamespace(get_tensor_dtype=lambda **kw: ttnn.bfloat16, get_math_fidelity=lambda **kw: compute)
        norm = RMSNorm(mesh, dim, state, "norm", axis=None)
        across_policies = {}
        for implementation, mlp_cls in (("reference", MLP), ("optimized", OptimizedMLP)):
            for memory in ("dram", "l1"):
                args = SimpleNamespace(
                    dim=dim,
                    hidden_dim=hidden,
                    ccl_dtype=ttnn.bfloat16,
                    ccl_topology=lambda: ttnn.Topology.Linear,
                    cluster_shape=list(mesh.shape),
                    decoders_optimizations=precision,
                    dummy_weights=True,
                    prefill_len_cutoff=1024,
                    auto_shard_residency=ActivationResidency(memory),
                    auto_shard_workload=(128, 4),
                    batch_size_per_device_group=1,
                )
                mlp = mlp_cls(mesh, None, args, state, None, 0, ttnn.bfloat16, {}, state_dict_prefix="mlp")
                weights = [mlp.w1, mlp.w3, mlp.w2] if implementation == "reference" else [mlp.w1_w3, mlp.w2]
                assert all(w.memory_config() == ttnn.DRAM_MEMORY_CONFIG for w in weights)
                policy = mlp.residency
                for mode, rows in ((Mode.DECODE, 32), (Mode.PREFILL, 128)):
                    torch.manual_seed(1234 + rows)
                    host_input = torch.randn(1, 1, rows, dim).bfloat16()
                    x = upload(host_input)
                    target = policy.memory_config(mode)
                    observed = []

                    def pipeline():
                        stream = ensure_activation_residency(x, mode, policy)
                        normalized = norm(stream, **policy.output_kwargs(mode))
                        output = mlp(normalized, mode)
                        return ttnn.add(stream, output, **policy.output_kwargs(mode))

                    def inspect(name, original):
                        def wrapped(*a, **kw):
                            result = original(*a, **kw)
                            assert result.memory_config() == target, f"{name} ignored {memory} residency"
                            observed.append(dict(operation=name, memory=str(result.memory_config())))
                            return result

                        return wrapped

                    print(f"Running {implementation}/{memory}/{mode.value}", flush=True)
                    with ExitStack() as stack:
                        for op in ("linear", "mul", "rms_norm", "add"):
                            stack.enter_context(patch.object(ttnn, op, inspect(op, getattr(ttnn, op))))
                        eager = pipeline()
                    actual = download(eager)
                    z = host_input.float()
                    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * state["norm.weight"].float()
                    expected = (
                        host_input.float()
                        + (
                            torch.nn.functional.silu(z @ state["mlp.w1.weight"].float().T)
                            * (z @ state["mlp.w3.weight"].float().T)
                        )
                        @ state["mlp.w2.weight"].float().T
                    )
                    pcc = correlation(actual, expected)
                    assert pcc >= 0.99, f"CPU reference PCC {pcc} < 0.99"
                    key = (implementation, mode.value)
                    delta = None
                    if memory == "dram":
                        across_policies[key] = actual
                    else:
                        baseline = across_policies[key]
                        torch.testing.assert_close(actual, baseline, rtol=0.03, atol=0.02)
                        delta = float((actual - baseline).abs().max())
                    row = dict(
                        implementation=implementation,
                        memory=memory,
                        phase=mode.value,
                        cpu_reference_pcc=pcc,
                        dram_l1_max_abs_diff=delta,
                        actual_output_memory=str(eager.memory_config()),
                        observed_operations=observed,
                    )
                    ttnn.deallocate(eager)
                    if mode == Mode.DECODE:
                        # Eager run above compiles kernels; captured graph reuses persistent input.
                        trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
                        traced = pipeline()
                        ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
                        for _ in range(3):
                            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
                            torch.testing.assert_close(download(traced), actual, rtol=0, atol=0)
                        ttnn.release_trace(mesh, trace_id)
                        ttnn.deallocate(traced)
                        row["trace_replays"] = 3
                    ttnn.deallocate(x)
                    report["results"].append(row)
                    save()
                    print(json.dumps({k: v for k, v in row.items() if k != "observed_operations"}), flush=True)
                for weight in weights:
                    ttnn.deallocate(weight)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if mesh is not None:
            import ttnn

            ttnn.close_mesh_device(mesh)
        if lock is not None:
            lock.close()
        save()


if __name__ == "__main__":
    main()
