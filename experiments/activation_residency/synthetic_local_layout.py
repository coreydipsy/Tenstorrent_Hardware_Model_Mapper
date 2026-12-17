#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-chip sharded residual-add checks, including nontrivial height/block grids."""

import argparse
import hashlib
import json
from pathlib import Path

from experiments.activation_residency.synthetic_hardware import idle_lock, correlation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(status="running", harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=[])
    mesh = lock = None

    def save():
        opts.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        lock = idle_lock()
        import torch
        import ttnn
        from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
        from models.tt_transformers.tt.auto_shard.local_layout import residual_add, residual_memory_config

        mesh = ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0], trace_region_size=4000000
        )
        mesh.enable_program_cache()
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        report["runtime_module"] = ttnn.__file__

        def upload(x, dtype, device=mesh):
            return ttnn.from_torch(
                x,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if device else None,
                mesh_mapper=mapper,
            )

        def download(x):
            return ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()

        for layout, height, grid in [
            ("width_sharded", 32, (4, 1)),
            ("height_sharded", 128, (2, 2)),
            ("block_sharded", 64, (2, 2)),
        ]:
            for right_dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
                policy = ActivationResidency("l1", residual_layout=layout, residual_core_grid=grid)
                case = dict(
                    layout=layout,
                    grid=grid,
                    shape=[1, 1, height, 2048],
                    right_dtype=str(right_dtype),
                    eager=[],
                    trace=[],
                )
                report["cases"].append(case)

                def run(a, b):
                    return residual_add(a, b, mode="decode", policy=policy, mesh_device=mesh, dtype=ttnn.bfloat16)

                inputs = []
                actuals = []
                for step in range(3):
                    torch.manual_seed(7000 + step)
                    hosts = [torch.randn(1, 1, height, 2048).bfloat16() for _ in range(2)]
                    inputs.append(hosts)
                    a, b = upload(hosts[0], ttnn.bfloat16), upload(hosts[1], right_dtype)
                    expected = download(a) + download(b)
                    baseline = ttnn.add(a, b, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    out = run(a, b)
                    assert out.memory_config() == residual_memory_config(a, "decode", policy, mesh)
                    actual = download(out)
                    actuals.append(actual)
                    torch.testing.assert_close(actual, download(baseline), rtol=0, atol=0)
                    pcc = correlation(actual, expected)
                    assert pcc >= 0.999
                    case["eager"].append(
                        dict(step=step, cpu_pcc=pcc, exact_interleaved_match=True, memory=str(out.memory_config()))
                    )
                    for tensor in (a, b, baseline, out):
                        ttnn.deallocate(tensor)
                a, b = upload(inputs[0][0], ttnn.bfloat16), upload(inputs[0][1], right_dtype)
                warm = run(a, b)
                ttnn.deallocate(warm)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                out = run(a, b)
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                for step, hosts in enumerate(inputs):
                    for host, dtype, tensor in zip(hosts, (ttnn.bfloat16, right_dtype), (a, b)):
                        ttnn.copy_host_to_device_tensor(upload(host, dtype, device=None), tensor)
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    torch.testing.assert_close(download(out), actuals[step], rtol=0, atol=0)
                    case["trace"].append(dict(step=step, exact_eager_match=True))
                ttnn.release_trace(mesh, tid)
                for tensor in (a, b, out):
                    ttnn.deallocate(tensor)
                save()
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
