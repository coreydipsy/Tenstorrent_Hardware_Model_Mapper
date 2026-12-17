#!/usr/bin/env python3
"""Isolated DRAM eager/trace comparison without eager-only hidden downloads.

The derived worker differs from block_placement_python.py only by a gated
diagnostic flag. It cannot enter calibration, admission, or profile promotion.
"""

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

from experiments.placement_throughput import block_placement as study


REPLACEMENTS = (
    ('elif current["position"] in wanted:',
     'elif current["position"] in wanted and not spec.get("diagnostic_skip_hidden"):'),
    ('if mode != "trace" or not multi_device:',
     'if (mode != "trace" or not multi_device) and not spec.get("diagnostic_skip_hidden"):'),
)


def derive_worker(source, destination, capture_output=False, verify_cache_restore=False,
                  retain_restore_sources=False, whole_mesh_restore=False):
    code = source.read_text()
    for original, replacement in REPLACEMENTS:
        if code.count(original) != 1:
            raise RuntimeError(f"Expected exactly one worker patch point: {original}")
        code = code.replace(original, replacement)
    root_line = "ROOT = Path(__file__).resolve().parents[2]"
    if code.count(root_line) != 1:
        raise RuntimeError("Cannot locate derived worker repository root")
    code = code.replace(root_line, f"ROOT = Path({str(study.ROOT)!r})")
    if capture_output:
        before = "        restore()\n        return result\n"
        after = (
            '        if spec.get("diagnostic_capture_output"):\n'
            '            capture_logits = self.process_decode_output_host(self.read_decode_output(result[1]))[0]\n'
            '            torch.save(capture_logits.detach().float().clone(), spec["diagnostic_capture_output"])\n'
            "        restore()\n        return result\n"
        )
        if code.count(before) != 1:
            raise RuntimeError("Cannot locate trace capture output hook")
        code = code.replace(before, after)
    if verify_cache_restore:
        before = "        restore()\n        return result\n"
        after = (
            "        restore()\n"
            '        if spec.get("diagnostic_verify_cache_restore"):\n'
            "            differences = []\n"
            "            checked = 0\n"
            "            for cache_index, (target, hosts) in enumerate(saved):\n"
            "                actuals = capture_device_shards(target, ttnn)\n"
            "                for device_index, (expected, actual) in enumerate(zip(hosts, actuals)):\n"
            "                    checked += 1\n"
            "                    if not torch.equal(expected, actual):\n"
            "                        differences.append(dict(cache_index=cache_index, device_index=device_index,\n"
            "                                                max_abs=float((expected.float()-actual.float()).abs().max())))\n"
            '            save(spec["diagnostic_verify_cache_restore"], dict(checked=checked, differences=differences))\n'
            "        return result\n"
        )
        if code.count(before) != 1:
            raise RuntimeError("Cannot locate trace cache restoration hook")
        code = code.replace(before, after)
    if retain_restore_sources:
        before = (
            "    for shard, host in zip(targets, hosts):\n"
            "        source = runtime.from_torch(host, dtype=target.dtype, layout=runtime.TILE_LAYOUT)\n"
            "        runtime.copy_host_to_device_tensor(source, shard)\n"
        )
        after = (
            "    sources = []\n"
            "    for shard, host in zip(targets, hosts):\n"
            "        source = runtime.from_torch(host, dtype=target.dtype, layout=runtime.TILE_LAYOUT)\n"
            "        sources.append(source)\n"
            "        runtime.copy_host_to_device_tensor(source, shard)\n"
            "    return sources\n"
        )
        if code.count(before) != 1:
            raise RuntimeError("Cannot locate per-shard cache restore")
        code = code.replace(before, after)
        before = (
            "        def restore():\n"
            "            for target, hosts in saved:\n"
            "                restore_device_shards(target, hosts, ttnn)\n"
            "            ttnn.synchronize_device(models[0].mesh_device)\n"
        )
        after = (
            "        def restore():\n"
            "            retained_sources = []\n"
            "            for target, hosts in saved:\n"
            "                retained_sources.extend(restore_device_shards(target, hosts, ttnn))\n"
            "            ttnn.synchronize_device(models[0].mesh_device)\n"
        )
        if code.count(before) != 1:
            raise RuntimeError("Cannot locate trace restoration synchronization")
        code = code.replace(before, after)
    if whole_mesh_restore:
        before = (
            "        def restore():\n"
            "            for target, hosts in saved:\n"
            "                restore_device_shards(target, hosts, ttnn)\n"
            "            ttnn.synchronize_device(models[0].mesh_device)\n"
        )
        after = (
            "        def restore():\n"
            "            retained_sources = []\n"
            "            for target, hosts in saved:\n"
            "                source = ttnn.from_torch(torch.cat(hosts, dim=1), dtype=target.dtype,\n"
            "                                         layout=ttnn.TILE_LAYOUT,\n"
            "                                         mesh_mapper=ttnn.ShardTensorToMesh(models[0].mesh_device, dim=1))\n"
            "                retained_sources.append(source)\n"
            "                ttnn.copy_host_to_device_tensor(source, target)\n"
            "            ttnn.synchronize_device(models[0].mesh_device)\n"
        )
        if code.count(before) != 1:
            raise RuntimeError("Cannot locate whole-mesh restoration patch point")
        code = code.replace(before, after)
    return finish_worker(code, destination)


def finish_worker(code, destination):
    destination.write_text(code)
    return study.model.file_sha(destination)


def run(source, directory, capture_output=False, verify_cache_restore=False,
        retain_restore_sources=False, whole_mesh_restore=False):
    source, directory = source.resolve(), directory.resolve()
    if source == directory or source in directory.parents:
        raise ValueError("Diagnostic must be isolated from the admission study")
    manifest = study.read(source / "manifest.json")
    if manifest["sources"] != study.model.execution_sources() or manifest["measurement_sources"] != study.measurement_sources():
        raise RuntimeError("Admission source identity changed; do not reuse old runs")
    directory.mkdir(parents=True, exist_ok=True)
    for relative in ("manifest.json", "prompts/128.json", "trajectories/128.json"):
        src, dst = source / relative, directory / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and study.model.file_sha(dst) != study.model.file_sha(src):
            raise RuntimeError(f"Diagnostic input changed: {dst}")
        if not dst.exists():
            shutil.copy2(src, dst)
    worker = directory / "worker-no-hidden.py"
    expected = derive_worker(study.WORKER, worker, capture_output, verify_cache_restore,
                             retain_restore_sources, whole_mesh_restore) if not worker.exists() else None
    if expected is None:
        # Re-derive in memory to check that a resumed diagnostic uses the same source.
        check = directory / "worker-no-hidden.check.py"
        try:
            expected = derive_worker(study.WORKER, check, capture_output, verify_cache_restore,
                                     retain_restore_sources, whole_mesh_restore)
        finally:
            check.unlink(missing_ok=True)
    if study.model.file_sha(worker) != expected:
        raise RuntimeError("Derived diagnostic worker changed")
    plan = dict(kind="eager_hidden_download_ablation_not_calibration",
                source_manifest_sha256=study.model.file_sha(source / "manifest.json"),
                original_worker_sha256=study.model.file_sha(study.WORKER),
                derived_worker_sha256=expected,
                diagnostic_skip_hidden=True, diagnostic_capture_output=capture_output,
                diagnostic_verify_cache_restore=verify_cache_restore,
                retain_restore_sources=retain_restore_sources,
                whole_mesh_restore=whole_mesh_restore,
                model=manifest["config"]["checkpoint"],
                mesh=manifest["config"]["mesh_shape"], prompt_length=128)
    plan_path = directory / "plan.json"
    if plan_path.exists() and study.read(plan_path) != plan:
        raise RuntimeError("Diagnostic plan changed")
    study.save(plan_path, plan)

    original_command = study.command
    def diagnostic_command(manifest, spec):
        command = original_command(manifest, spec)
        if spec["mode"] != "probe":
            command[1] = str(worker)
        return command

    outputs = {}
    with patch.object(study, "command", diagnostic_command):
        for mode in ("eager", "trace"):
            tensor = directory / "correctness" / f"dram-128-{mode}.pt"
            spec = study.spec_for(
                directory, manifest, mode, study.BASELINE, 128,
                tensor_output=str(tensor.resolve()), diagnostic_skip_hidden=True,
                **({"diagnostic_capture_output": str((directory / "capture-logits.pt").resolve())}
                   if mode == "trace" and capture_output else {}),
                **({"diagnostic_verify_cache_restore": str((directory / "cache-restore.json").resolve())}
                   if mode == "trace" and verify_cache_restore else {}),
                **({"eager_reference": str(outputs["eager"].resolve())} if mode == "trace" else {}),
            )
            state = study.run_child(directory, manifest, spec)
            outputs[mode] = tensor
            print(f"{mode}: {state['status']} {state['result'].get('reason', '')}", flush=True)
    import torch
    from experiments.placement_throughput.block_placement_python import tensor_metrics

    eager = torch.load(outputs["eager"], map_location="cpu", weights_only=True)
    trace = torch.load(outputs["trace"], map_location="cpu", weights_only=True)
    if set(eager) != set(trace):
        raise RuntimeError("Eager and trace diagnostic snapshots have different coverage")
    metrics = {f"logits/{pos}": tensor_metrics(trace[f"logits/{pos}"], eager[f"logits/{pos}"])
               for pos in (128, 191, 255)}
    for pos in (128, 191, 255):
        key = f"logits/{pos}"
        metrics[key]["eager_top_token"] = int(eager[key].flatten().argmax())
        metrics[key]["trace_top_token"] = int(trace[key].flatten().argmax())
    report = dict(kind=plan["kind"], metrics=metrics,
                  all_snapshots_exact=all(torch.equal(eager[key], trace[key]) for key in eager))
    if capture_output:
        capture = torch.load(directory / "capture-logits.pt", map_location="cpu", weights_only=True)
        report["capture_first_token"] = tensor_metrics(capture, eager["logits/128"])
        report["capture_first_token"]["capture_top_token"] = int(capture.flatten().argmax())
        report["capture_first_token"]["eager_top_token"] = int(eager["logits/128"].flatten().argmax())
        report["capture_vs_replay"] = tensor_metrics(capture, trace["logits/128"])
    if verify_cache_restore:
        report["cache_restore"] = study.read(directory / "cache-restore.json")
    study.save(directory / "diagnostic-results.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--capture-output", action="store_true")
    parser.add_argument("--verify-cache-restore", action="store_true")
    parser.add_argument("--retain-restore-sources", action="store_true")
    parser.add_argument("--whole-mesh-restore", action="store_true")
    args = parser.parse_args()
    if args.retain_restore_sources and args.whole_mesh_restore:
        parser.error("Choose one cache restoration variant")
    run(args.source, args.directory, args.capture_output, args.verify_cache_restore,
        args.retain_restore_sources, args.whole_mesh_restore)


if __name__ == "__main__":
    main()
