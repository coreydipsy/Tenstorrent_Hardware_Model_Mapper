#!/usr/bin/env python3
"""Untimed first-decode attention comparison using a recorded study trajectory.

Runs DRAM then L1 serially under the shared hardware lock. Stops deliberately
after the first attention invocation; this is neither admission nor a benchmark.
No calibration, source fingerprints or historical study files are modified.
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class DiagnosticComplete(Exception):
    """Expected stop after the requested attention block, not a device failure."""


def compare_stages(baseline, actual):
    from experiments.placement_throughput.block_placement_python import tensor_metrics

    if not baseline or list(baseline) != list(actual):
        raise RuntimeError("Different or empty attention operation sequence")
    rows = [dict(stage=key, **tensor_metrics(actual[key], baseline[key])) for key in baseline]
    if not rows[0]["exact"]:
        raise RuntimeError("Attention diagnostic inputs differ")
    failure = next((row for row in rows if row["pcc"] < .999 or row["nrmse"] > .05), None)
    return dict(scope="first decode attention only; no timing or full-model validation",
                first_failed_stage=failure, stages=rows)


def worker():
    import torch
    import ttnn
    from experiments.placement_throughput import block_placement_python as harness
    from models.tt_transformers.tt.auto_shard import attention_auto_shard as attention

    output = Path(os.environ["ATTENTION_DIAGNOSTIC_OUTPUT"])
    spec = json.loads(Path(os.environ["BLOCK_STUDY_SPEC"]).read_text())
    expected_identity = json.loads((output.parent / "source.json").read_text())["original_identity"]
    tensors, metadata = {}, []
    active = False
    runtime_context = harness.model.runtime_context

    def checked_context(*args, **kwargs):
        identity = runtime_context(*args, **kwargs)
        if identity != expected_identity:
            raise RuntimeError("Runtime/checkpoint/source identity changed since the recorded study")
        (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        return identity

    def capture(name, value):
        if isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                capture(f"{name}/{i}", item)
        elif isinstance(value, ttnn.Tensor):
            key = f"{len(metadata):03d}/{name}"
            tensors[key] = ttnn.to_torch(ttnn.get_device_tensors(value)[0]).float().clone()
            metadata.append(dict(key=key, shape=list(value.shape), dtype=str(value.dtype),
                                 memory=str(value.memory_config())))

    def instrument(original, name):
        def wrapped(*args, **kwargs):
            if active and name == "linear":
                capture("linear_input", args[0])
            value = original(*args, **kwargs)
            if active:
                capture(name, value)
            return value
        return wrapped

    original = attention.Attention.forward_decode

    def first_attention(self, x, *args, **kwargs):
        nonlocal active
        if active:
            raise RuntimeError("Nested attention diagnostic")
        capture("attention_input", x)
        active = True
        try:
            with patch.object(self, "rotary_embedding_decode",
                              instrument(self.rotary_embedding_decode, "rotary_embedding_decode")):
                value = original(self, x, *args, **kwargs)
            capture("attention_output", value)
        finally:
            active = False
        # Persist before the deliberate stop; pytest tears down the mesh normally.
        torch.save(tensors, output / "stages.pt")
        (output / "stages.json").write_text(json.dumps(metadata, indent=2) + "\n")
        raise DiagnosticComplete("Captured first decode attention; intentional diagnostic stop")

    targets = [
        (ttnn, "linear"), (attention, "all_reduce"),
        (ttnn.experimental, "nlp_create_qkv_heads_decode"),
        (ttnn.experimental, "nlp_concat_heads_decode"),
        (ttnn.transformer, "paged_scaled_dot_product_attention_decode"),
        (ttnn.transformer, "scaled_dot_product_attention_decode"),
    ]
    with ExitStack() as stack:
        stack.enter_context(patch.object(harness.model, "runtime_context", checked_context))
        for owner, name in targets:
            stack.enter_context(patch.object(owner, name, instrument(getattr(owner, name), name)))
        stack.enter_context(patch.object(attention.Attention, "forward_decode", first_attention))
        try:
            harness.execute(spec, output / "unused-result.json")
        except DiagnosticComplete:
            (output / "complete.json").write_text(json.dumps(dict(
                status="captured", scope="first decode attention only; untimed",
                stages_sha256=harness.model.file_sha(output / "stages.pt"),
                prompt_sha256=spec["prompt_sha256"], trajectory_sha256=spec["trajectory_sha256"],
            ), indent=2) + "\n")
        else:
            raise RuntimeError("Diagnostic did not reach its intentional stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    opts = parser.parse_args()
    from experiments.placement_throughput import block_placement as runner
    from experiments.activation_residency.synthetic_hardware import idle_lock

    study, output = opts.study.resolve(), opts.directory.resolve()
    manifest = runner.read(study / "manifest.json")
    output.mkdir(parents=True, exist_ok=False)
    runner.save(output / "source.json", dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        diagnostic_sha256=runner.model.file_sha(__file__),
        measurement_sources=runner.measurement_sources(),
        original_manifest_sha256=runner.model.file_sha(study / "manifest.json"),
        original_identity=runner.read(study / "probe.json")["identity"],
    ))
    # An OS-owned lock is retained by this controller across both fresh workers.
    with idle_lock():
        for memory in ("dram", "l1"):
            directory = output / memory
            directory.mkdir()
            spec = runner.spec_for(study, manifest, "eager", runner.BASELINE, 128)
            runner.save(directory / "spec.json", spec)
            env = runner.environment(manifest)
            env.update(BLOCK_STUDY_SPEC=str(directory / "spec.json"),
                       ATTENTION_DIAGNOSTIC_OUTPUT=str(directory),
                       AUTO_SHARD_RESIDUAL_MEM="dram", AUTO_SHARD_MLP_MEM="dram",
                       AUTO_SHARD_ATTENTION_MEM=memory)
            # The harness checks the baseline policy identity; L1 is a separate
            # explicit registry plan with otherwise identical input/trajectory.
            if memory == "l1":
                spec["candidate"] = "r_dram__a_l1__m_dram"
                runner.save(directory / "spec.json", spec)
            argv = runner.command(manifest, spec)
            argv[1] = str(Path(__file__).resolve())
            with (directory / "output.log").open("w") as log:
                subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               timeout=manifest["config"].get("timeout", 1800), check=True)
            if not (directory / "complete.json").exists():
                raise RuntimeError(f"Missing capture completion: {directory}")
    import torch
    baseline = torch.load(output / "dram/stages.pt", weights_only=True)
    actual = torch.load(output / "l1/stages.pt", weights_only=True)
    comparison = compare_stages(baseline, actual)
    runner.save(output / "comparison.json", comparison)
    print(json.dumps(dict(directory=str(output), first_failed_stage=comparison["first_failed_stage"]), indent=2))


if __name__ == "__main__":
    if os.environ.get("ATTENTION_DIAGNOSTIC_OUTPUT"):
        worker()
    else:
        main()
