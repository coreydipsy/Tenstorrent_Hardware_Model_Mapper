#!/usr/bin/env python3
"""Untimed first-decode attention comparison using a recorded study trajectory.

Runs DRAM then L1 serially under the shared hardware lock. Stops deliberately
after the first attention invocation; this is neither admission nor a benchmark.
No calibration, source fingerprints or historical study files are modified.
"""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class DiagnosticComplete(Exception):
    """Expected stop after the requested attention block, not a device failure."""


PADDED_BATCH_STAGES = {
    "attention_input", "linear_input", "linear", "all_reduce",
    "nlp_concat_heads_decode", "attention_output",
}


def logical_tensor(stage, tensor):
    """Select the active batch-1 row from decode activations padded to 32."""
    name = stage.split("/", 1)[-1]
    return tensor[..., :1, :] if name in PADDED_BATCH_STAGES and tensor.ndim >= 2 and tensor.shape[-2] == 32 else tensor


def compare_stages(baseline, actual):
    from experiments.placement_throughput.block_placement_python import tensor_metrics
    import torch

    if not baseline or list(baseline) != list(actual):
        raise RuntimeError("Different or empty attention operation sequence")
    rows = []
    for key in baseline:
        expected, observed = logical_tensor(key, baseline[key]), logical_tensor(key, actual[key])
        rows.append(dict(
            stage=key,
            logical_shape=list(expected.shape),
            baseline_padding_nonfinite=int((~torch.isfinite(baseline[key])).sum() - (~torch.isfinite(expected)).sum()),
            actual_padding_nonfinite=int((~torch.isfinite(actual[key])).sum() - (~torch.isfinite(observed)).sum()),
            **tensor_metrics(observed, expected),
        ))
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
    from models.tt_transformers.tt.auto_shard import attention_local_layout

    output = Path(os.environ["ATTENTION_DIAGNOSTIC_OUTPUT"])
    spec = json.loads(Path(os.environ["BLOCK_STUDY_SPEC"]).read_text())
    expected_identity = json.loads((output.parent / "source.json").read_text())["original_identity"]
    tensors, metadata = {}, []
    linear_references = []
    active = False
    explicit_qkv = os.environ.get("ATTENTION_DIAGNOSTIC_EXPLICIT_QKV") == "1"
    qkv_linear_seen = False
    qkv_grid = None
    runtime_context = harness.model.runtime_context

    def checked_context(*args, **kwargs):
        identity = runtime_context(*args, **kwargs)
        # A fix-validation run intentionally changes execution sources. Require
        # every hardware, runtime, checkpoint, shape, and precision field to
        # remain frozen; source hashes are recorded separately in source.json.
        stable = lambda value: {k: v for k, v in value.items() if k != "execution_sources"}
        if stable(identity) != stable(expected_identity):
            raise RuntimeError("Runtime/checkpoint/hardware identity changed since the recorded study")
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

    def host_copy(value):
        return ttnn.to_torch(ttnn.get_device_tensors(value)[0]).float().clone()

    def compare_linear_to_fp32(input_tensor, weight_tensor, output_tensor, bias_tensor=None):
        """Use captured, effective device weights for an independent FP32 matmul."""
        import torch

        x = host_copy(input_tensor)
        weight = host_copy(weight_tensor)
        actual = host_copy(output_tensor)
        # Decode tensors pad batch one to 32 rows; compare the active row only.
        if x.ndim >= 2 and x.shape[-2] == 32:
            x = x[..., :1, :]
        if actual.ndim >= 2 and actual.shape[-2] == 32:
            actual = actual[..., :1, :]
        reference = torch.matmul(x.float(), weight.float())
        if bias_tensor is not None:
            bias = host_copy(bias_tensor)
            if bias.ndim >= 2 and bias.shape[-2] == 32:
                bias = bias[..., :1, :]
            reference = reference + bias.float()
        return dict(
            input_shape=list(x.shape), weight_shape=list(weight.shape), output_shape=list(actual.shape),
            input_sha256=__import__("hashlib").sha256(x.contiguous().numpy().tobytes()).hexdigest(),
            effective_weight_sha256=__import__("hashlib").sha256(weight.contiguous().numpy().tobytes()).hexdigest(),
            **harness.tensor_metrics(actual, reference),
        )

    def instrument(original, name):
        def wrapped(*args, **kwargs):
            nonlocal qkv_linear_seen
            linear_args = None
            if active and name == "linear":
                capture("linear_input", args[0])
                linear_args = (args[0], args[1], kwargs.get("bias"))
                if not qkv_linear_seen:
                    qkv_linear_seen = True
                    details = dict(
                        input_shape=list(args[0].shape), input_dtype=str(args[0].dtype),
                        input_memory=str(args[0].memory_config()),
                        weight_shape=list(args[1].shape), weight_dtype=str(args[1].dtype),
                        output_memory=str(kwargs.get("memory_config")),
                        output_dtype=str(kwargs.get("dtype")),
                        compute_kernel_config=str(kwargs.get("compute_kernel_config")),
                        explicit_program=explicit_qkv,
                    )
                    if explicit_qkv:
                        if "program_config" in kwargs:
                            raise RuntimeError("Diagnostic would overwrite an existing QKV program")
                        grid = qkv_grid
                        if grid is None:
                            raise RuntimeError("No QKV compute grid was captured")
                        config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                            compute_with_storage_grid_size=grid,
                            in0_block_w=1,
                            out_subblock_h=1,
                            out_subblock_w=1,
                            per_core_M=max(1, math.ceil(args[0].shape[-2] / 32 / grid[1])),
                            per_core_N=max(1, math.ceil(args[1].shape[-1] / 32 / grid[0])),
                            transpose_mcast=False,
                            fused_activation=None,
                            fuse_batch=False,
                        )
                        kwargs["program_config"] = config
                        details["program_config"] = str(config)
                    (output / "qkv-program.json").write_text(json.dumps(details, indent=2) + "\n")
            value = original(*args, **kwargs)
            if active:
                capture(name, value)
                if name == "linear" and linear_args is not None:
                    linear_references.append(
                        compare_linear_to_fp32(linear_args[0], linear_args[1], value, linear_args[2])
                    )
            return value
        return wrapped

    original = attention.Attention.forward_decode

    def first_attention(self, x, *args, **kwargs):
        nonlocal active, qkv_grid
        if active:
            raise RuntimeError("Nested attention diagnostic")
        capture("attention_input", x)
        grid = self.mesh_device.compute_with_storage_grid_size()
        qkv_grid = (grid.x, grid.y)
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
        (output / "linear-fp32-references.json").write_text(json.dumps(linear_references, indent=2) + "\n")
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
        if os.environ.get("ATTENTION_DIAGNOSTIC_UNPIN_QKV") == "1":
            # Recreate TTNN's original automatic-program control even after the
            # manual direct-L1 path has been pinned in production.
            stack.enter_context(patch.object(attention_local_layout, "interleaved_l1_qkv_program", lambda *a: None))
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
    parser.add_argument("--candidate", choices=("l1_qkv_dram", "wo_w2", "qkv_program"), default="l1_qkv_dram")
    parser.add_argument("--output-block-w", type=int, default=1)
    parser.add_argument("--out-subblock-w", type=int, default=1)
    opts = parser.parse_args()
    from experiments.placement_throughput import block_placement as runner
    from experiments.activation_residency.synthetic_hardware import idle_lock

    study, output = opts.study.resolve(), opts.directory.resolve()
    manifest = runner.read(study / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    source_path = output / "source.json"
    new_source = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        diagnostic_sha256=runner.model.file_sha(__file__),
        measurement_sources=runner.measurement_sources(),
        original_manifest_sha256=runner.model.file_sha(study / "manifest.json"),
        original_identity=runner.read(study / "probe.json")["identity"],
    )
    if source_path.exists():
        old_source = runner.read(source_path)
        old_stable = {key: value for key, value in old_source.items() if key != "diagnostic_sha256"}
        new_stable = {key: value for key, value in new_source.items() if key != "diagnostic_sha256"}
        if old_stable != new_stable:
            raise RuntimeError("Refusing to resume diagnostic against a changed study identity")
        if old_source.get("diagnostic_sha256") != new_source["diagnostic_sha256"]:
            new_source["previous_diagnostic_sha256"] = old_source.get("diagnostic_sha256")
    runner.save(source_path, new_source)
    # An OS-owned lock is retained by this controller across both fresh workers.
    with idle_lock():
        trials = ("dram", "l1") if opts.candidate != "qkv_program" else (
            "dram", "dram_explicit", "l1_direct", "l1_direct_explicit")
        for trial in trials:
            memory = "dram" if trial.startswith("dram") else "l1"
            directory = output / trial
            if (directory / "complete.json").exists():
                continue
            if directory.exists():
                attempt = 1
                while (output / f"{trial}-failed-attempt-{attempt:02d}").exists():
                    attempt += 1
                directory.rename(output / f"{trial}-failed-attempt-{attempt:02d}")
            directory.mkdir()
            spec = runner.spec_for(study, manifest, "eager", runner.BASELINE, 128)
            runner.save(directory / "spec.json", spec)
            env = runner.environment(manifest)
            env["TT_METAL_CACHE"] = os.environ.get("TT_METAL_CACHE", str(Path.home() / ".cache/tt-metal-residency"))
            env.update(BLOCK_STUDY_SPEC=str(directory / "spec.json"),
                       ATTENTION_DIAGNOSTIC_OUTPUT=str(directory),
                       AUTO_SHARD_RESIDUAL_MEM="dram", AUTO_SHARD_MLP_MEM="dram",
                       AUTO_SHARD_ATTENTION_MEM=memory)
            if trial.endswith("explicit"):
                env["ATTENTION_DIAGNOSTIC_EXPLICIT_QKV"] = "1"
            if opts.candidate == "qkv_program" and memory == "l1":
                env["ATTENTION_DIAGNOSTIC_UNPIN_QKV"] = "1"
            # The harness checks the baseline policy identity; L1 is a separate
            # explicit registry plan with otherwise identical input/trajectory.
            if memory == "l1" and opts.candidate == "l1_qkv_dram":
                spec["candidate"] = "r_dram__a_l1_qkv_dram__m_dram"
                env["AUTO_SHARD_ATTENTION_QKV_MEMORY"] = "dram"
                runner.save(directory / "spec.json", spec)
            elif memory == "l1" and opts.candidate == "wo_w2":
                from dataclasses import asdict
                from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency

                policy = runner.model.canonical(asdict(ActivationResidency(
                    attention="l1",
                    attention_layout="width_sharded",
                    attention_core_grid=(2, 1),
                    attention_qkv_memory="dram",
                    attention_output_block_w=opts.output_block_w,
                    attention_out_subblock_w=opts.out_subblock_w,
                )))
                spec["candidate"] = None
                spec["manual_policy"] = policy
                env.update(runner.manual_policy_environment(policy))
                runner.save(directory / "spec.json", spec)
            elif memory == "l1" and opts.candidate == "qkv_program":
                from dataclasses import asdict
                from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency

                policy = runner.model.canonical(asdict(ActivationResidency(attention="l1")))
                spec["candidate"] = None
                spec["manual_policy"] = policy
                env.update(runner.manual_policy_environment(policy))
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
    if opts.candidate == "qkv_program":
        comparison = {
            trial: compare_stages(baseline, torch.load(output / trial / "stages.pt", weights_only=True))
            for trial in trials if trial != "dram"
        }
    else:
        actual = torch.load(output / "l1/stages.pt", weights_only=True)
        comparison = compare_stages(baseline, actual)
    runner.save(output / "comparison.json", comparison)
    reference_report = {
        trial: json.loads((output / trial / "linear-fp32-references.json").read_text())
        for trial in trials
    }
    runner.save(output / "linear-fp32-comparison.json", reference_report)
    failures = (
        {name: result["first_failed_stage"] for name, result in comparison.items()}
        if opts.candidate == "qkv_program" else comparison["first_failed_stage"]
    )
    print(json.dumps(dict(directory=str(output), first_failed_stages=failures), indent=2))


if __name__ == "__main__":
    if os.environ.get("ATTENTION_DIAGNOSTIC_OUTPUT"):
        worker()
    else:
        main()
