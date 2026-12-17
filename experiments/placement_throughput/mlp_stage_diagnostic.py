#!/usr/bin/env python3
"""Capture one decode MLP and compare its matmuls with FP32 references.

This diagnostic compares DRAM and width-sharded execution at the first decoder
MLP. For each projection it computes an independent torch FP32 matmul from the
actual activation and effective, dequantized device weight. It is not a model
quality test or a performance measurement.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class DiagnosticComplete(Exception):
    """Expected stop after capturing the first decode MLP."""


def _host(ttnn, tensor):
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]).float().clone()


def _active_rows(tensor):
    return tensor[..., :1, :] if tensor.ndim >= 2 and tensor.shape[-2] == 32 else tensor


def _sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def worker():
    import torch
    import torch.nn.functional as F
    import ttnn
    from experiments.placement_throughput import block_placement_python as harness
    from models.tt_transformers.tt.auto_shard import mlp_auto_shard as mlp
    from models.tt_transformers.tt.common import Mode

    output = Path(os.environ["MLP_DIAGNOSTIC_OUTPUT"])
    spec = json.loads(Path(os.environ["BLOCK_STUDY_SPEC"]).read_text())
    stages, records = {}, []
    sequence = 0
    active = False

    def capture(name, tensor):
        nonlocal sequence
        if not isinstance(tensor, ttnn.Tensor):
            return None
        value = _host(ttnn, tensor)
        key = f"{sequence:03d}/{name}"
        sequence += 1
        stages[key] = value
        return value

    def instrument(original, name):
        def wrapped(*args, **kwargs):
            if not active:
                return original(*args, **kwargs)
            if name == "linear":
                input_value = _active_rows(capture("linear_input", args[0]))
                weight_value = _host(ttnn, args[1])
                bias = kwargs.get("bias")
                bias_value = _host(ttnn, bias) if isinstance(bias, ttnn.Tensor) else None
                result = original(*args, **kwargs)
                output_value = _active_rows(capture("linear", result))
                reference = torch.matmul(input_value.float(), weight_value.float())
                if bias_value is not None:
                    reference = reference + bias_value.float()
                records.append(dict(
                    operation="linear", input_shape=list(input_value.shape),
                    weight_shape=list(weight_value.shape), output_shape=list(output_value.shape),
                    input_sha256=_sha(input_value), effective_weight_sha256=_sha(weight_value),
                    requested_output_dtype=str(kwargs.get("dtype")),
                    requested_program_config=str(kwargs.get("program_config")),
                    **harness.tensor_metrics(output_value, reference),
                ))
                return result
            if name == "mul":
                left = _active_rows(capture("mul_left", args[0]))
                right = _active_rows(capture("mul_right", args[1]))
                result = original(*args, **kwargs)
                observed = _active_rows(capture("mul", result))
                reference = F.silu(left.float()) * right.float()
                records.append(dict(
                    operation="silu_mul", left_shape=list(left.shape),
                    right_shape=list(right.shape), output_shape=list(observed.shape),
                    requested_output_dtype=str(kwargs.get("dtype")),
                    **harness.tensor_metrics(observed, reference),
                ))
                return result
            return original(*args, **kwargs)
        return wrapped

    original_forward = mlp.MLP.forward

    def first_decode_mlp(self, x, *args, **kwargs):
        nonlocal active
        phase = kwargs.get("mode", args[0] if args else Mode.DECODE)
        if Mode(phase) != Mode.DECODE:
            return original_forward(self, x, *args, **kwargs)
        if active:
            raise RuntimeError("Nested MLP diagnostic")
        capture("mlp_input", x)
        active = True
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(ttnn, "linear", instrument(ttnn.linear, "linear")))
                stack.enter_context(patch.object(ttnn, "mul", instrument(ttnn.mul, "mul")))
                result = original_forward(self, x, *args, **kwargs)
            capture("mlp_output", result)
        finally:
            active = False
        torch.save(stages, output / "stages.pt")
        (output / "stages.json").write_text(json.dumps(records, indent=2) + "\n")
        raise DiagnosticComplete("Captured the first decode MLP; intentional diagnostic stop")

    with patch.object(mlp.MLP, "forward", first_decode_mlp):
        try:
            harness.execute(spec, output / "unused-result.json")
        except DiagnosticComplete:
            (output / "complete.json").write_text(json.dumps(dict(
                status="captured", scope="first decode MLP only; untimed",
                stages_sha256=harness.model.file_sha(output / "stages.pt"),
                prompt_sha256=spec["prompt_sha256"], trajectory_sha256=spec["trajectory_sha256"],
            ), indent=2) + "\n")
        else:
            raise RuntimeError("Diagnostic did not reach its intentional stop")


def run_trial(study_dir, manifest, output, placement):
    from experiments.placement_throughput import block_placement as runner
    from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency

    output.mkdir()
    spec = runner.spec_for(study_dir, manifest, "eager", runner.BASELINE, 128)
    env = runner.environment(manifest)
    if placement == "sharded":
        policy = runner.model.canonical(dict(
            ActivationResidency(
                residual="dram", attention="dram", mlp="l1",
                mlp_layout="width_sharded", mlp_core_grid="auto",
            ).__dict__
        ))
        spec["candidate"] = None
        spec["manual_policy"] = policy
        env.update(runner.manual_policy_environment(policy))
    runner.save(output / "spec.json", spec)
    env.update(BLOCK_STUDY_SPEC=str(output / "spec.json"), MLP_DIAGNOSTIC_OUTPUT=str(output))
    argv = runner.command(manifest, spec)
    argv[1] = str(Path(__file__).resolve())
    with (output / "output.log").open("w") as log:
        subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=manifest["config"].get("timeout", 1800), check=True)
    if not (output / "complete.json").exists():
        raise RuntimeError(f"Missing diagnostic completion marker: {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    from experiments.placement_throughput import block_placement as runner
    from experiments.placement_throughput import block_placement_python as harness
    from experiments.activation_residency.synthetic_hardware import idle_lock
    import torch

    study_dir, output = args.study.resolve(), args.directory.resolve()
    manifest = runner.read(study_dir / "manifest.json")
    source = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        diagnostic_sha256=runner.model.file_sha(__file__),
        execution_sources=runner.model.execution_sources(),
        measurement_sources=runner.measurement_sources(),
        study_manifest_sha256=runner.model.file_sha(study_dir / "manifest.json"),
        runtime_identity=runner.read(study_dir / "probe.json")["identity"],
    )
    if output.exists():
        if not (output / "source.json").exists():
            raise RuntimeError(f"Refusing to overwrite an unrelated diagnostic directory: {output}")
        previous_source = runner.read(output / "source.json")
        stable_previous = {key: value for key, value in previous_source.items() if key != "diagnostic_sha256"}
        stable_current = {key: value for key, value in source.items() if key != "diagnostic_sha256"}
        if stable_previous != stable_current:
            raise RuntimeError(f"Refusing to resume diagnostic with changed study identity: {output}")
        if previous_source.get("diagnostic_sha256") != source["diagnostic_sha256"]:
            source["previous_diagnostic_sha256"] = previous_source.get("diagnostic_sha256")
        runner.save(output / "source.json", source)
    else:
        output.mkdir(parents=True)
        runner.save(output / "source.json", source)
    with idle_lock():
        for name, placement in (("dram", "dram"), ("width-sharded", "sharded")):
            if not (output / name / "complete.json").exists():
                run_trial(study_dir, manifest, output / name, placement)
    baseline = torch.load(output / "dram/stages.pt", weights_only=True)
    sharded = torch.load(output / "width-sharded/stages.pt", weights_only=True)
    stage_comparison = {}
    for key in baseline:
        if key not in sharded:
            raise RuntimeError(f"Missing S counterpart for captured MLP stage {key}")
        left, right = _active_rows(baseline[key]), _active_rows(sharded[key])
        stage_comparison[key] = harness.tensor_metrics(right, left)
    reference_comparison = {
        "dram": runner.read(output / "dram/stages.json"),
        "width_sharded": runner.read(output / "width-sharded/stages.json"),
    }
    report = dict(
        scope="first decoder MLP only; DRAM is comparator while FP32 matmuls use effective device weights",
        runtime_identity=source["runtime_identity"],
        dram_vs_width_sharded_first_differences=[
            dict(stage=key, metrics=value) for key, value in stage_comparison.items()
            if not value["exact"]
        ],
        fp32_operation_references=reference_comparison,
    )
    runner.save(output / "comparison.json", report)
    print(json.dumps({
        "directory": str(output),
        "differing_stages": [key for key, value in stage_comparison.items() if not value["exact"]],
        "reference_stage_metrics": reference_comparison,
    }, indent=2))


if __name__ == "__main__":
    if os.environ.get("MLP_DIAGNOSTIC_OUTPUT"):
        worker()
    else:
        main()
