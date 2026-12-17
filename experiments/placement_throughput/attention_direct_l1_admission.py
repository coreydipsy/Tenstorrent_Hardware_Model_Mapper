#!/usr/bin/env python3
"""Untimed 128-token direct-L1 attention admission against a fresh DRAM baseline.

Reuses a recorded prompt/trajectory and the existing strict decoder harness.
Each worker acquires the shared hardware lock and records source identity.
"""

import argparse
from dataclasses import asdict
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput import block_placement as runner
from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    opts = parser.parse_args()
    study, output = opts.study.resolve(), opts.directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = runner.read(study / "manifest.json")
    manifest["sources"] = runner.model.execution_sources()
    manifest["measurement_sources"] = runner.measurement_sources()
    runner.save(output / "manifest.json", manifest)
    for subdir, name in (("prompts", "128.json"), ("trajectories", "128.json")):
        target = output / subdir
        target.mkdir()
        shutil.copy2(study / subdir / name, target / name)

    def run(mode, policy, name, **extra):
        spec = runner.spec_for(
            output, manifest,
            mode,
            candidate=(
                "r_dram__a_l1_qkv_l1__m_dram" if name == "direct_l1" and mode != "probe" else None
            ),
            prompt_length=None if mode == "probe" else 128,
            manual_capability_study=True,
            manual_policy=runner.model.canonical(asdict(policy)),
            **extra,
        )
        state = runner.run_child(output, manifest, spec)
        if state["status"] != "passed":
            raise RuntimeError(f"{name} {mode} rejected: {state['result'].get('reason')}")
        if mode != "probe":
            runner.check_identity(manifest, state["result"]["identity"], output)
        return state

    dram, direct = ActivationResidency(), ActivationResidency(attention="l1")
    probe = run("probe", dram, "dram")
    runner.save(output / "probe.json", probe["result"])
    baseline = output / "correctness/dram-eager.pt"
    dram_eager = run("eager", dram, "dram", tensor_output=str(baseline))
    dram_trace = run(
        "trace", dram, "dram", tensor_output=str(output / "correctness/dram-trace.pt"),
        baseline=str(baseline), eager_reference=str(baseline),
    )
    candidate = output / "correctness/direct-l1-eager.pt"
    l1_eager = run(
        "eager", direct, "direct_l1", tensor_output=str(candidate), baseline=str(baseline)
    )
    l1_trace = run(
        "trace", direct, "direct_l1", tensor_output=str(output / "correctness/direct-l1-trace.pt"),
        baseline=str(baseline), eager_reference=str(candidate),
    )
    runner.save(output / "summary.json", dict(
        scope="one-chip Qwen2.5-1.5B direct L1 attention, 128 recorded decode tokens; untimed",
        numerical_gate=dict(pcc_min=0.999, nrmse_max=0.05),
        admission_policy=(
            "DRAM PCC/NRMSE remain recorded as strict-equivalence diagnostics; "
            "the direct-L1 candidate uses explicit experimental quality tolerance"
        ),
        trace_gate="exact",
        baseline=dram_eager["result"]["status"],
        baseline_trace=dram_trace["result"]["status"],
        direct_l1_eager=l1_eager["result"]["status"],
        direct_l1_trace=l1_trace["result"]["status"],
        eager_metrics=l1_eager["result"]["baseline_metrics"],
        trace_metrics=l1_trace["result"]["trace_metrics"],
        identity=l1_eager["result"]["identity"],
    ))
    print(output / "summary.json")


if __name__ == "__main__":
    main()
