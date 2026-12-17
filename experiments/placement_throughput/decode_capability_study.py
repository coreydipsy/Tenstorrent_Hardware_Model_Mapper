#!/usr/bin/env python3
"""Manual multi-family decode admission and matched timing; no fitting/promotion.

Reuses the whole-block harness's numerical snapshots, recorded token trajectories,
exact trace comparison, physical-device checks and 127-step timing boundary.
"""

import argparse
from dataclasses import asdict
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import block_placement as runner
from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency


def plans(scope="all", attention_output_block_w=2):
    if type(attention_output_block_w) is not int or attention_output_block_w <= 0:
        raise ValueError("Attention output block width must be a positive integer")
    result = {
        "dram": ActivationResidency(),
        "attention_l1_qkv_dram": ActivationResidency(attention="l1", attention_qkv_memory="dram"),
    }
    if scope == "attention_fix":
        return {name: runner.model.canonical(asdict(policy)) for name, policy in result.items()}
    if scope not in ("all", "attention_shards"):
        raise ValueError(f"Unknown capability plan scope: {scope}")
    for cores in (2, 4, 8):
        name = f"attention_wo_w{cores}" if scope == "attention_shards" else f"attention_w{cores}"
        result[name] = ActivationResidency(
            attention="l1",
            attention_layout="width_sharded",
            attention_core_grid=(cores, 1),
            attention_qkv_memory="dram" if scope == "attention_shards" else "attention",
            # Hardware stage isolation on Qwen2.5-1.5B found that grouping two
            # K tiles makes the width-sharded Wo projection bit-exact to the
            # interleaved reference.  A one-tile block accumulates a small
            # per-layer difference; larger valid blocks still differ.
            attention_output_block_w=attention_output_block_w,
        )
    if scope == "attention_shards":
        result.pop("attention_l1_qkv_dram")
        return {name: runner.model.canonical(asdict(policy)) for name, policy in result.items()}
    # Exercise each local decoder layout independently before composing them.
    # Four cores is legal for both the small-GQA 1.5B model and the wider
    # families used by this study; model-specific geometry can still reject it.
    result["residual_w4"] = ActivationResidency(
        "l1", residual_layout="width_sharded", residual_core_grid=(4, 1)
    )
    result["mlp_w4"] = ActivationResidency(
        "dram", mlp="l1", mlp_layout="width_sharded", mlp_core_grid=(4, 1)
    )
    result["composed_w4"] = ActivationResidency(
        "l1",
        residual_layout="width_sharded",
        residual_core_grid=(4, 1),
        attention_layout="width_sharded",
        attention_core_grid=(4, 1),
        attention_output_block_w=attention_output_block_w,
        mlp_layout="width_sharded",
        mlp_core_grid=(4, 1),
    )
    result["composed_w8"] = ActivationResidency(
        "l1",
        residual_layout="width_sharded",
        residual_core_grid=(8, 1),
        attention_layout="width_sharded",
        attention_core_grid=(8, 1),
        attention_output_block_w=attention_output_block_w,
        mlp_layout="width_sharded",
        mlp_core_grid=(8, 1),
    )
    return {name: runner.model.canonical(asdict(policy)) for name, policy in result.items()}


def sources():
    return dict(
        execution=runner.model.execution_sources(),
        measurement=runner.measurement_sources(),
        capability_runner=runner.model.file_sha(__file__),
    )


def study_manifest(opts):
    checkpoint_config = runner.read(opts.checkpoint / "config.json")
    max_seq_len = min(4096, int(checkpoint_config.get("max_position_embeddings", 4096)))
    if max_seq_len < 256:
        raise ValueError("Checkpoint context length cannot cover the 128-token prompt and decode trajectory")
    scope = "attention_fix" if opts.attention_fix_only else "attention_shards" if opts.attention_shards_only else "all"
    mesh_shape = {"N150": (1, 1), "N150x4": (2, 2), "N300x1x4": (1, 4)}[opts.mesh_device]
    device_ids = list(range(4)) if opts.mesh_device != "N150" else [0]
    return dict(
        schema="manual_decode_capability_v1",
        sources=sources(),
        plan_scope=scope,
        attention_output_block_w=opts.attention_output_block_w,
        plans=plans(scope, opts.attention_output_block_w),
        prompt_length=128,
        repetitions=3,
        timer=runner.model.TIMER,
        config=dict(
            checkpoint=str(opts.checkpoint.resolve()),
            python=str(Path(opts.python).absolute()),
            runtime_root=str(opts.runtime_root.resolve()),
            cache_dir=str((opts.cache_dir or opts.directory / "tensor-cache").resolve()),
            runtime_cache=str((Path.home() / ".cache/tt-metal-residency").resolve()),
            device=0,
            device_ids=device_ids,
            mesh_device=opts.mesh_device,
            mesh_shape=list(mesh_shape),
            seed=4821,
            timeout=1800,
            max_seq_len=max_seq_len,
        ),
    )


def prepare_prompt(directory, manifest):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(manifest["config"]["checkpoint"], local_files_only=True)
    length = manifest["prompt_length"]
    text = "The engineer measured the system and recorded the results. " * (length // 4 + 4)
    tokens = tokenizer.encode(text, add_special_tokens=False)[:length]
    prompt = tokenizer.decode(tokens, skip_special_tokens=False)
    if len(tokens) != length or tokenizer.encode(prompt, add_special_tokens=False) != tokens:
        raise ValueError("Prompt token round trip failed")
    runner.save(directory / "prompts" / f"{length}.json", [dict(prompt=prompt)])


def run(directory, manifest):
    from experiments.activation_residency.synthetic_hardware import idle_lock

    # Availability preflight, with the same lock acquired again by each child.
    with idle_lock():
        pass

    def child(mode, name="dram", **extra):
        spec = runner.spec_for(
            directory,
            manifest,
            mode,
            prompt_length=None if mode == "probe" else 128,
            manual_capability_study=True,
            manual_policy=manifest["plans"][name],
            **extra,
        )
        state = runner.run_child(directory, manifest, spec)
        if state["status"] == "passed" and mode != "probe":
            runner.check_identity(manifest, state["result"]["identity"], directory)
        return state

    probe = child("probe")
    if probe["status"] != "passed":
        raise RuntimeError("Baseline probe failed; stop")
    runner.save(directory / "probe.json", probe["result"])
    state = child("record")
    if state["status"] != "passed":
        raise RuntimeError("Baseline trajectory failed; stop")
    runner.save(directory / "trajectories/128.json", state["result"]["trajectory"])
    eligible, rejected = [], {}
    baseline = directory / "correctness/dram-eager.pt"
    # JSON manifests sort dictionary keys; reference admission must remain first.
    for name in ["dram", *(name for name in manifest["plans"] if name != "dram")]:
        eager = directory / "correctness" / f"{name}-eager.pt"
        try:
            for mode in ("eager", "trace"):
                state = child(
                    mode,
                    name,
                    tensor_output=str((directory / "correctness" / f"{name}-{mode}.pt").resolve()),
                    baseline=str(baseline.resolve()) if name != "dram" else None,
                    eager_reference=str(eager.resolve()) if mode == "trace" else None,
                )
                if state["status"] != "passed":
                    raise runner.CandidateRejected(state["result"].get("reason", "Rejected"))
            eligible.append(name)
        except runner.CandidateRejected as error:
            if name == "dram":
                raise RuntimeError(f"Baseline numerical/trace failure; stop: {error}") from error
            rejected[name] = str(error)
        runner.save(directory / "admission.json", dict(eligible=eligible, rejected=rejected))

    rows = {}
    # Round-robin ordering avoids measuring one candidate only at one point in time.
    for repetition in range(manifest["repetitions"]):
        for name in eligible:
            state = child("timing", name, repetition=repetition)
            if state["status"] != "passed":
                raise RuntimeError(f"Admitted plan failed timing; stop: {name}")
            rows.setdefault(name, []).append(state["result"]["tpot_ms"])
            runner.save(directory / "timings.json", rows)
    smoke = child("smoke")
    if smoke["status"] != "passed":
        raise RuntimeError("Baseline generation smoke failed; stop")
    runner.save(
        directory / "summary.json",
        dict(
            scope="manual capability checks; no calibration or automatic promotion",
            identity=probe["result"]["identity"],
            eligible=eligible,
            rejected=rejected,
            tpot_ms={
                name: dict(
                    raw=values,
                    median=statistics.median(values),
                    median_tokens_per_second=1000 / statistics.median(values),
                )
                for name, values in rows.items()
            },
            baseline_smoke="passed",
            numerical_gate=dict(pcc_min=0.999, nrmse_max=0.05),
            trace_gate="exact",
            timing=manifest["timer"],
            timed_steps=127,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--attention-fix-only", action="store_true")
    parser.add_argument("--attention-shards-only", action="store_true")
    parser.add_argument("--attention-output-block-w", type=int, default=2)
    parser.add_argument("--mesh-device", choices=("N150", "N150x4", "N300x1x4"), default="N150")
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    path = directory / "manifest.json"
    if opts.stage == "prepare":
        if opts.attention_fix_only and opts.attention_shards_only:
            parser.error("choose at most one focused plan scope")
        if not opts.checkpoint or not opts.runtime_root:
            parser.error("prepare requires --checkpoint and --runtime-root")
        if path.exists():
            raise FileExistsError("Preserve the existing study; choose a fresh directory")
        manifest = study_manifest(opts)
        runner.save(path, manifest)
        prepare_prompt(directory, manifest)
        print(f"Prepared {directory}: {len(manifest['plans'])} manual plans, no hardware opened")
    else:
        manifest = runner.read(path)
        if (
            manifest.get("schema") != "manual_decode_capability_v1"
            or manifest["sources"] != sources()
            or manifest["plans"] != plans(
                manifest.get("plan_scope", "all"), manifest.get("attention_output_block_w", 2)
            )
        ):
            raise ValueError("Study sources/plans changed; prepare a fresh directory")
        run(directory, manifest)


if __name__ == "__main__":
    main()
