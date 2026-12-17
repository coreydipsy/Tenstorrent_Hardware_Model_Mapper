#!/usr/bin/env python3
"""Resumable hardware study for shared decoder activation placement.

Only probe/admit/collect/validate/smoke open hardware. Plan and fit are host-only.
Run with --help; see docs/data-placement/block-selector-handoff.md.
"""

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.tt_transformers.tt.auto_shard.cost_model import block_execution as model
from experiments.placement_throughput import block_placement_model as fitting
from experiments.placement_throughput.fabric_health import run_preflight

DEV = (128, 512, 1024, 2048)
HELDOUT = (256, 768, 1536)
BASELINE = "r_dram__a_dram__m_dram"
QUALITY_TOLERANT_CANDIDATES = {
    "r_dram__a_l1_qkv_l1__m_dram",
    "r_dram__a_auto_qkv_l1__m_dram",
}
STUDY_SCHEMA = "block_placement_study_v1"
WORKER = ROOT / "experiments/placement_throughput/block_placement_python.py"


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def measurement_sources():
    return {
        str(p.relative_to(ROOT)): model.file_sha(p)
        for p in (
            Path(__file__),
            WORKER,
            ROOT / "experiments/placement_throughput/block_placement_model.py",
        )
    }


def selected_candidates(
    include_shards, include_experimental, include_direct_l1, requested=(), capability_study=False,
    include_shape_driven=False,
):
    available = {c.name: c for c in model.candidates(
        include_shards, include_experimental, include_direct_l1,
        include_shape_driven=include_shape_driven,
    )}
    if capability_study:
        registry = model.registry(include_experimental, include_shape_driven=include_shape_driven)
        for name in ("r_dram__a_wo_w4__m_dram", "r_dram__a_wo_w8__m_dram", "r_dram__a_l1_qkv_dram__m_dram", "r_dram__a_l1_bf16__m_dram"):
            if name in registry:
                available.setdefault(name, registry[name])
    if not requested:
        return tuple(available)
    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError(f"Unknown or disabled block candidates: {sorted(unknown)}")
    names = {BASELINE, *requested}
    return tuple(name for name in available if name in names)


def environment(manifest):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("AUTO_SHARD_", "FORCE_", "MLP_FF", "ATTN_")) or key in (
            "CI",
            "PYTEST_ADDOPTS",
            "AUTO_DP",
            "PAD_MLP_CORES",
            "MAX_PREFILL_CHUNK_SIZE",
            "TT_MESH_GRAPH_DESC_PATH",
            "TT_METAL_DEVICE_PROFILER",
        ):
            env.pop(key, None)
    config = manifest["config"]
    env.update(
        HF_MODEL=config["checkpoint"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=str(ROOT),
        MESH_DEVICE=config.get("mesh_device", "N150"),
        ARCH_NAME="wormhole_b0",
        AUTO_DP="0",
        AUTO_SHARD_OPTIMIZED="0",
        AUTO_SHARD_OBJECTIVE=config.get("objective", "memory_first"),
        FORCE_HOST_SAMPLING="1",
        TT_METAL_DEVICE_PROFILER="0",
        TT_CACHE_PATH=config["cache_dir"],
    )
    if config["runtime_root"]:
        # TT_METAL_RUNTIME_ROOT selects the source-matched installed kernels
        # and compiler.  TT_METAL_HOME is intentionally the writable mapper
        # checkout so generated graph/mapping artifacts do not require write
        # access to a teammate's Metalium installation.
        env.update(TT_METAL_HOME=str(ROOT), TT_METAL_RUNTIME_ROOT=config["runtime_root"])
        if config.get("mesh_device") in ("N150x4", "N300x1x4"):
            env["TT_MESH_GRAPH_DESC_PATH"] = str(
                Path(config["runtime_root"])
                / "tt_metal/fabric/mesh_graph_descriptors/n300_2x2_count2_mesh_graph_descriptor.textproto"
            )
    if config.get("runtime_cache"):
        env["TT_METAL_CACHE"] = config["runtime_cache"]
    return env


def command(manifest, spec):
    argv = [manifest["config"]["python"], str(WORKER)]
    if spec["mode"] == "probe":
        return argv + ["--probe"]
    return argv + [
        "-m",
        "pytest",
        "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
        "-k",
        "performance and batch-1 and not ci",
        "-q",
        "-s",
        "-c",
        str(ROOT / "pytest.ini"),
        f"--rootdir={ROOT}",
        f"--confcutdir={ROOT}",
        "--color=no",
        f"--timeout={manifest['config'].get('timeout', 1800)}",
        "--batch_size",
        "1",
        "--max_seq_len",
        str(manifest["config"].get("max_seq_len", 4096)),
        "--max_generated_tokens",
        "128",
        "--data_parallel",
        "1",
        "--repeat_batches",
        "1",
        "--stop_at_eos",
        "0",
        "--enable_trace",
        f"--input_prompts={spec['prompt']}",
        "--instruct",
        "0",
        "--mode",
        "full",
        "--page_params",
        json.dumps(dict(page_block_size=64, page_max_num_blocks_per_dp=64)),
    ]


def manual_policy_environment(policy):
    """Explicit manual study controls; never expand the automatic registry."""
    from dataclasses import asdict
    from models.tt_transformers.tt.auto_shard.act_layout import resolve_activation_residency

    values = asdict(resolve_activation_residency(policy))
    env = {}
    for name, value in values.items():
        if value is None:
            continue
        key = (
            "ACT_MEM"
            if name == "memory"
            else f"{name.upper()}_MEM" if name in ("residual", "attention", "mlp") else name.upper()
        )
        env[f"AUTO_SHARD_{key}"] = (
            value if isinstance(value, str) else "x".join(map(str, value))
            if name.endswith("core_grid") else str(value)
        )
    return env


def run_child(directory, manifest, spec):
    """Immutable run identity; completed passing/rejected runs are never rerun on resume."""
    directory = Path(directory)
    run_id = model.digest(dict(manifest=model.digest(manifest), spec=spec))[:24]
    run_dir = directory / "runs" / run_id
    state_path = run_dir / "state.json"
    if state_path.exists():
        state = read(state_path)
        if state["status"] in ("passed", "rejected"):
            if (
                state["spec"] != spec
                or state["result_sha256"] != model.file_sha(run_dir / "result.json")
                or state["result"] != read(run_dir / "result.json")
            ):
                raise ValueError("Saved run identity or result changed")
            if state["status"] == "passed" and spec.get("tensor_output"):
                tensor_path = Path(spec["tensor_output"])
                if not tensor_path.exists() or model.file_sha(tensor_path) != state["result"]["tensor_sha256"]:
                    raise ValueError("Saved correctness tensors are missing or changed")
            return state
        if state["status"] == "failed":
            raise RuntimeError(f"Previous unexpected/device failure: {run_dir}; inspect before starting a fresh study")
        # A running state left by an interrupted parent is safely retried under the hardware lock.
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = dict(spec)
    save(run_dir / "spec.json", spec)
    state = dict(status="running", spec=spec, run_id=run_id)
    save(state_path, state)
    result_path = run_dir / "result.json"
    result_path.unlink(missing_ok=True)  # never interpret a stale interrupted worker result
    env = environment(manifest)
    env["BLOCK_STUDY_SPEC"] = str((run_dir / "spec.json").resolve())
    env["BLOCK_STUDY_RESULT"] = str((run_dir / "result.json").resolve())
    if spec.get("profile"):
        env["AUTO_SHARD_BLOCK_COST_MODEL"] = spec["profile"]
    elif spec.get("manual_policy"):
        if spec.get("candidate"):
            raise ValueError("Manual policy and registered candidate are mutually exclusive")
        env.update(manual_policy_environment(spec["manual_policy"]))
    elif spec.get("candidate"):
        policy = model.registry(
            manifest["config"].get("experimental_candidates", False),
            include_shape_driven=manifest["config"].get("shape_driven_candidates", False),
        )[spec["candidate"]].policy
        env.update(
            AUTO_SHARD_RESIDUAL_MEM=policy.residual,
            AUTO_SHARD_ATTENTION_MEM=policy.attention,
            AUTO_SHARD_MLP_MEM=policy.mlp,
            AUTO_SHARD_RESIDUAL_LAYOUT=policy.residual_layout,
            AUTO_SHARD_MLP_LAYOUT=policy.mlp_layout,
            AUTO_SHARD_ATTENTION_QKV_DTYPE=policy.attention_qkv_dtype,
            AUTO_SHARD_ATTENTION_QKV_MEMORY=policy.attention_qkv_memory,
            AUTO_SHARD_ATTENTION_LAYOUT=policy.attention_layout,
        )
        if policy.attention_core_grid:
            env["AUTO_SHARD_ATTENTION_CORE_GRID"] = (
                policy.attention_core_grid
                if isinstance(policy.attention_core_grid, str)
                else "x".join(map(str, policy.attention_core_grid))
            )
        if policy.attention_layout != "interleaved":
            env.update(
                AUTO_SHARD_ATTENTION_QKV_BLOCK_W=str(policy.attention_qkv_block_w),
                AUTO_SHARD_ATTENTION_OUTPUT_BLOCK_W=str(policy.attention_output_block_w),
                AUTO_SHARD_ATTENTION_OUT_SUBBLOCK_W=str(policy.attention_out_subblock_w),
                AUTO_SHARD_ATTENTION_L1_TENSOR_BUDGET_BYTES=str(policy.attention_l1_tensor_budget_bytes),
            )
        if policy.residual_core_grid:
            env["AUTO_SHARD_RESIDUAL_CORE_GRID"] = (
                policy.residual_core_grid
                if isinstance(policy.residual_core_grid, str)
                else "x".join(map(str, policy.residual_core_grid))
            )
        if policy.mlp_core_grid:
            env.update(
                AUTO_SHARD_MLP_CORE_GRID=(
                    policy.mlp_core_grid
                    if isinstance(policy.mlp_core_grid, str)
                    else "x".join(map(str, policy.mlp_core_grid))
                ),
                AUTO_SHARD_MLP_GATE_BLOCK_W=str(policy.mlp_gate_block_w),
                AUTO_SHARD_MLP_DOWN_BLOCK_W=str(policy.mlp_down_block_w),
                AUTO_SHARD_MLP_OUT_SUBBLOCK_W=str(policy.mlp_out_subblock_w),
                AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES=str(policy.mlp_l1_tensor_budget_bytes),
            )
    if spec.get("experimental_quality_tolerance"):
        # The opt-in applies to manual diagnostics and automatic evaluation as
        # well as registered candidate runs. Runtime choose() still restricts
        # the exception to designated width-sharded attention policies.
        env["AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY"] = "1"
    from experiments.activation_residency.synthetic_hardware import idle_lock

    print(f"START {spec['mode']} {spec.get('candidate', '')} P={spec.get('prompt_length', '')} {run_id}", flush=True)
    lock = idle_lock()
    try:
        with (run_dir / "output.log").open("w") as log:
            completed = subprocess.run(
                command(manifest, spec),
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=manifest["config"]["timeout"],
            )
        code = completed.returncode
    except subprocess.TimeoutExpired:
        code = 124
    finally:
        lock.close()
    result = read(result_path) if result_path.exists() else dict(status="failed", reason="worker produced no result")
    if code == 124:
        result = dict(status="failed", reason="Hardware subprocess timed out; inspect device health before resuming")
    if result["status"] == "passed" and code != 0:
        result = dict(status="failed", reason=f"pytest/process failed after worker completed: {code}")
    if result["status"] == "passed" and spec["mode"] != "probe":
        log_text = (run_dir / "output.log").read_text(errors="replace")
        if not re.search(r"\b1 passed\b", log_text):
            result = dict(status="failed", reason="Expected exactly one passing demo test")
    if result["status"] == "passed" and spec["mode"] in ("timing", "automatic", "smoke"):
        matches = re.findall(r"Average speed:\s*([\d.]+)ms @", (run_dir / "output.log").read_text(errors="replace"))
        if len(matches) != 1:
            result = dict(status="failed", reason="Missing unique end-to-end TPOT summary")
        else:
            # Worker records unrounded per-step durations, independent of log rounding.
            if result.get("timed_steps") != 127 or result.get("tpot_ms", 0) <= 0:
                result = dict(status="failed", reason="Wrong timing window or missing unrounded durations")
    save(result_path, result)
    state.update(status=result["status"], exit_code=code, result_sha256=model.file_sha(result_path), result=result)
    save(state_path, state)
    print(f"FINISH {run_id} {state['status']}", flush=True)
    if state["status"] not in ("passed", "rejected"):
        raise RuntimeError(f"Study stopped: {result.get('reason')}; inspect {run_dir / 'output.log'}")
    return state


def manifest_for(opts):
    directory = opts.directory.resolve()
    path = directory / "manifest.json"
    if path.exists():
        manifest = read(path)
        if manifest.get("schema") != STUDY_SCHEMA:
            raise ValueError("Unsupported study manifest schema")
        if not getattr(opts, "allow_source_drift", False) and (
            manifest["sources"] != model.execution_sources() or manifest["measurement_sources"] != measurement_sources()
        ):
            raise ValueError("Sources changed since study creation; use a fresh directory")
        for name in ("checkpoint", "runtime_root", "cache_dir"):
            value = getattr(opts, name)
            if value is not None and str(value.resolve()) != manifest["config"][name]:
                raise ValueError(f"Cannot change {name} on resume; use a fresh study directory")
        if (
            getattr(opts, "objective", None) is not None
            and opts.objective != manifest["config"].get("objective", "memory_first")
        ):
            raise ValueError("Cannot change objective on resume; use a fresh study directory")
        if opts.include_shards and not manifest["config"]["include_shards"]:
            raise ValueError("Cannot add shards to a frozen interleaved study; use a new directory")
        if opts.include_experimental and not manifest["config"].get("experimental_candidates", False):
            raise ValueError("Cannot add experimental candidates to a frozen study; use a new directory")
        if getattr(opts, "include_direct_l1", False) and not manifest["config"].get("direct_l1_candidates", False):
            raise ValueError("Cannot add direct L1 QKV candidates to a frozen study; use a new directory")
        if getattr(opts, "include_shape_driven", False) and not manifest["config"].get("shape_driven_candidates", False):
            raise ValueError("Cannot add shape-driven candidates to a frozen study; use a new directory")
        if getattr(opts, "capability_study", False) and not manifest["config"].get("capability_study", False):
            raise ValueError("Cannot enable capability-study mode on a frozen study; use a fresh study directory")
        requested_lengths = list(getattr(opts, "admission_lengths", None) or ())
        if requested_lengths and requested_lengths != manifest["config"].get("admission_lengths", []):
            raise ValueError("Cannot change admission_lengths on resume; use a fresh study directory")
        if getattr(opts, "candidate", ()) and selected_candidates(
            manifest["config"]["include_shards"], manifest["config"].get("experimental_candidates", False),
            manifest["config"].get("direct_l1_candidates", False), opts.candidate,
            capability_study=manifest["config"].get("capability_study", False),
            include_shape_driven=manifest["config"].get("shape_driven_candidates", False),
        ) != tuple(manifest["config"].get("selected_candidates", ())):
            raise ValueError("Cannot change selected candidates in a frozen study")
        return manifest
    if opts.stage != "probe":
        raise ValueError("Run probe first to create the study manifest")
    if not opts.checkpoint:
        raise ValueError("probe requires --checkpoint")
    capability_study = bool(getattr(opts, "capability_study", False))
    max_seq_len = 4096
    checkpoint_config = opts.checkpoint / "config.json"
    if capability_study and checkpoint_config.is_file():
        max_seq_len = min(4096, int(read(checkpoint_config).get("max_position_embeddings", 4096)))
        if max_seq_len < 256:
            raise ValueError("Checkpoint context length cannot cover capability admission")
    admission_lengths = list(getattr(opts, "admission_lengths", None) or ())
    if capability_study and not admission_lengths:
        admission_lengths = [128, 2048] if max_seq_len >= 2048 + 128 else [128, 1024]
    if any(type(length) is not int or length <= 0 or length + 128 > max_seq_len for length in admission_lengths):
        raise ValueError(f"Admission lengths {admission_lengths} exceed max_seq_len={max_seq_len} - 128")
    mesh_shape = {"N150": (1, 1), "N150x4": (2, 2), "N300x1x4": (1, 4)}[opts.mesh_device]
    device_ids = list(range(4)) if opts.mesh_device != "N150" else [opts.device]
    config = dict(
        checkpoint=str(opts.checkpoint.resolve()),
        python=str(Path(opts.python).absolute()),
        runtime_root=str(opts.runtime_root.resolve()) if opts.runtime_root else None,
        cache_dir=str((opts.cache_dir or directory / "tensor-cache").resolve()),
        device=opts.device,
        device_ids=device_ids,
        mesh_device=opts.mesh_device,
        mesh_shape=list(mesh_shape),
        objective=getattr(opts, "objective", None) or "memory_first",
        seed=opts.seed,
        include_shards=opts.include_shards,
        experimental_candidates=opts.include_experimental,
        direct_l1_candidates=getattr(opts, "include_direct_l1", False),
        shape_driven_candidates=getattr(opts, "include_shape_driven", False),
        selected_candidates=list(selected_candidates(
            opts.include_shards, opts.include_experimental,
            getattr(opts, "include_direct_l1", False), getattr(opts, "candidate", ()),
            capability_study=capability_study,
            include_shape_driven=getattr(opts, "include_shape_driven", False),
        )),
        timeout=opts.timeout,
    )
    if capability_study:
        config["capability_study"] = True
        config["max_seq_len"] = max_seq_len
    if admission_lengths:
        config["admission_lengths"] = admission_lengths
    manifest = dict(
        schema=STUDY_SCHEMA,
        config=config,
        sources=model.execution_sources(),
        measurement_sources=measurement_sources(),
        development=list(DEV),
        heldout=list(HELDOUT),
        timer=model.TIMER,
        candidates=[c.as_dict() for c in model.candidates(
            opts.include_shards, opts.include_experimental, getattr(opts, "include_direct_l1", False),
        )],
    )
    save(path, manifest)
    return manifest


def prepare_prompts(directory, manifest):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(manifest["config"]["checkpoint"], local_files_only=True)
    result = {}
    lengths = tuple(manifest["config"].get("admission_lengths") or (DEV + HELDOUT))
    for length in lengths:
        text = (
            "The engineer measured the system and recorded the results. "
            if length in DEV
            else "The researcher observed the forest and described the changing seasons. "
        ) * (length + 1)
        prompt = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)[:length], skip_special_tokens=False)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) != length:
            raise ValueError(f"Prompt round trip did not preserve {length} tokens")
        path = directory / "prompts" / f"{length}.json"
        content = [dict(prompt=prompt)]
        if path.exists() and read(path) != content:
            raise ValueError("Prompt fixture changed")
        save(path, content)
        result[length] = str(path.resolve())
    return result


def spec_for(directory, manifest, mode, candidate=None, prompt_length=None, repetition=0, **extra):
    spec = dict(
        mode=mode,
        candidate=candidate,
        prompt_length=prompt_length,
        repetition=repetition,
        seed=manifest["config"]["seed"],
        device=manifest["config"]["device"],
        device_ids=manifest["config"].get("device_ids", [manifest["config"]["device"]]),
        mesh_shape=manifest["config"].get("mesh_shape", [1, 1]),
        checkpoint=manifest["config"]["checkpoint"],
        max_seq_len=manifest["config"].get("max_seq_len", 4096),
        shape_driven_candidates=manifest["config"].get("shape_driven_candidates", False),
        **extra,
    )
    if manifest["config"].get("capability_study") and mode not in ("automatic", "smoke") and not extra.get("profile"):
        spec.setdefault("manual_capability_study", True)
        if mode in ("eager", "trace") and candidate != BASELINE:
            # First-pass capability studies record numerical/trace differences
            # without turning them into execution failures. Production studies
            # keep the existing strict gates.
            spec["matrix_sweep"] = True
    if candidate and (candidate.startswith("r_dram__a_l1w2__") or candidate in QUALITY_TOLERANT_CANDIDATES):
        spec["quality_tolerant_candidates"] = [candidate]
        spec["experimental_quality_tolerance"] = True
    if mode in ("automatic", "smoke") and (
        manifest["config"].get("experimental_candidates", False)
        or manifest["config"].get("direct_l1_candidates", False)
    ):
        spec["experimental_quality_tolerance"] = True
        profile_path = spec.get("profile")
        if profile_path and Path(profile_path).exists():
            profile = read(Path(profile_path))
            names = set(profile.get("quality_tolerant_candidates", ()))
            if profile.get("experimental_candidates"):
                names.update(
                    name for name in profile.get("coefficients", {})
                    if name.startswith("r_dram__a_l1w2__")
                )
            spec["quality_tolerant_candidates"] = sorted(names)
    if prompt_length is not None:
        spec["prompt"] = str((directory / "prompts" / f"{prompt_length}.json").resolve())
        spec["prompt_sha256"] = model.file_sha(spec["prompt"])
        trajectory = directory / "trajectories" / f"{prompt_length}.json"
        if mode != "record" and mode != "smoke":
            spec.update(trajectory=str(trajectory.resolve()), trajectory_sha256=model.file_sha(trajectory))
    for name in ("baseline", "eager_reference", "profile"):
        if spec.get(name):
            actual = model.file_sha(spec[name])
            if spec.get(name + "_sha256", actual) != actual:
                raise ValueError(f"{name} changed while preparing the run")
            spec[name + "_sha256"] = actual
    return spec


def result_rows(directory, mode=None):
    for path in sorted((directory / "runs").glob("*/state.json")):
        state = read(path)
        if state["status"] == "passed" and (mode is None or state["spec"]["mode"] == mode):
            if state["result_sha256"] != model.file_sha(path.parent / "result.json") or state["result"] != read(
                path.parent / "result.json"
            ):
                raise ValueError("Saved hardware result changed")
            yield state


def check_identity(manifest, identity, directory):
    probe = read(directory / "probe.json")["identity"]
    if identity != probe:
        raise ValueError("Hardware/runtime/precision identity changed from the probe")


def admit(directory, manifest):
    prepare_prompts(directory, manifest)
    probe = read(directory / "probe.json")
    expected_mesh = manifest["config"].get("mesh_shape", [1, 1])
    if probe["identity"]["mesh"] != expected_mesh or probe["identity"]["arch"] != "wormhole_b0":
        raise ValueError(f"Probe identity does not match requested Wormhole mesh {expected_mesh}")
    record_lengths = tuple(manifest["config"].get("admission_lengths") or (DEV + HELDOUT))
    admit_lengths = tuple(manifest["config"].get("admission_lengths") or (DEV[0], DEV[-1]))
    baseline_placements = None
    for length in record_lengths:
        path = directory / "trajectories" / f"{length}.json"
        state = run_child(directory, manifest, spec_for(directory, manifest, "record", BASELINE, length))
        if state["status"] != "passed":
            raise RuntimeError("DRAM baseline trajectory failed; resolve it before admitting candidates")
        check_identity(manifest, state["result"]["identity"], directory)
        placements = state["result"]["weight_placements"]
        if baseline_placements is not None and placements != baseline_placements:
            raise RuntimeError("DRAM baseline weight placement changed across workloads")
        baseline_placements = placements
        trajectory = state["result"]["trajectory"]
        if path.exists() and read(path) != trajectory:
            raise ValueError("Recorded trajectory changed")
        save(path, trajectory)
    admitted, strictly_admitted, execution_passed = [], [], []
    rejected, unsupported = {}, {}
    numerical_discrepancies, trace_discrepancies, candidate_matrix = {}, {}, {}
    quality_tolerant = []
    identity = probe["identity"]
    registry = model.registry(
        manifest["config"].get("experimental_candidates", False),
        include_shape_driven=manifest["config"].get("shape_driven_candidates", False),
    )
    ordered_names = list(manifest["config"].get("selected_candidates", ()))
    if not ordered_names:
        ordered_names = [
            c.name for c in model.candidates(
                manifest["config"]["include_shards"], manifest["config"].get("experimental_candidates", False),
                manifest["config"].get("direct_l1_candidates", False),
                include_shape_driven=manifest["config"].get("shape_driven_candidates", False),
            )
        ]
    ordered_names = [BASELINE, *(name for name in ordered_names if name != BASELINE)]
    for name in ordered_names:
        candidate = registry[name]
        reason = candidate.rejection_for_identity(identity)
        if not reason:
            reason = candidate.rejection_for_weight_placement(identity, baseline_placements["mlp"])
        if reason:
            unsupported[candidate.name] = reason
            candidate_matrix[candidate.name] = dict(
                status="unsupported_for_identity",
                execution_passed=None,
                placement_match=None,
                strict_numerical_passed=None,
                trace_correct=None,
                eligible_for_followup=False,
                reason=reason,
            )
            continue
        run_rows = []
        try:
            for length in admit_lengths:
                baseline_eager = directory / "correctness" / f"{BASELINE}-{length}-eager.pt"
                own_eager = directory / "correctness" / f"{candidate.name}-{length}-eager.pt"
                for mode in ("eager", "trace"):
                    destination = directory / "correctness" / f"{candidate.name}-{length}-{mode}.pt"
                    spec = spec_for(
                        directory,
                        manifest,
                        mode,
                        candidate.name,
                        length,
                        tensor_output=str(destination.resolve()),
                        baseline=str(baseline_eager.resolve()) if candidate.name != BASELINE else None,
                        eager_reference=str(own_eager.resolve()) if mode == "trace" else None,
                    )
                    state = run_child(directory, manifest, spec)
                    if state["status"] != "passed":
                        raise CandidateRejected(state["result"].get("reason", "hardware candidate rejection"))
                    check_identity(manifest, state["result"]["identity"], directory)
                    result = state["result"]
                    baseline_metrics = result.get("baseline_metrics", {})
                    trace_metrics = result.get("trace_metrics", {})
                    baseline_rows = list(baseline_metrics.values())
                    trace_rows = list(trace_metrics.values())
                    run_rows.append(dict(
                        prompt_length=length,
                        mode=mode,
                        execution_status="passed",
                        placement_match=bool(result.get("layout_observations")),
                        placement_observations=result.get("layout_observations", []),
                        numerical=dict(
                            sample_count=len(baseline_rows),
                            strict_passed=all(row.get("strict_passed", False) for row in baseline_rows),
                            strict_failure_count=sum(not row.get("strict_passed", False) for row in baseline_rows),
                            min_pcc=min((row["pcc"] for row in baseline_rows), default=None),
                            max_nrmse=max((row["nrmse"] for row in baseline_rows), default=None),
                            worst_pcc_key=min(baseline_metrics, key=lambda key: baseline_metrics[key]["pcc"])
                            if baseline_metrics else None,
                            worst_nrmse_key=max(baseline_metrics, key=lambda key: baseline_metrics[key]["nrmse"])
                            if baseline_metrics else None,
                        ),
                        trace=dict(
                            checked=bool(trace_metrics),
                            passed=result.get("trace_correctness", {}).get("passed", True),
                            exact_mismatch_count=result.get("trace_correctness", {}).get("exact_mismatch_count", 0),
                            mismatch_keys=[key for key, row in trace_metrics.items() if not row.get("exact", False)][:20],
                        ) if mode == "trace" else None,
                    ))
        except CandidateRejected as exc:
            rejected[candidate.name] = str(exc)
            candidate_matrix[candidate.name] = dict(
                status="execution_or_layout_failure",
                execution_passed=False,
                placement_match=False,
                strict_numerical_passed=None,
                trace_correct=None,
                eligible_for_followup=True,
                reason=str(exc),
                runs=run_rows,
            )
        else:
            execution_passed.append(candidate.name)
            placement_match = bool(run_rows) and all(row["placement_match"] for row in run_rows)
            numerical_passed = all(row["numerical"]["strict_passed"] for row in run_rows)
            trace_rows = [row["trace"] for row in run_rows if row["trace"] is not None]
            trace_passed = all(row["passed"] for row in trace_rows)
            is_quality_tolerant = (
                candidate.name in QUALITY_TOLERANT_CANDIDATES
                or candidate.name.startswith("r_dram__a_l1w2__")
            )
            if not numerical_passed:
                numerical_discrepancies[candidate.name] = [
                    row for row in run_rows if not row["numerical"]["strict_passed"]
                ]
            if not trace_passed:
                trace_discrepancies[candidate.name] = [
                    row for row in trace_rows if not row["passed"]
                ]
            if placement_match and trace_passed and numerical_passed:
                strictly_admitted.append(candidate.name)
            if placement_match and trace_passed and (numerical_passed or is_quality_tolerant):
                admitted.append(candidate.name)
                if is_quality_tolerant and not numerical_passed:
                    quality_tolerant.append(candidate.name)
            if not placement_match:
                rejected[candidate.name] = "No verified activation-layout observations were recorded"
            status = (
                "execution_pass_trace_discrepancy" if not trace_passed
                else "execution_pass_quality_tolerant" if not numerical_passed and is_quality_tolerant
                else "execution_pass_numerical_discrepancy" if not numerical_passed
                else "strict_pass"
            )
            candidate_matrix[candidate.name] = dict(
                status=status,
                execution_passed=True,
                placement_match=placement_match,
                strict_numerical_passed=numerical_passed,
                trace_correct=trace_passed,
                strict_profile_eligible=candidate.name in admitted and numerical_passed,
                quality_tolerant_eligible=candidate.name in quality_tolerant,
                eligible_for_followup=True,
                strict_thresholds=dict(pcc_min=0.999, nrmse_max=0.05),
                runs=run_rows,
            )
        save(directory / "admission.json", dict(
            eligible=admitted,
            strictly_admitted=strictly_admitted,
            execution_passed=execution_passed,
            rejected=rejected,
            unsupported=unsupported,
            numerical_discrepancies=numerical_discrepancies,
            trace_discrepancies=trace_discrepancies,
            candidate_matrix=candidate_matrix,
            complete=False,
            quality_tolerant_candidates=quality_tolerant,
        ))
        if candidate.name == BASELINE and BASELINE not in execution_passed:
            raise RuntimeError("DRAM baseline admission failed; stop and resolve setup before continuing")
    save(
        directory / "admission.json",
        dict(
            eligible=admitted, rejected=rejected, complete=True, identity=identity,
            strictly_admitted=strictly_admitted,
            execution_passed=execution_passed,
            unsupported=unsupported,
            numerical_discrepancies=numerical_discrepancies,
            trace_discrepancies=trace_discrepancies,
            candidate_matrix=candidate_matrix,
            weight_placements=baseline_placements, admission_lengths=list(admit_lengths),
            sources=manifest["sources"], quality_tolerant_candidates=quality_tolerant,
        ),
    )


class CandidateRejected(RuntimeError):
    pass


def timing_candidates(admission, manifest):
    """Return candidates to time without changing admission semantics.

    Capability studies deliberately retain execution-pass candidates whose
    numerical output differs from the DRAM comparator.  Timing those rows is
    useful for ranking analysis, but they must not become strictly admitted
    profile candidates.  Production studies continue to time only the strict
    ``eligible`` set.
    """
    if manifest["config"].get("capability_study"):
        names = admission.get("execution_passed", ())
    else:
        names = admission.get("eligible", ())
    return list(names)


def collect(directory, manifest, split, profile=None):
    admission = read(directory / "admission.json")
    if not admission["complete"] or BASELINE not in admission["eligible"]:
        raise ValueError("Complete successful baseline and candidate admission first")
    # Capability studies may intentionally admit only a small, explicit set
    # of lengths (for example 128 and 2048).  Time those same workloads;
    # production profile studies retain the fixed DEV/HELDOUT grids.
    if manifest["config"].get("capability_study"):
        lengths = tuple(manifest["config"].get("admission_lengths") or (DEV + HELDOUT))
    else:
        lengths = DEV if split == "development" else HELDOUT
    if split == "heldout" and not profile:
        raise ValueError("Held-out collection requires frozen provisional profile")
    names = timing_candidates(admission, manifest)
    if BASELINE not in names:
        raise ValueError("Complete successful baseline and candidate admission first")
    for repetition in range(3):
        for length in lengths:
            order = names if repetition % 2 == 0 else list(reversed(names))
            for name in order:
                state = run_child(
                    directory, manifest, spec_for(directory, manifest, "timing", name, length, repetition)
                )
                if state["status"] != "passed":
                    raise RuntimeError("An admitted policy failed timing; create a new study after resolving it")
                check_identity(manifest, state["result"]["identity"], directory)
            if profile:
                state = run_child(
                    directory,
                    manifest,
                    spec_for(
                        directory,
                        manifest,
                        "automatic",
                        None,
                        length,
                        repetition,
                        profile=str(profile.resolve()),
                        profile_sha256=model.file_sha(profile),
                        experimental_profile=True,
                    ),
                )
                if state["status"] != "passed":
                    raise RuntimeError("Automatic selection failed")
                check_identity(manifest, state["result"]["identity"], directory)


def fit(directory, manifest):
    path = directory / "profile-provisional.json"
    admission = read(directory / "admission.json")
    if not admission["complete"]:
        raise ValueError("Incomplete candidate admission")
    rows = list(result_rows(directory, "timing"))
    recorded_placements = {json.dumps(s["result"]["weight_placements"], sort_keys=True) for s in rows}
    if len(recorded_placements) != 1:
        raise ValueError("Development runs used different attention/MLP weight placements")
    weight_placements = json.loads(recorded_placements.pop())
    coefficients, diagnostics = {}, {}
    for name in admission["eligible"]:
        points = []
        for length in DEV:
            states = [s for s in rows if s["spec"]["candidate"] == name and s["spec"]["prompt_length"] == length]
            cases = [s["result"] for s in states]
            if (
                len(cases) != 3
                or {s["spec"]["repetition"] for s in states} != {0, 1, 2}
                or len({r["feature_mb"] for r in cases}) != 1
            ):
                raise ValueError(f"Need three matching development samples for {name}/{length}")
            for case in cases:
                check_identity(manifest, case["identity"], directory)
            points.append((cases[0]["feature_mb"], statistics.median(r["tpot_ms"] for r in cases)))
        coefficients[name], diagnostics[name] = fitting.fit_candidate(points)
    profile = dict(
        schema=model.SCHEMA,
        identity=admission["identity"],
        include_shards=manifest["config"]["include_shards"],
        experimental_candidates=manifest["config"].get("experimental_candidates", False),
        direct_l1_candidates=manifest["config"].get("direct_l1_candidates", False),
        quality_tolerant_candidates=admission.get("quality_tolerant_candidates", []),
        candidate_registry=manifest["candidates"],
        weight_placements=weight_placements,
        coefficients=coefficients,
        diagnostics=diagnostics,
        timer=model.TIMER,
        history_bounds=[min(DEV) + 2, max(DEV) + 128],
        admission_passed=True,
        evaluation=dict(passed=False),
        synthetic=False,
        measurement_sources=manifest["measurement_sources"],
        study_manifest_sha256=model.file_sha(directory / "manifest.json"),
        admission_sha256=model.file_sha(directory / "admission.json"),
        development_results={s["run_id"]: s["result_sha256"] for s in rows if s["spec"]["prompt_length"] in DEV},
    )
    if path.exists() and read(path) != profile:
        raise ValueError("Frozen profile or its development inputs changed; use a new study")
    if not path.exists():
        save(path, profile)
    model.load_profile(path, require_validated=False)
    frozen = dict(
        profile_sha256=model.file_sha(path),
        admission_sha256=profile["admission_sha256"],
        study_manifest_sha256=profile["study_manifest_sha256"],
    )
    freeze_path = directory / "freeze.json"
    if freeze_path.exists() and read(freeze_path) != frozen:
        raise ValueError("Profile freeze identity changed")
    save(freeze_path, frozen)
    print(f"Frozen provisional profile: {path}; production loader will reject it until validation passes")


def complete_interrupted_noise_runs(directory, manifest, profile, frozen, rows):
    """Finish a previously started 3-to-5 repetition expansion before scoring.

    A heartbeat can stop after repetition 3, when comparison() intentionally
    rejects four samples. Only contexts that already have an extra held-out
    repetition may be resumed here; no held-out outcome changes the fit.
    """
    for length in HELDOUT:
        cases = [r for r in rows() if r["prompt_length"] == length]
        if not any(r["repetition"] in (3, 4) for r in cases):
            continue
        for repetition in (3, 4):
            for name in list(profile["coefficients"]) + [None]:
                label = "automatic" if name is None else name
                if any(r["candidate"] == label and r["repetition"] == repetition for r in cases):
                    continue
                extra = (
                    dict(profile=str((directory / "profile-provisional.json").resolve()),
                         profile_sha256=frozen, experimental_profile=True)
                    if name is None else {}
                )
                state = run_child(
                    directory, manifest,
                    spec_for(directory, manifest, "automatic" if name is None else "timing",
                             name, length, repetition, **extra),
                )
                if state["status"] != "passed":
                    raise RuntimeError("Interrupted noise-resolution measurement failed")
                cases.append(dict(candidate=label, repetition=repetition, prompt_length=length))


def validate(directory, manifest):
    path = directory / "profile-provisional.json"
    profile = model.load_profile(path, require_validated=False)
    freeze = read(directory / "freeze.json")
    if (
        freeze["profile_sha256"] != model.file_sha(path)
        or freeze["admission_sha256"] != model.file_sha(directory / "admission.json")
        or freeze["study_manifest_sha256"] != model.file_sha(directory / "manifest.json")
    ):
        raise ValueError("Frozen calibration inputs changed")
    if profile["study_manifest_sha256"] != model.file_sha(directory / "manifest.json"):
        raise ValueError("Profile belongs to another study")
    frozen = model.file_sha(path)
    collect(directory, manifest, "heldout", path)

    def rows():
        result = []
        for state in result_rows(directory):
            spec = state["spec"]
            if spec["mode"] not in ("timing", "automatic") or spec["prompt_length"] not in HELDOUT:
                continue
            if spec["mode"] == "automatic" and spec["profile_sha256"] != frozen:
                raise ValueError("Held-out run used different coefficients")
            check_identity(manifest, state["result"]["identity"], directory)
            if state["result"].get("weight_placements") != profile["weight_placements"]:
                raise ValueError("Held-out run changed the frozen attention/MLP weight placements")
            result.append(
                dict(
                    candidate="automatic" if spec["mode"] == "automatic" else spec["candidate"],
                    prompt_length=spec["prompt_length"],
                    repetition=spec["repetition"],
                    **state["result"],
                )
            )
        return result

    complete_interrupted_noise_runs(directory, manifest, profile, frozen, rows)
    report = fitting.comparison(profile, rows(), HELDOUT)
    uncertain = [r["prompt_length"] for r in report["workloads"] if r["inconclusive"]]
    for length in uncertain:
        for repetition in (3, 4):
            for name in list(profile["coefficients"]) + [None]:
                extra = (
                    dict(profile=str(path.resolve()), profile_sha256=frozen, experimental_profile=True)
                    if name is None
                    else {}
                )
                state = run_child(
                    directory,
                    manifest,
                    spec_for(
                        directory,
                        manifest,
                        "automatic" if name is None else "timing",
                        name,
                        length,
                        repetition,
                        **extra,
                    ),
                )
                if state["status"] != "passed":
                    raise RuntimeError("Additional noise-resolution measurement failed")
    report = fitting.comparison(profile, rows(), HELDOUT)
    report.update(frozen_profile_sha256=frozen, synthetic=False)
    save(directory / "validation.json", report)
    if model.file_sha(path) != frozen:
        raise ValueError("Provisional profile changed during held-out validation")
    if report["passed"]:
        profile["evaluation"] = report
        save(directory / "profile-validated.json", profile)
        print("Held-out gates passed; profile-validated.json is now accepted by production")
    else:
        print("Profile NOT promoted: failed or inconclusive held-out gate; retain all evidence")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "probe", "admit", "collect", "fit", "validate", "smoke"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", type=int, choices=(0,), default=0)
    parser.add_argument("--mesh-device", choices=("N150", "N150x4", "N300x1x4"), default="N150")
    parser.add_argument("--objective", choices=("memory_first", "analytical"))
    parser.add_argument("--seed", type=int, default=4821)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--include-shards", action="store_true")
    parser.add_argument("--include-experimental", action="store_true")
    parser.add_argument("--include-direct-l1", action="store_true", help="Admit and measure direct interleaved L1 QKV")
    parser.add_argument("--include-shape-driven", action="store_true", help="Include shape-driven residual auto-grid candidates")
    parser.add_argument("--candidate", action="append", default=[], help="Measure only these candidates plus the DRAM baseline")
    parser.add_argument("--capability-study", action="store_true", help="Allow exploratory admission on non-Qwen2.5 checkpoints without changing production eligibility")
    parser.add_argument("--admission-lengths", type=int, nargs="+", help="Explicit prompt lengths to record and admit")
    parser.add_argument(
        "--skip-fabric-preflight", action="store_true",
        help="Unsafe escape hatch for host-only debugging; never use for hardware studies",
    )
    opts = parser.parse_args(argv)
    if opts.timeout <= 0:
        parser.error("--timeout must be positive")
    if opts.stage == "plan":
        names = selected_candidates(
            opts.include_shards, opts.include_experimental, opts.include_direct_l1, opts.candidate,
            capability_study=opts.capability_study,
            include_shape_driven=opts.include_shape_driven,
        )
        count = len(names)
        print(
            json.dumps(
                dict(
                    candidate_count=count,
                    candidate_names=names,
                    development=list(DEV),
                    heldout=list(HELDOUT),
                    repetitions=3,
                    performance_runs_per_model=count * 7 * 3 + 9,
                    note="Upper bound before geometry/correctness filtering; excludes admission/trajectory/smoke runs",
                ),
                indent=2,
            )
        )
        return
    directory = opts.directory.resolve()
    manifest = manifest_for(opts)
    if manifest["config"].get("capability_study") and opts.stage in ("fit", "validate", "smoke"):
        raise ValueError("Capability studies only run probe, admit, and manual timing without fitting or promoting profiles")
    if opts.stage in ("probe", "admit", "collect", "validate", "smoke") and not opts.skip_fabric_preflight:
        # Serialize diagnostics with all other device access.  The preflight
        # is deliberately outside the model worker, so a failed fabric never
        # allocates a checkpoint or mutates a study result.
        from experiments.activation_residency.synthetic_hardware import idle_lock
        lock = idle_lock()
        try:
            preflight = run_preflight(
                manifest["config"].get("runtime_root"),
                directory / "fabric-preflight.json",
            )
        finally:
            lock.close()
        if not preflight["ok"]:
            raise RuntimeError(
                "Fabric health preflight failed; no model run was started. "
                f"See {directory / 'fabric-preflight.json'}"
            )
    if opts.stage == "probe":
        state = run_child(directory, manifest, spec_for(directory, manifest, "probe"))
        if state["status"] != "passed":
            raise RuntimeError("Hardware probe did not pass")
        save(directory / "probe.json", state["result"])
    elif opts.stage == "admit":
        admit(directory, manifest)
    elif opts.stage == "collect":
        collect(directory, manifest, "development")
    elif opts.stage == "fit":
        fit(directory, manifest)
    elif opts.stage == "validate":
        validate(directory, manifest)
    elif opts.stage == "smoke":
        profile = directory / "profile-validated.json"
        model.load_profile(profile)
        state = run_child(
            directory,
            manifest,
            spec_for(
                directory,
                manifest,
                "smoke",
                None,
                HELDOUT[0],
                profile=str(profile.resolve()),
                profile_sha256=model.file_sha(profile),
            ),
        )
        if state["status"] != "passed":
            raise RuntimeError("Ordinary-generation smoke test failed")


if __name__ == "__main__":
    main()
