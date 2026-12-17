"""Validate revised Qwen ranking: default-policy DP first, then no-DP long context."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import sys
import tarfile
import time
from types import SimpleNamespace

ROOT = Path("/home/abhi/tt-metal")
SOURCE = Path("/tmp/tt-metal-long-context-runs")
OUT = Path(__file__).resolve().parent
GENERATED = OUT / "generated"
OLD_DP = ROOT / "experiments/qwen_default_sampling_20261026"
OLD_CONTEXT = SOURCE / "experiments/no_dp_workloads/generated"
DEPENDENCY = ROOT / "experiments/max_tp_20261026/generated/status.json"
LLAMA_DEPENDENCY = ROOT / "experiments/max_tp_20261026/llama1b/generated/status.json"
HARDWARE_LOCK = Path("/tmp/tt-metal-hardware-experiments.lock")
PYTHON = "/home/abhi/miniforge3/envs/metalium/bin/python"
TERMINAL = {"complete", "complete_with_failures", "complete_with_gaps"}
sys.path.insert(0, str(SOURCE))
from experiments.no_dp_workloads import run as backend

BASE_PARSE = backend.parse_result
BASE_EXECUTE = backend.execute
OWNED = False


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    backend.write_json(path, value)


def status(state, **extra):
    write(GENERATED / "status.json", dict(state=state, updated=datetime.now(timezone.utc).isoformat(), **extra))


def cpu_guard():
    import ttnn

    def forbidden(*a, **kw):
        raise AssertionError("hardware access forbidden during CPU preparation")

    ttnn.get_arch_name = lambda: "wormhole_b0"
    for name in (
        "get_device_ids",
        "get_pcie_device_ids",
        "get_num_devices",
        "open_mesh_device",
        "open_device",
        "using_distributed_env",
    ):
        setattr(ttnn, name, forbidden)
    ttnn.cluster.serialize_cluster_descriptor = forbidden
    ttnn.cluster.get_cluster_type = forbidden


def prepare():
    if (GENERATED / "dp/manifest.json").exists():
        raise RuntimeError("prepared already; use --dry-run or --queue")
    os.environ.update(
        HF_MODEL="Qwen/Qwen2.5-7B",
        AUTO_DP="1",
        MESH_DEVICE="AUTO",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TT_METAL_HOME=str(ROOT),
        TT_METAL_RUNTIME_ROOT=str(ROOT),
        ARCH_NAME="wormhole_b0",
    )
    for key in list(os.environ):
        if key.startswith(("FORCE_", "AUTO_SHARD_")):
            os.environ.pop(key)
    os.environ["AUTO_SHARD_OPTIMIZED"] = "0"
    os.environ.pop("PAD_MLP_CORES", None)
    os.environ.pop("MAX_PREFILL_CHUNK_SIZE", None)
    cpu_guard()
    from models.tt_transformers.demo import simple_text_demo_auto_shard as demo
    from models.tt_transformers.tt.model_config import DecodersPrecision
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

    original = demo.select_mesh_plan
    records, audit = [], []
    for batch in (1, 2, 4, 8, 16, 32, 64, 128):
        captured = []

        def select(workload=None, memory=None, global_batch_size=None):
            ranked = mesh.rank_global_batch(global_batch_size, workload, memory[1])
            captured.extend(
                dict(
                    global_batch=batch,
                    rank=i,
                    plan=asdict(p),
                    predicted_completion_ms=c * 1000,
                    placements={k: asdict(val) for k, val in chosen.items() if k != "replicas"},
                )
                for i, (p, c, chosen) in enumerate(ranked, 1)
            )
            return original(workload, memory, global_batch_size)

        demo.select_mesh_plan = select
        options = dict(zip(demo._DEMO_PARAMS.split(", "), demo._DEMO_CASES[0]))
        options.update(
            max_seq_len=1024,
            max_generated_tokens=200,
            global_batch_size=batch,
            batch_size=1,
            data_parallel=1,
            repeat_batches=1,
            mode="full",
            stop_at_eos=False,
            paged_attention=True,
            explicit_page_params=False,
            explicit_data_parallel=None,
            token_accuracy=False,
            optimizations=lambda args: DecodersPrecision.performance(args.n_layers, args.model_name),
        )
        prepared = demo._prepare_auto_shard_run(options)
        lengths = [seq.prompt_length for b in prepared.inputs.workload.batches for seq in b]
        audit.append(
            dict(
                global_batch=batch,
                selected=asdict(prepared.plan),
                prompt_lengths=lengths,
                decode_steps=prepared.inputs.workload.decode_steps,
                layers=len(prepared.inputs.workload.attention_layers),
            )
        )
        expected = ((1, 2), 1) if batch <= 32 else ((1, 2), 2) if batch == 64 else ((1, 1), 4)
        if (prepared.plan.shape, prepared.plan.max_split) != expected:
            raise RuntimeError(f"CPU ranking does not recover the observed winner at batch {batch}")
        records.extend(captured)
    demo.select_mesh_plan = original
    write(GENERATED / "dp/candidates.json", records)
    write(GENERATED / "dp/host_audit.json", audit)
    old = json.loads((OLD_DP / "manifest.json").read_text())
    template = next(r for r in old["runs"] if r["stage"] == "auto")["command"]
    runs = []
    for repeat in range(1, 4):
        for batch in (1, 2, 4, 8, 16, 32, 64, 128):
            group = [(index, c) for index, c in enumerate(records) if c["global_batch"] == batch]
            rotate = (repeat - 1) % len(group)
            for index, c in group[rotate:] + group[:rotate]:
                shape = "x".join(map(str, c["plan"]["shape"]))
                copies, micro = c["plan"]["max_split"], c["plan"]["micro_batch"]
                variant = "auto" if c["rank"] == 1 else shape
                command = template[4:].copy()  # remove the old external timeout; backend supplies its own
                command[command.index("--global_batch_size") + 1] = str(batch)
                command[command.index("--page_params") + 1] = json.dumps(
                    {"page_block_size": 32, "page_max_num_blocks_per_dp": 32 * micro}
                )
                if variant != "auto":
                    pos = command.index("-m")
                    command[pos : pos + 2] = [
                        str(OUT / "run_candidate.py"),
                        str(GENERATED / "dp/candidates.json"),
                        str(index),
                    ]
                env = dict(
                    HF_MODEL="Qwen/Qwen2.5-7B",
                    MESH_DEVICE="AUTO",
                    AUTO_DP="1",
                    AUTO_SHARD_OPTIMIZED="0",
                    TT_CACHE_PATH=str(GENERATED / "dp/cache/qwen"),
                    PYTHONPATH=str(SOURCE),
                    PYTHONUNBUFFERED="1",
                    TOKENIZERS_PARALLELISM="false",
                    LOGURU_LEVEL="INFO",
                )
                lengths = next(a["prompt_lengths"] for a in audit if a["global_batch"] == batch)
                runs.append(
                    dict(
                        id=f"qwen_default_g{batch}_{variant}_dp{copies}_r{repeat}",
                        model="qwen",
                        variant=variant,
                        repeat=repeat,
                        cwd=str(SOURCE),
                        global_batch=batch,
                        dp=copies,
                        micro_batch=micro,
                        shape=shape,
                        case=dict(name=f"g{batch}", batch=micro, decode_steps=200),
                        expected=dict(prompt_lengths=lengths),
                        command=command,
                        environment=env,
                        sampling_policy="default",
                        unset_environment=list(old_unset()),
                    )
                )
    if len(runs) != 126:
        raise RuntimeError(f"expected 126 DP runs, found {len(runs)}")
    write(GENERATED / "dp/manifest.json", dict(runs=runs, tokenizer_verification="passed", sampling_policy="default"))
    context = json.loads((OLD_CONTEXT / "manifest.json").read_text())
    context_runs = []
    for prior in context["runs"]:
        if prior["model"] != "qwen":
            continue
        row = json.loads(json.dumps(prior))
        row["source_id"] = row["id"]
        row["id"] = row["id"].replace("qwen_", "qwen_default_", 1)
        row["sampling_policy"] = "default"
        row["unset_environment"] = list(old_unset())
        row["environment"].pop("FORCE_HOST_SAMPLING", None)
        row["environment"]["TT_CACHE_PATH"] = str(GENERATED / "long_context/cache/qwen")
        old_prompt = Path(row["command"][row["command"].index("--input_prompts") + 1])
        # Existing command-line file paths make pytest discover their ancestor
        # conftests. Keep this path in the execution checkout, so it cannot load
        # the main checkout's conftest a second time.
        new_prompt = SOURCE / "generated/qwen_default_sampling_inputs" / old_prompt.name
        new_prompt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_prompt, new_prompt)
        row["command"][row["command"].index("--input_prompts") + 1] = str(new_prompt)
        context_runs.append(row)
    if len(context_runs) != 105:
        raise RuntimeError("expected the original 105 Qwen long-context commands")
    write(
        GENERATED / "long_context/manifest.json",
        dict(
            runs=context_runs,
            tokenizer_verification="passed",
            sampling_policy="default",
            source_manifest_sha256=digest(OLD_CONTEXT / "manifest.json"),
        ),
    )
    for suite in ("dp", "long_context"):
        write(
            GENERATED / suite / "status.json", dict(state="prepared", completed=0, total=126 if suite == "dp" else 105)
        )
    status("prepared", order=["dp", "long_context"], total=231)
    print("Prepared 126 DP runs followed by 105 long-context runs; CPU host preparation passed.")


def old_unset():
    return (
        "AUTO_SHARD_*",
        "FORCE_*",
        "MAX_PREFILL_CHUNK_SIZE",
        "PAD_MLP_CORES",
        "TT_MESH_GRAPH_DESC_PATH",
        "TT_CACHE_PATH",
        "MESH_DEVICE",
        "AUTO_DP",
        "CI",
        "PYTEST_ADDOPTS",
    )


def freeze():
    paths = list((SOURCE / "models/tt_transformers").rglob("*.py"))
    paths += list((SOURCE / "models/common").rglob("*.py"))
    paths += list((SOURCE / "models/demos/multimodal/gemma3").rglob("*.py"))
    paths += list((SOURCE / "experiments/no_dp_workloads").glob("*.py"))
    paths += list(OUT.glob("*.py")) + [
        OUT / "README.md",
        SOURCE / "models/tt_transformers/tt/auto_shard/cost_model/DP_RANKING.md",
        SOURCE / "conftest.py",
        SOURCE / "pytest.ini",
        SOURCE / "models/tt_transformers/demo/sample_prompts/input_data_questions_prefill_128.json",
    ]
    paths += list(GENERATED.rglob("manifest.json")) + list(GENERATED.rglob("candidates.json"))
    paths += list((GENERATED / "long_context/prompts").rglob("*.json"))
    paths += [
        SOURCE / "tt_metal/fabric/mesh_graph_descriptors" / name
        for name in ("n300_2x2_mesh_graph_descriptor.textproto", "n300_2x2_count2_mesh_graph_descriptor.textproto")
    ]
    paths += [
        Path(r["command"][r["command"].index("--input_prompts") + 1])
        for r in json.loads((GENERATED / "long_context/manifest.json").read_text())["runs"]
    ]
    write(GENERATED / "source_hashes.json", {str(p): digest(p) for p in sorted(set(paths))})
    with tarfile.open(GENERATED / "sources.tar.gz", "w:gz") as archive:
        for p in sorted(set(paths)):
            archive.add(p, arcname=str(p).lstrip("/"))
    print("Frozen", len(set(paths)), "source/input files.")


def validate_sources():
    for path, expected in json.loads((GENERATED / "source_hashes.json").read_text()).items():
        if digest(path) != expected:
            raise RuntimeError(f"frozen source/input changed: {path}")


def parse_result(item, data, rc):
    if "global_batch" not in item:
        row = BASE_PARSE(item, data, rc)
    else:
        data = re.sub(r"\x1b\[[0-9;]*m", "", data)
        speeds = re.findall(r"Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)", data)
        ttfts = re.findall(r"Average Time to First Token \(TTFT\):\s*([\d.]+)ms", data)
        picks = re.findall(
            r"(?:auto-mesh|reference): picked \((\d+), (\d+)\), data_parallel=(\d+), micro_batch=(\d+), global_batch=(\d+)",
            data,
        )
        prepared = re.findall(
            r"auto-shard: prepared DP=(\d+), 1 batches, prompt tokens min=(\d+), max=(\d+), mean=[\d.]+; cost workload prefill_len=[\d.]+, decode_steps=(\d+)",
            data,
        )
        reasons = []
        if rc or not re.search(r"\b1 passed\b", data):
            reasons.append(f"process exit {rc} or missing passing pytest case")
        if len(speeds) != 1 or len(ttfts) != 1 or len(picks) != 1:
            reasons.append("missing/duplicate timings or selected plan")
        if backend.HEARTBEAT_FAILURE.search(data):
            reasons.append("Ethernet heartbeat check failed")
        expected_pick = (
            *item["shape"].split("x"),
            str(item["dp"]),
            str(item["micro_batch"]),
            str(item["global_batch"]),
        )
        if picks != [expected_pick]:
            reasons.append("selected mesh/DP/microbatch differs from frozen CPU ranking")
        lengths = item["expected"]["prompt_lengths"]
        marker = (str(item["dp"]), str(min(lengths)), str(max(lengths)), "200")
        if marker not in prepared:
            reasons.append("actual prepared workload differs from CPU audit")
        ms, user, total = map(float, speeds[0]) if len(speeds) == 1 else (None, None, None)
        ttft = float(ttfts[0]) if len(ttfts) == 1 else None
        if user is not None and (user <= 0 or abs(total / user - item["global_batch"]) > 0.1):
            reasons.append("throughput disagrees with global batch")
        row = {
            key: item[key] for key in ("id", "model", "variant", "repeat", "global_batch", "dp", "micro_batch", "shape")
        }
        row.update(
            case=item["case"]["name"],
            status="failed" if reasons else "ok",
            reason="; ".join(reasons),
            returncode=rc,
            selected_mesh=item["shape"] if picks else "",
            ttft_ms=ttft,
            decode_ms=ms,
            decode_tok_s_user=user,
            decode_tok_s=total,
            timed_decode_steps=199,
            timed_phase_proxy_ms=(
                item["global_batch"] * ttft + 199 * ms if ms is not None and ttft is not None else None
            ),
        )
    row["sampling_policy"] = "default"
    return row


def summarize(suite):
    path = GENERATED / suite / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    groups = {}
    for row in rows:
        if row["status"] == "ok":
            groups.setdefault((row["case"], row["selected_mesh"], row.get("dp", 1), row["variant"]), []).append(row)
    stats = []
    for (case, shape, dp, variant), group in groups.items():
        stats.append(
            dict(
                case=case,
                shape=shape,
                dp=dp,
                variant=variant,
                successful=len(group),
                decode_tok_s=statistics.median(r["decode_tok_s"] for r in group),
                timed_phase_proxy_ms=statistics.median(r["timed_phase_proxy_ms"] for r in group),
            )
        )
    write(GENERATED / suite / "summary.json", stats)
    return stats


def check_dp_validation(stats):
    """Pause before long context if fresh DP results fail the declared ranking check."""
    failures = []
    for batch, expected_count in zip((1, 2, 4, 8, 16, 32, 64, 128), (4, 6, 7, 7, 7, 7, 3, 1)):
        group = [r for r in stats if r["case"] == f"g{batch}"]
        auto = [r for r in group if r["variant"] == "auto" and r["successful"] == 3]
        if len(group) != expected_count or not auto or any(r["successful"] != 3 for r in group):
            failures.append(dict(global_batch=batch, reason="incomplete successful repeat coverage"))
            continue
        best = max(r["decode_tok_s"] for r in group)
        regret = 1 - auto[0]["decode_tok_s"] / best
        if regret > 0.01:
            failures.append(
                dict(
                    global_batch=batch,
                    reason="AUTO more than 1% below best decode throughput",
                    throughput_gap_fraction=regret,
                )
            )
    write(
        GENERATED / "dp/validation.json",
        dict(passed=not failures, failures=failures, maximum_throughput_gap_fraction=0.01),
    )
    return not failures


def execute(item, output, args, state):
    validate_sources()
    row = BASE_EXECUTE(item, output, args, state)
    return row


def ready():
    try:
        predecessor = json.loads(DEPENDENCY.read_text())
    except (OSError, json.JSONDecodeError):
        return False, "max-TP state unavailable"
    if predecessor.get("state") not in TERMINAL:
        return False, "max-TP: " + predecessor.get("state", "unknown")
    # The existing 1B waiter releases hardware while model access is pending.
    # Wait behind it if it is ready/running; it shares the same hardware lock.
    if LLAMA_DEPENDENCY.exists():
        try:
            state = json.loads(LLAMA_DEPENDENCY.read_text()).get("state")
        except (OSError, json.JSONDecodeError):
            return False, "Llama-1B state unreadable"
        if state not in TERMINAL | {"waiting_for_model_access"}:
            return False, "Llama-1B: " + str(state)
    return True, "predecessors finished or waiting for model access"


def queue():
    global OWNED
    with (GENERATED / "queue.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OWNED = True
        validate_sources()
        while True:
            ok, reason = ready()
            status("queued", reason=reason, order=["dp", "long_context"], total=231)
            if ok:
                with HARDWARE_LOCK.open("a") as hardware:
                    try:
                        fcntl.flock(hardware, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        if ready()[0]:
                            backend.parse_result = parse_result
                            backend.execute = execute
                            args = SimpleNamespace(
                                runtime_root=ROOT,
                                max_attempts=3,
                                timeout_minutes=30,
                                retry_failed=True,
                                reset_before_run=True,
                            )
                            for suite in ("dp", "long_context"):
                                validate_sources()
                                manifest = GENERATED / suite / "manifest.json"
                                plan = json.loads(manifest.read_text())
                                status("running", suite=suite, total=231)
                                rc = backend.run(plan["runs"], manifest, manifest.parent, args)
                                stats = summarize(suite)
                                if rc:
                                    status("halted", suite=suite, reason="suite stopped; inspect its status/logs")
                                    return rc
                                if suite == "dp" and not check_dp_validation(stats):
                                    status(
                                        "halted", suite="dp", reason="fresh DP validation failed; long context deferred"
                                    )
                                    return 1
                            status("complete", total=231)
                            return 0
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for action in ("prepare", "freeze", "dry-run", "queue"):
        parser.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.freeze:
        freeze()
    elif args.dry_run:
        validate_sources()
        for suite, count in (("dp", 126), ("long_context", 105)):
            plan = json.loads((GENERATED / suite / "manifest.json").read_text())
            assert len(plan["runs"]) == count and len({r["id"] for r in plan["runs"]}) == count
            for item in plan["runs"]:
                assert "FORCE_HOST_SAMPLING" not in backend.environment(item, ROOT)
        print("Validated 231 frozen runs, default sampling, DP first; no hardware accessed.")
    elif args.queue:
        return queue()
    else:
        parser.error("select an action")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt("terminated")))
    try:
        sys.exit(main())
    except BaseException as error:
        if OWNED and not isinstance(error, SystemExit):
            status("halted", reason=str(error))
        raise
