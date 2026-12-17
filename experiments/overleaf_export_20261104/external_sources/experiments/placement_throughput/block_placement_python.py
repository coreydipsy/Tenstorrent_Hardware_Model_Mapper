#!/usr/bin/env python3
"""Hardware-only subprocess wrapper. Never imported by the production selector.

The experimental-profile override exists only in this benchmark process; the
production loader always requires held-out validation. Correctness instrumentation
and cache restoration are deliberately absent from timing runs.
"""

from contextlib import ExitStack
import inspect
import json
import math
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.tt_transformers.tt.auto_shard.cost_model import block_execution as model
from experiments.placement_throughput.block_placement import save


def failure_kind(error):
    text = str(error).lower()
    if any(word in text for word in ("watchdog", "timed out", "timeout", "device hang", "noc error", "firmware")):
        return "failed"
    if (
        isinstance(error, Rejected)
        or isinstance(error, MemoryError)
        or any(
            word in text
            for word in (
                "out of memory",
                "not enough space",
                "allocation failed",
                "failed to allocate",
                "exceeds unreserved l1",
                "exceeds budget",
            )
        )
    ):
        return "rejected"
    return "failed"


class Rejected(RuntimeError):
    pass


def tensor_metrics(actual, expected):
    import torch

    a, b = actual.float().flatten(), expected.float().flatten()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise Rejected("Nonfinite output or mismatched tensor shape")
    exact = torch.equal(a, b)
    variance_a, variance_b = a.std(), b.std()
    pcc = (
        1.0 if exact else float(torch.corrcoef(torch.stack((a, b)))[0, 1]) if variance_a > 0 and variance_b > 0 else 0.0
    )
    denominator = float(b.square().mean())
    mse = float((a - b).square().mean())
    nrmse = (mse / denominator) ** 0.5 if denominator else 0.0 if mse == 0 else float("inf")
    return dict(exact=exact, pcc=pcc, nrmse=nrmse)


def compare_snapshots(actual, reference, exact=False):
    if set(actual) != set(reference):
        raise Rejected("Missing correctness snapshots")
    rows = {}
    for key in actual:
        row = tensor_metrics(actual[key], reference[key])
        rows[key] = row
        if (
            not all(math.isfinite(v) for key, v in row.items() if key != "exact")
            or (exact and not row["exact"])
            or row["pcc"] < 0.999
            or row["nrmse"] > 0.05
        ):
            raise Rejected(f"Numerical/trace gate failed for {key}: {row}")
    return rows


def snapshot_copy(tensor, runtime):
    """Own a persistent DRAM snapshot without changing/freeing the borrowed input.

    clone cannot change sharded/interleaved layouts. to_memory_config performs
    that conversion explicitly, and is already a separate allocation in DRAM.
    """
    if tensor.memory_config() != runtime.DRAM_MEMORY_CONFIG:
        return runtime.to_memory_config(tensor, runtime.DRAM_MEMORY_CONFIG)
    return runtime.clone(tensor, memory_config=runtime.DRAM_MEMORY_CONFIG)


def open_study_mesh(original, device, *args, **kwargs):
    """Pin the demo fixture to the same physical chip as the standalone probe."""
    requested = kwargs.get("physical_device_ids")
    if requested is not None and list(requested) != [device]:
        raise ValueError(f"Conflicting study device request: {requested}")
    return original(*args, **dict(kwargs, physical_device_ids=[device]))


def probe(spec):
    # Match the model path's topology setup before opening the first mesh.
    # Boromir requires the existing explicit descriptor instead of discovery.
    from models.tt_transformers.tt.auto_shard import utils as _topology_setup

    import ttnn
    from models.tt_transformers.tt.model_config import ModelArgs, DecodersPrecision
    from models.tt_transformers.tt.common import PagedAttentionConfig

    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[spec["device"]], trace_region_size=4_000_000
    )
    try:
        args = ModelArgs(
            mesh,
            instruct=False,
            max_batch_size=1,
            max_seq_len=4096,
            max_generated_tokens=128,
            enable_program_trace=True,
            optimizations=lambda conf: DecodersPrecision.performance(conf.n_layers, conf.model_name),
        )
        identity = model.runtime_context(args, mesh, PagedAttentionConfig(block_size=64, max_num_blocks=64))
        if identity["model"] not in ("Qwen2.5-7B", "Qwen2.5-1.5B"):
            raise ValueError("This study currently supports the two Qwen2.5 base checkpoints")
        return dict(status="passed", identity=identity, device_ids=list(mesh.get_device_ids()))
    finally:
        ttnn.close_mesh_device(mesh)


def execute(spec, result_path):
    import torch
    import ttnn
    from models.tt_transformers.tt.generator import Generator
    from models.tt_transformers.tt.auto_shard import model_auto_shard as production
    from models.tt_transformers.tt.auto_shard.decoder_auto_shard import TransformerBlock
    from models.tt_transformers.tt.auto_shard.local_layout import residual_memory_config
    from models.tt_transformers.tt.auto_shard.attention_auto_shard import Attention
    from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
    from models.tt_transformers.tt.common import Mode

    if sys.argv[1:3] != ["-m", "pytest"]:
        raise ValueError("Hardware worker only accepts the prepared pytest invocation")
    torch.manual_seed(spec["seed"])
    mode = spec["mode"]
    correctness = mode in ("eager", "trace")
    trajectory = json.loads(Path(spec["trajectory"]).read_text()) if spec.get("trajectory") else None
    if trajectory and model.file_sha(spec["trajectory"]) != spec["trajectory_sha256"]:
        raise ValueError("Trajectory hash changed")
    if model.file_sha(spec["prompt"]) != spec["prompt_sha256"]:
        raise ValueError("Prompt hash changed")
    for field in ("baseline", "eager_reference", "profile"):
        if spec.get(field) and model.file_sha(spec[field]) != spec[field + "_sha256"]:
            raise ValueError(f"{field} artifact changed")
    positions, snapshots, persistent = {}, {}, {}
    report = dict(status="running", mode=mode, positions=[], layout_observations=[], baseline_metrics={})
    current = dict(position=None)
    wanted = {spec["prompt_length"] + i for i in (0, 63, 127)}
    tokens = {int(k): torch.tensor(v, dtype=torch.int64) for k, v in trajectory["tokens"].items()} if trajectory else {}
    decode_original = Generator.decode_forward
    decode_signature = inspect.signature(decode_original)
    init_original = production.Transformer.__init__
    block_original = TransformerBlock.forward
    attention_original = Attention.forward_decode
    mlp_original = MLP.forward
    capture_original = Generator._capture_decode_trace_text
    models = []
    role_layers = {}

    def download(tensor):
        return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]).float().clone()

    def init_hook(self, *a, **kw):
        init_original(self, *a, **kw)
        models.append(self)
        args, mesh = kw["args"], kw["mesh_device"]
        for layer in self.layers:
            role_layers[id(layer.attention)] = layer.layer_num
            role_layers[id(layer.feed_forward)] = layer.layer_num
            if any(
                component.residency is not self.residency for component in (layer, layer.attention, layer.feed_forward)
            ):
                raise RuntimeError("Decoder components did not receive one shared frozen placement policy")
        if list(mesh.get_device_ids()) != [spec["device"]]:
            raise RuntimeError(f"Demo opened physical devices {list(mesh.get_device_ids())}, expected {[spec['device']]}")
        report["identity"] = model.runtime_context(args, mesh, kw.get("paged_attention_config"))
        report["policy"] = model.canonical(__import__("dataclasses").asdict(self.residency))
        report["feature_mb"] = model.history_feature(args.auto_shard_workload, args.n_kv_heads, args.head_dim)
        histories = model.timed_histories(args.auto_shard_workload)
        report["timed_history_bounds"] = [min(histories), max(histories)]
        report["decision"] = getattr(args, "block_execution_decision", None)
        if spec.get("profile") and (not report["decision"] or "candidate" not in report["decision"]):
            raise RuntimeError(f"Automatic selection did not run: {report.get('decision')}")
        if (
            spec.get("profile")
            and report["policy"] != model.registry()[report["decision"]["candidate"]].as_dict()["policy"]
        ):
            raise RuntimeError("Automatic decision and constructed policy differ")
        if spec.get("candidate") and report["policy"] != model.registry()[spec["candidate"]].as_dict()["policy"]:
            raise RuntimeError("Constructed model did not use the requested policy")

    def block_hook(self, *a, **kw):
        output = block_original(self, *a, **kw)
        phase = kw.get("mode", "decode")
        if getattr(phase, "value", phase) == "decode":
            expected = residual_memory_config(output, Mode.DECODE, self.residency, self.mesh_device)
            if output.memory_config() != expected:
                raise Rejected("Decoder ignored requested residual layout")
            report["layout_observations"].append(
                dict(role="residual", layer=self.layer_num, memory=str(output.memory_config()))
            )
            # Eager outputs may be freed by the next layer; trace outputs may reuse storage.
            if mode == "trace":
                clone = snapshot_copy(output, ttnn)
                old = persistent.get(self.layer_num)
                if old is not None:
                    ttnn.deallocate(old)
                persistent[self.layer_num] = clone
            elif current["position"] in wanted:
                snapshots[f"hidden/{current['position']}/{self.layer_num}"] = download(output).reshape(
                    -1, self.hidden_size
                )[:1]
        return output

    def role_hook(original, role):
        def wrapped(self, *a, **kw):
            output = original(self, *a, **kw)
            phase = kw.get("mode", a[1] if role == "mlp" and len(a) > 1 else Mode.DECODE)
            if getattr(phase, "value", phase) == "decode":
                if output.memory_config() != self.residency.memory_config(Mode.DECODE, role):
                    raise Rejected(f"{role} output ignored requested role memory")
                report["layout_observations"].append(
                    dict(role=role, layer=role_layers[id(self)], memory=str(output.memory_config()))
                )
            return output

        return wrapped

    def cache_snapshots(self, position, page_table, caches):
        # Download one tile-aligned physical page per cache, not the full 4096-token cache.
        if page_table is None or caches is None:
            raise Rejected("Correctness admission requires explicit paged KV caches")
        physical_page = int(page_table[0, position // 64])
        for layer, pair in enumerate(caches[0]):
            for kind, cache in zip(("k", "v"), pair):
                shape = list(cache.shape)
                start, end = [0] * len(shape), shape.copy()
                start[0], end[0] = physical_page, physical_page + 1
                sliced = ttnn.slice(cache, start, end)
                snapshots[f"cache/{position}/{layer}/{kind}"] = download(sliced)
                ttnn.deallocate(sliced)

    def capture_hook(self, *a, **kw):
        # Compile and capture execute writes. Restore the pre-call cache state before replay.
        caches = kw.get("kv_cache")
        if caches is None:
            raise Rejected("Missing caches for trace restoration")
        saved = [
            (tensor, ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]).clone())
            for replica in caches
            for pair in replica
            for tensor in pair
        ]
        result = capture_original(self, *a, **kw)
        for target, host in saved:
            source = ttnn.from_torch(
                host,
                dtype=target.dtype,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(models[0].mesh_device),
            )
            ttnn.copy_host_to_device_tensor(source, target)
        ttnn.synchronize_device(models[0].mesh_device)
        return result

    def decode_hook(self, *a, **kw):
        bound = decode_signature.bind(self, *a, **kw)
        bound.apply_defaults()
        position = int(bound.arguments["start_pos"].flatten()[0])
        current["position"] = position
        if trajectory:
            if position not in tokens:
                raise ValueError("Missing recorded token for current decode position")
            bound.arguments["tokens"] = tokens[position]
        if mode == "eager":
            bound.arguments["enable_trace"] = False
        consumed = bound.arguments["tokens"]
        if mode == "record":
            positions[position] = consumed.tolist()
        elif trajectory and position not in report["positions"]:
            actual_table = bound.arguments["page_table"].tolist()
            if actual_table != trajectory["page_table"]:
                raise ValueError("Page table differs from recorded baseline")
        report["positions"].append(position)
        # This dictionary is used by correctness hooks only; timing runs avoid downloads/clones.
        result = decode_original(*bound.args, **bound.kwargs)
        if mode == "record":
            report["page_table"] = bound.arguments["page_table"].tolist()
        if correctness and position in wanted:
            snapshots[f"logits/{position}"] = result[0].detach().float().clone()
            if mode == "trace":
                for layer, tensor in persistent.items():
                    snapshots[f"hidden/{position}/{layer}"] = download(tensor).reshape(-1, models[0].args.dim)[:1]
            cache_snapshots(self, position, bound.arguments["page_table"], bound.arguments["kv_cache"])
        current["position"] = None
        return result

    # Capture the demo's unrounded durations without changing the measured operations.
    from models.perf.benchmarking_utils import BenchmarkProfiler

    duration_original = BenchmarkProfiler.get_duration
    durations = {}

    def duration_hook(self, name, *a, **kw):
        value = duration_original(self, name, *a, **kw)
        if name.startswith("inference_decode_time_"):
            durations[int(name.rsplit("_", 1)[1])] = value
        return value

    with ExitStack() as stack:
        open_original = ttnn.open_mesh_device
        stack.enter_context(
            patch.object(ttnn, "open_mesh_device", lambda *a, **kw: open_study_mesh(open_original, spec["device"], *a, **kw))
        )
        stack.enter_context(patch.object(production.Transformer, "__init__", init_hook))
        stack.enter_context(patch.object(Generator, "decode_forward", decode_hook))
        stack.enter_context(patch.object(BenchmarkProfiler, "get_duration", duration_hook))
        if correctness:
            stack.enter_context(patch.object(TransformerBlock, "forward", block_hook))
            stack.enter_context(patch.object(Attention, "forward_decode", role_hook(attention_original, "attention")))
            stack.enter_context(patch.object(MLP, "forward", role_hook(mlp_original, "mlp")))
            if mode == "trace":
                stack.enter_context(patch.object(Generator, "_capture_decode_trace_text", capture_hook))
        if spec.get("experimental_profile"):
            # This subprocess only: exercise the real constructor/scoring path before promotion.
            original_loader = model.load_profile
            stack.enter_context(
                patch.object(model, "load_profile", lambda path: original_loader(path, require_validated=False))
            )
        import pytest

        class FailureRecorder:
            error = None

            def pytest_runtest_setup(self, item):
                original = getattr(item.module, "create_tt_page_table", None)
                if original is None:
                    raise RuntimeError("Demo page-table function was not found")

                def seeded_page_table(*a, **kw):
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(spec["seed"])
                        table = original(*a, **kw)
                    if trajectory and table.tolist() != trajectory["page_table"]:
                        raise ValueError("Seeded page table differs from the recorded baseline")
                    return table

                stack.enter_context(patch.object(item.module, "create_tt_page_table", seeded_page_table))

            @pytest.hookimpl(hookwrapper=True)
            def pytest_runtest_makereport(self, item, call):
                yield
                if call.excinfo is not None:
                    self.error = call.excinfo.value

        recorder = FailureRecorder()
        code = pytest.main(sys.argv[3:], plugins=[recorder])
        if code:
            if recorder.error is not None:
                raise recorder.error
            raise RuntimeError(f"pytest did not complete the hardware test: {code}")
    expected_positions = list(range(spec["prompt_length"], spec["prompt_length"] + 128))
    if report["positions"] != expected_positions:
        raise ValueError("Demo executed different decode positions/count than the prepared workload")
    if not models:
        raise ValueError("No model was constructed")
    if mode == "record":
        report["trajectory"] = dict(tokens=positions, page_table=report["page_table"], seed=spec["seed"])
    if correctness:
        # Preserve evidence even when a coverage, numerical or exact-trace gate rejects it.
        path = Path(spec["tensor_output"])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(snapshots, path)
        report["tensor_sha256"] = model.file_sha(path)
        expected_keys = {f"hidden/{pos}/{layer}" for pos in wanted for layer in range(models[0].args.n_layers)}
        expected_keys |= {
            f"cache/{pos}/{layer}/{kind}"
            for pos in wanted
            for layer in range(models[0].args.n_layers)
            for kind in ("k", "v")
        }
        expected_keys |= {f"logits/{pos}" for pos in wanted}
        if set(snapshots) != expected_keys or not report["layout_observations"]:
            raise Rejected("Incomplete correctness or memory-layout coverage")
        for key, tensor in snapshots.items():
            if not torch.isfinite(tensor).all():
                raise Rejected(f"Nonfinite baseline snapshot: {key}")
        if spec.get("baseline"):
            baseline = torch.load(spec["baseline"], weights_only=True)
            report["baseline_metrics"] = compare_snapshots(snapshots, baseline)
        if spec.get("eager_reference"):
            eager = torch.load(spec["eager_reference"], weights_only=True)
            report["trace_metrics"] = compare_snapshots(snapshots, eager, exact=True)
    if mode in ("timing", "automatic", "smoke"):
        if set(durations) != set(range(1, 128)):
            raise ValueError("Did not observe exactly 127 timed decode iterations")
        report.update(
            timed_steps=127,
            tpot_ms=sum(durations.values()) / 127 * 1000,
            per_step_ms=[durations[i] * 1000 for i in range(1, 128)],
        )
    report["status"] = "passed"
    save(result_path, report)


def main():
    spec = json.loads(Path(os.environ["BLOCK_STUDY_SPEC"]).read_text())
    output = Path(os.environ["BLOCK_STUDY_RESULT"])
    try:
        if spec["mode"] == "probe":
            save(output, probe(spec))
        else:
            execute(spec, output)
    except BaseException as error:
        # Pytest normally catches test exceptions; preserve the real cause in the log too.
        traceback.print_exc()
        failure = dict(status=failure_kind(error), reason=f"{type(error).__name__}: {error}")
        if spec.get("tensor_output") and Path(spec["tensor_output"]).exists():
            failure.update(tensor_output=spec["tensor_output"], tensor_sha256=model.file_sha(spec["tensor_output"]))
        save(output, failure)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
