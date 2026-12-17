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
    from models.tt_transformers.tt.auto_shard.attention_local_layout import AttentionLayoutError
    from models.tt_transformers.tt.auto_shard.mlp_local_layout import MLPLayoutError

    text = str(error).lower()
    if any(word in text for word in ("watchdog", "timed out", "timeout", "device hang", "noc error", "firmware")):
        return "failed"
    # A program-specific LayerNorm circular-buffer overlap is a deterministic
    # layout/program incompatibility for this candidate. Keep it in the matrix
    # as a rejected execution and continue the sweep; it is not a device-health
    # failure. Baseline rejection is still fatal in the admission driver.
    if "statically allocated circular buffers" in text and "clash with l1 buffers" in text:
        return "rejected"
    if (
        isinstance(error, (Rejected, AttentionLayoutError, MLPLayoutError))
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


def compare_snapshots(
    actual,
    reference,
    exact=False,
    experimental=False,
    enforce_quality=True,
    enforce_exact=True,
):
    if set(actual) != set(reference):
        raise Rejected("Missing correctness snapshots")
    rows = {}
    for key in actual:
        row = tensor_metrics(actual[key], reference[key])
        row["strict_passed"] = bool(
            row["exact"] if exact else row["pcc"] >= 0.999 and row["nrmse"] <= 0.05
        )
        rows[key] = row
        if (
            not all(math.isfinite(v) for key, v in row.items() if key != "exact")
            or (exact and enforce_exact and not row["exact"])
            or (enforce_quality and not experimental and row["pcc"] < 0.999)
            or (enforce_quality and not experimental and row["nrmse"] > 0.05)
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


def capture_device_shards(tensor, runtime):
    """Own one host copy per physical-device shard for trace-state restoration."""
    return [runtime.to_torch(shard).clone() for shard in runtime.get_device_tensors(tensor)]


def heads_sharded_across_mesh(intermediate_shards, model_shards, device_count):
    """Whole-mesh head restoration applies only when multiple devices own heads."""
    return device_count > 1 and intermediate_shards == device_count and model_shards == 1


def restore_device_shards(target, hosts, runtime, mesh_device=None, all_devices_shard_heads=False):
    """Restore KV state through the whole mesh when heads are device-sharded.

    The mesh tensor's reported shape is local even when attention heads are
    split across every device. Use the recorded attention sharding plan, not
    tensor.shape, to choose the whole-mesh copy. Keep host sources alive until
    the caller synchronizes the mesh.
    """
    targets = runtime.get_device_tensors(target)
    if len(targets) != len(hosts):
        raise RuntimeError("KV-cache device shard count changed during trace capture")
    if all_devices_shard_heads:
        if len(hosts) < 2 or mesh_device is None:
            raise RuntimeError("Head-sharded KV restoration requires a multi-device mesh")
        import torch

        if any(host.shape != hosts[0].shape for host in hosts):
            raise RuntimeError("Head-sharded KV-cache shards have inconsistent shapes")
        source = runtime.from_torch(
            torch.cat(hosts, dim=1), dtype=target.dtype, layout=runtime.TILE_LAYOUT,
            mesh_mapper=runtime.ShardTensorToMesh(mesh_device, dim=1),
        )
        runtime.copy_host_to_device_tensor(source, target)
        return [source]
    if len(hosts) > 1 and mesh_device is not None and hasattr(mesh_device, "shape") and hasattr(runtime, "ShardTensor2dMesh"):
        import torch

        rows, cols = tuple(mesh_device.shape)
        if len(hosts) != rows * cols or any(host.shape != hosts[0].shape for host in hosts):
            raise RuntimeError("Multi-device KV-cache shards do not match mesh shape")
        grid_host = torch.cat(
            [torch.cat(hosts[row * cols : (row + 1) * cols], dim=1) for row in range(rows)],
            dim=0,
        )
        source = runtime.from_torch(
            grid_host, dtype=target.dtype, layout=runtime.TILE_LAYOUT,
            mesh_mapper=runtime.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(rows, cols)),
        )
        runtime.copy_host_to_device_tensor(source, target)
        return [source]
    sources = []
    for shard, host in zip(targets, hosts):
        source = runtime.from_torch(host, dtype=target.dtype, layout=runtime.TILE_LAYOUT)
        sources.append(source)
        runtime.copy_host_to_device_tensor(source, shard)
    return sources


def open_study_mesh(original, device_ids, *args, **kwargs):
    """Pin the demo fixture to the same physical chips as the standalone probe."""
    device_ids = list(device_ids)
    requested = kwargs.get("physical_device_ids")
    if requested is not None and list(requested) != device_ids:
        raise ValueError(f"Conflicting study device request: {requested}")
    return original(*args, **dict(kwargs, physical_device_ids=device_ids))


def probe(spec):
    # Match the model path's topology setup before opening the first mesh.
    # Boromir requires the existing explicit descriptor instead of discovery.
    from models.tt_transformers.tt.auto_shard import utils as _topology_setup

    import ttnn
    # Keep probe construction on the same model-specific dispatch path as the
    # worker.  Gemma's ModelArgs/precision policy is installed by this import;
    # omitting it makes the probe record the generic Llama identity and causes
    # a false probe-vs-baseline identity mismatch before admission starts.
    import models.tt_transformers.tt.gemma_dispatch  # noqa: F401
    from models.tt_transformers.tt.model_config import ModelArgs, DecodersPrecision
    from models.tt_transformers.tt.common import PagedAttentionConfig

    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(*spec.get("mesh_shape", [1, 1])),
        physical_device_ids=spec.get("device_ids", [spec["device"]]),
        trace_region_size=4_000_000,
    )
    try:
        args = ModelArgs(
            mesh,
            instruct=False,
            max_batch_size=1,
            max_seq_len=spec.get("max_seq_len", 4096),
            max_generated_tokens=128,
            enable_program_trace=True,
            defer_kv_head_sharding=True,
            optimizations=lambda conf: DecodersPrecision.performance(conf.n_layers, conf.model_name),
        )
        identity = model.runtime_context(args, mesh, PagedAttentionConfig(block_size=64, max_num_blocks=64))
        if not spec.get("manual_capability_study") and identity["model"] not in ("Qwen2.5-7B", "Qwen2.5-1.5B"):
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
    from models.tt_transformers.tt.auto_shard.decoder_gemma_auto_shard import GemmaTransformerBlock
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
    gemma_block_original = None
    attention_original = Attention.forward_decode
    mlp_original = MLP.forward
    capture_original = Generator._capture_decode_trace_text
    no_trace_original = Generator._decode_forward_no_trace_text
    models = []
    role_layers = {}
    multi_device = len(spec.get("device_ids", [spec["device"]])) > 1
    trace_capture_active = False
    decode_capture_scope = False

    def record_device_snapshot(key, tensor, first_row_width=None):
        """Record every physical-device shard; preserve legacy keys on one chip."""
        shards = ttnn.get_device_tensors(tensor)
        if len(shards) == 1:
            value = ttnn.to_torch(shards[0]).float()
            snapshots[key] = (value.reshape(-1, first_row_width)[:1] if first_row_width else value).clone()
            return
        for device_index, shard in enumerate(shards):
            value = ttnn.to_torch(shard).float()
            snapshots[f"{key}/device{device_index}"] = (
                value.reshape(-1, first_row_width)[:1] if first_row_width else value
            ).clone()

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
        from dataclasses import asdict

        placements = [
            dict(attention=asdict(layer.attention.sharding.placement),
                 mlp=asdict(layer.feed_forward.sharding.placement))
            for layer in self.layers
        ]
        if not placements or any(item != placements[0] for item in placements):
            raise RuntimeError("Calibration requires one consistent attention/MLP weight placement across layers")
        report["weight_placements"] = placements[0]
        expected_device_ids = spec.get("device_ids", [spec["device"]])
        if list(mesh.get_device_ids()) != expected_device_ids:
            raise RuntimeError(
                f"Demo opened physical devices {list(mesh.get_device_ids())}, expected {expected_device_ids}"
            )
        report["identity"] = model.runtime_context(args, mesh, kw.get("paged_attention_config"))
        report["policy"] = model.canonical(__import__("dataclasses").asdict(self.residency))
        if spec.get("manual_policy") and report["policy"] != model.canonical(spec["manual_policy"]):
            raise RuntimeError("Constructed model did not use the requested manual capability policy")
        report["feature_mb"] = model.history_feature(args.auto_shard_workload, args.n_kv_heads, args.head_dim)
        histories = model.timed_histories(args.auto_shard_workload)
        report["timed_history_bounds"] = [min(histories), max(histories)]
        report["decision"] = getattr(args, "block_execution_decision", None)
        if spec.get("profile") and (not report["decision"] or "candidate" not in report["decision"]):
            raise RuntimeError(f"Automatic selection did not run: {report.get('decision')}")
        if (
            spec.get("profile")
            and report["policy"]
            != model.registry(
                True, include_shape_driven=spec.get("shape_driven_candidates", False)
            )[report["decision"]["candidate"]].as_dict()["policy"]
        ):
            raise RuntimeError("Automatic decision and constructed policy differ")
        if spec.get("candidate") and report["policy"] != model.registry(
            True, include_shape_driven=spec.get("shape_driven_candidates", False)
        )[spec["candidate"]].as_dict()["policy"]:
            raise RuntimeError("Constructed model did not use the requested policy")

    def block_hook(self, *a, **kw):
        nonlocal trace_capture_active
        output = block_original(self, *a, **kw)
        if trace_capture_active:
            if decode_capture_scope and mode == "trace" and not multi_device:
                if self.layer_num in persistent:
                    raise RuntimeError("Duplicate decoder snapshot during trace capture")
                # Capture the same clone already compiled by the warmup run.
                # Otherwise persistent holds only the warmup value on replay.
                persistent[self.layer_num] = snapshot_copy(output, ttnn)
            return output
        phase = kw.get("mode", "decode")
        if getattr(phase, "value", phase) == "decode":
            expected = residual_memory_config(output, Mode.DECODE, self.residency, self.mesh_device)
            if output.memory_config() != expected:
                raise Rejected("Decoder ignored requested residual layout")
            report["layout_observations"].append(
                dict(role="residual", layer=self.layer_num, memory=str(output.memory_config()))
            )
            # Eager outputs may be freed by the next layer; trace outputs may reuse storage.
            # Persistent per-layer clones become operations in the captured
            # graph.  On multi-chip models they perturb asynchronous CCL for
            # wider decoders, so trace admission observes only external logits
            # and every KV-cache shard. Eager admission still covers each
            # layer's hidden state on every device.
            if mode == "trace":
                if not multi_device:
                    clone = snapshot_copy(output, ttnn)
                    old = persistent.get(self.layer_num)
                    if old is not None:
                        ttnn.deallocate(old)
                    persistent[self.layer_num] = clone
            elif current["position"] in wanted:
                record_device_snapshot(
                    f"hidden/{current['position']}/{self.layer_num}", output, self.hidden_size
                )
        return output

    def gemma_block_hook(self, *a, **kw):
        """Run Gemma's overridden block ordering, then apply residual observation."""
        nonlocal trace_capture_active
        output = gemma_block_original(self, *a, **kw)
        if trace_capture_active:
            if decode_capture_scope and mode == "trace" and not multi_device:
                if self.layer_num in persistent:
                    raise RuntimeError("Duplicate decoder snapshot during trace capture")
                persistent[self.layer_num] = snapshot_copy(output, ttnn)
            return output
        phase = kw.get("mode", "decode")
        if getattr(phase, "value", phase) == "decode":
            expected = residual_memory_config(output, Mode.DECODE, self.residency, self.mesh_device)
            if output.memory_config() != expected:
                raise Rejected("Gemma decoder ignored requested residual layout")
            report["layout_observations"].append(
                dict(role="residual", layer=self.layer_num, memory=str(output.memory_config()))
            )
            if mode == "trace":
                if not multi_device:
                    clone = snapshot_copy(output, ttnn)
                    old = persistent.get(self.layer_num)
                    if old is not None:
                        ttnn.deallocate(old)
                    persistent[self.layer_num] = clone
            elif current["position"] in wanted:
                record_device_snapshot(
                    f"hidden/{current['position']}/{self.layer_num}", output, self.hidden_size
                )
        return output

    def role_hook(original, role):
        def wrapped(self, *a, **kw):
            output = original(self, *a, **kw)
            if trace_capture_active:
                return output
            phase = kw.get("mode", a[1] if role == "mlp" and len(a) > 1 else Mode.DECODE)
            if getattr(phase, "value", phase) == "decode":
                if output.memory_config() != self.residency.memory_config(Mode.DECODE, role):
                    raise Rejected(f"{role} output ignored requested role memory")
                report["layout_observations"].append(
                    dict(role=role, layer=role_layers[id(self)], memory=str(output.memory_config()))
                )
                if role == "attention" and self.residency.attention_layout == "width_sharded":
                    plan = getattr(self, "attention_local_layout_plan", None)
                    if plan is None:
                        raise Rejected("Attention projection shard plan was not executed")
                    report["layout_observations"][-1]["projection_plan"] = plan.as_dict()
                if role == "mlp" and self.residency.mlp_layout == "width_sharded":
                    plan = getattr(self, "local_layout_plan", None)
                    if plan is None:
                        raise Rejected("MLP projection shard plan was not executed")
                    report["layout_observations"][-1]["projection_plan"] = plan.as_dict()
                program_observations = getattr(self, "width_shard_program_observations", None)
                if program_observations:
                    report["layout_observations"][-1]["program_observations"] = {
                        stage: dict(values) for stage, values in program_observations.items()
                    }
            return output

        return wrapped

    begin_trace_original = ttnn.begin_trace_capture
    end_trace_original = ttnn.end_trace_capture

    def begin_trace_hook(*a, **kw):
        nonlocal trace_capture_active
        if decode_capture_scope:
            for tensor in persistent.values():
                ttnn.deallocate(tensor)
            persistent.clear()
        trace_id = begin_trace_original(*a, **kw)
        trace_capture_active = True
        return trace_id

    def end_trace_hook(*a, **kw):
        nonlocal trace_capture_active
        try:
            return end_trace_original(*a, **kw)
        finally:
            trace_capture_active = False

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
                record_device_snapshot(f"cache/{position}/{layer}/{kind}", sliced)
                ttnn.deallocate(sliced)

    def capture_hook(self, *a, **kw):
        nonlocal decode_capture_scope
        # Compile and capture both execute the decode once. Restore after the compile run so the
        # captured graph sees the same pre-token cache as replay, then restore again before replay.
        caches = kw.get("kv_cache")
        if caches is None:
            raise Rejected("Missing caches for trace restoration")
        saved = [
            (tensor, capture_device_shards(tensor, ttnn))
            for replica in caches
            for pair in replica
            for tensor in pair
        ]
        compile_calls = 0

        def restore():
            retained_sources = []
            attention = models[0].layers[0].attention.sharding
            device_count = len(models[0].mesh_device.get_device_ids())
            all_devices_shard_heads = heads_sharded_across_mesh(
                attention.num_intermediate_shards, attention.num_model_shards, device_count
            )
            report["trace_cache_restore"] = dict(
                strategy=(
                    "whole_mesh"
                    if all_devices_shard_heads
                    else (
                        "whole_mesh_2d"
                        if hasattr(models[0].mesh_device, "shape") and len(models[0].mesh_device.get_device_ids()) > 1
                        else "per_device"
                    )
                ),
                intermediate_shards=attention.num_intermediate_shards,
                model_shards=attention.num_model_shards,
                device_count=len(models[0].mesh_device.get_device_ids()),
                tensor_shape=list(saved[0][0].shape),
                host_shard_shape=list(saved[0][1][0].shape),
            )
            for target, hosts in saved:
                retained_sources.extend(restore_device_shards(
                    target, hosts, ttnn, models[0].mesh_device, all_devices_shard_heads
                ))
            ttnn.synchronize_device(models[0].mesh_device)

        def no_trace_hook(generator, *inner_args, **inner_kw):
            nonlocal compile_calls
            result = no_trace_original(generator, *inner_args, **inner_kw)
            compile_calls += 1
            if compile_calls == 1:
                restore()
            return result

        decode_capture_scope = True
        try:
            with patch.object(Generator, "_decode_forward_no_trace_text", no_trace_hook):
                result = capture_original(self, *a, **kw)
        finally:
            decode_capture_scope = False
        if compile_calls != 1:
            raise RuntimeError(f"Expected one explicit compile decode execution, observed {compile_calls}")
        restore()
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
            if mode == "trace" and not multi_device:
                for layer, tensor in persistent.items():
                    record_device_snapshot(f"hidden/{position}/{layer}", tensor, models[0].args.dim)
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
            patch.object(
                ttnn,
                "open_mesh_device",
                lambda *a, **kw: open_study_mesh(
                    open_original, spec.get("device_ids", [spec["device"]]), *a, **kw
                ),
            )
        )
        stack.enter_context(patch.object(production.Transformer, "__init__", init_hook))
        stack.enter_context(patch.object(Generator, "decode_forward", decode_hook))
        stack.enter_context(patch.object(BenchmarkProfiler, "get_duration", duration_hook))
        if correctness:
            stack.enter_context(patch.object(TransformerBlock, "forward", block_hook))
            # Gemma has a model-specific block ordering and overrides forward;
            # observe that implementation too so its residual placement is
            # covered by the same correctness/placement gates.
            gemma_block_original = GemmaTransformerBlock.forward
            stack.enter_context(patch.object(GemmaTransformerBlock, "forward", gemma_block_hook))
            stack.enter_context(patch.object(Attention, "forward_decode", role_hook(attention_original, "attention")))
            stack.enter_context(patch.object(MLP, "forward", role_hook(mlp_original, "mlp")))
            if mode == "trace":
                stack.enter_context(patch.object(Generator, "_capture_decode_trace_text", capture_hook))
                stack.enter_context(patch.object(ttnn, "begin_trace_capture", begin_trace_hook))
                stack.enter_context(patch.object(ttnn, "end_trace_capture", end_trace_hook))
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
        logical_keys = {
            f"cache/{pos}/{layer}/{kind}"
            for pos in wanted
            for layer in range(models[0].args.n_layers)
            for kind in ("k", "v")
        }
        if mode != "trace" or not multi_device:
            logical_keys |= {
                f"hidden/{pos}/{layer}" for pos in wanted for layer in range(models[0].args.n_layers)
            }
        device_count = len(spec.get("device_ids", [spec["device"]]))
        expected_keys = (
            logical_keys
            if device_count == 1
            else {f"{key}/device{device}" for key in logical_keys for device in range(device_count)}
        )
        expected_keys |= {f"logits/{pos}" for pos in wanted}
        if set(snapshots) != expected_keys or not report["layout_observations"]:
            raise Rejected("Incomplete correctness or memory-layout coverage")
        for key, tensor in snapshots.items():
            if not torch.isfinite(tensor).all():
                raise Rejected(f"Nonfinite baseline snapshot: {key}")
        if spec.get("baseline"):
            baseline = torch.load(spec["baseline"], weights_only=True)
            if mode == "trace" and multi_device:
                baseline = {key: baseline[key] for key in snapshots}
            selected = spec.get("candidate") or (report.get("decision") or {}).get("candidate")
            experimental = bool(
                spec.get("experimental_quality_tolerance")
                and selected in spec.get("quality_tolerant_candidates", ())
                and os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") == "1"
            )
            report["experimental_quality"] = experimental
            report["baseline_metrics"] = compare_snapshots(
                snapshots,
                baseline,
                experimental=experimental,
                enforce_quality=not spec.get("matrix_sweep", False),
            )
        if spec.get("eager_reference"):
            eager = torch.load(spec["eager_reference"], weights_only=True)
            if multi_device:
                eager = {key: eager[key] for key in snapshots}
            report["trace_metrics"] = compare_snapshots(
                snapshots,
                eager,
                exact=True,
                enforce_quality=not spec.get("matrix_sweep", False),
                enforce_exact=not spec.get("matrix_sweep", False),
            )
            trace_exact = all(row["exact"] for row in report["trace_metrics"].values())
            report["trace_correctness"] = dict(
                passed=trace_exact,
                exact_mismatch_count=sum(not row["exact"] for row in report["trace_metrics"].values()),
            )
            report["trace_coverage"] = (
                "exact logits and every per-device KV-cache shard; hidden states covered by eager numerical gate"
                if multi_device
                else "exact logits, hidden states, and KV cache"
            )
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
