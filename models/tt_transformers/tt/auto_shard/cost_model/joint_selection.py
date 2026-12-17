"""Opt-in, host-side ranking of mesh, weight shards, and decoder placement.

The baseline is the existing analytical cross-chip model. Local activation
traffic is estimated without a model-specific latency profile. If an exact,
validated profile is available, its whole-decoder difference from the same
profile's DRAM baseline supersedes that estimate for the measured candidate.
"""

import json
import os
import socket
from dataclasses import asdict, dataclass
from pathlib import Path

from . import block_execution, local_analytical, memory_first
from .cost_models import placement_cost, placement_costs
from .sharding import (
    _drop_all_replicated,
    attention_footprint,
    dram_budget,
    legal_correct_placements,
    legal_mlp_placements,
    mlp_footprint,
)
from .workload import Workload, completion_time, workload_summary


@dataclass(frozen=True)
class CompleteExecutionPlan:
    mesh: object
    attention: object
    mlp: object
    local: block_execution.BlockCandidate | None
    profile_path: str | None
    analytical_seconds: float
    local_correction_seconds: float
    predicted_seconds: float
    local_cost_terms: dict | None = None


def profile_paths(index_path):
    """A JSON list of validated profile paths, relative to the index or absolute."""
    if not index_path:
        return ()
    index = Path(index_path).resolve()
    entries = json.loads(index.read_text())
    if not isinstance(entries, list) or any(not isinstance(item, str) or not item for item in entries):
        raise ValueError("AUTO_SHARD_JOINT_PROFILES must name a JSON list of profile paths")
    return tuple(str((index.parent / item).resolve()) for item in entries)


def _local_scope(host_args, options, workload, mesh_plan):
    """Keep block placement's current batch, trace, and kernel restrictions."""
    return _local_scope_reason(host_args, options, workload, mesh_plan) is None


def _local_scope_reason(host_args, options, workload, mesh_plan):
    """Return the first reason local ranking is unavailable, or ``None``.

    Keeping this diagnostic separate makes a profile-free fallback explainable
    without changing the existing conservative execution scope.
    """
    if not isinstance(workload, Workload):
        return "workload is not a structured Workload"
    try:
        block_execution.timed_histories(workload)
    except ValueError:
        return "workload has no supported timed decode history"
    pages = options.get("page_params") or {}
    batch_size = workload.batch_size
    page_ok = (
        (options.get("max_seq_len"), pages.get("page_block_size"), pages.get("page_max_num_blocks_per_dp"))
        in ((1024, 64, 16), (4096, 64, 64))
        if batch_size == 1
        else (
            options.get("max_seq_len") in (1024, 4096)
            and pages.get("page_block_size") == 64
            and (pages.get("page_max_num_blocks_per_dp") or 0) >= 16
        )
    )
    checks = (
        ("mesh has DP replicas", mesh_plan.max_split == 1),
        ("model is outside local-placement scope", block_execution.supports_local_placement_model(getattr(host_args, "base_model_name", None))),
        (
            "max_seq_len/page configuration is unsupported",
            page_ok,
        ),
        ("host sampling is not forced", os.environ.get("FORCE_HOST_SAMPLING") == "1"),
        ("trace is disabled", bool(options.get("enable_trace"))),
        ("prefetcher is enabled", not options.get("use_prefetcher")),
        ("HF RoPE is enabled", not options.get("use_hf_rope")),
        ("fused QK is disabled", bool(getattr(host_args, "use_qk_fused", False))
         or block_execution.supports_nonfused_local_attention(getattr(host_args, "base_model_name", None))),
        ("optimized Auto-Shard is enabled", os.environ.get("AUTO_SHARD_OPTIMIZED") != "1"),
        ("objective is not local-placement compatible", memory_first.objective() in ("memory_first", "analytical")),
        ("unvalidated overrides are present", not block_execution.unvalidated_overrides({"AUTO_SHARD_JOINT_SELECTION", "AUTO_SHARD_JOINT_PROFILES"})),
    )
    return next((reason for reason, passed in checks if not passed), None)


def _preopen_identity(host_args, options, workload, mesh_plan):
    """Fields knowable before opening devices; the remaining fields are checked at construction."""
    from models.tt_transformers.tt.mlp_padding import mlp_padding_cores, padded_mlp_width

    from .mlp_execution import runtime_identity

    runtime, arch = runtime_identity()
    n_layers = len(workload.attention_layers)
    pages = options["page_params"]
    hidden = padded_mlp_width(
        host_args.hidden_dim,
        mlp_padding_cores(host_args.base_model_name),
        mesh_plan.shape[0] * mesh_plan.shape[1],
    )
    identity = dict(
            model=host_args.base_model_name,
            checkpoint=block_execution.checkpoint_identity(host_args.CKPT_DIR),
            dim=host_args.dim,
            hidden=hidden,
            n_layers=n_layers,
            n_heads=host_args.n_heads,
            n_kv_heads=host_args.n_kv_heads,
            head_dim=host_args.head_dim,
            use_hf_rope=bool(options.get("use_hf_rope")),
            use_qk_fused=host_args.use_qk_fused,
            mapping_objective=memory_first.objective(),
            attention_layers=[asdict(layer) for layer in workload.attention_layers],
            mesh=list(mesh_plan.shape),
            device_ids=list(range(mesh_plan.shape[0] * mesh_plan.shape[1])),
            host=socket.gethostname(),
            arch=arch,
            runtime_sha256=runtime,
            max_seq_len=options["max_seq_len"],
            batch=workload.batch_size,
            backend="reference",
            page_size=pages["page_block_size"],
            pages=pages["page_max_num_blocks_per_dp"],
            host_sampling=True,
            trace=True,
            timer=block_execution.TIMER,
            execution_sources=block_execution.execution_sources(),
        )
    # Host-only ModelArgs may not have device-created compute-kernel config
    # objects yet.  Precision is checked again during construction; do not
    # make automatic mesh selection depend on opening a device early.
    precision = _preopen_precision(host_args, n_layers)
    if precision is not None:
        identity["precision"] = precision
    return block_execution.canonical(identity)


def _preopen_precision(host_args, n_layers):
    try:
        return block_execution.precision_identity(host_args, n_layers)
    except AttributeError as error:
        if "compute_kernel_config" not in str(error):
            raise
        return None


def matching_profile(profile, host_args, options, workload, mesh_plan):
    if not _local_scope(host_args, options, workload, mesh_plan) or "weight_placements" not in profile:
        return False
    histories = block_execution.timed_histories(workload)
    lo, hi = profile["history_bounds"]
    if min(histories) < lo or max(histories) > hi:
        return False
    identity = profile["identity"]
    known = _preopen_identity(host_args, options, workload, mesh_plan)
    # Profiles store the canonical decoder-family name, while ModelArgs may
    # retain the Hugging Face repository path (for example
    # ``Qwen/Qwen2.5-7B-Instruct``).  Normalize only this family identity;
    # every other runtime/profile field remains an exact match.
    known["model"] = local_analytical.canonical_model_name(known.get("model"))
    profile_model = local_analytical.canonical_model_name(identity.get("model"))
    if identity.get("model") is not None:
        identity = dict(identity)
        identity["model"] = profile_model
    return all(identity.get(key) == value for key, value in known.items())


def _analytical_seconds(mesh_plan, model, workload, attention, mlp, beta):
    from . import mesh_selection as mesh

    prefill_len, decode_steps = workload_summary(workload, (mesh.PREFILL_LEN, mesh.DECODE_STEPS))
    batch = workload.batch_size if isinstance(workload, Workload) else mesh.BATCH
    fixed = decode_steps * (
        mesh.fixed_decode_cost(mesh_plan.shape, model)
        + mesh.host_replica_sync_cost(mesh_plan.shape, model, mesh_plan.max_split)
    )
    if isinstance(workload, Workload):
        # Aggregate both block components before taking the slowest replica,
        # matching the existing context-aware mesh objective.
        attention_batches = placement_costs(attention, model.attn, mesh_plan.shape, beta, workload)
        mlp_batches = placement_costs(mlp, model.mlp, mesh_plan.shape, beta, workload)
        total = completion_time(
            tuple(
                tuple(fixed + model.n_layers * (attn + ff) for attn, ff in zip(attn_batch, ff_batch))
                for attn_batch, ff_batch in zip(attention_batches, mlp_batches)
            )
        )
    else:
        layer = placement_cost(attention, model.attn, mesh_plan.shape, beta, prefill_len, decode_steps, batch)
        layer += placement_cost(mlp, model.mlp, mesh_plan.shape, beta, prefill_len, decode_steps, batch)
        total = fixed + model.n_layers * layer
    return total / mesh_plan.max_split if mesh_plan.micro_batch is None and mesh.auto_dp() else total


def rank_complete_plans(
    mesh_plans,
    model,
    workload_for_dp,
    max_seq_len,
    profiles=(),
    host_args=None,
    options=None,
    resolved_s_mappings=None,
):
    """Rank complete plans; every legal DRAM pair survives absent calibration."""
    from . import mesh_selection as mesh

    ranked = []
    for mesh_plan in mesh_plans:
        workload = workload_for_dp(mesh_plan.max_split) if callable(workload_for_dp) else workload_for_dp
        if isinstance(workload, Workload) and workload.data_parallel != mesh_plan.max_split:
            raise ValueError("candidate DP factor disagrees with its workload")
        candidate_model = mesh._candidate_model(model, workload, mesh_plan.shape)
        batch = workload.batch_size if isinstance(workload, Workload) else mesh_plan.micro_batch or mesh.BATCH
        memory = mesh.default_memory_params(candidate_model, batch, max_seq_len) if max_seq_len else None
        if memory is not None and isinstance(workload, Workload):
            from dataclasses import replace

            memory = replace(memory, kv_bytes=max(layer.kv_bytes for layer in workload.attention_layers))
        attention_options = _drop_all_replicated(
            legal_correct_placements(candidate_model.attn, mesh_plan.shape, memory), mesh_plan.shape
        )
        mlp_options = _drop_all_replicated(legal_mlp_placements(candidate_model.mlp, mesh_plan.shape), mesh_plan.shape)
        if not attention_options or not mlp_options:
            continue
        beta = mesh._beta(mesh_plan.shape, mesh_plan)
        eligible_profiles = {}
        if host_args is not None and options is not None:
            for path, profile in profiles:
                if matching_profile(profile, host_args, options, workload, mesh_plan):
                    key = json.dumps(profile["weight_placements"], sort_keys=True)
                    if key in eligible_profiles:
                        raise ValueError(f"Multiple joint profiles match mesh {mesh_plan.shape} and weight pair {key}")
                    eligible_profiles[key] = (path, profile)
        for attention in attention_options:
            for mlp in mlp_options:
                if memory is not None:
                    footprint = attention_footprint(attention, candidate_model.attn, mesh_plan.shape, memory)["total"]
                    footprint += mlp_footprint(mlp, candidate_model.mlp, mesh_plan.shape, memory)
                    if footprint > dram_budget(memory):
                        continue
                analytical = _analytical_seconds(mesh_plan, candidate_model, workload, attention, mlp, beta)
                # The analytical DRAM baseline is always available.
                ranked.append(CompleteExecutionPlan(mesh_plan, attention, mlp, None, None, analytical, 0.0, analytical))
                key = json.dumps(dict(attention=asdict(attention), mlp=asdict(mlp)), sort_keys=True)
                matched = eligible_profiles.get(key)
                profile_names = set(matched[1]["coefficients"]) if matched else set()
                if host_args is not None and options is not None and _local_scope(host_args, options, workload, mesh_plan):
                    identity = local_analytical.preopen_identity(
                        host_args, mesh_plan.shape, candidate_model.mlp.hidden_dim
                    )
                    local_coefficients = local_analytical.coefficients_for(
                        host_args.base_model_name, mesh_plan.shape
                    )
                    _, decode_steps = workload_summary(workload, (mesh.PREFILL_LEN, mesh.DECODE_STEPS))
                    cost_mode = local_analytical.local_cost_model_mode()
                    if cost_mode in ("unified", "calibrated_di"):
                        local_shapes = local_analytical.local_operation_shapes(
                            candidate_model.attn.dim,
                            candidate_model.mlp.hidden_dim,
                            candidate_model.attn.n_heads,
                            candidate_model.attn.n_kv_heads,
                            candidate_model.attn.head_dim,
                            candidate_model.n_layers,
                            decode_steps,
                            mesh_plan.shape,
                            attention,
                            mlp,
                            batch=batch,
                            norm_per_module_residual=bool(
                                getattr(host_args, "rms_norm_add_unit_offset", False)
                            ),
                        )
                        if os.environ.get("AUTO_SHARD_LOCAL_COST_PROFILE"):
                            hw_resources = local_analytical.HardwareResources(
                                dram_act_bytes_per_second=local_coefficients["dram_bytes_per_second"],
                                l1_noc_bytes_per_second=local_coefficients["local_bytes_per_second"],
                                direct_qkv_seconds_per_chip_flop=local_coefficients[
                                    "direct_qkv_kernel_seconds_per_flop"
                                ],
                            )
                        elif cost_mode == "calibrated_di":
                            hw_resources = local_analytical.HardwareResources.calibrated()
                        else:
                            hw_resources = local_analytical.HardwareResources()
                    # Reaching this function means the complete-plan joint
                    # selector is active (including its default AUTO-mesh
                    # path). Request the structural shape-driven candidates
                    # explicitly instead of depending on a second environment
                    # flag intended for the standalone local selector.
                    for candidate in local_analytical.candidates(
                        host_args.base_model_name, mesh_plan.shape, attention, mlp,
                        include_shape_driven=True,
                    ):
                        # The analytical DRAM plan above is the canonical
                        # representation of the baseline.  Do not append a
                        # second local BlockCandidate with the same visible
                        # name; doing so makes pinned complete plans
                        # ambiguous when a model's strict profile exposes the
                        # baseline explicitly (Gemma 1x4 is one such case).
                        if candidate.name == "r_dram__a_dram__m_dram":
                            continue
                        if (
                            candidate.name in local_analytical._DIRECT_QKV_NAMES
                            and os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") != "1"
                        ):
                            continue
                        if candidate.name in profile_names:
                            continue
                        try:
                            candidate = local_analytical.resolve_shape_driven_candidate(
                                candidate, identity, attention, mlp
                            )
                        except (ValueError, ZeroDivisionError):
                            # A structurally listed S candidate can still fail
                            # the exact local shape/program planner for this
                            # weight partition. Keep it out of this plan set.
                            continue
                        if local_analytical.rejection(candidate, identity, attention, mlp):
                            continue
                        if callable(resolved_s_mappings):
                            explicit_s_mapping = resolved_s_mappings(mesh_plan, attention, mlp, candidate)
                        elif isinstance(resolved_s_mappings, dict):
                            explicit_s_mapping = resolved_s_mappings.get(candidate.name)
                        else:
                            explicit_s_mapping = resolved_s_mappings

                        if cost_mode in ("unified", "calibrated_di"):
                            dtypes = local_analytical.TensorDtypeSpec(
                                qkv_bytes=(
                                    float(local_analytical.BYTES)
                                    if candidate.policy.attention_qkv_dtype == "bfloat16"
                                    else 1.0625
                                )
                            )
                            s_mapping = (
                                explicit_s_mapping
                                if explicit_s_mapping is not None
                                else local_analytical.resolved_execution_mapping_for(
                                    candidate, local_shapes, dtypes, hw_resources
                                )
                            )
                            breakdown = local_analytical.estimate_local_cost(
                                local_shapes,
                                dtypes,
                                hw_resources,
                                candidate.policy,
                                resolved_execution_mapping=s_mapping,
                                allow_unresolved_s=True,
                            )
                            correction = breakdown.total_delta_seconds
                            terms_dict = asdict(breakdown)
                        else:
                            local_terms = local_analytical.estimate_cost_terms(
                                candidate,
                                candidate_model.attn.dim,
                                candidate_model.n_layers,
                                decode_steps,
                                qkv_size=candidate_model.attn.qkv_size,
                                attention=attention,
                                mlp=mlp,
                                mesh=mesh_plan.shape,
                                coefficients=local_coefficients,
                                identity=identity,
                            )
                            correction = local_terms.total_seconds
                            if local_analytical.unresolved_s_roles(candidate.policy, explicit_s_mapping):
                                min_floor = local_analytical.SHARED_DISPATCH_SECONDS if hasattr(local_analytical, "SHARED_DISPATCH_SECONDS") else local_analytical.UNFITTED_DISPATCH_SECONDS
                                correction = max(correction, min_floor * max(candidate_model.n_layers * decode_steps, 1))
                            terms_dict = local_terms.as_dict()
                        if analytical + correction > 0:
                            ranked.append(CompleteExecutionPlan(
                                mesh_plan, attention, mlp, candidate, None,
                                analytical, correction, analytical + correction,
                                terms_dict,
                            ))
                if matched:
                    path, profile = matched
                    identity = profile["identity"]
                    feature = block_execution.history_feature(workload, identity["n_kv_heads"], identity["head_dim"])
                    baseline = profile["coefficients"]["r_dram__a_dram__m_dram"]
                    baseline_ms = baseline["intercept_ms"] + baseline["ms_per_mb"] * feature
                    for name, terms in profile["coefficients"].items():
                        if name == "r_dram__a_dram__m_dram":
                            continue
                        if (
                            name.startswith("r_dram__a_l1w2__")
                            and os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") != "1"
                        ):
                            continue
                        if (
                            name in set(profile.get("quality_tolerant_candidates", ()))
                            and os.environ.get("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY") != "1"
                        ):
                            continue
                        candidate = block_execution.registry(profile.get("experimental_candidates", False))[name]
                        if candidate.rejection_for_identity(identity) or candidate.rejection_for_weight_placement(
                            identity, profile["weight_placements"]["mlp"]
                        ):
                            continue
                        predicted_ms = terms["intercept_ms"] + terms["ms_per_mb"] * feature
                        _, decode_steps = workload_summary(workload, (mesh.PREFILL_LEN, mesh.DECODE_STEPS))
                        correction = (predicted_ms - baseline_ms) * max(decode_steps - 1, 0) / 1000
                        if analytical + correction <= 0:
                            continue
                        ranked.append(
                            CompleteExecutionPlan(
                                mesh_plan,
                                attention,
                                mlp,
                                candidate,
                                path,
                                analytical,
                                correction,
                                analytical + correction,
                            )
                        )
    if not ranked:
        raise ValueError("No legal complete execution plan fits the model and mesh candidates")

    def key(item):
        shape = item.mesh.shape
        if memory_first.objective() == "max_tp":
            return (-(shape[0] * shape[1]), shape != (1, 4), item.predicted_seconds, item.mesh.max_split, shape)
        if memory_first.objective() == "fixed_mesh_lb":
            return (
                -memory_first.useful_shards(item.attention, shape),
                -memory_first.useful_shards(item.mlp, shape),
                item.predicted_seconds,
                shape,
            )
        if memory_first.objective() == "memory_first":
            return (shape[0] * shape[1] * item.mesh.max_split, item.predicted_seconds, item.mesh.max_split, shape)
        return (item.predicted_seconds, shape[0] * shape[1] * item.mesh.max_split, item.mesh.max_split, shape)

    if memory_first.objective() == "analytical":
        ordered = sorted(ranked, key=key)
        cutoff = ordered[0].predicted_seconds * (1 + mesh._RANKING_TIE_FRACTION)
        close = [item for item in ordered if item.predicted_seconds <= cutoff]
        rest = [item for item in ordered if item.predicted_seconds > cutoff]
        return (
            sorted(
                close,
                key=lambda item: (
                    item.mesh.shape[0] * item.mesh.shape[1] * item.mesh.max_split,
                    item.mesh.max_split,
                    item.predicted_seconds,
                    item.mesh.shape,
                ),
            )
            + rest
        )
    return sorted(ranked, key=key)


def load_validated_profiles(index_path):
    return tuple((path, block_execution.load_profile(path)) for path in profile_paths(index_path))
