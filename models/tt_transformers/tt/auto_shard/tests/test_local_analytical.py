import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest

from models.tt_transformers.tt.auto_shard.cost_model import block_execution, local_analytical


def _candidate(name):
    return block_execution.registry()[name]


def test_default_decomposition_preserves_existing_byte_model():
    dim, qkv_size, layers, steps = 3584, 10752, 28, 127
    bandwidth = local_analytical.DRAM_INTERLEAVED_BYTES_PER_SECOND
    for candidate in (
        _candidate("r_dram__a_dram__m_dram"),
        _candidate("r_dram__a_l1__m_dram"),
        _candidate("r_dram__a_l1_qkv_l1__m_dram"),
    ):
        terms = local_analytical.estimate_cost_terms(
            candidate, dim, layers, steps, qkv_size=qkv_size
        )
        policy = candidate.policy
        states = (policy.residual, policy.attention, policy.mlp, policy.residual)
        saved = 2 * sum(state == "l1" for state in states[:3])
        crossings = sum(a != b for a, b in zip(states, states[1:]))
        layout_moves = 2 * sum(
            getattr(policy, f"{role}_layout") != "interleaved"
            for role in ("residual", "attention", "mlp")
        )
        expected = (crossings + layout_moves - saved) * 32 * dim * 2 * layers * steps / bandwidth
        if policy.attention == "l1":
            qkv_staging = 2 * 32 * (dim + qkv_size) * 2 * layers * steps / bandwidth
            expected += qkv_staging * (1 if policy.attention_qkv_memory == "dram" else -1)
            if policy.attention_qkv_memory == "attention":
                qkv_flops = 2 * 32 * dim * qkv_size * layers * steps
                expected += (
                    local_analytical.DEFAULT_COST_COEFFICIENTS["direct_qkv_kernel_seconds_per_flop"]
                    * qkv_flops
                )
        # The local correction now includes the bytes consumed from L1 as a
        # separate transfer term.  The old assertion covered only DRAM traffic
        # (plus direct-QKV compute), so it silently stopped checking the new
        # DRAM-versus-L1 distinction.
        expected += terms.local_l1_bytes / bandwidth
        assert terms.total_seconds == pytest.approx(expected)
        assert local_analytical.estimate_delta_seconds(
            candidate, dim, layers, steps, qkv_size=qkv_size
        ) == pytest.approx(terms.total_seconds)


def test_direct_l1_terms_only_apply_to_direct_l1_attention():
    coefficients = {
        "attention_l1_kernel_seconds_per_layer_step": 2e-6,
        "direct_qkv_kernel_seconds_per_flop": 3e-15,
        "attention_l1_launch_sync_seconds_per_layer_step": 4e-6,
        "direct_qkv_launch_sync_seconds_per_layer_step": 5e-6,
    }
    baseline = local_analytical.estimate_cost_terms(
        _candidate("r_dram__a_dram__m_dram"), 3584, 28, 127,
        qkv_size=10752, coefficients=coefficients,
    )
    staged = local_analytical.estimate_cost_terms(
        _candidate("r_dram__a_l1__m_dram"), 3584, 28, 127,
        qkv_size=10752, coefficients=coefficients,
    )
    direct = local_analytical.estimate_cost_terms(
        _candidate("r_dram__a_l1_qkv_l1__m_dram"), 3584, 28, 127,
        qkv_size=10752, coefficients=coefficients,
    )
    steps = 28 * 127
    assert baseline.launch_sync_seconds == 0
    assert baseline.attention_kernel_seconds == 0
    assert staged.attention_kernel_seconds == pytest.approx(2e-6 * steps)
    assert staged.launch_sync_seconds == pytest.approx(4e-6 * steps)
    assert staged.qkv_flops == 0
    assert direct.qkv_flops == 2 * 32 * 3584 * 10752 * steps
    assert direct.direct_qkv_kernel_seconds == pytest.approx(3e-15 * direct.qkv_flops)
    assert direct.launch_sync_seconds == pytest.approx((4e-6 + 5e-6) * steps)


def test_coefficients_reject_unknown_nonfinite_and_nonpositive_bandwidth():
    with pytest.raises(ValueError, match="Unknown"):
        local_analytical._cost_coefficients({"mystery": 1})
    with pytest.raises(ValueError, match="finite"):
        local_analytical._cost_coefficients({"direct_qkv_kernel_seconds_per_flop": float("nan")})
    with pytest.raises(ValueError, match="positive"):
        local_analytical._cost_coefficients({"local_bytes_per_second": 0})


def test_validated_profile_requires_exact_source_runtime_model_and_mesh():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "profile.json"
        identity = {
            "models": ["Qwen2.5-1.5B"],
            "mesh_shapes": [[1, 4]],
            "local_model_source_sha256": hashlib.sha256(
                Path(local_analytical.__file__).read_bytes()
            ).hexdigest(),
            "execution_sources": block_execution.execution_sources(),
            "runtime_sha256": "runtime-sha",
            "arch": "wormhole_b0",
        }
        profile = {
            "schema": "local_placement_cost_v1",
            "validated": True,
            "identity": identity,
            "coefficients": {"direct_qkv_kernel_seconds_per_flop": 1e-15},
        }
        path.write_text(json.dumps(profile))
        with patch.dict(os.environ, {"AUTO_SHARD_LOCAL_COST_PROFILE": str(path)}), patch(
            "models.tt_transformers.tt.auto_shard.cost_model.mlp_execution.runtime_identity",
            return_value=("runtime-sha", "wormhole_b0"),
        ):
            assert local_analytical.coefficients_for("Qwen2.5-1.5B", (1, 4))[
                "direct_qkv_kernel_seconds_per_flop"
            ] == 1e-15
            with pytest.raises(ValueError, match="does not cover"):
                local_analytical.coefficients_for("Qwen2.5-7B", (1, 4))
            with pytest.raises(ValueError, match="does not cover"):
                local_analytical.coefficients_for("Qwen2.5-1.5B", (2, 2))
            identity["local_model_source_sha256"] = "stale"
            path.write_text(json.dumps(profile))
            with pytest.raises(ValueError, match="different local estimator source"):
                local_analytical.coefficients_for("Qwen2.5-1.5B", (1, 4))


def test_unfitted_defaults_and_calibrated_baseline_are_distinct():
    unfitted = local_analytical.HardwareResources()
    calibrated = local_analytical.HardwareResources.calibrated()
    assert unfitted.dram_act_bytes_per_second == pytest.approx(190e9)
    assert unfitted.l1_noc_bytes_per_second == pytest.approx(512e9)
    assert unfitted.dispatch_seconds == pytest.approx(3.0e-6)
    assert calibrated.dram_act_bytes_per_second == pytest.approx(122.4e9)
    assert calibrated.l1_noc_bytes_per_second == pytest.approx(1_000e9)
    assert calibrated.dispatch_seconds == pytest.approx(2.62e-6)


def test_unified_op_level_fixes_qkv_double_count_and_tracks_mlp_intermediates():
    from models.tt_transformers.tt.auto_shard.cost_model import sharding

    reg = block_execution.registry()
    hw = local_analytical.HardwareResources()
    dtypes = local_analytical.TensorDtypeSpec()
    shapes_2x2 = local_analytical.local_operation_shapes(
        3584, 18944, 28, 4, 128, 28, 127,
        mesh=(2, 2),
        attention=sharding.Placement(1, None),
        mlp=sharding.Placement(1, None),
    )
    ddd = local_analytical.estimate_local_cost(shapes_2x2, dtypes, hw, reg["r_dram__a_dram__m_dram"].policy)
    idi = local_analytical.estimate_local_cost(shapes_2x2, dtypes, hw, reg["r_l1__a_dram__m_l1"].policy)
    iii = local_analytical.estimate_local_cost(shapes_2x2, dtypes, hw, reg["r_l1__a_l1__m_l1"].policy)
    did = local_analytical.estimate_local_cost(shapes_2x2, dtypes, hw, reg["r_dram__a_l1__m_dram"].policy)
    ddi = local_analytical.estimate_local_cost(shapes_2x2, dtypes, hw, reg["r_dram__a_dram__m_l1"].policy)
    idd = local_analytical.estimate_local_cost(shapes_2x2, dtypes, hw, reg["r_l1__a_dram__m_dram"].policy)

    assert ddd.total_delta_seconds == 0.0
    assert iii.total_delta_seconds < idi.total_delta_seconds < 0.0
    assert did.dram_act_bytes_delta < 0.0
    assert abs(ddi.dram_act_bytes_delta) > abs(idd.dram_act_bytes_delta)
    assert iii.ccl_dram_bytes_delta < 0.0
    assert iii.ccl_dram_seconds_delta == 0.0


def test_unified_model_integrates_width_shard_selector_without_double_counting():
    from models.tt_transformers.tt.auto_shard.cost_model import sharding

    reg = block_execution.registry(include_shape_driven=True)
    hw = local_analytical.HardwareResources()
    dtypes = local_analytical.TensorDtypeSpec()
    shapes = local_analytical.local_operation_shapes(
        1536, 8960, 12, 2, 128, 28, 1,
        mesh=(1, 1), attention=None, mlp=None,
    )
    s_pol = reg["r_auto__a_dram__m_auto"].policy

    with pytest.raises(ValueError, match="Unresolved S execution mapping"):
        local_analytical.estimate_local_cost(shapes, dtypes, hw, s_pol)

    unresolved = local_analytical.estimate_local_cost(
        shapes, dtypes, hw, s_pol, allow_unresolved_s=True
    )
    assert unresolved.unresolved_s_roles == ("residual", "mlp")
    assert unresolved.total_delta_seconds > 0.0

    # Resolve grids via preserved S selector and verify ResolvedExecutionMapping integration
    identity = {
        "dim": 1536, "hidden": 8960, "n_heads": 12, "n_kv_heads": 2, "head_dim": 128,
        "mesh": [1, 1], "worker_grid": [8, 8], "l1_capacity": local_analytical.PREOPEN_L1_BYTES,
    }
    attn = sharding.Placement(None, None)
    mlp = sharding.Placement(None, None)
    resolved_s_cand = local_analytical.resolve_shape_driven_candidate(
        reg["r_auto__a_dram__m_auto"], identity, attn, mlp
    )
    s_map = local_analytical.resolved_execution_mapping_for(
        resolved_s_cand, shapes, dtypes, hw
    )
    assert s_map.residual is not None and s_map.mlp is not None and s_map.attention is None
    assert s_map.residual.conversion_bytes == 0.0
    assert s_map.residual.required_layout_conversions == 4
    assert s_map.mlp.required_layout_conversions == 2
    bd = local_analytical.estimate_local_cost(
        shapes, dtypes, hw, resolved_s_cand.policy, resolved_execution_mapping=s_map
    )
    assert bd.unresolved_s_roles == ()
    # Active cores drop to 8x1 / 2x4 on MLP S, producing positive S compute/noc penalty
    assert bd.s_compute_seconds_delta + bd.s_noc_seconds_delta > 0.0
    # Verify non-double-counting: explicit required_layout_transitions supersedes role_map overrides
    explicit = local_analytical.required_layout_transitions_for(
        shapes, dtypes, resolved_s_cand.policy, s_map
    )
    assert local_analytical.estimate_local_cost(
        shapes, dtypes, hw, resolved_s_cand.policy, s_map, required_layout_transitions=explicit
    ).dispatch_ops == local_analytical.estimate_local_cost(
        shapes, dtypes, hw, resolved_s_cand.policy,
        local_analytical.ResolvedExecutionMapping(
            residual=local_analytical.ResolvedModuleMapping(
                storage_grid=s_map.residual.storage_grid,
                compute_grid=s_map.residual.compute_grid,
                active_cores=s_map.residual.active_cores,
            ),
            mlp=local_analytical.ResolvedModuleMapping(
                storage_grid=s_map.mlp.storage_grid,
                compute_grid=s_map.mlp.compute_grid,
                active_cores=s_map.mlp.active_cores,
            ),
        ),
        required_layout_transitions=explicit,
    ).dispatch_ops


def test_unified_model_accounts_for_model_axis_and_residual_fusion():
    from models.tt_transformers.tt.auto_shard.cost_model import sharding

    shapes_2d = local_analytical.local_operation_shapes(
        5376, 21504, 32, 16, 128, 62, 1,
        mesh=(2, 2),
        attention=sharding.Placement(0, 1),
        mlp=sharding.Placement(1, 0),
        norm_per_module_residual=True,
    )
    assert shapes_2d.attention_dense_width == 2688
    assert shapes_2d.attention_out_width == 2688
    assert shapes_2d.mlp_dense_width == 2688
    assert shapes_2d.mlp_out_width == 2688

    shapes_fused = local_analytical.local_operation_shapes(
        4096, 14336, 32, 8, 128, 32, 1,
        mesh=(2, 2),
        attention=sharding.Placement(None, 0),
        mlp=sharding.Placement(None, 0),
    )
    assert shapes_fused.residual_fused is True
    assert shapes_fused.stack_fractured is False
    reg = block_execution.registry()
    hw = local_analytical.HardwareResources()
    dtypes = local_analytical.TensorDtypeSpec()
    idd = local_analytical.estimate_local_cost(shapes_fused, dtypes, hw, reg["r_l1__a_dram__m_dram"].policy)
    expected_saved_bytes = 32 * 32 * 2.0 * (2 * 4096 + 7 * 2048)
    assert -idd.dram_act_bytes_delta == pytest.approx(expected_saved_bytes)


def test_resolve_uses_stack_fractured_residual_and_mlp_row_reduce_factor():
    from models.tt_transformers.tt.auto_shard.cost_model import sharding

    reg = block_execution.registry(include_shape_driven=True)
    # Phi-3.5-mini on 1x4 with (None, 1): stack_fractured=True -> res_in = 3072 // 4 = 768
    identity = {
        "dim": 3072, "hidden": 8192, "n_heads": 32, "n_kv_heads": 32, "head_dim": 96,
        "mesh": [1, 4], "worker_grid": [8, 8], "l1_capacity": local_analytical.PREOPEN_L1_BYTES,
    }
    attn = sharding.Placement(None, 1)
    mlp = sharding.Placement(None, 1)
    resolved_r = local_analytical.resolve_shape_driven_candidate(
        reg["r_auto__a_dram__m_dram"], identity, attn, mlp,
    )
    assert math.prod(resolved_r.policy.residual_core_grid) <= 768 // 32
    assert local_analytical.rejection(resolved_r, identity, attn, mlp) is None

    # Qwen2.5-1.5B on 1x4 with intermediate-sharded MLP: row_reduce_factor == 4
    q_id = {
        "dim": 1536, "hidden": 8960, "n_heads": 12, "n_kv_heads": 2, "head_dim": 128,
        "mesh": [1, 4], "worker_grid": [8, 8], "l1_capacity": local_analytical.PREOPEN_L1_BYTES,
    }
    q_attn = sharding.Placement(None, 1)
    q_mlp = sharding.Placement(1, None)
    assert local_analytical._mlp_row_reduce_factor(q_mlp, (1, 4)) == 4
    resolved_m = local_analytical.resolve_shape_driven_candidate(
        reg["r_l1__a_l1__m_auto"], q_id, q_attn, q_mlp,
    )
    assert local_analytical.rejection(resolved_m, q_id, q_attn, q_mlp) is None
    assert 1536 % (4 * math.prod(resolved_m.policy.mlp_core_grid) * 32) == 0


def test_direct_qkv_penalty_not_double_charged_on_s_attention():
    from models.tt_transformers.tt.auto_shard.cost_model import sharding

    hw = local_analytical.HardwareResources()
    dtypes = local_analytical.TensorDtypeSpec()
    shapes = local_analytical.local_operation_shapes(
        1536, 8960, 12, 2, 128, 28, 1, mesh=(1, 1),
    )
    s_direct = block_execution.BlockCandidate(
        "r_dram__a_auto_qkv_l1__m_dram",
        block_execution.ActivationResidency(
            "dram",
            attention="l1",
            attention_layout="width_sharded",
            attention_core_grid="auto",
            attention_qkv_memory="attention",
        ),
    )
    resolved = local_analytical.resolve_shape_driven_candidate(
        s_direct,
        {
            "dim": 1536, "hidden": 8960, "n_heads": 12, "n_kv_heads": 2, "head_dim": 128,
            "mesh": [1, 1], "worker_grid": [8, 8], "l1_capacity": local_analytical.PREOPEN_L1_BYTES,
        },
        sharding.Placement(None, None),
        sharding.Placement(None, None),
    )
    s_map = local_analytical.resolved_execution_mapping_for(resolved, shapes, dtypes, hw)
    bd = local_analytical.estimate_local_cost(
        shapes, dtypes, hw, resolved.policy, resolved_execution_mapping=s_map,
    )
    assert bd.direct_qkv_kernel_seconds_delta == 0.0


def test_residual_s_accounts_local_adds_without_interleaved_dram_reloads():
    """Residual-S adds execute on the shard grid; norms read converted copies."""
    from models.tt_transformers.tt.auto_shard.cost_model import sharding

    shape = local_analytical.local_operation_shapes(
        1536, 8960, 12, 2, 128, 28, 1,
        mesh=(1, 1),
        attention=sharding.Placement(None, None),
        mlp=sharding.Placement(None, None),
    )
    reg = block_execution.registry(include_shape_driven=True)
    identity = {
        "dim": 1536,
        "hidden": 8960,
        "n_heads": 12,
        "n_kv_heads": 2,
        "head_dim": 128,
        "mesh": [1, 1],
        "worker_grid": [8, 8],
        "l1_capacity": local_analytical.PREOPEN_L1_BYTES,
    }
    policy = local_analytical.resolve_shape_driven_candidate(
        reg["r_auto__a_dram__m_dram"], identity,
        sharding.Placement(None, None), sharding.Placement(None, None),
    )
    mapping = local_analytical.resolved_execution_mapping_for(
        policy, shape, local_analytical.TensorDtypeSpec(), local_analytical.HardwareResources(),
    )
    assert mapping.residual is not None
    assert mapping.residual.storage_grid is not None

    actual, _ = local_analytical._evaluate_sequential_layer(
        shape,
        local_analytical.TensorDtypeSpec(),
        local_analytical.HardwareResources(),
        policy.policy,
        resolved_execution_mapping=mapping,
    )

    # Pin a source-level regression value for this exact 1x1 Qwen-shaped local
    # workload. This includes the residual-local add traffic and excludes the
    # old duplicate DRAM residual reads; predictions are not decoder timings.
    assert actual == pytest.approx(0.0003272358381265664, rel=1e-10)
