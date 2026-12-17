"""Host-only checks for opt-in joint mesh and decoder placement."""

from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from models.tt_transformers.tt.auto_shard.cost_model import block_execution, joint_selection as joint, local_analytical
from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh, sharding
from models.tt_transformers.tt.auto_shard.cost_model.workload import AttentionLayer, SequenceWorkload, Workload
from models.tt_transformers.tt.auto_shard.tests.residency.test_block_execution import artificial_profile
from models.tt_transformers.tt.mlp_padding import mlp_padding_cores


def qwen15():
    return mesh.ModelShapes(
        sharding.AttentionShapes(12, 2, 128, 1536, 2048),
        sharding.MLPShapes(1536, 8960),
        28,
        151936,
    )


def qwen7():
    return mesh.ModelShapes(
        sharding.AttentionShapes(28, 4, 128, 3584, 4608),
        sharding.MLPShapes(3584, 18944),
        28,
        152064,
    )


def test_profile_index_loads_only_validated_profiles(tmp_path):
    profile = artificial_profile()
    profile["weight_placements"] = dict(
        attention=dict(intermediate_axis=None, model_axis=None),
        mlp=dict(intermediate_axis=None, model_axis=None),
    )
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    (tmp_path / "index.json").write_text(json.dumps(["profile.json"]))
    loaded = joint.load_validated_profiles(tmp_path / "index.json")
    assert loaded[0][0] == str((tmp_path / "profile.json").resolve())
    assert loaded[0][1]["weight_placements"] == profile["weight_placements"]
    profile["evaluation"] = dict(passed=False)
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="held-out"):
        joint.load_validated_profiles(tmp_path / "index.json")


def workload(dp=1, batch=1, decode=128):
    return Workload(
        (tuple(SequenceWorkload(128, 128, 128) for _ in range(dp * batch)),),
        decode,
        dp,
        (AttentionLayer(),) * 28,
        ((1, 4096), (2, 4096), (4, 4096)),
    )


def local_context(model="Qwen2.5-1.5B"):
    args = SimpleNamespace(
        base_model_name=model, dim=1536, hidden_dim=8960,
        n_heads=12, n_kv_heads=2, head_dim=128, use_qk_fused=True,
        auto_shard_workload=workload(),
    )
    options = dict(
        max_seq_len=4096, page_params=dict(page_block_size=64, page_max_num_blocks_per_dp=64),
        enable_trace=True, use_prefetcher=False, use_hf_rope=False,
    )
    return args, options


def test_analytical_local_candidates_need_no_latency_profile(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    args, options = local_context()
    ranked = joint.rank_complete_plans(
        [mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096,
        host_args=args, options=options,
    )
    local = [item for item in ranked if item.local is not None]
    assert {item.local.name for item in local} == local_analytical.supported_names(
        args.base_model_name, (1, 4),
        sharding.Placement(None, 1), sharding.Placement(1, None),
        include_shape_driven=True,
    )
    assert all(item.profile_path is None for item in local)
    # L1 traffic is charged explicitly; candidate reachability must not imply
    # a predicted win over the all-DRAM baseline.
    assert any(item.local.name == "r_l1__a_l1__m_l1" for item in local)
    assert all(item.predicted_seconds == pytest.approx(item.analytical_seconds + item.local_correction_seconds) for item in local)
    assert all(item.local_cost_terms is not None for item in local)
    assert all(
        item.local_cost_terms["width_shard_seconds"] > 0
        for item in local if any(
            getattr(item.local.policy, f"{role}_layout") == "width_sharded"
            for role in ("residual", "attention", "mlp")
        )
    )


def test_shape_driven_candidates_are_opt_in_and_rankable_without_profile(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context()
    attention = sharding.Placement(None, 1)
    mlp = sharding.Placement(1, None)
    ordinary = local_analytical.candidates(args.base_model_name, (1, 4), attention, mlp)
    assert not {candidate.name for candidate in ordinary} & local_analytical._SHAPE_DRIVEN_NAMES

    monkeypatch.setenv("AUTO_SHARD_INCLUDE_SHAPE_DRIVEN", "1")
    names = {candidate.name for candidate in local_analytical.candidates(
        args.base_model_name, (1, 4), attention, mlp
    )}
    assert local_analytical._SHAPE_DRIVEN_NAMES <= names
    ranked = joint.rank_complete_plans(
        [mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096,
        host_args=args, options=options,
    )
    auto = [item for item in ranked if item.local and item.local.name == "r_auto__a_auto__m_auto"]
    assert auto and all(item.profile_path is None for item in auto)
    assert all(item.predicted_seconds == pytest.approx(item.analytical_seconds + item.local_correction_seconds) for item in auto)


def test_joint_opt_in_exposes_shape_driven_candidates_without_second_flag(monkeypatch):
    """Joint selection owns its capability opt-in; legacy selection stays unchanged."""
    monkeypatch.delenv("AUTO_SHARD_INCLUDE_SHAPE_DRIVEN", raising=False)
    monkeypatch.setenv("AUTO_SHARD_JOINT_SELECTION", "1")
    names = {
        candidate.name
        for candidate in local_analytical.candidates(
            "Qwen2.5-1.5B", (1, 4),
            sharding.Placement(None, 1), sharding.Placement(1, None),
        )
    }
    assert local_analytical._SHAPE_DRIVEN_NAMES <= names


def test_shape_driven_registry_contains_all_basic_residency_roles():
    expected = {
        "r_dram__a_dram__m_auto", "r_dram__a_auto__m_dram", "r_dram__a_auto__m_auto",
        "r_auto__a_dram__m_dram", "r_auto__a_dram__m_auto", "r_auto__a_auto__m_dram",
        "r_auto__a_auto__m_auto",
    }
    registry = block_execution.registry(include_shape_driven=True)
    assert expected <= registry.keys()
    for name in expected:
        policy = registry[name].policy
        assert all(getattr(policy, role) in ("dram", "l1") for role in ("residual", "attention", "mlp"))


def test_shape_driven_registry_exposes_independent_three_way_roles():
    categories = ("dram", "l1", "auto")
    expected = {
        f"r_{residual}__a_{attention}__m_{mlp}"
        for residual in categories
        for attention in categories
        for mlp in categories
    }
    registry = block_execution.registry(include_shape_driven=True)
    assert expected <= registry.keys()
    assert len(expected) == 27
    # ``auto`` is the only category that requests a core-sharded local layout;
    # ordinary L1 remains interleaved and DRAM remains the fallback path.
    for name in expected:
        policy = registry[name].policy
        for token, role in ((name.split("__")[0][2:], "residual"),
                            (name.split("__")[1][2:], "attention"),
                            (name.split("__")[2][2:], "mlp")):
            if token == "auto":
                assert getattr(policy, f"{role}_layout") == "width_sharded"
                assert getattr(policy, f"{role}_core_grid") == "auto"
            else:
                assert getattr(policy, f"{role}_layout") == "interleaved"
                assert getattr(policy, f"{role}_core_grid") is None


def test_shape_driven_selector_keeps_all_nonbaseline_roles():
    names = local_analytical.supported_names(
        "Qwen2.5-1.5B", (1, 4),
        sharding.Placement(None, 1), sharding.Placement(1, None),
        include_shape_driven=True,
    )
    # The 26 non-baseline role tuples plus the separately gated direct-QKV
    # alternative are present in this historical Qwen scope.
    assert len(names) == 27
    assert "r_l1__a_l1__m_l1" in names
    assert "r_l1__a_dram__m_auto" in names
    assert "r_dram__a_dram__m_dram" not in names  # analytical baseline plan


@pytest.mark.parametrize("mesh_shape", ((1, 2), (2, 2), (1, 4)))
def test_qwen15_joint_plan_space_keeps_all_local_roles_on_each_mesh(mesh_shape, monkeypatch):
    """Joint ranking must retain the 26 non-baseline local tuples on each TP4/TP2 mesh."""
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    monkeypatch.setenv("AUTO_SHARD_JOINT_SELECTION", "1")
    args, options = local_context()
    ranked = joint.rank_complete_plans(
        [mesh.PLANS[mesh_shape]], qwen15(), workload(), 4096,
        host_args=args, options=options,
    )
    local_names = {item.local.name for item in ranked if item.local is not None}
    expected = {
        f"r_{residual}__a_{attention}__m_{mlp}"
        for residual in ("dram", "l1", "auto")
        for attention in ("dram", "l1", "auto")
        for mlp in ("dram", "l1", "auto")
    }
    expected.remove("r_dram__a_dram__m_dram")
    assert expected <= local_names
    # The complete-plan ranker also preserves more than one legal weight pair
    # where that mesh/model geometry permits it; local candidates are not
    # collapsed into a single preselected cross-chip placement.
    assert len(ranked) >= len(expected)


@pytest.mark.parametrize(
    "mesh_shape, expected_weight_pairs",
    [((1, 1), 1), ((1, 2), 4), ((2, 2), 18), ((1, 4), 2)],
)
def test_qwen15_joint_plan_space_keeps_all_legal_weight_pairs(mesh_shape, expected_weight_pairs, monkeypatch):
    """Local placement must not collapse legal TP weight pairs into one profile pair."""
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context()
    ranked = joint.rank_complete_plans(
        [mesh.PLANS[mesh_shape]], qwen15(), workload(), 4096,
        host_args=args, options=options,
    )
    pairs = {
        (
            item.attention.intermediate_axis, item.attention.model_axis,
            item.mlp.intermediate_axis, item.mlp.model_axis,
        )
        for item in ranked
    }
    local_pairs = {
        (
            item.attention.intermediate_axis, item.attention.model_axis,
            item.mlp.intermediate_axis, item.mlp.model_axis,
        )
        for item in ranked if item.local is not None
    }
    assert len(pairs) == expected_weight_pairs
    assert local_pairs == pairs


def test_profile_free_joint_candidates_are_not_limited_to_admitted_weight_pair():
    """Joint structural candidates remain executable for a new legal weight pair."""
    assert "r_l1__a_dram__m_l1" in local_analytical._INTERLEAVED_NON_DRAM
    assert "r_l1__a_dram__m_l1" not in local_analytical.supported_names(
        "Qwen2.5-1.5B", (1, 2), sharding.Placement(1, None), sharding.Placement(1, None)
    )
    assert local_analytical._SHAPE_DRIVEN_NAMES


def test_execution_geometry_is_retained_for_cost_ranking():
    candidate = block_execution.registry(include_shape_driven=True)["r_dram__a_l1__m_dram"]
    geometry = local_analytical.execution_geometry(candidate)
    assert geometry["attention_layout"] == "interleaved"
    assert geometry["attention_qkv_memory"] == "dram"
    assert geometry["mlp_gate_block_w"] == 1
    assert "residual_core_grid" in geometry


def test_joint_s_cost_resolves_shape_plan_and_accounts_for_interleaved_l1():
    args, _ = local_context()
    mesh_shape = (1, 4)
    attention = sharding.Placement(None, 1)
    mlp = sharding.Placement(1, None)
    identity = local_analytical.preopen_identity(args, mesh_shape, args.hidden_dim)
    s_candidate = block_execution.registry(include_shape_driven=True)["r_auto__a_auto__m_auto"]
    resolved = local_analytical.resolve_shape_driven_candidate(s_candidate, identity, attention, mlp)
    geometry = local_analytical.execution_geometry(resolved)
    assert all(geometry[f"{role}_core_grid"] != "auto" for role in ("residual", "attention", "mlp"))
    s_terms = local_analytical.estimate_cost_terms(
        resolved, args.dim, 28, 127, qkv_size=2048,
        attention=attention, mlp=mlp, mesh=mesh_shape, identity=identity,
    )
    assert s_terms.width_shard_seconds > 0
    assert s_terms.width_shard_reference_seconds > 0
    assert s_terms.local_l1_bytes == 0  # S movement is included in its grid costs.

    interleaved = block_execution.registry(include_shape_driven=True)["r_l1__a_l1__m_l1"]
    i_terms = local_analytical.estimate_cost_terms(
        interleaved, args.dim, 28, 127, qkv_size=2048,
        attention=attention, mlp=mlp, mesh=mesh_shape, identity=identity,
    )
    assert i_terms.width_shard_seconds == 0
    assert i_terms.local_l1_bytes > 0
    assert i_terms.local_transfer_seconds > 0


def test_shape_driven_qkv_registry_requires_quality_opt_in(monkeypatch):
    name = "r_dram__a_auto_qkv_l1__m_dram"
    monkeypatch.delenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", raising=False)
    assert name not in block_execution.registry(include_shape_driven=True)
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    assert name in block_execution.registry(include_shape_driven=True)


def test_shape_driven_candidates_are_model_agnostic_after_opt_in():
    """Auto plans are structural candidates, not a model-specific allowlist."""
    attention = sharding.Placement(None, 1)
    mlp = sharding.Placement(1, None)
    names = local_analytical.supported_names(
        "Gemma-3-27B", (1, 4), attention, mlp, include_shape_driven=True
    )
    assert local_analytical._SHAPE_DRIVEN_NAMES <= names
    assert not local_analytical.supported_names("Gemma-3-27B", (1, 4), attention, mlp)


@pytest.mark.parametrize(
    "model_name,mesh_shape,attention,mlp",
    [
        ("Llama-3.1-8B", (1, 1), sharding.Placement(None, None), sharding.Placement(None, None)),
        ("Llama-3.2-1B", (1, 4), sharding.Placement(None, 1), sharding.Placement(1, None)),
        ("Qwen2.5-7B", (2, 2), sharding.Placement(1, None), sharding.Placement(1, None)),
        ("Phi-3.5-mini-instruct", (1, 4), sharding.Placement(None, 1), sharding.Placement(1, None)),
        ("Gemma-3-27B", (2, 2), sharding.Placement(1, None), sharding.Placement(1, None)),
    ],
)
def test_shape_driven_candidates_cover_paper_models_and_meshes(model_name, mesh_shape, attention, mlp):
    """Structural candidates must not depend on a model or mesh allow-list."""
    names = local_analytical.supported_names(
        model_name,
        mesh_shape,
        attention,
        mlp,
        include_shape_driven=True,
    )
    assert local_analytical._SHAPE_DRIVEN_NAMES <= names


def test_gemma_paper_2x2_exposes_interleaved_residency_candidates():
    attention = sharding.Placement(0, 1)
    mlp = sharding.Placement(1, 0)
    names = local_analytical.supported_names(
        "Gemma-3-27B", (2, 2), attention, mlp, include_shape_driven=True
    )
    assert local_analytical._INTERLEAVED_NON_DRAM <= names
    assert not local_analytical.supported_names("Gemma-3-27B", (2, 2), attention, mlp)


def test_gemma_paper_1x4_exposes_all_basic_residency_candidates():
    names = local_analytical.supported_names(
        "google/gemma-3-27b-it",
        (1, 4),
        sharding.Placement(1, None),
        sharding.Placement(1, None),
    )
    assert names == {
        "r_dram__a_dram__m_dram", "r_dram__a_dram__m_l1",
        "r_dram__a_l1__m_dram", "r_dram__a_l1__m_l1",
        "r_l1__a_dram__m_dram", "r_l1__a_dram__m_l1",
        "r_l1__a_l1__m_dram", "r_l1__a_l1__m_l1",
    }


@pytest.mark.parametrize(
    "checkpoint_name",
    [
        "meta-llama/Llama-3.1-8B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "microsoft/Phi-3.5-mini-instruct",
        "google/gemma-3-27b-it",
    ],
)
def test_local_scope_normalizes_huggingface_family_names(checkpoint_name):
    """Repository/revision suffixes must not hide an implemented family."""
    assert block_execution.supports_local_placement_model(checkpoint_name)


def test_profile_family_names_normalize_huggingface_aliases():
    assert local_analytical.canonical_model_name("Qwen/Qwen2.5-7B-Instruct") == "Qwen2.5-7B"
    assert local_analytical.canonical_model_name("meta-llama/Llama-3.1-8B-Instruct") == "Llama-3.1-8B"
    assert local_analytical.canonical_model_name("google/gemma-3-27b-it") == "Gemma-3-27B"
    names = local_analytical.supported_names(
        "Qwen/Qwen2.5-7B-Instruct", (1, 4),
        sharding.Placement(1, None), sharding.Placement(1, None),
    )
    assert "r_dram__a_dram__m_l1" in names
    assert mlp_padding_cores("Qwen/Qwen2.5-7B-Instruct") == mlp_padding_cores("Qwen2.5-7B")


def test_matching_profile_accepts_repository_alias_for_canonical_family(monkeypatch):
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context("Qwen/Qwen2.5-7B-Instruct")
    current_workload = workload()
    mesh_plan = mesh.PLANS[(1, 4)]
    monkeypatch.setattr(
        joint,
        "_preopen_identity",
        lambda *unused: {"model": "Qwen/Qwen2.5-7B-Instruct"},
    )
    profile = {
        "identity": {"model": "Qwen2.5-7B"},
        "weight_placements": {},
        "history_bounds": [129, 2200],
    }
    assert joint.matching_profile(profile, args, options, current_workload, mesh_plan)


def test_nonfused_scope_is_limited_to_gemma_family():
    assert block_execution.supports_nonfused_local_attention("google/gemma-3-27b-it")
    assert not block_execution.supports_nonfused_local_attention("Qwen/Qwen2.5-7B-Instruct")


def test_direct_l1_qkv_is_structural_and_quality_opt_in(monkeypatch):
    attention = sharding.Placement(None, 1)
    mlp = sharding.Placement(1, None)
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    names = local_analytical.supported_names(
        "Gemma-3-27B", (1, 4), attention, mlp, include_shape_driven=True
    )
    assert local_analytical._DIRECT_QKV_NAMES <= names
    monkeypatch.delenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY")
    names = local_analytical.supported_names(
        "Gemma-3-27B", (1, 4), attention, mlp, include_shape_driven=True
    )
    assert not local_analytical._DIRECT_QKV_NAMES & names


def test_analytical_local_scope_and_numerical_pair_are_separate_from_cost(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context()
    rank = lambda: joint.rank_complete_plans(
        [mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096,
        host_args=args, options=options,
    )
    assert any(item.local for item in rank())
    options["enable_trace"] = False
    assert all(item.local is None for item in rank())
    options["enable_trace"] = True
    args.base_model_name = "Unknown-1B"
    assert all(item.local is None for item in rank())
    assert not local_analytical.supported_names(
        "Qwen2.5-1.5B", (1, 2), sharding.Placement(None, 1), sharding.Placement(1, None)
    )
    assert "r_dram__a_l1_qkv_l1__m_dram" in local_analytical.supported_names(
        "Qwen2.5-1.5B", (2, 2), sharding.Placement(0, None), sharding.Placement(0, None)
    )


def test_matching_profile_refines_only_its_measured_candidate(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context()
    plain = joint.rank_complete_plans(
        [mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096,
        host_args=args, options=options,
    )
    pair = next(item for item in plain if item.local and item.local.name == "r_dram__a_l1__m_dram")
    profile = profile_for(pair)
    monkeypatch.setattr(joint, "matching_profile", lambda *unused: True)
    ranked = joint.rank_complete_plans(
        [mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096,
        (("measured.json", profile),), args, options,
    )
    measured = [item for item in ranked if item.local and item.local.name == "r_dram__a_l1__m_dram"]
    profiled = [item for item in measured if item.profile_path == "measured.json"]
    assert len(profiled) == 1
    # The same local policy on a different weight pair remains profile-free
    # and uses the analytical correction.
    assert any(item.profile_path is None for item in measured)
    assert any(item.local and item.local.name == "r_l1__a_l1__m_l1" and item.profile_path is None for item in ranked)


def test_new_family_attention_core_geometry_and_runtime_policy(monkeypatch):
    attention = sharding.Placement(1, None)
    mlp = sharding.Placement(1, None)
    names = local_analytical.supported_names("Qwen3-8B", (1, 4), attention, mlp)
    assert names == {
        "r_dram__a_l1__m_dram", "r_dram__a_wo_w4__m_dram", "r_dram__a_wo_w8__m_dram"
    }
    args = SimpleNamespace(
        base_model_name="Qwen3-8B", dim=4096, hidden_dim=14336,
        n_heads=32, n_kv_heads=8, head_dim=128, auto_shard_workload=workload(),
    )
    identity = local_analytical.preopen_identity(args, (1, 4), args.hidden_dim)
    for candidate in local_analytical.candidates(args.base_model_name, (1, 4), attention, mlp):
        assert local_analytical.rejection(candidate, identity, attention, mlp) is None
    candidate = block_execution.registry()["r_dram__a_wo_w4__m_dram"]
    plan = SimpleNamespace(
        mesh=SimpleNamespace(max_split=1), attention=attention, mlp=mlp, local=candidate,
    )
    runtime = dict(identity, arch="wormhole_b0", batch=1, max_seq_len=4096,
                   page_size=64, pages=64, host_sampling=True, trace=True,
                   backend="reference", use_hf_rope=False, use_qk_fused=True)
    local_analytical.validate_pinned(args, SimpleNamespace(shape=(1, 4)), plan, runtime)
    # The default AUTO-mesh joint path does not need an environment flag; a
    # complete plan carries the shape-driven capability through validation.
    shape_candidate = local_analytical.resolve_shape_driven_candidate(
        block_execution.registry(include_shape_driven=True)["r_dram__a_auto__m_dram"],
        identity, attention, mlp,
    )
    shape_plan = SimpleNamespace(
        mesh=SimpleNamespace(max_split=1), attention=attention, mlp=mlp, local=shape_candidate,
    )
    args.auto_shard_joint_plan = shape_plan
    local_analytical.validate_pinned(args, SimpleNamespace(shape=(1, 4)), shape_plan, runtime)
    with pytest.raises(ValueError, match="scope"):
        local_analytical.validate_pinned(args, SimpleNamespace(shape=(1, 4)), plan,
                                         dict(runtime, host_sampling=False))


@pytest.mark.parametrize("model_name", ["Qwen3-8B", "Mistral-7B-Instruct-v0.3"])
def test_joint_shape_driven_candidates_are_reachable_for_new_families(monkeypatch, model_name):
    """The complete selector must retain shape-driven choices, not just expose them in a registry."""
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context(model_name)
    args.dim = 4096
    args.hidden_dim = 14336
    args.n_heads = 32
    args.n_kv_heads = 8
    args.head_dim = 128
    shapes = mesh.ModelShapes(
        sharding.AttentionShapes(32, 8, 128, 4096, 6144),
        sharding.MLPShapes(4096, 14336),
        32,
        152064,
    )
    ranked = joint.rank_complete_plans(
        [mesh.PLANS[(1, 4)]], shapes, workload(), 4096,
        host_args=args, options=options,
    )
    names = {item.local.name for item in ranked if item.local is not None}
    assert local_analytical._SHAPE_DRIVEN_NAMES <= names


@pytest.mark.parametrize(
    "model_name,dim,hidden,n_heads,n_kv_heads,head_dim,layers,expected",
    [
        (
            "Llama-3.2-1B", 2048, 8192, 32, 8, 64, 16,
            {
                "r_dram__a_dram__m_l1",
                "r_dram__a_l1__m_dram",
                    "r_dram__a_l1__m_l1",
                "r_l1__a_dram__m_dram",
                "r_l1__a_dram__m_l1",
                    "r_l1__a_l1__m_dram",
                "r_l1__a_l1__m_l1",
            },
        ),
        (
            "Llama-3.1-8B", 4096, 14336, 32, 8, 128, 32,
            {
                    "r_dram__a_l1__m_dram",
                    "r_dram__a_l1__m_l1",
                "r_l1__a_dram__m_dram",
                "r_l1__a_dram__m_l1",
                    "r_l1__a_l1__m_dram",
                "r_l1__a_l1__m_l1",
            },
        ),
    ],
)
def test_llama_local_candidates_match_2x2_hardware_admission(
    monkeypatch, model_name, dim, hidden, n_heads, n_kv_heads, head_dim, layers, expected
):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context(model_name)
    args.dim = dim
    args.hidden_dim = hidden
    args.n_heads = n_heads
    args.n_kv_heads = n_kv_heads
    args.head_dim = head_dim
    shapes = mesh.ModelShapes(
        sharding.AttentionShapes(n_heads, n_kv_heads, head_dim, dim,
                                 (n_heads + 2 * n_kv_heads) * head_dim),
        sharding.MLPShapes(dim, hidden),
        layers,
        128256,
    )
    attention = sharding.Placement(1, None)
    mlp = sharding.Placement(1, None)

    assert local_analytical.supported_names(model_name, (2, 2), attention, mlp) == expected
    assert local_analytical.supported_names(model_name, (1, 4), attention, mlp)
    assert not local_analytical.supported_names(
        model_name, (2, 2), sharding.Placement(0, None), mlp
    )

    ranked = joint.rank_complete_plans(
        [mesh.PLANS[(2, 2)]], shapes, workload(), 4096,
        host_args=args, options=options,
    )
    selected_candidates = {item.local.name for item in ranked if item.local is not None}
    # Shape-driven mode now exposes every non-baseline interleaved tuple too,
    # even when an older hardware-admission allow-list omitted one of them.
    assert selected_candidates == (
        expected | local_analytical._SHAPE_DRIVEN_NAMES | local_analytical._INTERLEAVED_NON_DRAM
    )


def test_uncalibrated_dram_stays_eligible_on_every_feasible_mesh(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    plans = [mesh.PLANS[shape] for shape in ((1, 1), (1, 2), (2, 2), (1, 4))]
    ranked = joint.rank_complete_plans(plans, qwen15(), workload(), 4096)
    assert {item.mesh.shape for item in ranked} == set(mesh.PLANS)
    assert all(
        item.local is None and item.profile_path is None and item.local_correction_seconds == 0 for item in ranked
    )
    assert all(item.predicted_seconds == item.analytical_seconds for item in ranked)


def test_dram_fallback_includes_tp_dp_candidates_without_local_profile(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("AUTO_DP", "1")
    plans = list(mesh.global_batch_candidates(4))
    ranked = joint.rank_complete_plans(plans, qwen15(), lambda dp: workload(dp, 4 // dp), 4096)
    assert {(item.mesh.shape, item.mesh.max_split) for item in ranked} >= {
        ((1, 4), 1),
        ((2, 2), 1),
        ((1, 2), 2),
        ((1, 1), 4),
    }
    assert all(item.local is None for item in ranked)


@pytest.mark.parametrize("shape,dp", [((1, 4), 1), ((1, 2), 2)])
def test_analytical_pair_matches_existing_context_mesh_cost(monkeypatch, shape, dp):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("AUTO_DP", "1" if dp > 1 else "0")
    case = workload(dp=dp)
    plan = next(p for p in mesh.global_batch_candidates(dp) if p.shape == shape and p.max_split == dp)
    model = mesh._candidate_model(qwen15(), case, shape)
    memory = mesh.default_memory_params(model, 1, 4096)
    expected, placements = mesh.mesh_cost(
        shape, model, memory_params=memory, batch_size=1, normalize_by_dp=False, workload=case, plan=plan
    )
    ranked = joint.rank_complete_plans([plan], qwen15(), case, 4096)
    same_pair = next(item for item in ranked if item.attention == placements["attn"] and item.mlp == placements["mlp"])
    assert same_pair.analytical_seconds == pytest.approx(expected)


def test_max_tp_keeps_main_branch_1x4_preference(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "max_tp")
    ranked = joint.rank_complete_plans([mesh.PLANS[(2, 2)], mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096)
    assert ranked[0].mesh.shape == (1, 4)


def test_joint_pair_filter_rejects_dram_over_budget(monkeypatch):
    monkeypatch.setattr(joint, "dram_budget", lambda memory: 1)
    with pytest.raises(ValueError, match="No legal complete execution plan"):
        joint.rank_complete_plans([mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096)


def profile_for(pair, candidate="r_dram__a_l1__m_dram"):
    return dict(
        identity=dict(n_kv_heads=2, head_dim=128, dim=1536, hidden=8960, worker_grid=[8, 8], l1_capacity=1465568),
        weight_placements=dict(attention=asdict(pair.attention), mlp=asdict(pair.mlp)),
        coefficients={
            "r_dram__a_dram__m_dram": dict(intercept_ms=2, ms_per_mb=0),
            candidate: dict(intercept_ms=1, ms_per_mb=0),
        },
        experimental_candidates="a_l1w2" in candidate,
    )


def test_local_delta_is_added_once_only_to_its_measured_weight_pair(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "memory_first")
    plan = mesh.PLANS[(1, 4)]
    baseline = joint.rank_complete_plans([plan], qwen15(), workload(), 4096)[0]
    monkeypatch.setattr(joint, "legal_correct_placements", lambda *a, **kw: [baseline.attention])
    monkeypatch.setattr(joint, "legal_mlp_placements", lambda *a, **kw: [baseline.mlp])
    monkeypatch.setattr(joint, "matching_profile", lambda *a: True)
    profile = profile_for(baseline)
    ranked = joint.rank_complete_plans([plan], qwen15(), workload(), 4096, (("synthetic.json", profile),), object(), {})
    selected = ranked[0]
    assert selected.local.name == "r_dram__a_l1__m_dram"
    assert selected.profile_path == "synthetic.json"
    assert selected.local_correction_seconds == pytest.approx(-0.127)
    assert selected.predicted_seconds == pytest.approx(selected.analytical_seconds - 0.127)
    assert ranked[1].local is None and ranked[1].local_correction_seconds == 0

    profile["coefficients"]["r_dram__a_l1__m_dram"]["intercept_ms"] = 3
    slower = joint.rank_complete_plans([plan], qwen15(), workload(), 4096, (("synthetic.json", profile),), object(), {})
    assert slower[0].local is None

    profile["weight_placements"]["attention"]["model_axis"] = 0
    no_match = joint.rank_complete_plans(
        [plan], qwen15(), workload(), 4096, (("synthetic.json", profile),), object(), {}
    )
    assert all(item.local is None for item in no_match)


def test_joint_direct_l1_qkv_is_profile_free_and_keeps_dram_fallback(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "memory_first")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    plan = mesh.PLANS[(1, 4)]
    baseline = joint.rank_complete_plans([plan], qwen15(), workload(), 4096)[0]
    monkeypatch.setattr(joint, "legal_correct_placements", lambda *a, **kw: [baseline.attention])
    monkeypatch.setattr(joint, "legal_mlp_placements", lambda *a, **kw: [baseline.mlp])
    name = "r_dram__a_l1_qkv_l1__m_dram"
    # The candidate is excluded by default; experimental opt-in makes it
    # profile-free while retaining the analytical DRAM fallback.
    monkeypatch.delenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", raising=False)
    ordinary = joint.rank_complete_plans(
        [plan], qwen15(), workload(), 4096, host_args=local_context()[0], options=local_context()[1]
    )
    assert not any(item.local and item.local.name == name for item in ordinary)
    auto_qkv = "r_dram__a_auto_qkv_l1__m_dram"
    assert not any(item.local and item.local.name == auto_qkv for item in ordinary)
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    profile_free = joint.rank_complete_plans(
        [plan], qwen15(), workload(), 4096, host_args=local_context()[0], options=local_context()[1]
    )
    assert any(item.local and item.local.name == name and item.profile_path is None for item in profile_free)
    assert any(item.local and item.local.name == auto_qkv and item.profile_path is None for item in profile_free)
    assert any(item.local is None for item in profile_free)

    monkeypatch.setattr(joint, "matching_profile", lambda *a: True)
    profile = profile_for(baseline, name)
    profile["quality_tolerant_candidates"] = [name]
    profile["identity"]["n_heads"] = 12
    ranked = joint.rank_complete_plans([plan], qwen15(), workload(), 4096, (("matched.json", profile),), object(), {})
    assert ranked[0].local.name == name
    assert ranked[0].profile_path == "matched.json"
    assert ranked[0].local_correction_seconds == pytest.approx(-0.127)
    profile["identity"]["l1_capacity"] = 100000
    rejected = joint.rank_complete_plans([plan], qwen15(), workload(), 4096, (("matched.json", profile),), object(), {})
    assert all(item.local is None for item in rejected)


def test_direct_l1_qkv_candidate_follows_mesh_and_weight_geometry(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    args, options = local_context()
    direct_name = "r_dram__a_l1_qkv_l1__m_dram"

    for shape, plan in mesh.PLANS.items():
        ranked = joint.rank_complete_plans(
            [plan], qwen15(), workload(), 4096, host_args=args, options=options
        )
        direct = [item for item in ranked if item.local and item.local.name == direct_name]
        # The quality opt-in exposes this structural candidate on every mesh
        # with legal placement pairs; it is not restricted to historically
        # measured topologies.  Hardware validation remains a separate gate.
        assert direct, f"expected structural direct-L1 QKV candidate on mesh {shape}"
        assert all(item.profile_path is None for item in direct)


def test_qwen7_profile_free_direct_l1_qkv_requires_opt_in(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args, options = local_context("Qwen2.5-7B")
    args.dim, args.hidden_dim = 3584, 18944
    args.n_heads, args.n_kv_heads, args.head_dim = 28, 4, 128
    name = "r_dram__a_l1_qkv_l1__m_dram"
    plan = mesh.PLANS[(1, 4)]
    monkeypatch.delenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", raising=False)
    ordinary = joint.rank_complete_plans(
        [plan], qwen7(), workload(), 4096, host_args=args, options=options
    )
    assert not any(item.local and item.local.name == name for item in ordinary)
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    opted_in = joint.rank_complete_plans(
        [plan], qwen7(), workload(), 4096, host_args=args, options=options
    )
    direct = [item for item in opted_in if item.local and item.local.name == name]
    assert direct and all(item.profile_path is None for item in direct)

def test_distinct_weight_pair_profiles_can_share_a_mesh(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    plan = mesh.PLANS[(1, 4)]
    baseline = joint.rank_complete_plans([plan], qwen15(), workload(), 4096)
    first = baseline[0]
    second = next(item for item in baseline if (item.attention, item.mlp) != (first.attention, first.mlp))
    profiles = (("first.json", profile_for(first)), ("second.json", profile_for(second)))
    monkeypatch.setattr(joint, "matching_profile", lambda *a: True)
    ranked = joint.rank_complete_plans([plan], qwen15(), workload(), 4096, profiles, object(), {})
    assert {item.profile_path for item in ranked if item.local is not None} == {"first.json", "second.json"}
    with pytest.raises(ValueError, match="weight pair"):
        joint.rank_complete_plans([plan], qwen15(), workload(), 4096, profiles + (profiles[0],), object(), {})


def test_analytical_objective_can_change_mesh_ranking_with_matched_local_latency(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    plans = [mesh.PLANS[(1, 4)], mesh.PLANS[(2, 2)]]
    plain = joint.rank_complete_plans(plans, qwen15(), workload(), 4096)
    winner = plain[0]
    loser = next(item for item in plain if item.mesh.shape != winner.mesh.shape)
    profile = profile_for(loser)
    target = winner.predicted_seconds * 0.8
    profile["coefficients"]["r_dram__a_dram__m_dram"]["intercept_ms"] = (
        1 + (loser.predicted_seconds - target) * 1000 / 127
    )
    monkeypatch.setattr(joint, "matching_profile", lambda p, h, o, w, plan: plan.shape == loser.mesh.shape)
    selected = joint.rank_complete_plans(plans, qwen15(), workload(), 4096, (("loser.json", profile),), object(), {})[0]
    assert selected.mesh.shape == loser.mesh.shape
    assert selected.local is not None
    assert selected.profile_path == "loser.json"


def test_experimental_attention_requires_separate_opt_in(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "memory_first")
    plan = mesh.PLANS[(1, 4)]
    baseline = joint.rank_complete_plans([plan], qwen15(), workload(), 4096)[0]
    monkeypatch.setattr(joint, "legal_correct_placements", lambda *a, **kw: [baseline.attention])
    monkeypatch.setattr(joint, "legal_mlp_placements", lambda *a, **kw: [baseline.mlp])
    monkeypatch.setattr(joint, "matching_profile", lambda *a: True)
    profile = profile_for(baseline, "r_dram__a_l1w2__m_dram")
    args = ([plan], qwen15(), workload(), 4096, (("synthetic.json", profile),), object(), {})
    monkeypatch.delenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", raising=False)
    assert all(item.local is None for item in joint.rank_complete_plans(*args))
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    assert joint.rank_complete_plans(*args)[0].local.name == "r_dram__a_l1w2__m_dram"


def test_one_profile_does_not_remove_uncalibrated_meshes(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "memory_first")
    plans = [mesh.PLANS[shape] for shape in ((1, 1), (1, 2), (2, 2), (1, 4))]
    baseline = joint.rank_complete_plans([mesh.PLANS[(1, 4)]], qwen15(), workload(), 4096)[0]
    profile = profile_for(baseline)
    monkeypatch.setattr(joint, "matching_profile", lambda p, h, o, w, plan: plan.shape == (1, 4))
    ranked = joint.rank_complete_plans(plans, qwen15(), workload(), 4096, (("one-mesh.json", profile),), object(), {})
    assert {item.mesh.shape for item in ranked if item.local is None} == set(mesh.PLANS)
    assert ranked[0].mesh.shape == (1, 1)
    assert all(item.local is None for item in ranked if item.mesh.shape != (1, 4))


def test_joint_rank_can_compare_fixed_mesh_topologies_with_matching_profiles(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "memory_first")
    plans = [mesh.PLANS[(1, 4)], mesh.PLANS[(2, 2)]]
    first = joint.rank_complete_plans([plans[0]], qwen15(), workload(), 4096)[0]
    second = joint.rank_complete_plans([plans[1]], qwen15(), workload(), 4096)[0]
    p1 = profile_for(first)
    p2 = profile_for(second)
    p1["coefficients"]["r_dram__a_dram__m_dram"]["intercept_ms"] = 40
    p1["coefficients"]["r_dram__a_l1__m_dram"]["intercept_ms"] = 20
    p2["coefficients"]["r_dram__a_dram__m_dram"]["intercept_ms"] = 20
    p2["coefficients"]["r_dram__a_l1__m_dram"]["intercept_ms"] = 21
    monkeypatch.setattr(
        joint,
        "matching_profile",
        lambda p, h, o, w, plan: (p is p1 and plan.shape == (1, 4)) or (p is p2 and plan.shape == (2, 2)),
    )
    ranked = joint.rank_complete_plans(
        plans, qwen15(), workload(), 4096, (("1x4.json", p1), ("2x2.json", p2)), object(), {}
    )
    assert ranked[0].mesh.shape == (1, 4)
    assert {item.mesh.shape for item in ranked if item.local is not None} == {(1, 4), (2, 2)}
    assert all(item.profile_path is None for item in ranked if item.local is None)


def test_profile_matching_checks_static_identity_and_current_scope(monkeypatch):
    monkeypatch.setattr(joint, "_local_scope", lambda *a: True)
    monkeypatch.setattr(
        joint, "_preopen_identity", lambda *a: {"mesh": list(a[-1].shape), "execution_sources": {"source": "new"}}
    )
    profile = dict(
        identity=dict(mesh=[1, 4], execution_sources={"source": "new"}),
        weight_placements={},
        history_bounds=[128, 4096],
    )
    assert joint.matching_profile(profile, object(), {}, workload(), mesh.PLANS[(1, 4)])
    assert not joint.matching_profile(profile, object(), {}, workload(), mesh.PLANS[(2, 2)])
    profile["identity"]["execution_sources"] = {"source": "old"}
    assert not joint.matching_profile(profile, object(), {}, workload(), mesh.PLANS[(1, 4)])
    profile["identity"]["execution_sources"] = {"source": "new"}
    profile["history_bounds"] = [500, 1000]
    assert not joint.matching_profile(profile, object(), {}, workload(), mesh.PLANS[(1, 4)])
    profile["history_bounds"] = [128, 4096]
    monkeypatch.setattr(joint, "_local_scope", lambda *a: False)
    assert not joint.matching_profile(profile, object(), {}, workload(), mesh.PLANS[(1, 4)])


def test_existing_local_scope_guards_batch_trace_host_sampling_and_page_shape(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "memory_first")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args = type("Args", (), dict(base_model_name="Qwen2.5-1.5B", use_qk_fused=True))()
    options = dict(
        max_seq_len=4096,
        page_params=dict(page_block_size=64, page_max_num_blocks_per_dp=64),
        enable_trace=True,
        use_prefetcher=False,
        use_hf_rope=False,
    )
    plan = mesh.PLANS[(1, 4)]
    assert joint._local_scope(args, options, workload(), plan)
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    assert joint._local_scope(args, options, workload(), plan)
    assert joint._local_scope(args, options, workload(batch=2), plan)
    assert not joint._local_scope(args, options, workload(dp=2), plan)
    assert not joint._local_scope(args, dict(options, enable_trace=False), workload(), plan)
    assert not joint._local_scope(
        args, dict(options, page_params=dict(page_block_size=32, page_max_num_blocks_per_dp=64)), workload(), plan
    )
    short_options = dict(options, max_seq_len=1024, page_params=dict(page_block_size=64, page_max_num_blocks_per_dp=16))
    assert joint._local_scope(args, short_options, workload(), plan)
    assert joint._local_scope(args, dict(short_options), workload(decode=200), plan)
    monkeypatch.delenv("FORCE_HOST_SAMPLING")
    assert not joint._local_scope(args, options, workload(), plan)
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    monkeypatch.setenv("PAD_MLP_CORES", "16")
    assert not joint._local_scope(args, options, workload(), plan)


def test_runtime_profile_scope_accepts_latency_objective_without_widening_batch(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("AUTO_SHARD_OPTIMIZED", "0")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args = SimpleNamespace(
        max_batch_size=1,
        base_model_name="Qwen2.5-1.5B",
        max_seq_len=4096,
        _enable_program_trace=True,
        prefetcher=None,
        use_hf_rope=False,
        use_qk_fused=True,
        auto_shard_workload=workload(),
        n_layers=28,
    )
    page = SimpleNamespace(block_size=64, max_num_blocks=64)
    assert (
        block_execution.scope_rejection(args, SimpleNamespace(shape=(1, 4)), page, {"identity": {"mesh": [1, 4]}})
        is None
    )
    args.max_batch_size = 2
    assert block_execution.scope_rejection(args, SimpleNamespace(shape=(1, 4)), page, {"identity": {"mesh": [1, 4]}})


@pytest.mark.parametrize("model_name", ["Qwen3-8B", "Mistral-7B-Instruct-v0.3"])
def test_runtime_scope_matches_admitted_new_decoder_families(monkeypatch, model_name):
    """Families with capability evidence must not be rejected at runtime."""
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args = SimpleNamespace(
        max_batch_size=1,
        base_model_name=model_name,
        max_seq_len=4096,
        _enable_program_trace=True,
        prefetcher=None,
        use_hf_rope=False,
        use_qk_fused=True,
        auto_shard_workload=workload(),
        n_layers=28,
    )
    page = SimpleNamespace(block_size=64, max_num_blocks=64)
    assert block_execution.scope_rejection(
        args, SimpleNamespace(shape=(1, 4)), page, {"identity": {"mesh": [1, 4]}}
    ) is None


def test_runtime_scope_accepts_canonical_gemma_checkpoint_name(monkeypatch):
    """HF's lowercase Gemma identity must share the tested display-name path."""
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    args = SimpleNamespace(
        max_batch_size=1,
        base_model_name="gemma-3-27b",
        max_seq_len=4096,
        _enable_program_trace=True,
        prefetcher=None,
        use_hf_rope=False,
        use_qk_fused=True,
        auto_shard_workload=workload(),
        # The shared fixture has 28 synthetic layer records; this test targets
        # name normalization, not Gemma's full layer count.
        n_layers=28,
    )
    page = SimpleNamespace(block_size=64, max_num_blocks=64)
    assert block_execution.scope_rejection(
        args, SimpleNamespace(shape=(1, 4)), page, {"identity": {"mesh": [1, 4]}}
    ) is None
    args.base_model_name = "/path/to/models/gemma-3-27b-it"
    assert block_execution.scope_rejection(
        args, SimpleNamespace(shape=(1, 4)), page, {"identity": {"mesh": [1, 4]}}
    ) is None


def test_selected_experimental_profile_is_rechecked_without_reranking(monkeypatch):
    monkeypatch.delenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", raising=False)
    name = "r_dram__a_l1w2__m_dram"
    identity = dict(
        attention_layers=[asdict(layer) for layer in workload().attention_layers],
        dim=1536,
        hidden=8960,
        worker_grid=[8, 8],
        l1_capacity=1465568,
    )
    profile = dict(identity=identity, history_bounds=[128, 4096], coefficients={name: {}}, experimental_candidates=True)
    with pytest.raises(ValueError, match="quality opt-in"):
        block_execution.validate_selected(profile, identity, workload(), name)
    monkeypatch.setenv("AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY", "1")
    assert block_execution.validate_selected(profile, identity, workload(), name).name == name
    changed = dict(identity, worker_grid=[1, 1])
    with pytest.raises(ValueError, match="identity differs"):
        block_execution.validate_selected(profile, changed, workload(), name)
    monkeypatch.setattr(joint, "_local_scope", lambda *a: False)
    assert not joint.matching_profile(profile, object(), {}, workload(), mesh.PLANS[(1, 4)])


def test_pinned_weight_sharding_cannot_rerank_or_use_illegal_placement(monkeypatch):
    shapes = qwen15().attn
    plan = mesh.PLANS[(1, 4)]
    legal = sharding.legal_correct_placements(shapes, plan.shape)[0]
    monkeypatch.setattr(sharding, "cost_model", lambda *a, **kw: pytest.fail("weight placement reranked"))
    chosen = sharding.select_sharding(None, shapes, plan.shape, forced_placement=legal)
    assert chosen.placement == legal
    with pytest.raises(ValueError, match="Pinned joint"):
        sharding.select_sharding(
            None, shapes, plan.shape, forced_placement=sharding.Placement(intermediate_axis=1, model_axis=1)
        )


def test_mesh_selector_carries_complete_plan_before_device_open(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_JOINT_SELECTION", "1")
    monkeypatch.setenv("FORCE_MESH", "1x4")
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setattr(mesh, "model_shapes", qwen15)
    monkeypatch.setattr(joint, "load_validated_profiles", lambda *a: ())

    def rank(plans, *args):
        selected = plans[0]
        return [
            joint.CompleteExecutionPlan(
                selected, sharding.Placement(None, 1), sharding.Placement(1, None), None, None, 1.0, 0.0, 1.0
            )
        ]

    monkeypatch.setattr(joint, "rank_complete_plans", rank)
    plan = mesh.select_mesh_plan(workload(), (1, 4096))
    assert plan.shape == (1, 4)
    assert plan.execution_plan.mesh.shape == plan.shape
    assert plan.execution_plan.attention == sharding.Placement(None, 1)


def test_unrestricted_auto_joint_selection_passes_all_meshes_to_ranker(monkeypatch):
    """AUTO joint selection must rank the complete mesh set without FORCE_MESH."""
    monkeypatch.setenv("AUTO_SHARD_JOINT_SELECTION", "1")
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.delenv("FORCE_MESH", raising=False)
    monkeypatch.setattr(mesh, "model_shapes", qwen15)
    captured = {}

    def choose(workload_arg, memory_arg, batch_arg, context):
        captured["shapes"] = tuple(sorted(plan.shape for plan in mesh.PLANS.values()))
        selected = mesh.PLANS[(1, 4)]
        return selected

    monkeypatch.setattr(mesh, "_select_joint_mesh_plan", choose)
    selected = mesh.select_mesh_plan(workload(), (1, 4096), joint_context={"manual": False})
    assert selected.shape == (1, 4)
    assert captured["shapes"] == ((1, 1), (1, 2), (1, 4), (2, 2))


def test_supplied_auto_mesh_context_enables_joint_by_default(monkeypatch):
    monkeypatch.delenv("AUTO_SHARD_JOINT_SELECTION", raising=False)
    monkeypatch.setenv("FORCE_MESH", "1x4")
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    selected = object()
    monkeypatch.setattr(mesh, "_select_joint_mesh_plan", lambda *args: selected)
    assert mesh.select_mesh_plan(workload(), (1, 4096), joint_context={"manual": False}) is selected

    monkeypatch.setenv("AUTO_SHARD_JOINT_SELECTION", "0")
    monkeypatch.setattr(mesh, "model_shapes", qwen15)
    monkeypatch.setattr(
        mesh, "mesh_cost",
        lambda *args, **kwargs: (1.0, {"attn": sharding.Placement(None, 1), "mlp": sharding.Placement(1, None)}),
    )
    legacy = mesh.select_mesh_plan(workload(), (1, 4096), joint_context={"manual": False})
    assert legacy.shape == (1, 4) and legacy.execution_plan is None


def test_manual_local_override_keeps_legacy_mesh_and_weight_selection(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_JOINT_SELECTION", "1")
    monkeypatch.setenv("FORCE_MESH", "1x4")
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setattr(mesh, "model_shapes", qwen15)
    monkeypatch.setattr(
        mesh,
        "mesh_cost",
        lambda *a, **kw: (1.0, {"attn": sharding.Placement(None, 1), "mlp": sharding.Placement(1, None)}),
    )
    monkeypatch.setattr(mesh, "_select_joint_mesh_plan", lambda *a: pytest.fail("manual placement was reranked"))
    plan = mesh.select_mesh_plan(workload(), (1, 4096), joint_context={"manual": True})
    assert plan.shape == (1, 4) and plan.execution_plan is None


def test_unified_vs_calibrated_di_vs_legacy_modes_in_joint_selection(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "analytical")
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    monkeypatch.setenv("AUTO_SHARD_JOINT_SELECTION", "1")
    args, options = local_context("Qwen2.5-7B")
    args = SimpleNamespace(
        **{**vars(args), "dim": 3584, "hidden_dim": 18944, "n_heads": 28, "n_kv_heads": 4, "head_dim": 128}
    )

    monkeypatch.delenv("AUTO_SHARD_LOCAL_COST_MODEL", raising=False)
    unified = joint.rank_complete_plans(
        [mesh.PLANS[(2, 2)]], qwen7(), workload(), 4096,
        host_args=args, options=options,
    )
    assert unified[0].local is not None
    assert unified[0].local.name == "r_l1__a_l1__m_l1"
    assert unified[0].local_correction_seconds < 0.0

    monkeypatch.setenv("AUTO_SHARD_LOCAL_COST_MODEL", "calibrated_di")
    calibrated = joint.rank_complete_plans(
        [mesh.PLANS[(2, 2)]], qwen7(), workload(), 4096,
        host_args=args, options=options,
    )
    assert calibrated[0].local is not None
    assert calibrated[0].local.name == "r_l1__a_l1__m_l1"
    assert calibrated[0].local_correction_seconds != pytest.approx(unified[0].local_correction_seconds)

    monkeypatch.setenv("AUTO_SHARD_LOCAL_COST_MODEL", "legacy")
    legacy = joint.rank_complete_plans(
        [mesh.PLANS[(2, 2)]], qwen7(), workload(), 4096,
        host_args=args, options=options,
    )
    # Previous legacy selector with L1=190GB/s DRAM proxy chose DRAM baseline DDD
    assert legacy[0].local is None
    assert legacy[0].local_correction_seconds == 0.0

    # Verify unresolved S roles cannot beat resolved DDD/D/I plans if resolver returns None
    monkeypatch.delenv("AUTO_SHARD_LOCAL_COST_MODEL", raising=False)
    monkeypatch.setattr(local_analytical, "resolve_shape_driven_candidate", lambda cand, *a: cand)
    guarded = joint.rank_complete_plans(
        [mesh.PLANS[(2, 2)]], qwen7(), workload(), 4096,
        host_args=args, options=options,
    )
    unresolved = [
        p for p in guarded
        if p.local is not None and local_analytical.unresolved_s_roles(p.local.policy)
    ]
    assert unresolved
    assert all(p.local_correction_seconds > 0.0 for p in unresolved)
