# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only regression tests. Run with --confcutdir pointing at this directory."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest_plugins = ["pytester"]


class HostArgs:
    def __init__(self, mesh=None, max_seq_len=32768, **kwargs):
        assert mesh is None
        self.max_seq_len = max_seq_len
        self.max_context_len = 131072
        self.model_name = "test-model"
        self.tokenizer = SimpleNamespace(decode=lambda ids: "".join(chr(i) for i in ids))

    def encode_prompt(self, prompt, instruct=False):
        tokens = [ord(c) for c in prompt]
        return [1, *tokens, 2] if instruct else tokens


@pytest.fixture
def demo(monkeypatch):
    import ttnn

    def no_hardware(*args, **kwargs):
        raise AssertionError("Hardware access is forbidden in these tests")

    monkeypatch.setattr(ttnn, "get_arch_name", lambda: "wormhole_b0")
    for name in (
        "get_device_ids",
        "get_pcie_device_ids",
        "get_num_devices",
        "open_mesh_device",
        "open_device",
        "using_distributed_env",
    ):
        monkeypatch.setattr(ttnn, name, no_hardware)
    monkeypatch.setenv("MESH_DEVICE", "AUTO")
    monkeypatch.delenv("AUTO_DP", raising=False)
    monkeypatch.delenv("FORCE_MESH", raising=False)
    monkeypatch.delenv("HF_MODEL", raising=False)
    module = importlib.import_module("models.tt_transformers.demo.simple_text_demo_auto_shard")
    model_config = importlib.import_module("models.tt_transformers.tt.model_config")
    monkeypatch.setattr(module, "_real_model_args_for_test", model_config.ModelArgs, raising=False)
    monkeypatch.setattr(model_config, "ModelArgs", HostArgs)
    monkeypatch.setattr(module, "_auto_mesh", lambda: False)
    return module


def options(demo, **changes):
    result = dict(zip(demo._DEMO_PARAMS.split(", "), demo._DEMO_CASES[0]))
    result.update(
        input_prompts=["a" * 128],
        instruct=False,
        max_seq_len=32768,
        max_generated_tokens=128,
        paged_attention=False,
        stop_at_eos=False,
        explicit_data_parallel=None,
    )
    result.update(changes)
    return result


def test_actual_prompt_is_independent_of_cache_capacity(demo):
    small = demo._prepare_auto_shard_run(options(demo, max_seq_len=1024))
    large = demo._prepare_auto_shard_run(options(demo, max_seq_len=32768))
    assert small.inputs.workload.summary == large.inputs.workload.summary == (128, 128)
    assert large.inputs.encoded[0][2] == [128]


@pytest.mark.parametrize("instruct,expected", [(False, [5, 80]), (True, [7, 80])])
def test_mixed_length_prompts_clip_and_preserve_short_prompt(demo, instruct, expected):
    run = demo._prepare_auto_shard_run(
        options(
            demo,
            input_prompts=["short", "x" * 200],
            batch_size=2,
            max_seq_len=100,
            max_generated_tokens=20,
            instruct=instruct,
        )
    )
    assert run.inputs.encoded[0][2] == expected
    assert run.inputs.workload.summary == (sum(expected) / 2, 20)


@pytest.mark.parametrize("mode,expected", [("full", (128, 37)), ("prefill", (128, 0)), ("decode", (0, 37))])
def test_mode_controls_costed_phases(demo, mode, expected):
    run = demo._prepare_auto_shard_run(options(demo, mode=mode, max_generated_tokens=37))
    assert run.inputs.workload.summary == expected
    seq = run.inputs.workload.batches[0][0]
    assert seq.decode_start == (128 if mode == "full" else 0)
    assert seq.prefill_length == (0 if mode == "decode" else 128)


def test_repeat_batches_use_the_actual_rotated_schedule(demo):
    run = demo._prepare_auto_shard_run(options(demo, input_prompts=["a", "bbbb", "ccccccc"], repeat_batches=3))
    assert run.inputs.prompts == [["a"], ["bbbb"], ["ccccccc"]]
    assert run.inputs.workload.summary == (4, 128)
    assert [batch[0].prompt_length for batch in run.inputs.workload.batches] == [1, 4, 7]


def test_prompt_file_is_loaded_before_selection(demo, tmp_path):
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps([{"prompt": "a" * 2048}, {"prompt": "b" * 8192}]))
    run = demo._prepare_auto_shard_run(options(demo, input_prompts=str(path), repeat_batches=2))
    assert run.inputs.workload.summary == (5120, 128)
    assert [batch[2] for batch in run.inputs.encoded] == [[2048], [8192]]


def test_real_cpu_model_args_can_prepare_without_a_mesh(demo, monkeypatch):
    from models.tt_transformers.tt import model_config

    args_class = demo._real_model_args_for_test
    local_config = Path(demo.__file__).resolve().parents[1] / "model_params" / "Meta-Llama-3-8B"
    tokenizer = HostArgs().tokenizer
    tokenizer.encode = lambda text, **kwargs: [ord(c) for c in text]
    monkeypatch.setenv("HF_MODEL", str(local_config))
    monkeypatch.setattr(args_class, "create_tokenizer", lambda self: tokenizer)
    monkeypatch.setattr(args_class, "create_processor", lambda self: None)
    monkeypatch.setattr(model_config, "ModelArgs", args_class)
    run = demo._prepare_auto_shard_run(options(demo, max_seq_len=1024))
    assert run.inputs.workload.summary == (128, 128)


def test_auto_dp_costs_each_candidates_actual_inputs(demo, monkeypatch):
    monkeypatch.setattr(demo, "_auto_mesh", lambda: True)
    monkeypatch.setenv("AUTO_DP", "1")
    observed = {}

    def select(workload, memory, **kwargs):
        observed.update(memory=memory, one=workload(1).summary, two=workload(2).summary, four=workload(4).summary)
        return SimpleNamespace(max_split=2)

    monkeypatch.setattr(demo, "select_mesh_plan", select)
    run = demo._prepare_auto_shard_run(options(demo, input_prompts=["a", "bbb", "ccccc", "ddddddd"]))
    assert observed == {"memory": (1, 32768), "one": (1, 128), "two": (2, 128), "four": (4, 128)}
    assert run.data_parallel == 2
    assert run.inputs.workload.summary == observed["two"]
    assert run.inputs.prompts == [["a", "bbb"]]


@pytest.mark.parametrize("copies,micro", [(1, 8), (2, 4), (4, 2)])
def test_fixed_global_batch_preserves_workload_and_allocates_selected_pages(demo, monkeypatch, copies, micro):
    monkeypatch.setattr(demo, "_auto_mesh", lambda: True)
    monkeypatch.setenv("AUTO_DP", "1")

    def select(workload, memory, global_batch_size, **kwargs):
        assert global_batch_size == 8
        assert workload(1).summary == workload(2).summary == workload(4).summary == (4, 128)
        return SimpleNamespace(max_split=copies, micro_batch=micro)

    monkeypatch.setattr(demo, "select_mesh_plan", select)
    run = demo._prepare_auto_shard_run(
        options(
            demo,
            input_prompts=["a", "bbb", "ccccc", "ddddddd"],
            global_batch_size=8,
            max_seq_len=1024,
            paged_attention=True,
            page_params={"page_block_size": 32, "page_max_num_blocks_per_dp": 1},
        )
    )
    assert run.data_parallel == copies
    assert run.options["batch_size"] == micro
    assert len(run.inputs.prompts[0]) == 8
    assert run.options["page_params"]["page_max_num_blocks_per_dp"] == micro * 32
    assert run.inputs.workload.summary == (4, 128)


def test_global_ranking_resolves_callable_workloads(demo, monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

    monkeypatch.setenv("AUTO_DP", "1")
    seen = []

    def cost(shape, model, prefill, decode, memory, batch, *, normalize_by_dp, plan):
        copies = 8 // batch
        assert (prefill, decode) == (copies * 100, 128)
        assert not normalize_by_dp
        seen.append(copies)
        return batch, {}

    monkeypatch.setattr(mesh, "mesh_cost", cost)
    mesh.rank_global_batch(8, workload=lambda dp: (dp * 100, 128), model=object())
    assert set(seen) == {1, 2, 4}


@pytest.mark.parametrize("explicit", ["batch_size", "data_parallel"])
def test_global_batch_rejects_conflicting_cli_flags(demo, monkeypatch, explicit):
    monkeypatch.setattr(demo, "_auto_mesh", lambda: True)
    overrides = {"global_batch_size": 8, explicit: 2}
    request = SimpleNamespace(
        node=SimpleNamespace(callspec=SimpleNamespace(params=options(demo))),
        config=SimpleNamespace(getoption=lambda name, default=None: overrides.get(name, default)),
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        demo._run_options(request)


def test_explicit_dp_cannot_silently_override_auto_dp(demo, monkeypatch):
    monkeypatch.setattr(demo, "_auto_mesh", lambda: True)
    monkeypatch.setenv("AUTO_DP", "1")
    with pytest.raises(ValueError, match="remove --data_parallel"):
        demo._prepare_auto_shard_run(options(demo, explicit_data_parallel=2))


def test_page_capacity_is_checked_before_model_creation(demo):
    with pytest.raises(ValueError, match="paged KV capacity"):
        demo._prepare_auto_shard_run(
            options(demo, paged_attention=True, page_params={"page_block_size": 32, "page_max_num_blocks_per_dp": 4})
        )


def test_selected_case_and_cli_options_are_resolved_without_argv(demo):
    overrides = dict(
        input_prompts="custom.json",
        instruct=0,
        max_seq_len=16384,
        max_generated_tokens=0,
        mode="prefill",
        repeat_batches=5,
        batch_size=2,
        stop_at_eos=0,
        page_params='{"page_block_size": 64, "page_max_num_blocks_per_dp": 1024}',
    )
    request = SimpleNamespace(
        node=SimpleNamespace(callspec=SimpleNamespace(params=options(demo))),
        config=SimpleNamespace(getoption=lambda name, default=None: overrides.get(name, default)),
    )
    resolved = demo._run_options(request)
    for name, value in overrides.items():
        if name != "page_params":
            assert resolved[name] == value
    assert resolved["page_params"]["page_block_size"] == 64


def test_placements_receive_explicit_workload_including_zero(demo):
    from models.tt_transformers.tt.auto_shard.cost_model.sharding import workload_from_config
    from models.tt_transformers.tt.params import PREFILL_LEN, DECODE_STEPS

    for workload in ((8192, 128), (8192, 0), (0, 128)):
        config = SimpleNamespace(auto_shard_workload=workload, max_seq_len=65536, max_generated_tokens=999)
        assert workload_from_config(config) == workload
    assert workload_from_config(SimpleNamespace()) == (PREFILL_LEN, DECODE_STEPS)
    assert workload_from_config(SimpleNamespace(max_seq_len=65536, max_generated_tokens=0)) == (PREFILL_LEN, 0)


def test_create_model_sets_workload_before_transformer_construction(demo, monkeypatch):
    from models.tt_transformers.tt import common, model, model_config

    class Args(HostArgs):
        def load_state_dict(self):
            return {"weights": True}

        def weight_cache_path(self, dtype):
            return "/unused"

    def transformer(**kwargs):
        assert kwargs["args"].auto_shard_workload == (8192, 128)
        return SimpleNamespace(layers=[])

    monkeypatch.setattr(model_config, "ModelArgs", Args)
    monkeypatch.setattr(model, "Transformer", transformer)
    args, _, _, _ = common.create_tt_model(None, False, 1, None, 16384, auto_shard_workload=(8192, 128))
    assert args.auto_shard_workload == (8192, 128)


def test_generator_passes_each_local_replicas_own_context(demo, monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model.workload import SequenceWorkload, Workload

    w = Workload((tuple(SequenceWorkload(s, s, s) for s in (128, 256, 4096, 8192)),), 128, 2)
    monkeypatch.setattr(demo, "create_submeshes", lambda *args: ["first", "second"])
    monkeypatch.setattr(demo, "get_local_submesh_indices", lambda *args: [1])
    seen = []

    def create(submesh, **kwargs):
        assert submesh == "second"
        assert kwargs["max_batch_size"] == 2
        seen.append(kwargs["auto_shard_workload"])
        return SimpleNamespace(tokenizer=None, processor=None), object(), None, {"weights": True}

    monkeypatch.setattr(demo, "create_tt_model", create)
    demo.prepare_generator_args(
        num_devices=4,
        data_parallel=2,
        mesh_device=None,
        instruct=False,
        global_batch_size=4,
        optimizations=None,
        max_seq_len=16384,
        page_params={},
        paged_attention=False,
        num_layers=None,
        use_prefetcher=False,
        use_hf_rope=False,
        auto_shard_workload=w,
    )
    assert seen == [w.for_replica(1)]


def test_mesh_selection_passes_candidate_workloads_to_cost_model(demo, monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

    monkeypatch.setenv("AUTO_DP", "1")
    monkeypatch.setattr(mesh, "PLANS", dict(mesh.PLANS))
    monkeypatch.setattr(mesh, "model_shapes", lambda: object())
    monkeypatch.setattr(mesh, "default_memory_params", lambda *args: "memory")
    seen = {}

    def cost(shape, model, prefill, decode, memory, batch, *, plan):
        seen[shape] = (prefill, decode, memory, batch)
        return (1 if shape == (1, 2) else 2), {}

    monkeypatch.setattr(mesh, "mesh_cost", cost)
    # Keep descriptor side effects local to this test.
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", "unused")
    plan = mesh.select_mesh_plan(lambda dp: (dp * 100, 128), (2, 32768))
    assert plan.shape == (1, 2)
    assert plan.max_split == 2
    assert seen[(1, 1)] == (400, 128, "memory", 2)
    assert seen[(1, 2)] == (200, 128, "memory", 2)
    assert seen[(1, 4)] == seen[(2, 2)] == (100, 128, "memory", 2)


def test_mesh_fixture_overrides_parent_before_open(demo, pytester):
    # Exercise pytest's real override/delegation order, with a host-only parent fixture.
    pytester.makeconftest("""
import pytest
@pytest.fixture
def silicon_arch_name():
    return "wormhole_b0"
@pytest.fixture
def device_params(request):
    return {**request.param, "from_parent": True}
@pytest.fixture
def mesh_device(request, silicon_arch_name, device_params):
    assert request.param in ((1, 2), 4)
    return (request.param, device_params["fabric_config"])
""")
    pytester.makepyfile("""
import pytest
from types import SimpleNamespace
from models.tt_transformers.demo.simple_text_demo_auto_shard import mesh_device, device_params, _fabric_config_for
@pytest.fixture(params=[True, False])
def auto_shard_run(request):
    return SimpleNamespace(plan=SimpleNamespace(open_shape=(1, 2)) if request.param else None)
@pytest.mark.parametrize("mesh_device", [4], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": "placeholder"}], indirect=True)
def test_selected_mesh(mesh_device, auto_shard_run, device_params):
    if auto_shard_run.plan is not None:
        assert mesh_device == ((1, 2), _fabric_config_for((1, 2)))
    else:
        assert mesh_device == (4, "placeholder")
        assert device_params["from_parent"]
""")
    result = pytester.runpytest_inprocess("-q", "--confcutdir", str(pytester.path), "-o", "addopts=")
    result.assert_outcomes(passed=2)


@pytest.mark.parametrize(
    "shape,expected",
    [
        ((1, 4), "FABRIC_1D_RING"),
        ((2, 2), "FABRIC_2D"),
        (4, "FABRIC_1D_RING"),
    ],
)
def test_fabric_routing_matches_mesh_geometry(demo, shape, expected):
    import ttnn

    assert demo._fabric_config_for(shape) == getattr(ttnn.FabricConfig, expected)
