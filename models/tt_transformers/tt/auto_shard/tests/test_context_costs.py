# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Structural/scaling checks only: no hardware measurements or fitted accuracy claims."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from models.tt_transformers.tt.auto_shard.cost_model.context import (
    ContextCalibration,
    causal_pairs,
    decode_attention,
    prefill_attention,
    prefill_execution,
)
from models.tt_transformers.tt.auto_shard.cost_model.workload import (
    AttentionLayer,
    SequenceWorkload,
    Workload,
    completion_time,
)
from models.tt_transformers.tt.auto_shard.cost_model.cost_models import placement_cost
from models.tt_transformers.tt.auto_shard.cost_model.sharding import AttentionShapes, MLPShapes, Placement
from models.tt_transformers.tt.params import ALPHA, BETA

SHAPES = AttentionShapes(8, 2, 128, 4096, 1536)
ABSOLUTE = ContextCalibration(reference_prefill=0, reference_decode=0, context_tile=1)


def workload(lengths=(128,), steps=1, *, prefill=True, dp=1, layers=(AttentionLayer(),), starts=None, chunks=()):
    sequences = tuple(
        SequenceWorkload(length, length if prefill else 0, starts[i] if starts is not None else length)
        for i, length in enumerate(lengths)
    )
    return Workload((sequences,), steps, dp, layers, chunks)


def price(w, p=Placement(None, None), mesh=(1, 1), shapes=SHAPES, calibration=ABSOLUTE):
    return placement_cost(p, shapes, mesh, [BETA, BETA], workload=w, calibration=calibration)


@pytest.mark.parametrize("length,window", [(0, None), (1, None), (128, None), (256, 32), (16, 64)])
def test_causal_pair_count_matches_explicit_attention_mask(length, window):
    expected = sum(1 for query in range(length) for key in range(query + 1) if window is None or query - key < window)
    assert causal_pairs(length, window) == expected


def test_full_prefill_attention_is_quadratic_and_windowed_tail_is_linear():
    compute_only = replace(ABSOLUTE, kv_read_bytes_s=1e30, kv_write_bytes_s=1e30)
    small = prefill_attention(1024, 1, SHAPES, 1, calibration=compute_only)
    large = prefill_attention(4096, 1, SHAPES, 1, calibration=compute_only)
    assert large / small == pytest.approx(causal_pairs(4096) / causal_pairs(1024))
    window = AttentionLayer(128)
    values = [prefill_attention(s, 1, SHAPES, 1, window, compute_only) for s in (1024, 2048, 3072)]
    assert values[2] - values[1] == pytest.approx(values[1] - values[0])
    assert large > prefill_attention(4096, 1, SHAPES, 1, window, compute_only)


def test_decode_grows_with_history_and_windowed_decode_plateaus():
    full = [decode_attention([s], SHAPES, 1, calibration=ABSOLUTE) for s in (128, 4096, 16384)]
    assert full[0] < full[1] < full[2]
    sliding = [decode_attention([s], SHAPES, 1, AttentionLayer(1024), ABSOLUTE) for s in (4096, 16384)]
    assert sliding[0] == sliding[1]


def test_gqa_kv_bandwidth_uses_kv_heads_and_dtype():
    bandwidth_only = replace(ABSOLUTE, decode_flops_s=1e30, kv_write_bytes_s=1e30)
    base = decode_attention([8192], SHAPES, 1, AttentionLayer(kv_bytes=1), bandwidth_only)
    more_queries = decode_attention([8192], replace(SHAPES, n_heads=32), 1, AttentionLayer(kv_bytes=1), bandwidth_only)
    more_kv = decode_attention([8192], replace(SHAPES, n_kv_heads=8), 1, AttentionLayer(kv_bytes=1), bandwidth_only)
    bf16 = decode_attention([8192], SHAPES, 1, AttentionLayer(kv_bytes=2), bandwidth_only)
    assert more_queries == base
    assert more_kv == pytest.approx(4 * base)
    assert bf16 == pytest.approx(2 * base)


def test_decode_steps_use_growing_positions_including_first_cache_update():
    calibration = replace(ABSOLUTE, decode_flops_s=1e30, kv_write_bytes_s=1e30)
    start, steps = 1000, 20
    w = workload((start,), steps, prefill=False)
    baseline = placement_cost(Placement(None, None), SHAPES, (1, 1), [BETA, BETA], 0, steps)
    predicted_increment = price(w, calibration=calibration) - baseline
    token_sum = steps * (start + 1) + steps * (steps - 1) / 2
    expected = 2 * SHAPES.n_kv_heads * SHAPES.head_dim * 1.0625 * token_sum / calibration.kv_read_bytes_s
    assert predicted_increment == pytest.approx(expected)


def test_attention_splits_only_on_heads_not_model_axis():
    w = workload((8192,), 16, prefill=False)
    head, model = Placement(1, None), Placement(None, 1)
    increments = []
    for p in (head, model):
        baseline = placement_cost(p, SHAPES, (1, 4), [BETA, BETA], 0, 16)
        increments.append(price(w, p, (1, 4)) - baseline)
    assert increments[1] == pytest.approx(4 * increments[0])


def test_individual_lengths_are_not_replaced_by_their_mean():
    varied = workload((256, 768), steps=0)
    uniform = workload((512, 512), steps=0)
    assert varied.summary == uniform.summary
    assert price(varied) > price(uniform)


def test_full_and_sliding_layers_are_weighted_by_layer_count():
    full = workload((4096,), 8, layers=(AttentionLayer(),))
    sliding = replace(full, attention_layers=(AttentionLayer(128),))
    mixed = replace(full, attention_layers=(AttentionLayer(), AttentionLayer(128), AttentionLayer(128)))
    assert price(mixed) == pytest.approx((price(full) + 2 * price(sliding)) / 3)


def test_reference_anchor_preserves_short_context_fit():
    w = workload((128,), steps=0)
    baseline = placement_cost(Placement(None, None), SHAPES, (1, 1), [BETA, BETA], 128, 0)
    assert price(w, calibration=ContextCalibration()) == baseline
    decode = workload((128,), 1, prefill=False, starts=(127,))
    baseline = placement_cost(Placement(None, None), SHAPES, (1, 1), [BETA, BETA], 0, 1)
    assert price(decode, calibration=ContextCalibration()) == baseline
    assert price(workload((16384,), 1, prefill=False), calibration=ContextCalibration()) > baseline


def test_no_phantom_prefill_or_decode():
    assert price(workload((128,), 0, prefill=False)) == 0
    no_prompt = workload((0,), 1, prefill=False, starts=(0,))
    assert price(no_prompt) > 0


def test_prefill_chunk_padding_and_early_exit_match_generator():
    seq = SequenceWorkload(9000, 16384, 9000)
    assert prefill_execution(seq, 4096) == (12288, 3)
    assert prefill_execution(seq, 65536) == (16384, 1)
    assert prefill_execution(SequenceWorkload(128, 0, 0), 4096) == (0, 0)
    with pytest.raises(ValueError, match="multiple of 2048"):
        prefill_execution(seq, 3072)


def test_chunked_prefill_pays_additional_launches():
    w = workload((8192,), 0)
    chunked = replace(w, prefill_chunk_limits=((4, 4096),))
    calibration = replace(ABSOLUTE, prefill_launch_s=0.001)
    p = Placement(1, None)
    assert price(chunked, p, (1, 4), calibration=calibration) - price(
        w, p, (1, 4), calibration=calibration
    ) == pytest.approx(ALPHA + 0.001)


def test_workload_replica_slicing_preserves_repeat_schedule_and_metadata():
    w = workload((128, 256, 4096, 8192), 128, dp=2)
    w = replace(w, batches=(w.batches[0], tuple(reversed(w.batches[0]))))
    group = w.for_replica(1)
    assert [[s.prompt_length for s in batch] for batch in group.batches] == [[4096, 8192], [256, 128]]
    assert group.batch_size == 2 and group.data_parallel == 1
    assert group.attention_layers == w.attention_layers
    assert hash(w) != hash(group)


@pytest.mark.parametrize(
    "changes", [{"decode_steps": -1}, {"data_parallel": 0}, {"data_parallel": 3}, {"attention_layers": ()}]
)
def test_invalid_workload_is_rejected(changes):
    with pytest.raises(ValueError):
        replace(workload(), **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"kv_read_bytes_s": 0},
        {"decode_flops_s": float("nan")},
        {"kv_write_bytes_s": float("inf")},
        {"prefill_launch_s": -1},
        {"context_tile": 0},
    ],
)
def test_invalid_calibration_is_rejected(changes):
    with pytest.raises(ValueError):
        replace(ABSOLUTE, **changes)


def test_long_history_can_change_best_attention_placement():
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

    short = workload((32,), 1, prefill=False)
    long = workload((16384,), 1, prefill=False)
    # Both candidates must be legal: four-way head sharding needs at least four KV heads.
    shapes = replace(SHAPES, n_kv_heads=8, qkv_size=3072)
    p_short, _ = mesh._best_placement(shapes, (1, 4), [BETA, BETA], 0, 1, workload=short)
    p_long, _ = mesh._best_placement(shapes, (1, 4), [BETA, BETA], 0, 1, workload=long)
    assert p_short.model_axis == 1
    assert p_long.intermediate_axis == 1


def test_mesh_sums_modules_before_taking_replica_bottleneck(monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

    w = workload((10, 20), 0, prefill=False, dp=2)
    model = mesh.ModelShapes(SHAPES, MLPShapes(4096, 8192), 1, 32768)
    monkeypatch.setattr(mesh, "_best_placement", lambda *a, **kw: (Placement(None, None), 0))
    monkeypatch.setattr(mesh, "fixed_decode_cost", lambda *a: 0)

    def module_costs(p, shapes, mesh_shape, beta, group):
        first = group.batches[0][0].prompt_length == 10
        return ((100 if first == isinstance(shapes, AttentionShapes) else 1,),)

    monkeypatch.setattr(mesh, "placement_costs", module_costs)
    total, chosen = mesh.mesh_cost((1, 1), model, batch_size=1, normalize_by_dp=False, workload=w)
    assert total == 101
    assert len(chosen["replicas"]) == 2
    assert completion_time(((100, 1), (1, 100))) == 100


def test_preopen_and_live_selectors_use_the_same_context_cost(monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh, cost_models, sharding

    w = workload((16384,), 8, prefill=False)
    monkeypatch.setattr(
        cost_models,
        "fabric_link_report",
        lambda _: {
            "axes": [{"bandwidth": 0, "wires": []}, {"bandwidth": 1, "wires": []}],
            "faster_axis": 1,
        },
    )
    monkeypatch.setattr(sharding, "_CACHE", {})
    expected, _ = mesh._best_placement(SHAPES, (1, 4), mesh._beta((1, 4)), 0, 8, workload=w)
    actual = sharding.select_sharding(None, SHAPES, (1, 4), prefill_len=0, decode_steps=8, workload=w)
    assert actual.placement == expected


def test_context_workload_is_part_of_the_placement_cache_key(monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model import sharding

    calls = []
    monkeypatch.setattr(sharding, "_CACHE", {})

    def select(*args):
        calls.append(args[-1])
        return SimpleNamespace(placement=Placement(None, 1))

    monkeypatch.setattr(sharding, "_select_sharding", select)
    for w in (workload((1024,)), workload((8192,)), workload((1024,))):
        sharding.select_sharding(None, SHAPES, (1, 4), workload=w)
    assert len(calls) == 2


def test_mlp_decode_does_not_gain_a_context_penalty():
    mlp = MLPShapes(4096, 8192)
    assert price(workload((128,), prefill=False), shapes=mlp) == price(workload((32768,), prefill=False), shapes=mlp)


def test_host_metadata_preserves_each_layers_window_and_kv_dtype():
    from models.tt_transformers.tt.auto_shard.cost_model.workload_config import attention_layers_from_config

    precision = SimpleNamespace(get_tensor_dtype=lambda layer, group: ("bfloat8_b", "bfloat16", "bfloat4_b")[layer])
    config = SimpleNamespace(
        n_layers=3,
        layer_types=("full_attention", "sliding_attention", "full_attention"),
        sliding_window=256,
        decoders_optimizations=precision,
    )
    layers = attention_layers_from_config(config)
    assert layers == (AttentionLayer(None, 1.0625), AttentionLayer(256, 2.0), AttentionLayer(None, 0.5625))
    assert attention_layers_from_config(config, 2) == layers[:2]


def test_complete_global_batch_ranker_handles_heterogeneous_contexts(monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

    monkeypatch.setenv("AUTO_DP", "1")
    model = mesh.ModelShapes(SHAPES, MLPShapes(4096, 8192), 1, 32768)
    ranked = mesh.rank_global_batch(
        4,
        workload=lambda dp: workload((64, 8192, 4096, 128), 4, prefill=False, dp=dp),
        model=model,
        max_seq_len=32768,
    )
    assert ranked and all(cost > 0 for _, cost, _ in ranked)
    assert all(plan.micro_batch * plan.max_split == 4 for plan, _, _ in ranked)
    assert [cost for _, cost, _ in ranked] == sorted(cost for _, cost, _ in ranked)


def test_workload_canonicalizes_mutable_input_containers():
    original = [[SequenceWorkload(128, 128, 128)]]
    w = Workload(original, 1)
    original[0].append(SequenceWorkload(256, 256, 256))
    assert w.batch_size == 1
    assert isinstance(hash(w), int)
