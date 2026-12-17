from types import SimpleNamespace

import pytest

from experiments.placement_throughput.joint_plan_benchmark import pin_ranked_plan, _rank_context, _timed_workload
from models.tt_transformers.tt.auto_shard.cost_model.workload import AttentionLayer, SequenceWorkload, Workload


def plan(local, mesh=(1, 4), dp=1, attention=(None, 1), mlp=(1, None)):
    return SimpleNamespace(
        mesh=SimpleNamespace(shape=mesh, max_split=dp),
        local=SimpleNamespace(name=local) if local != "r_dram__a_dram__m_dram" else None,
        attention=SimpleNamespace(intermediate_axis=attention[0], model_axis=attention[1]),
        mlp=SimpleNamespace(intermediate_axis=mlp[0], model_axis=mlp[1]),
    )


def target(local):
    return {
        "mesh": [1, 4],
        "dp": 1,
        "attention": {"intermediate_axis": None, "model_axis": 1},
        "mlp": {"intermediate_axis": 1, "model_axis": None},
        "local": local,
    }


def test_pins_exact_local_candidate_with_fixed_weight_plan():
    ranked = [
        plan("r_dram__a_l1_qkv_l1__m_dram"),
        plan("r_dram__a_dram__m_dram"),
        plan("r_dram__a_l1__m_dram"),
    ]

    ordered = pin_ranked_plan(ranked, target("r_dram__a_l1__m_dram"))

    assert ordered[0] is ranked[2]
    assert set(map(id, ordered)) == set(map(id, ranked))


def test_pinning_rejects_missing_or_ambiguous_plan():
    with pytest.raises(ValueError, match="found 0"):
        pin_ranked_plan([plan("r_dram__a_l1__m_dram", mesh=(2, 2))], target("r_dram__a_l1__m_dram"))
    with pytest.raises(ValueError, match="found 2"):
        pin_ranked_plan(
            [plan("r_dram__a_l1__m_dram"), plan("r_dram__a_l1__m_dram")],
            target("r_dram__a_l1__m_dram"),
        )


def test_pinning_prefers_matching_calibrated_plan_over_baseline_duplicate():
    baseline = plan("r_dram__a_l1__m_dram")
    calibrated = plan("r_dram__a_l1__m_dram")
    calibrated.profile_path = "validated-profile.json"

    ordered = pin_ranked_plan([baseline, calibrated], target("r_dram__a_l1__m_dram"))

    assert ordered[0] is calibrated


def test_timed_workload_matches_tpot_boundary():
    workload = Workload(
        batches=((SequenceWorkload(prompt_length=256, prefill_length=256, decode_start=256),),),
        decode_steps=128,
        attention_layers=(AttentionLayer(),),
    )

    timed = _timed_workload(workload)

    assert timed.decode_steps == 127


def test_timed_workload_preserves_arbitrary_generation_length():
    workload = Workload(
        batches=((SequenceWorkload(prompt_length=256, prefill_length=256, decode_start=256),),),
        decode_steps=200,
        attention_layers=(AttentionLayer(),),
    )
    timed = _timed_workload(workload)
    assert timed.decode_steps == 199
    assert all(sequence.decode_start == original.decode_start + 1
               for batch, original_batch in zip(timed.batches, workload.batches)
               for sequence, original in zip(batch, original_batch))
    assert timed.batches[0][0] == SequenceWorkload(prompt_length=256, prefill_length=0, decode_start=257)


def test_rank_context_preserves_positional_profile_identity_arguments():
    host_args, options = object(), object()

    assert _rank_context((None, None, None, None, (), host_args, options), {}) == (host_args, options)
    assert _rank_context((), {"host_args": host_args, "options": options}) == (host_args, options)
