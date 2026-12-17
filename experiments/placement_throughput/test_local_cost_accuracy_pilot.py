import pytest

from experiments.placement_throughput.run_local_cost_accuracy_pilot import (
    CANDIDATES,
    randomized_blocks,
    summarize,
)
from experiments.placement_throughput.fit_local_cost_coefficients import (
    CALIBRATION_SCHEMA,
    REQUIRED_CANDIDATES,
    fit_matrix,
)
from models.tt_transformers.tt.auto_shard.cost_model import block_execution, local_analytical


def test_pilot_schedule_has_each_candidate_once_per_paired_block():
    blocks = randomized_blocks(20261130, 3)
    expanded_blocks = randomized_blocks(20261130, 5)

    assert [block["repetition"] for block in blocks] == [1, 2, 3]
    assert all(len(block["candidate_order"]) == 3 for block in blocks)
    assert all(set(block["candidate_order"]) == set(CANDIDATES) for block in blocks)
    assert blocks == randomized_blocks(20261130, 3)
    assert [block["repetition"] for block in expanded_blocks] == [1, 2, 3, 4, 5]
    assert all(set(block["candidate_order"]) == set(CANDIDATES) for block in expanded_blocks)


def test_summary_computes_paired_regret_and_rank_agreement():
    measured = {
        CANDIDATES[0]: [10.0, 10.1, 9.9],
        CANDIDATES[1]: [10.2, 10.0, 10.1],
        CANDIDATES[2]: [9.5, 9.6, 9.4],
    }
    results = [
        {"candidate": name, "repetition": repetition, "tpot_ms": values[repetition - 1]}
        for name, values in measured.items()
        for repetition in range(1, 4)
    ]
    predicted = [
        {
            "mesh": [1, 4],
            "dp": 1,
            "attention_weight_placement": {"intermediate_axis": None, "model_axis": 1},
            "mlp_weight_placement": {"intermediate_axis": 1, "model_axis": None},
            "local_candidate": name,
            "predicted_tpot_ms_over_127_timed_iterations": latency,
        }
        for name, latency in zip(CANDIDATES, (10.0, 10.1, 9.4))
    ]

    summary = summarize(results, predicted)

    assert summary["selector_choice"] == CANDIDATES[2]
    assert summary["measured_best_candidate"] == CANDIDATES[2]
    assert summary["top_ranked_candidate_agreement"]
    assert summary["decision_label"] == "clear_pass"
    assert len(summary["paired_bootstrap_regret_95pct_ci"]) == 2


def test_summary_marks_overlapping_measured_winner_and_separated_selector_miss():
    measured = {
        CANDIDATES[0]: [16.45, 16.54, 16.85],
        CANDIDATES[1]: [16.88, 16.89, 16.64],
        CANDIDATES[2]: [17.10, 17.06, 16.90],
    }
    results = [
        {"candidate": name, "repetition": repetition, "tpot_ms": values[repetition - 1]}
        for name, values in measured.items()
        for repetition in range(1, 4)
    ]
    predicted = [
        {
            "mesh": [1, 4],
            "dp": 1,
            "attention_weight_placement": {"intermediate_axis": None, "model_axis": 1},
            "mlp_weight_placement": {"intermediate_axis": 1, "model_axis": None},
            "local_candidate": name,
            "predicted_tpot_ms_over_127_timed_iterations": latency,
        }
        for name, latency in zip(CANDIDATES, (18.55, 18.62, 18.48))
    ]

    summary = summarize(results, predicted)

    assert summary["selector_choice"] == CANDIDATES[2]
    assert summary["measured_best_candidate"] == CANDIDATES[0]
    assert summary["measured_winner_uncertain"]
    assert summary["selector_separated_from_measured_best"]
    assert summary["decision_label"] == "clear_miss"


def test_summary_aggregates_five_paired_repetitions():
    measured = {
        CANDIDATES[0]: [10.0, 10.1, 9.9, 10.0, 10.2],
        CANDIDATES[1]: [10.2, 10.3, 10.1, 10.0, 10.4],
        CANDIDATES[2]: [9.8, 9.9, 10.0, 9.7, 9.9],
    }
    results = [
        {"candidate": name, "repetition": repetition, "tpot_ms": values[repetition - 1]}
        for name, values in measured.items()
        for repetition in range(1, 6)
    ]
    predicted = [
        {
            "mesh": [1, 4],
            "dp": 1,
            "attention_weight_placement": {"intermediate_axis": None, "model_axis": 1},
            "mlp_weight_placement": {"intermediate_axis": 1, "model_axis": None},
            "local_candidate": name,
            "predicted_tpot_ms_over_127_timed_iterations": latency,
        }
        for name, latency in zip(CANDIDATES, (10.0, 10.2, 9.9))
    ]

    summary = summarize(results, predicted)

    assert summary["measured_best_candidate"] == CANDIDATES[2]
    assert len(summary["measured"][CANDIDATES[0]]["values_ms"]) == 5
    assert len(summary["per_repetition_regret"]) == 5


def test_paired_delta_can_separate_selector_when_candidate_intervals_overlap():
    measured = {
        CANDIDATES[0]: [10.0, 10.5, 10.1, 10.6, 10.2],
        CANDIDATES[1]: [10.1, 10.6, 10.2, 10.7, 10.3],
        CANDIDATES[2]: [10.2, 10.7, 10.3, 10.8, 10.4],
    }
    results = [
        {"candidate": name, "repetition": repetition, "tpot_ms": values[repetition - 1]}
        for name, values in measured.items()
        for repetition in range(1, 6)
    ]
    predicted = [
        {
            "mesh": [1, 4],
            "dp": 1,
            "attention_weight_placement": {"intermediate_axis": None, "model_axis": 1},
            "mlp_weight_placement": {"intermediate_axis": 1, "model_axis": None},
            "local_candidate": name,
            "predicted_tpot_ms_over_127_timed_iterations": latency,
        }
        for name, latency in zip(CANDIDATES, (10.0, 10.1, 9.9))
    ]

    summary = summarize(results, predicted)

    assert summary["measured_winner_uncertain"]
    assert summary["selector_separated_from_measured_best"]
    paired_ci = summary["selector_vs_measured_best_delta_ms"]["paired_bootstrap_95pct_ci_ms"]
    assert paired_ci[0] > 0 and paired_ci[1] > 0
    assert summary["decision_label"] == "accepted_close"


def _synthetic_calibration_matrix():
    blocks = []
    beta_attention = 7e-7
    beta_qkv = 2e-15
    for model, dim, qkv_size in (("Qwen2.5-1.5B", 1536, 2048), ("Qwen2.5-7B", 3584, 4608)):
        for mesh in ([1, 4], [2, 2]):
            for prompt in (256, 768):
                layers, steps, baseline_ms = 28, 127, 20.0
                measurements = {REQUIRED_CANDIDATES[0]: [baseline_ms - 0.01, baseline_ms, baseline_ms + 0.01]}
                for name in REQUIRED_CANDIDATES[1:]:
                    terms = local_analytical.estimate_cost_terms(
                        block_execution.registry()[name], dim, layers, steps, qkv_size=qkv_size
                    )
                    delta_seconds = (
                        terms.total_seconds
                        + beta_attention * layers * steps
                        + beta_qkv * terms.qkv_flops
                    )
                    measured_ms = baseline_ms + delta_seconds / steps * 1000
                    measurements[name] = [measured_ms - 0.01, measured_ms, measured_ms + 0.01]
                blocks.append({
                    "model": model,
                    "mesh": mesh,
                    "prompt_tokens": prompt,
                    "layers": layers,
                    "timed_steps": steps,
                    "dim": dim,
                    "qkv_size": qkv_size,
                    "tpot_ms": measurements,
                })
    return {"schema": CALIBRATION_SCHEMA, "blocks": blocks}


def test_fit_requires_matrix_and_never_promotes_without_held_out_validation():
    data = _synthetic_calibration_matrix()
    pilot_only = {"schema": CALIBRATION_SCHEMA, "blocks": data["blocks"][:1]}
    try:
        fit_matrix(pilot_only)
    except ValueError as error:
        assert "two models and two mesh shapes" in str(error)
    else:
        raise AssertionError("a one-cell pilot must not be sufficient for fitting")

    profile = fit_matrix(data)

    assert profile["validated"] is False
    assert profile["validation_status"] == "requires_frozen_held_out_evaluation"
    assert profile["coefficients"]["attention_l1_kernel_seconds_per_layer_step"] == pytest.approx(7e-7)
    assert profile["coefficients"]["direct_qkv_kernel_seconds_per_flop"] == pytest.approx(2e-15)
    assert profile["fit"]["feature_rank"] == 2
    assert any("local_bytes_per_second" in item for item in profile["fit"]["terms_not_identified"])


def test_fit_rejects_missing_prompt_group_and_unpaired_repetitions():
    data = _synthetic_calibration_matrix()
    data["blocks"].pop()
    try:
        fit_matrix(data)
    except ValueError as error:
        assert "prompt lengths 256 and 768" in str(error)
    else:
        raise AssertionError("incomplete prompt coverage must be rejected")

    data = _synthetic_calibration_matrix()
    data["blocks"][0]["tpot_ms"][REQUIRED_CANDIDATES[-1]].append(17.0)
    try:
        fit_matrix(data)
    except ValueError as error:
        assert "paired" in str(error)
    else:
        raise AssertionError("unequal repetition counts must be rejected")
