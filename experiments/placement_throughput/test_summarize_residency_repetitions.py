from experiments.placement_throughput.summarize_residency_repetitions import (
    DRAM_BASELINE,
    _ranking_metrics,
    _spearman,
)


def test_spearman_preserves_ties_and_perfect_order():
    assert _spearman({"a": 1.0, "b": 2.0, "c": 2.0}, {"a": 10.0, "b": 20.0, "c": 20.0}) == 1.0


def test_ranking_metrics_reports_baseline_spread_and_topk():
    measured = {DRAM_BASELINE: 10.0, "r_l1": 9.0, "r_l1_m_l1": 11.0, "r_a_l1": 9.5}
    predicted = {DRAM_BASELINE: 10.2, "r_l1": 9.1, "r_l1_m_l1": 10.8, "r_a_l1": 9.4}
    metrics = _ranking_metrics(measured, predicted)

    assert metrics["all_dram_baseline_median_ms"] == 10.0
    assert metrics["improvement_vs_all_dram"]["r_l1"] == 0.1
    assert metrics["performance_spread_ms"] == 2.0
    assert metrics["top1_selection_accuracy"]
    assert metrics["top3_selection_accuracy"]
    assert metrics["top3_overlap_count"] == 3
    assert metrics["spearman_rank_correlation"] == 1.0
