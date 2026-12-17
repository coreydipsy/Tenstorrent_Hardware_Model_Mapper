"""Reproducibility and zero-measurement-leak check for evaluate_unified_dis_replay."""

import json
from pathlib import Path

from experiments.placement_throughput import evaluate_unified_dis_replay as replay


def test_unified_dis_predictions_are_deterministic_and_match_frozen_manifest(tmp_path):
    frozen = json.loads(Path(replay.DEFAULT_PRED_PATH).read_text())
    out_path = tmp_path / "unified_predictions.json"
    replay.predict_manifest(out_path)
    regenerated = json.loads(out_path.read_text())

    assert regenerated["schema"] == frozen["schema"]
    assert (
        regenerated["frozen_model"]["local_analytical_sha256"]
        == frozen["frozen_model"]["local_analytical_sha256"]
    )
    assert (
        regenerated["frozen_model"]["unfitted_hardware_resources"]
        == frozen["frozen_model"]["unfitted_hardware_resources"]
    )
    assert (
        regenerated["frozen_model"]["calibrated_di_hardware_resources"]
        == frozen["frozen_model"]["calibrated_di_hardware_resources"]
    )
    assert regenerated["di_15_studies"] == frozen["di_15_studies"]
    assert regenerated["one_by_one_residual_s"] == frozen["one_by_one_residual_s"]
    assert regenerated["sensitivity_pre_eval"] == frozen["sensitivity_pre_eval"]
    assert regenerated["multimesh_joint_plans"] == frozen["multimesh_joint_plans"]
