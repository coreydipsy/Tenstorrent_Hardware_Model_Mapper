"""CPU checks for the fixed-mesh load-balancing baseline."""

import pytest

from models.tt_transformers.tt.auto_shard.cost_model import cost_models, memory_first, mesh_selection
from models.tt_transformers.tt.auto_shard.cost_model.sharding import AttentionShapes, MLPShapes, Placement


@pytest.fixture(autouse=True)
def fixed_mesh_objective(monkeypatch):
    monkeypatch.setenv("AUTO_SHARD_OBJECTIVE", "fixed_mesh_lb")
    monkeypatch.setenv("AUTO_DP", "0")
    monkeypatch.delenv("FORCE_MESH", raising=False)


def test_useful_shards_precede_communication():
    shapes = MLPShapes(256, 1024)
    placements = [Placement(0, 1), Placement(1, None)]
    bandwidth = (10e9, 40e9)
    assert memory_first.communication_cost(placements[0], shapes, (2, 2), bandwidth, 128) > (
        memory_first.communication_cost(placements[1], shapes, (2, 2), bandwidth, 128)
    )
    assert memory_first.select_placement(placements, shapes, (2, 2), bandwidth, 128) == placements[0]
    assert memory_first.useful_shards(placements[0], (2, 2)) == 4
    assert memory_first.useful_shards(placements[1], (2, 2)) == 2


def test_bandwidth_breaks_equal_shard_tie():
    shapes = MLPShapes(256, 1024)
    placements = [Placement(0, 1), Placement(1, 0)]
    assert memory_first.select_placement(placements, shapes, (2, 2), (10e9, 40e9), 128) == placements[0]
    assert memory_first.select_placement(placements, shapes, (2, 2), (40e9, 10e9), 128) == placements[1]


def test_preopen_and_live_select_same_legal_placements_without_calibration(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("calibrated selector was called")

    monkeypatch.setattr(mesh_selection, "placement_cost", forbidden)
    monkeypatch.setattr(mesh_selection, "fixed_decode_cost", forbidden)
    monkeypatch.setattr(cost_models, "cost_model_analytical", forbidden)
    model = mesh_selection.ModelShapes(AttentionShapes(32, 8, 128, 4096, 6144), MLPShapes(4096, 14336), 32, 128256)
    _, chosen = mesh_selection.mesh_cost((2, 2), model, 128, 128)
    for kind, shapes in (("attn", model.attn), ("mlp", model.mlp)):
        placements = (
            mesh_selection.legal_correct_placements(shapes, (2, 2))
            if kind == "attn"
            else mesh_selection.legal_mlp_placements(shapes, (2, 2))
        )
        placements = mesh_selection._drop_all_replicated(placements, (2, 2))
        assert cost_models.cost_model(None, placements, shapes, (2, 2), 128, 128) == chosen[kind]


def test_auto_mesh_requires_force_mesh(monkeypatch):
    with pytest.raises(ValueError, match="requires FORCE_MESH"):
        mesh_selection.select_mesh_plan()
    monkeypatch.setenv("FORCE_MESH", "2x2")
    monkeypatch.setattr(
        mesh_selection,
        "model_shapes",
        lambda: mesh_selection.ModelShapes(AttentionShapes(32, 8, 128, 4096, 6144), MLPShapes(4096, 14336), 32, 128256),
    )
    assert mesh_selection.select_mesh_plan((128, 128)).shape == (2, 2)


def test_auto_mesh_disallows_auto_dp(monkeypatch):
    monkeypatch.setenv("FORCE_MESH", "2x2")
    monkeypatch.setenv("AUTO_DP", "1")
    with pytest.raises(ValueError, match="requires AUTO_DP=0"):
        mesh_selection.select_mesh_plan()
