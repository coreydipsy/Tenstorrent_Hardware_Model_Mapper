# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh
from models.tt_transformers.tt.auto_shard.cost_model.sharding import AttentionShapes, MLPShapes
from models.tt_transformers.tt.auto_shard.cost_model.workload import AttentionLayer, SequenceWorkload, Workload
from models.tt_transformers.tt.mlp_padding import mlp_padding_cores, padded_mlp_width


def qwen():
    return mesh.ModelShapes(AttentionShapes(28, 4, 128, 3584, 4608), MLPShapes(3584, 18944), 28, 152064, 16)


def test_padding_matches_executed_dimensions_and_override(monkeypatch):
    monkeypatch.delenv("PAD_MLP_CORES", raising=False)
    assert mlp_padding_cores("Qwen2.5-7B") == 16
    assert [padded_mlp_width(18944, 16, n) for n in (1, 2, 4)] == [18944, 19456, 20480]
    monkeypatch.setenv("PAD_MLP_CORES", "0")
    assert mlp_padding_cores("Qwen2.5-7B") == 0
    assert padded_mlp_width(18944, 0, 4) == 18944
    assert qwen().mlp.hidden_dim == 18944  # candidate adaptation must not mutate checkpoint shapes


@pytest.mark.parametrize("relative", ["Qwen2.5-7B", "models--Qwen--Qwen2.5-7B/snapshots/revision"])
def test_local_config_paths_keep_model_padding_metadata(monkeypatch, tmp_path, relative):
    from types import SimpleNamespace
    from transformers import AutoConfig

    config = dict(
        hidden_size=3584,
        num_attention_heads=28,
        num_key_value_heads=4,
        intermediate_size=18944,
        num_hidden_layers=28,
        vocab_size=152064,
    )
    monkeypatch.setenv("HF_MODEL", str(tmp_path / relative))
    monkeypatch.delenv("PAD_MLP_CORES", raising=False)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a: SimpleNamespace(to_dict=lambda: config))
    assert mesh.model_shapes().mlp_padding_cores == 16


def test_bandwidth_matches_logged_parent_fabric_normalization(monkeypatch):
    monkeypatch.setenv("AUTO_DP", "1")
    plans = list(mesh.global_batch_candidates(4))
    single = next(p for p in plans if p.shape == (1, 2) and p.max_split == 1)
    copies = next(p for p in plans if p.shape == (1, 2) and p.max_split == 2)
    assert mesh._beta(single.shape, single)[1] == mesh.BETA
    assert mesh._beta(copies.shape, copies)[1] == mesh.BETA / 4
    assert mesh._beta((2, 2)) == [mesh.BETA, mesh.BETA / 4]
    assert mesh._beta((1, 4)) == [mesh.BETA, mesh.BETA / 4]


def test_replica_sync_is_host_only_and_not_per_layer(monkeypatch):
    monkeypatch.delenv("FORCE_HOST_SAMPLING", raising=False)
    model = qwen()
    assert mesh.host_replica_sync_cost((1, 2), model, 1) == 0
    assert mesh.host_replica_sync_cost((1, 2), model, 4) == 3 * mesh._HOST_EXTRA_REPLICA_S
    assert mesh.host_replica_sync_cost((1, 2), replace(model, n_layers=1), 4) == mesh.host_replica_sync_cost(
        (1, 2), model, 4
    )
    assert mesh.host_replica_sync_cost((1, 4), model, 2) == 0
    monkeypatch.setenv("FORCE_HOST_SAMPLING", "1")
    assert mesh.host_replica_sync_cost((1, 4), model, 2) > 0


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32, 64, 128])
def test_default_qwen_ranking_recovers_measured_dp_winners(monkeypatch, batch):
    monkeypatch.setenv("AUTO_DP", "1")
    monkeypatch.delenv("FORCE_HOST_SAMPLING", raising=False)
    model = qwen()

    def workload(copies):
        return Workload(
            (tuple(SequenceWorkload(99, 128, 99) for _ in range(batch)),),
            200,
            copies,
            (AttentionLayer(),) * 28,
            ((1, 4096), (2, 4096), (4, 4096)),
        )

    ranked = mesh.rank_global_batch(batch, workload, 1024, model)
    expected = ((1, 2), 1) if batch <= 32 else ((1, 2), 2) if batch == 64 else ((1, 1), 4)
    assert (ranked[0][0].shape, ranked[0][0].max_split) == expected


def test_small_prediction_differences_do_not_spend_extra_chips():
    small = replace(mesh.PLANS[(1, 2)], max_split=1)
    large = replace(mesh.PLANS[(2, 2)], max_split=1)
    assert mesh._rank_candidates([(large, 1.0, {}), (small, 1.005, {})])[0][0] == small
    assert mesh._rank_candidates([(large, 1.0, {}), (small, 1.02, {})])[0][0] == large
