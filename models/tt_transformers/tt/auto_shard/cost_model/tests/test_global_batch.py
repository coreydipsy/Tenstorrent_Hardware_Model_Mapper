# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests: no model downloads or accelerator operations."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.setenv("AUTO_DP", "1")
    monkeypatch.delenv("FORCE_MESH", raising=False)
    monkeypatch.setattr(mesh, "PLANS", dict(mesh.PLANS))


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32, 64, 128])
def test_candidates_preserve_global_batch_and_open_correct_parent(batch):
    candidates = list(mesh.global_batch_candidates(batch))
    assert candidates
    for plan in candidates:
        assert plan.micro_batch * plan.max_split == batch
        assert plan.micro_batch in {1, 2, 4, 8, 16, 32}
        if plan.max_split > 1:
            parent = mesh.PLANS[plan.dp_source]
            effective_shape = parent.submesh or (
                (1, parent.open_shape) if isinstance(parent.open_shape, int) else parent.open_shape
            )
            assert effective_shape == (1, plan.shape[1] * plan.max_split)
            assert (plan.open_shape, plan.submesh, plan.descriptor) == (
                parent.open_shape, parent.submesh, parent.descriptor
            )


def test_large_batches_drop_unsupported_micro_batches():
    assert {(p.shape, p.max_split) for p in mesh.global_batch_candidates(64)} == {
        ((1, 1), 2), ((1, 1), 4), ((1, 2), 2)
    }
    assert [(p.shape, p.max_split, p.micro_batch) for p in mesh.global_batch_candidates(128)] == [
        ((1, 1), 4, 32)
    ]


@pytest.mark.parametrize("batch", [0, -1, True, 4.5])
def test_invalid_global_batch(batch):
    with pytest.raises(ValueError, match="positive integer"):
        list(mesh.global_batch_candidates(batch))


@pytest.mark.parametrize("batch", [3, 256])
def test_no_supported_division(batch):
    with pytest.raises(ValueError, match="no supported"):
        mesh.rank_global_batch(batch, model=object())


def test_auto_dp_off_does_not_create_replicas(monkeypatch):
    monkeypatch.delenv("AUTO_DP")
    assert all(p.max_split == 1 and p.micro_batch == 8 for p in mesh.global_batch_candidates(8))
    assert not list(mesh.global_batch_candidates(64))


def test_ranking_uses_candidate_micro_batch_and_completion_time(monkeypatch):
    calls = []
    def cost(shape, model, prefill, decode, memory, batch, *, normalize_by_dp, plan):
        calls.append((shape, batch, normalize_by_dp))
        # A compute-heavy example should reward multiple replicas at their lower micro batch.
        return batch * 10 + shape[0] * shape[1], {}
    monkeypatch.setattr(mesh, "mesh_cost", cost)
    ranked = mesh.rank_global_batch(8, model=object())
    assert (ranked[0][0].shape, ranked[0][0].max_split, ranked[0][0].micro_batch) == ((1, 1), 4, 2)
    assert all(not normalized for _, _, normalized in calls)
    assert {(shape, batch) for shape, batch, _ in calls} >= {((1, 4), 8), ((1, 2), 4), ((1, 1), 2)}


def test_mesh_cost_does_not_divide_fixed_global_latency(monkeypatch):
    monkeypatch.setattr(mesh, "_best_placement", lambda *a: (None, 2.0))
    monkeypatch.setattr(mesh, "fixed_decode_cost", lambda *a: 1.0)
    monkeypatch.setattr(mesh, "host_replica_sync_cost", lambda *a: 0.0)
    mesh.apply_max_splits(mesh.mesh_splits())
    model = SimpleNamespace(attn=None, mlp=None, n_layers=3)
    legacy, _ = mesh.mesh_cost((1, 1), model, decode_steps=2)
    fixed, _ = mesh.mesh_cost((1, 1), model, decode_steps=2, normalize_by_dp=False)
    assert fixed == 14.0
    assert legacy == fixed / 4


def test_memory_checked_at_candidate_batch_and_rejected_candidates_skipped(monkeypatch):
    seen = []
    monkeypatch.setattr(mesh, "default_memory_params", lambda model, batch, seq: (batch, seq))
    def cost(shape, model, prefill, decode, memory, batch, **kwargs):
        seen.append(memory)
        assert memory == (batch, 1024)
        raise ValueError("does not fit")
    monkeypatch.setattr(mesh, "mesh_cost", cost)
    with pytest.raises(ValueError, match="no candidate mesh can hold"):
        mesh.rank_global_batch(8, max_seq_len=1024, model=object())
    assert {b for b, _ in seen} == {2, 4, 8}


def test_forced_mesh_still_ranks_its_dp_degrees(monkeypatch):
    monkeypatch.setattr(mesh, "mesh_cost", lambda *a, **kw: (1.0, {}))
    ranked = mesh.rank_global_batch(8, model=object(), shape=(1, 1))
    assert {p.max_split for p, _, _ in ranked} == {1, 2, 4}


@pytest.mark.parametrize("copies,micro", [(1, 8), (2, 4), (4, 2)])
def test_demo_applies_both_selected_parameters(copies, micro):
    # Extract the pure helper without importing the device-backed demo stack.
    demo = Path(__file__).resolve().parents[4] / "demo/simple_text_demo_auto_shard.py"
    tree = ast.parse(demo.read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_selected_plan")
    namespace = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(demo), "exec"), namespace)
    plan = SimpleNamespace(micro_batch=micro, max_split=copies)
    options = {"batch_size": 1, "data_parallel": 4}
    namespace["_apply_selected_plan"](options, plan)
    assert options == {"batch_size": micro, "data_parallel": copies}
