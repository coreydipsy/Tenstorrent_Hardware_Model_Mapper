"""Max-TP maximizes TP, prefers 1x4, and retains legal communication placements."""
from types import SimpleNamespace
import pytest
from models.tt_transformers.tt.auto_shard.cost_model import memory_first as h, mesh_selection as mesh, cost_models, sharding


@pytest.fixture(autouse=True)
def objective(monkeypatch):
    monkeypatch.setenv('AUTO_SHARD_OBJECTIVE', 'max_tp')
    monkeypatch.setenv('AUTO_DP', '0')
    monkeypatch.delenv('FORCE_MESH', raising=False)


def test_tp_precedes_communication_and_does_not_count_dp_replicas():
    assert h.ranking_key((1,4),1,100) < h.ranking_key((1,2),1,0)
    assert h.ranking_key((1,2),1,100) < h.ranking_key((1,1),4,0)
    assert h.ranking_key((1,4),1,100) < h.ranking_key((2,2),1,1)
    assert h.ranking_key((1,8),1,100) < h.ranking_key((1,4),1,0)


def test_prefer_1x4_and_fall_back_to_largest_legal_mesh(monkeypatch):
    monkeypatch.setattr(mesh, 'model_shapes', lambda: object())
    costs={(1,1):0, (1,2):1, (2,2):20, (1,4):30}
    def cost(shape,*a,**k):
        if shape not in costs: raise ValueError('illegal')
        return costs[shape],{}
    monkeypatch.setattr(mesh, 'mesh_cost', cost)
    assert mesh.select_mesh_plan().shape == (1,4)
    del costs[(1,4)]
    assert mesh.select_mesh_plan().shape == (2,2)
    del costs[(2,2)]
    assert mesh.select_mesh_plan().shape == (1,2)


def test_communication_and_placements_identical_to_memory_first(monkeypatch):
    def forbidden(*a,**k): raise AssertionError('calibrated cost called')
    monkeypatch.setattr(mesh,'fixed_decode_cost',forbidden)
    monkeypatch.setattr(mesh,'placement_cost',forbidden)
    monkeypatch.setattr(cost_models,'placement_cost',forbidden)
    monkeypatch.setattr(cost_models,'cost_model_analytical',forbidden)
    model=mesh.ModelShapes(sharding.AttentionShapes(32,8,128,4096,6144),sharding.MLPShapes(4096,14336),32,128256)
    for shape in mesh.PLANS:
        score,chosen=mesh.mesh_cost(shape,model,128,128)
        for kind,shapes in (('attn',model.attn),('mlp',model.mlp)):
            placements=mesh.legal_correct_placements(shapes,shape) if kind=='attn' else mesh.legal_mlp_placements(shapes,shape)
            placements=mesh._drop_all_replicated(placements,shape)
            assert cost_models.cost_model(None,placements,shapes,shape,128,128)==chosen[kind]
        monkeypatch.setenv('AUTO_SHARD_OBJECTIVE','memory_first')
        assert mesh.mesh_cost(shape,model,128,128)==(score,chosen)
        monkeypatch.setenv('AUTO_SHARD_OBJECTIVE','max_tp')


def test_global_batch_maximizes_tp_not_total_chips(monkeypatch):
    monkeypatch.setenv('AUTO_DP','1')
    monkeypatch.setattr(mesh,'mesh_cost',lambda *a,**k:(0,{}))
    ranked=mesh.rank_global_batch(8,model=object())
    assert ranked[0][0].shape == (1,4)


def test_cache_separates_all_three_objectives(monkeypatch):
    monkeypatch.setattr(sharding,'_CACHE',{})
    calls=[]
    def select(*a,**k):
        calls.append(h.objective())
        return SimpleNamespace(placement=h.objective())
    monkeypatch.setattr(sharding,'_select_sharding',select)
    args=(object(), sharding.MLPShapes(128,256), (1,2))
    for obj in ('memory_first','max_tp','analytical','max_tp'):
        monkeypatch.setenv('AUTO_SHARD_OBJECTIVE',obj)
        sharding.select_sharding(*args)
    assert calls==['memory_first','max_tp','analytical']
