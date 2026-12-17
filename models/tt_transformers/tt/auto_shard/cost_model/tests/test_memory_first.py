"""CPU regressions for lexicographic selection and uncalibrated communication."""
from types import SimpleNamespace
import pytest
from models.tt_transformers.tt.auto_shard.cost_model import memory_first as h, mesh_selection as mesh, cost_models
from models.tt_transformers.tt.auto_shard.cost_model.sharding import Placement, MLPShapes, AttentionShapes

@pytest.fixture(autouse=True)
def objective(monkeypatch):
    monkeypatch.setenv('AUTO_SHARD_OBJECTIVE','memory_first')
    monkeypatch.setenv('AUTO_DP','0')
    monkeypatch.delenv('FORCE_MESH',raising=False)


def test_chip_count_precedes_communication_and_counts_replicas():
    assert h.ranking_key((1,1),1,100) < h.ranking_key((1,2),1,0)
    assert h.ranking_key((1,2),1,100) < h.ranking_key((1,1),4,0)
    assert h.ranking_key((2,2),1,1) < h.ranking_key((1,4),1,2)


def test_collective_volume_and_bandwidth():
    shapes=MLPShapes(dim=128,hidden_dim=256)
    p=Placement(1,None)
    # Two participants, 10 BF16 output vectors, one row all-reduce.
    assert h.communication_cost(p,shapes,(1,2),[0,100],10) == pytest.approx(25.6)
    assert h.communication_cost(p,shapes,(1,2),[0,200],10) == pytest.approx(12.8)
    assert h.communication_cost(Placement(None,None),shapes,(1,1),[0,0],10)==0
    assert h.communication_cost(p,shapes,(1,2),[0,100],0)==0


def test_no_calibrated_terms_and_live_matches_host(monkeypatch):
    def forbidden(*a,**k): raise AssertionError('calibrated function called')
    monkeypatch.setattr(mesh,'fixed_decode_cost',forbidden)
    monkeypatch.setattr(cost_models,'placement_cost',forbidden)
    monkeypatch.setattr(cost_models,'cost_model_analytical',forbidden)
    monkeypatch.setattr(mesh,'placement_cost',forbidden)
    model=mesh.ModelShapes(AttentionShapes(32,8,128,4096,6144),MLPShapes(4096,14336),32,128256)
    value,chosen=mesh.mesh_cost((1,2),model,128,128)
    assert value>0
    for kind,shapes in (('attn',model.attn),('mlp',model.mlp)):
        placements=(mesh.legal_correct_placements(shapes,(1,2)) if kind=='attn' else mesh.legal_mlp_placements(shapes,(1,2)))
        placements=mesh._drop_all_replicated(placements,(1,2))
        live=cost_models.cost_model(None,placements,shapes,(1,2),128,128)
        assert live==chosen[kind]


def test_reject_illegal_smallest_and_choose_next(monkeypatch):
    monkeypatch.setattr(mesh,'model_shapes',lambda: object())
    def cost(shape,*a,**k):
        if shape==(1,1): raise ValueError('does not fit')
        return {(1,2):100,(2,2):0.1,(1,4):0.01}[shape],{}
    monkeypatch.setattr(mesh,'mesh_cost',cost)
    assert mesh.select_mesh_plan().shape==(1,2)


def test_zero_communication_single_chip_is_valid(monkeypatch):
    monkeypatch.setattr(mesh,'model_shapes',lambda: object())
    monkeypatch.setattr(mesh,'mesh_cost',lambda *a,**k:(0,{}))
    assert mesh.select_mesh_plan().shape==(1,1)


def test_equal_chips_choose_bandwidth_cost(monkeypatch):
    monkeypatch.setattr(mesh,'model_shapes',lambda: object())
    def cost(shape,*a,**k):
        if shape in ((1,1),(1,2)): raise ValueError('does not fit')
        return (1 if shape==(2,2) else 2),{}
    monkeypatch.setattr(mesh,'mesh_cost',cost)
    assert mesh.select_mesh_plan().shape==(2,2)


def test_global_batch_uses_total_active_chips(monkeypatch):
    monkeypatch.setenv('AUTO_DP','1')
    monkeypatch.setattr(mesh,'mesh_cost',lambda shape,*a,**k:(100/(shape[0]*shape[1]),{}))
    ranked=mesh.rank_global_batch(8,model=object())
    assert (ranked[0][0].shape,ranked[0][0].max_split)==((1,1),1)


def test_invalid_objective_fails_explicitly(monkeypatch):
    monkeypatch.setenv('AUTO_SHARD_OBJECTIVE','typo')
    with pytest.raises(ValueError,match='unknown'): h.enabled()


@pytest.mark.parametrize('selector', ['memory_first', 'max_tp'])
def test_context_path_never_calls_calibrated_functions(monkeypatch, selector):
    from models.tt_transformers.tt.auto_shard.cost_model.workload import Workload, SequenceWorkload, AttentionLayer
    monkeypatch.setenv('AUTO_SHARD_OBJECTIVE', selector)
    def forbidden(*a,**k): raise AssertionError('calibrated path called')
    monkeypatch.setattr(mesh,'placement_costs',forbidden)
    monkeypatch.setattr(mesh,'fixed_decode_cost',forbidden)
    monkeypatch.setattr(mesh,'host_replica_sync_cost',forbidden)
    monkeypatch.setattr(mesh,'placement_cost',forbidden)
    model=mesh.ModelShapes(AttentionShapes(32,8,128,4096,6144),MLPShapes(4096,14336),2,128256)
    w=Workload(((SequenceWorkload(128,128,128),),),128,attention_layers=(AttentionLayer(),)*2)
    context,chosen=mesh.mesh_cost((1,2),model,workload=w)
    legacy,_=mesh.mesh_cost((1,2),model,128,128)
    assert context==pytest.approx(legacy)
    assert context>0


def test_live_cache_separates_objectives(monkeypatch):
    from models.tt_transformers.tt.auto_shard.cost_model import sharding
    monkeypatch.setattr(sharding, '_CACHE', {})
    calls=[]
    def select(*a, **k):
        calls.append(h.enabled())
        return SimpleNamespace(placement=str(h.enabled()))
    monkeypatch.setattr(sharding, '_select_sharding', select)
    args=(object(), MLPShapes(128,256), (1,2))
    sharding.select_sharding(*args)
    monkeypatch.setenv('AUTO_SHARD_OBJECTIVE','analytical')
    sharding.select_sharding(*args)
    sharding.select_sharding(*args)
    assert calls == [True, False]
