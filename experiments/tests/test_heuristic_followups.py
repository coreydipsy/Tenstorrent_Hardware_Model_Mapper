"""Queue gating and experiment controls for the heuristic follow-ups."""
import json
from pathlib import Path
import pytest
from experiments.heuristic_followups_20261028 import run as r


def plan():
    return json.loads((r.GENERATED/'manifest.json').read_text())


@pytest.mark.parametrize('state', ['running','queued','halted','paused','unavailable'])
def test_unfinished_predecessor_does_not_release_queue(tmp_path,state):
    p=tmp_path/'status.json';p.write_text(json.dumps({'state':state}))
    assert r.ready({'dependencies':[str(p)]})[0] is False


def test_all_predecessors_must_finish(tmp_path):
    a=tmp_path/'a.json';b=tmp_path/'b.json'
    a.write_text('{"state":"complete"}')
    p={'dependencies':[str(a),str(b)]}
    assert not r.ready(p)[0]
    b.write_text('{"state":"halted"}')
    assert not r.ready(p)[0]
    b.write_text('{"state":"complete_with_failures"}')
    assert r.ready(p)[0]


def test_default_sampling_clears_inherited_overrides(monkeypatch):
    monkeypatch.setenv('FORCE_HOST_SAMPLING','1')
    monkeypatch.setenv('FORCE_MESH','1x4')
    monkeypatch.setenv('PAD_MLP_CORES','999')
    p=plan();r.validate(p)
    for item in p['runs']:
        env=r.b.validation.environment(item,r.ROOT)
        assert 'FORCE_MESH' not in env and 'PAD_MLP_CORES' not in env
        if item['model']=='qwen':assert 'FORCE_HOST_SAMPLING' not in env
        else:assert env['FORCE_HOST_SAMPLING']=='1'


def test_transformation_preserves_workload_and_prompt_bytes():
    p=plan()
    originals={x['id']:x for name in p['source_manifests'] for x in json.loads(Path(name).read_text())['runs']}
    for item in p['runs']:
        old=originals[item['source_id']]
        assert item['case']==old['case'] and item['expected']==old['expected']
        a=list(item['command']);b=list(old['command'])
        index=a.index('--input_prompts')+1
        assert Path(a[index]).read_bytes()==Path(b[index]).read_bytes()
        a[index]=b[index]='<prompt>'
        assert a==b


def test_parser_requires_objective_audited_mesh_and_valid_timings(monkeypatch):
    item=next(x for x in plan()['runs'] if x['model']=='qwen' and x['objective']=='max_tp')
    monkeypatch.setattr(r,'audit_rows',lambda:[{'id':item['id'],'plan':{'shape':[2,2]}}])
    log='''1 passed
    auto-shard: prepared DP=1, 1 batches, prompt tokens min=128, max=128, mean=128.00; cost workload prefill_len=128.0, decode_steps=128
    auto-mesh: objective=max_tp
    auto-mesh: spread 0.00% -> picked (2, 2)
    Average speed: 20ms @ 50 tok/s/user (50 tok/s throughput)
    Average Time to First Token (TTFT): 200ms
    '''
    assert r.parse_result(item,log,0)['status']=='ok'
    for bad in (log.replace('objective=max_tp','objective=analytical'),log.replace('(2, 2)','(1, 4)'),log.replace('TTFT): 200ms','TTFT): 0ms')):
        assert r.parse_result(item,bad,0)['status']=='failed'
    assert r.parse_result(item,log,1)['status']=='failed'
