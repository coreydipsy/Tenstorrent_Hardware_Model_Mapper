import json
from experiments.gemma_memory_first_20261026 import resume as r


def test_only_recovered_explicit_runtime_errors_are_deferred(tmp_path):
    log=tmp_path/'failure.log'
    row=dict(status='failed',cleanup_ok=True,log=str(log))
    log.write_text('TT_FATAL: Out of Memory: Not enough space to allocate 123 B')
    assert r.failure_kind(row)=='runtime DRAM out of memory'
    assert r.failure_kind(dict(row,cleanup_ok=False)) is None
    assert r.failure_kind(dict(row,status='ok')) is None
    log.write_text('NotImplementedError: Sliding window not supported for chunked prefill SDPA')
    assert r.failure_kind(row)=='unsupported sliding-window chunked prefill'
    log.write_text('Ethernet heartbeat failed')
    assert r.failure_kind(row) is None


def test_resume_preserves_success_defers_same_config_and_runs_new(tmp_path,monkeypatch):
    b=r.b
    monkeypatch.setattr(b,'GENERATED',tmp_path)
    monkeypatch.setattr(b,'OUT',tmp_path)
    log=tmp_path/'oom.log';log.write_text('TT_FATAL: Out of Memory: Not enough space to allocate')
    old=[dict(id='bad1',model='gemma',case='short',objective='memory_first',status='failed',cleanup_ok=True,log=str(log),reason='oom',repeat=1),
         dict(id='good1',model='gemma',case='short',objective='analytical',status='ok',cleanup_ok=True,log=str(log),reason='',repeat=1)]
    path=tmp_path/'results.jsonl';path.write_text(''.join(json.dumps(x)+'\n' for x in old))
    monkeypatch.setattr(b,'write_status',lambda *a,**k:None)
    monkeypatch.setattr(b,'summarize',lambda rows:(tmp_path/'COMPARISON.md').write_text('ok/attempted'))
    calls=[]
    def execute(item):
        calls.append(item['id'])
        return dict(id=item['id'],model='gemma',case=item['case']['name'],objective=item['objective'],repeat=1,status='ok',reason='',cleanup_ok=True,log=str(log))
    monkeypatch.setattr(b,'execute',execute)
    items=[dict(id=i,model='gemma',case={'name':c},objective=o,repeat=n) for i,c,o,n in
           [('bad1','short','memory_first',1),('good1','short','analytical',1),('bad2','short','memory_first',2),('new','medium','analytical',1)]]
    assert r.continue_run({'runs':items},retry_failed=True)==0
    assert calls==['new']
    journal=[json.loads(x) for x in path.read_text().splitlines()]
    assert journal[:2]==old
    assert journal[2]['status']=='deferred' and journal[2]['attempts']==0
