import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from experiments.memory_first_20261025 import run as runner


def test_halted_predecessor_never_releases_queue(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEPENDENCY',tmp_path)
    for state in ('running','recovering','halted'):
        (tmp_path/'status.json').write_text(json.dumps({'state':state}))
        assert runner.dependency_ready({})==(False,state)


def test_completed_predecessor_requires_matching_provenance(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEPENDENCY',tmp_path)
    (tmp_path/'status.json').write_text(json.dumps({'state':'complete_with_failures'}))
    for name in ('manifest.json','source.patch'): (tmp_path/name).write_text('frozen')
    plan={'dependency_manifest_sha256':runner.digest(tmp_path/'manifest.json'),
          'dependency_source_sha256':runner.digest(tmp_path/'source.patch')}
    assert runner.dependency_ready(plan)==(True,'complete_with_failures')
    (tmp_path/'source.patch').write_text('changed')
    with pytest.raises(RuntimeError,match='provenance'): runner.dependency_ready(plan)


def test_recovery_is_bounded_and_preserves_attempts(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'GENERATED',tmp_path)
    (tmp_path/'logs').mkdir()
    monkeypatch.setattr(runner,'execution_command',lambda item:item['command'])
    monkeypatch.setattr(runner.validation,'devices_idle',lambda:None)
    monkeypatch.setattr(runner.validation,'environment',lambda *a:{})
    monkeypatch.setattr(runner.validation,'parse_result',lambda *a:{'status':'failed','reason':'timeout'})
    monkeypatch.setattr(runner.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=124))
    resets=[]
    monkeypatch.setattr(runner,'reset_devices',lambda log:resets.append(log))
    row=runner.execute({'id':'test','command':['false'],'objective':'analytical'})
    assert row['attempts']==3 and row['status']=='failed'
    assert len(resets)==2 and len(list((tmp_path/'logs').glob('*.log')))==3


def test_reuse_validates_existing_log_and_identical_prompts():
    # Read-only check against the frozen prepared matrix and first completed auto run.
    plan=json.loads((runner.GENERATED/'manifest.json').read_text())
    item=next(x for x in plan['runs'] if x['id']=='llama_short_analytical_r1')
    row=runner.reusable(item,plan)
    assert row is not None and row['reused'] and row['status']=='ok'
    assert runner.reusable(dict(item,objective='memory_first'),plan) is None


def test_prompt_staging_preserves_manifest_and_rejects_changed_inputs(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'CHECKOUT',tmp_path/'checkout')
    source=tmp_path/'runtime'/'128.json'
    source.parent.mkdir();source.write_text('[{"prompt":"test"}]')
    command=['python','-m','pytest','test.py','--input_prompts',str(source)]
    item={'command':command,'model':'llama'}
    executed=runner.execution_command(item)
    assert command[-1]==str(source)
    assert Path(executed[-1]).is_relative_to(runner.CHECKOUT)
    assert Path(executed[-1]).read_bytes()==source.read_bytes()
    source.write_text('changed')
    with pytest.raises(RuntimeError,match='staged prompt differs'):
        runner.execution_command(item)


def test_retry_failed_retains_journal_and_skips_success(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'GENERATED',tmp_path)
    path=tmp_path/'results.jsonl'
    old=[dict(id='good',status='ok',reused=True,reason=''),dict(id='bad',status='failed',reused=False,reason='setup')]
    path.write_text(''.join(json.dumps(row)+'\n' for row in old))
    monkeypatch.setattr(runner,'reusable',lambda *a:None)
    calls=[]
    def execute(item):
        calls.append(item['id'])
        return dict(id=item['id'],status='ok',reused=False,reason='')
    monkeypatch.setattr(runner,'execute',execute)
    summaries=[]
    monkeypatch.setattr(runner,'summarize',lambda rows:summaries.append(rows))
    runner.run({'runs':[{'id':'good'},{'id':'bad'},{'id':'new'}]},retry_failed=True)
    assert calls==['bad','new']
    journal=[json.loads(s) for s in path.read_text().splitlines()]
    assert journal[:2]==old and len(journal)==4
    assert len(summaries[-1])==3 and all(r['status']=='ok' for r in summaries[-1])


def test_reused_success_does_not_hide_consecutive_hardware_failures(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'GENERATED',tmp_path)
    monkeypatch.setattr(runner,'summarize',lambda rows:None)
    monkeypatch.setattr(runner,'reusable',lambda item,plan:dict(id=item['id'],status='ok',reused=True,reason='') if item['id']=='reuse' else None)
    calls=[]
    def execute(item):
        calls.append(item['id'])
        return dict(id=item['id'],status='failed',reused=False,reason='failed')
    monkeypatch.setattr(runner,'execute',execute)
    assert runner.run({'runs':[{'id':x} for x in ('bad1','reuse','bad2','never')]})==1
    assert calls==['bad1','bad2']


def test_setup_failure_does_not_reset_devices(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'GENERATED',tmp_path)
    (tmp_path/'logs').mkdir()
    monkeypatch.setattr(runner,'execution_command',lambda item:['false'])
    monkeypatch.setattr(runner.validation,'devices_idle',lambda:None)
    monkeypatch.setattr(runner.validation,'environment',lambda *a:{})
    monkeypatch.setattr(runner.validation,'parse_result',lambda *a:{'status':'failed','reason':'process exit 1'})
    def fail(*a,**kw):
        kw['stdout'].write("ValueError: option names {'--tt-arch'} already added\n")
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(runner.subprocess,'run',fail)
    def forbidden(*a): raise AssertionError('setup failures must not reset hardware')
    monkeypatch.setattr(runner,'reset_devices',forbidden)
    row=runner.execute({'id':'test','objective':'memory_first'})
    assert row['attempts']==1 and 'pytest setup failure' in row['reason']
    assert 'process exit 1' in row['reason']
