import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner(tmp_path,monkeypatch):
    script=Path(__file__).resolve().parents[1]/'qwen_default_sampling_20261026/run.py'
    spec=importlib.util.spec_from_file_location('qwen_default',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'OUT',tmp_path)
    for part in ('logs','auto/logs','reference/logs'):(tmp_path/part).mkdir(parents=True,exist_ok=True)
    return module


def test_inherited_host_sampling_and_debug_flags_do_not_leak(runner,monkeypatch):
    for key in ('FORCE_HOST_SAMPLING','FORCE_MESH','TT_METAL_WATCHER','DP_DEBUG_PREFILL_SYNC'):
        monkeypatch.setenv(key,'1')
    env=runner.environment({'environment':{'AUTO_SHARD_OBJECTIVE':'analytical'}})
    assert not any(key in env for key in ('FORCE_HOST_SAMPLING','FORCE_MESH','TT_METAL_WATCHER','DP_DEBUG_PREFILL_SYNC'))
    assert env['AUTO_SHARD_OBJECTIVE']=='analytical'


@pytest.mark.parametrize('cleanup_ok,ready',[(True,True),(False,False),(None,False)])
def test_only_cleaned_up_previous_retry_may_be_bypassed(runner,tmp_path,monkeypatch,cleanup_ok,ready):
    paths=[tmp_path/f'dep{i}.json' for i in range(3)]
    for p in paths:p.write_text(json.dumps({'state':'complete'}))
    paths[-1].write_text(json.dumps({'state':'halted','cleanup_ok':cleanup_ok}))
    monkeypatch.setattr(runner,'DEPENDENCIES',paths)
    assert runner.dependencies_ready()[0] is ready
    paths[0].write_text(json.dumps({'state':'running'}))
    assert runner.dependencies_ready()[0] is False


@pytest.mark.parametrize('reset_fails',[False,True])
def test_hang_cleanup_precedes_next_case_and_defers_failed_configuration(runner,monkeypatch,reset_fails):
    def item(batch,repeat):
        return dict(id=f'g{batch}_r{repeat}',model='qwen',global_batch=batch,micro_batch=batch,
                    dp=1,shape='1x1',repeat=repeat,stage='auto',command=[],environment={})
    plan={'runs':[item(4,1),item(8,1),item(4,2),item(4,3),item(16,1)]}
    monkeypatch.setattr(runner,'validate',lambda plan:None)
    monkeypatch.setattr(runner,'summarize',lambda rows:None)
    events=[]
    def reset(path):
        events.append('reset')
        if reset_fails and len(events)>1:raise RuntimeError('reset failed')
    def attempt(command,**kw):
        batch=kw['global_batch'];events.append(f'run{batch}')
        return SimpleNamespace(ok=batch!=4,metrics=('10','100',str(batch*100)),
                               returncode=124 if batch==4 else 0,log=kw['log'],reason='exhausted')
    monkeypatch.setattr(runner,'reset_devices',reset)
    monkeypatch.setattr(runner,'run_with_recovery',attempt)
    runner.execute(plan)
    state=json.loads((runner.OUT/'status.json').read_text())
    if reset_fails:
        assert events==['reset','run4','reset']
        assert state['state']=='halted' and state['requires_hardware_check']
    else:
        assert events==['reset','run4','reset','run8','run16']
        assert state['state']=='complete_with_gaps'
        assert state['deferred']==['g4_r2','g4_r3']
    rows=runner.read_rows()
    assert rows[0]['status']=='failed'
    assert len(rows)==(1 if reset_fails else 3)
