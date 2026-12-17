import json
from types import SimpleNamespace
import pytest
from experiments.gemma_memory_first_20261026 import execution as e

@pytest.fixture
def harness(tmp_path,monkeypatch):
    b=e.baseline
    monkeypatch.setattr(b,'GENERATED',tmp_path)
    (tmp_path/'logs').mkdir()
    monkeypatch.setattr(b.validation,'devices_idle',lambda:None)
    monkeypatch.setattr(b.validation,'environment',lambda *a:{})
    monkeypatch.setattr(b,'execution_command',lambda item:['python','-m','pytest'])
    monkeypatch.setattr(b.validation,'parse_result',lambda item,data,rc:dict(id=item['id'],status='ok' if rc==0 else 'failed',reason='' if rc==0 else 'exit failed'))
    events=[]
    monkeypatch.setattr(e,'status',lambda state,**k:events.append((state,k)))
    resets=[]
    monkeypatch.setattr(e,'reset_devices',lambda log:resets.append(log))
    monkeypatch.setattr(e,'heartbeat_check',lambda *a:True)
    return tmp_path,dict(id='test',objective='analytical',command=['python']),events,resets


def test_heartbeat_failure_skips_model_and_resets_every_attempt(harness,monkeypatch):
    path,item,events,resets=harness
    monkeypatch.setattr(e,'heartbeat_check',lambda *a:False)
    def forbidden(*a):raise AssertionError('unhealthy hardware must not start model')
    monkeypatch.setattr(e,'tracked_process',forbidden)
    row=e.execute(item)
    assert row['status']=='failed' and row['attempts']==3
    assert len(resets)==3 and row['cleanup_ok']
    assert len((path/'attempts.jsonl').read_text().splitlines())==3


def test_retry_tracks_and_uses_fresh_cache(harness,monkeypatch):
    path,item,events,resets=harness
    commands=[];caches=[]
    def run(cmd,env,*args):
        commands.append(cmd);caches.append(env['TT_CACHE_PATH'])
        return 124 if len(commands)==1 else 0
    monkeypatch.setattr(e,'tracked_process',run)
    row=e.execute(item)
    assert row['status']=='ok' and row['attempts']==2 and len(resets)==1
    assert len(set(caches))==2
    assert all('--timeout=1800' in c and '30m' in c for c in commands)


def test_setup_failure_does_not_reset(harness,monkeypatch):
    path,item,events,resets=harness
    def run(cmd,env,stream,*args):
        stream.write("ValueError: option names {'--tt-arch'} already added\n")
        return 1
    monkeypatch.setattr(e,'tracked_process',run)
    row=e.execute(item)
    assert row['attempts']==1 and 'pytest setup failure' in row['reason'] and not resets


def test_refused_reset_stops_and_retains_failed_attempt(harness,monkeypatch):
    path,item,events,resets=harness
    monkeypatch.setattr(e,'tracked_process',lambda *a:1)
    def fail(*a):raise RuntimeError('devices busy')
    monkeypatch.setattr(e,'reset_devices',fail)
    row=e.execute(item)
    assert not row['cleanup_ok'] and row['attempts']==1
    assert 'recovery stopped:' in row['reason']
    assert len((path/'attempts.jsonl').read_text().splitlines())==1


def test_failed_heartbeat_text_rejected_even_when_marker_present(harness,monkeypatch):
    path,item,events,resets=harness
    # Exercise the real helper, overriding the fixture stub.
    import importlib.util
    spec=importlib.util.spec_from_file_location('gemma_heartbeat_test',e.__file__)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def run(cmd,**kw):
        kw['stdout'].write('ETH heartbeat timed out\nETH_HEARTBEAT_CHECK_PASSED\n')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess,'run',run)
    assert not module.heartbeat_check(item,{},path/'probe.log')


def test_tracker_refreshes_while_process_runs(harness,monkeypatch):
    path,item,events,resets=harness
    class Process:
        pid=12345
        waits=0
        def __enter__(self):return self
        def __exit__(self,*a):return False
        def wait(self,timeout=None):
            self.waits+=1
            if self.waits==1:raise e.subprocess.TimeoutExpired('test',timeout)
            return 0
    monkeypatch.setattr(e.subprocess,'Popen',lambda *a,**k:Process())
    log=path/'run.log';log.write_text('progress')
    with log.open('a') as stream:
        assert e.tracked_process(['test'],{},stream,item,1,log)==0
    running=[d for state,d in events if state=='running']
    assert len(running)==2
    assert all(r['pid']==12345 and r['log_size_bytes']==8 for r in running)
