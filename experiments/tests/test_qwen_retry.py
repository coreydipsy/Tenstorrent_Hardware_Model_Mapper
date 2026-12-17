import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1]/'global_batch_auto_20261023/retry_qwen64.py'
    spec = importlib.util.spec_from_file_location('qwen_retry', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'OUT', tmp_path)
    monkeypatch.setattr(module, 'RUN', tmp_path/'retry')
    module.RUN.mkdir()
    return module


@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_exhausted_hang_stops_repetitions_and_preserves_results(runner, monkeypatch, cleanup_fails):
    csv_path = runner.OUT/'measurements.csv'
    original = 'id,status\nllama_g64_auto_r1,ok\nqwen_g64_auto_r1,failed\n'
    csv_path.write_text(original)
    resets, attempts = [], []

    def reset(path):
        resets.append(path)
        if cleanup_fails and len(resets)==2:
            raise RuntimeError('reset failed')

    def exhausted(command, **kwargs):
        attempts.append(kwargs['metadata']['id'])
        assert kwargs['max_attempts']==3
        return SimpleNamespace(ok=False, returncode=124, log=kwargs['log'], reason='all 3 attempts failed')

    monkeypatch.setattr(runner, 'reset_devices', reset)
    monkeypatch.setattr(runner, 'run_with_recovery', exhausted)
    monkeypatch.setattr(runner, 'refresh', lambda rows: pytest.fail('failed run must not publish results'))
    items = [dict(id=f'qwen_g64_auto_r{i}', environment={},
                  command=['timeout','--signal=TERM','--kill-after=30s','5m','python']) for i in (1,2,3)]
    runner.run(dict(source_hashes={}, runs=items))
    assert attempts == ['qwen_g64_auto_r1']
    assert len(resets)==2 and 'final-cleanup' in resets[-1].name
    assert csv_path.read_text()==original
    status=json.loads((runner.RUN/'status.json').read_text())
    assert status['state']=='halted'
    assert status['cleanup_ok'] is not cleanup_fails
    assert status['requires_hardware_check'] is cleanup_fails


@pytest.mark.parametrize('state', ['running','recovering','halted','waiting_for_long_context'])
def test_unfinished_predecessor_blocks_retry(runner, tmp_path, monkeypatch, state):
    paths=[tmp_path/'long.json',tmp_path/'memory.json']
    paths[0].write_text(json.dumps({'state':'complete'}))
    paths[1].write_text(json.dumps({'state':state}))
    monkeypatch.setattr(runner,'DEPENDENCIES',paths)
    assert not all(s in runner.TERMINAL for s in runner.dependency_states().values())


def test_unreadable_dependency_is_not_completion(runner, tmp_path, monkeypatch):
    path=tmp_path/'bad.json'
    path.write_text('{')
    monkeypatch.setattr(runner,'DEPENDENCIES',[path,tmp_path/'missing.json'])
    assert set(runner.dependency_states().values())=={'unavailable'}


@pytest.mark.parametrize('command', [
    ['python'], ['timeout','--signal=TERM','--kill-after=30s','30m','python'],
    ['timeout','--signal=TERM','5m','python'],
])
def test_unbounded_or_changed_timeout_rejected_before_device_reset(runner, monkeypatch, command):
    (runner.OUT/'measurements.csv').write_text('id,status\nother,ok\n')
    monkeypatch.setattr(runner,'reset_devices',lambda p: pytest.fail('must validate before resetting'))
    with pytest.raises(ValueError,match='five-minute'):
        runner.run(dict(source_hashes={}, runs=[dict(id='qwen_g64_auto_r1',command=command)]))
