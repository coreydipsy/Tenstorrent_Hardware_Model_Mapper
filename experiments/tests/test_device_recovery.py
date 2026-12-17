from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import device_recovery as recovery


def run_case(tmp_path, monkeypatch, outcomes):
    attempts, resets = [], []
    def run(command, **kwargs):
        code, output = outcomes[len(attempts)]
        attempts.append(command)
        kwargs['stdout'].write(output)
        return SimpleNamespace(returncode=code)
    monkeypatch.setattr(recovery.subprocess, 'run', run)
    monkeypatch.setattr(recovery, 'reset_devices', lambda log: resets.append(log))
    result = recovery.run_with_recovery(
        ['test'], env={}, cwd=tmp_path, log=tmp_path/'case.log', metadata={'id':'case'},
        global_batch=4, expected='picked plan',
    )
    return result, attempts, resets


GOOD = 'picked plan\nAverage speed: 10ms @ 100 tok/s/user (400 tok/s throughput)\n'


def test_success_does_not_reset(tmp_path, monkeypatch):
    result, attempts, resets = run_case(tmp_path, monkeypatch, [(0, GOOD)])
    assert result.ok and len(attempts) == 1 and not resets


def test_failure_resets_and_preserves_attempt_logs(tmp_path, monkeypatch):
    result, attempts, resets = run_case(tmp_path, monkeypatch, [(124, 'timeout'), (0, GOOD)])
    assert result.ok and len(attempts) == 2 and len(resets) == 1
    assert result.log != tmp_path/'case.log'
    assert 'timeout' in (tmp_path/'case.log').read_text()


def test_retry_limit_stops_after_three_attempts(tmp_path, monkeypatch):
    result, attempts, resets = run_case(tmp_path, monkeypatch, [(1, 'failed')]*3)
    assert not result.ok and len(attempts) == 3 and len(resets) == 2
    assert result.reason == 'all 3 attempts failed'


def test_bad_measurements_trigger_recovery_even_on_exit_zero(tmp_path, monkeypatch):
    result, attempts, resets = run_case(tmp_path, monkeypatch, [(0, GOOD.replace('400', '200')), (0, GOOD)])
    assert result.ok and len(resets) == 1


@pytest.mark.parametrize('code,stdout,stderr', [(0, '1234', ''), (2, '', 'error'), (1, '', 'permission denied')])
def test_busy_or_uncheckable_devices_are_not_reset(tmp_path, monkeypatch, code, stdout, stderr):
    for name in ('0', '1'):
        (tmp_path/name).touch()
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr)
    monkeypatch.setattr(recovery.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='reset skipped'):
        recovery.reset_devices(tmp_path/'reset.log', tmp_path)
    assert len(calls) == 1 and calls[0][0] == 'fuser'


def test_idle_devices_reset_both_cards(tmp_path, monkeypatch):
    for name in ('0', '1'):
        (tmp_path/name).touch()
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] != 'fuser':
            assert kwargs['env']['PYTHONNOUSERSITE'] == '1'
            assert 'PYTHONPATH' not in kwargs['env']
        return SimpleNamespace(returncode=1 if command[0]=='fuser' else 0, stdout='', stderr='')
    monkeypatch.setattr(recovery.subprocess, 'run', run)
    recovery.reset_devices(tmp_path/'reset.log', tmp_path)
    assert calls[1][-3:] == ['tt-smi', '-r', '0,1']


def test_reset_failure_stops_retries(tmp_path, monkeypatch):
    def run(command, **kwargs):
        kwargs['stdout'].write('failed')
        return SimpleNamespace(returncode=1)
    def reset(log):
        raise RuntimeError('reset failed')
    monkeypatch.setattr(recovery.subprocess, 'run', run)
    monkeypatch.setattr(recovery, 'reset_devices', reset)
    result = recovery.run_with_recovery(
        ['test'], env={}, cwd=tmp_path, log=tmp_path/'case.log', metadata={}, global_batch=4, expected='picked',
    )
    assert not result.ok and result.reason == 'reset failed'
    assert len(list(tmp_path.glob('case*.log'))) == 1


def test_reset_falls_back_after_backend_crash(tmp_path, monkeypatch):
    for name in ('0', '1'):
        (tmp_path/name).touch()
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        rc = 1 if command[0] == 'fuser' else (0 if '--use_luwen' in command else -11)
        return SimpleNamespace(returncode=rc, stdout='', stderr='')
    monkeypatch.setattr(recovery.subprocess, 'run', run)
    recovery.reset_devices(tmp_path/'reset.log', tmp_path)
    assert [command[0] for command in calls] == ['fuser', 'timeout', 'fuser', 'timeout']
    assert '--use_luwen' in calls[-1]


def test_existing_logs_are_never_overwritten(tmp_path, monkeypatch):
    (tmp_path/'case.log').write_text('previous attempt')
    result, _, _ = run_case(tmp_path, monkeypatch, [(0, GOOD)])
    assert result.ok and (tmp_path/'case.log').read_text() == 'previous attempt'
