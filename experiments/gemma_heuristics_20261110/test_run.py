import json
from pathlib import Path

import pytest

from experiments.gemma_heuristics_20261110 import run as runner


def test_cache_cleanup_preserves_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'GENERATED',tmp_path)
    cache=tmp_path/'cache'/'analytical'/'run1'/'123'
    cache.mkdir(parents=True);(cache/'weight.bin').write_bytes(b'123')
    (tmp_path/'results.jsonl').write_text('retained')
    runner.cleanup_caches({'objective':'analytical','id':'run1'})
    assert not cache.exists()
    assert (tmp_path/'results.jsonl').read_text()=='retained'
    assert json.loads((tmp_path/'cache_cleanup.jsonl').read_text())['bytes']==3


def test_cache_cleanup_rejects_symlink_escape(tmp_path,monkeypatch):
    generated=tmp_path/'generated';generated.mkdir()
    outside=tmp_path/'outside';(outside/'analytical'/'run1').mkdir(parents=True)
    (generated/'cache').symlink_to(outside,target_is_directory=True)
    monkeypatch.setattr(runner,'GENERATED',generated)
    with pytest.raises(RuntimeError,match='refusing cache cleanup'):
        runner.cleanup_caches({'objective':'analytical','id':'run1'})


def test_dependencies_require_complete_and_readable_status(tmp_path):
    path = tmp_path / 'status.json'
    plan = {'dependencies': [str(path)]}
    for value in (None, '{', '{"state":"halted"}', '{"state":"paused"}',
                  '{"state":"running"}', '{"state":"complete_with_failures"}'):
        if value is not None:
            path.write_text(value)
        assert not runner.dependencies_ready(plan)[0]
    path.write_text('{"state":"complete","results":[{"status":"ok"}]}')
    assert runner.dependencies_ready(plan)[0]


def test_waits_for_lock_then_device_owner_without_reset(monkeypatch):
    events = []
    monkeypatch.setattr(runner, 'dependencies_ready', lambda plan: (True, {}))
    acquisitions = 0

    def flock(lock, mode):
        nonlocal acquisitions
        events.append(('flock', mode))
        if mode != runner.fcntl.LOCK_UN:
            acquisitions += 1
            if acquisitions == 1:
                raise BlockingIOError('other suite owns lock')

    checks = 0

    def idle():
        nonlocal checks
        checks += 1
        if checks == 1:
            raise RuntimeError('devices are busy')

    monkeypatch.setattr(runner.fcntl, 'flock', flock)
    monkeypatch.setattr(runner.b.validation, 'devices_idle', idle)
    monkeypatch.setattr(runner, 'status', lambda state, **kw: events.append(('state', state)))
    monkeypatch.setattr(runner.time, 'sleep', lambda seconds: events.append(('sleep', seconds)))
    monkeypatch.setattr(runner.recovery, 'reset_devices', lambda *a: pytest.fail('reset while waiting'))
    runner.acquire_hardware({}, object())
    assert acquisitions == 3 and checks == 2
    assert ('state', 'waiting_for_hardware_lock') in events
    assert ('state', 'waiting_for_hardware_idle') in events
    release = events.index(('flock', runner.fcntl.LOCK_UN))
    assert events[release + 1] == ('state', 'waiting_for_hardware_idle')


def test_sources_checked_before_every_case(monkeypatch):
    def changed():
        raise RuntimeError('frozen source changed')
    monkeypatch.setattr(runner, 'validate_sources', changed)
    monkeypatch.setattr(runner.recovery, 'execute', lambda item: pytest.fail('ran changed sources'))
    with pytest.raises(RuntimeError, match='frozen source changed'):
        runner.execute({})


def test_parser_requires_audited_mesh_and_finite_metrics(monkeypatch):
    item = {'id': 'case_r2', 'sampling_policy': 'host', 'objective':'model_workload', 'expected_mesh':[1,4]}
    parsed = dict(status='ok', reason='', selected_mesh='1x4', ttft_ms=1., decode_ms=2.,
                  decode_tok_s=3., decode_tok_s_user=3., timed_phase_proxy_ms=4.)
    monkeypatch.setattr(runner, 'ORIGINAL_PARSE', lambda *args: dict(parsed))
    monkeypatch.setattr(runner, 'audit_rows', lambda: [{'id': 'case_r1', 'plan': {'shape': [1, 4]}}])
    assert runner.parse_result(item, 'objective=model_workload', 0)['status'] == 'ok'
    parsed['selected_mesh'] = '2x2'
    assert 'selected mesh' in runner.parse_result(item, 'objective=model_workload', 0)['reason']
    parsed['selected_mesh'] = '1x4'
    parsed['ttft_ms'] = float('nan')
    assert 'invalid ttft_ms' in runner.parse_result(item, 'objective=model_workload', 0)['reason']


