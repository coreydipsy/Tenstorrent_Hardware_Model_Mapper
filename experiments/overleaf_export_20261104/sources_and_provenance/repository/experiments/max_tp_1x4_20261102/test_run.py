import json
from pathlib import Path

import pytest

from experiments.max_tp_1x4_20261102 import run as runner


def test_dependencies_require_complete_and_readable_status(tmp_path):
    path = tmp_path / 'status.json'
    plan = {'dependencies': [str(path)]}
    for value in (None, '{', '{"state":"halted"}', '{"state":"paused"}',
                  '{"state":"running"}', '{"state":"complete_with_failures"}'):
        if value is not None:
            path.write_text(value)
        assert not runner.dependencies_ready(plan)[0]
    path.write_text('{"state":"complete"}')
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
    item = {'id': 'case_r2', 'sampling_policy': 'host'}
    parsed = dict(status='ok', reason='', selected_mesh='1x4', ttft_ms=1., decode_ms=2.,
                  decode_tok_s=3., decode_tok_s_user=3., timed_phase_proxy_ms=4.)
    monkeypatch.setattr(runner, 'ORIGINAL_PARSE', lambda *args: dict(parsed))
    monkeypatch.setattr(runner, 'audit_rows', lambda: [{'id': 'case_r1', 'plan': {'shape': [1, 4]}}])
    assert runner.parse_result(item, 'objective=max_tp', 0)['status'] == 'ok'
    parsed['selected_mesh'] = '2x2'
    assert 'selected mesh' in runner.parse_result(item, 'objective=max_tp', 0)['reason']
    parsed['selected_mesh'] = '1x4'
    parsed['ttft_ms'] = float('nan')
    assert 'invalid ttft_ms' in runner.parse_result(item, 'objective=max_tp', 0)['reason']


def test_manifest_preserves_prior_workload_and_prompt_bytes():
    plan = json.loads((runner.GENERATED / 'manifest.json').read_text())
    prior = {str(parent): {r['id']: r for r in json.loads((parent / 'manifest.json').read_text())['runs']}
             for parent in runner.PARENTS}
    for item in plan['runs']:
        parent = runner.PARENTS[2] if item['sampling_policy'] == 'default' else (
            runner.PARENTS[1] if item['model'] == 'llama1b' else runner.PARENTS[0])
        old = prior[str(parent)][item['source_id']]
        assert old['case'] == item['case'] and old['expected'] == item['expected']
        before, after = old['command'].copy(), item['command'].copy()
        index = before.index('--input_prompts') + 1
        assert Path(before[index]).read_bytes() == Path(after[index]).read_bytes()
        before[index] = after[index] = '<same prompt>'
        assert before == after
        ignored = {'PYTHONPATH', 'TT_CACHE_PATH'}
        assert {k: v for k, v in old['environment'].items() if k not in ignored} == {
            k: v for k, v in item['environment'].items() if k not in ignored}
