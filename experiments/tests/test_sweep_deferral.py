import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_runner(name, directory):
    path = Path(__file__).resolve().parents[1] / directory / 'run.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_deferred_samples_remain_missing_and_failed_rows_are_preserved(tmp_path, monkeypatch):
    runner = load_runner('auto_sweep', 'global_batch_auto_20261023')
    monkeypatch.setattr(runner, 'OUT', tmp_path)
    monkeypatch.setattr(runner.prior, 'MODELS', {'qwen': 'Qwen/Qwen2.5-7B'})
    monkeypatch.setattr(runner, 'GLOBAL_BATCHES', (4, 64))
    plans = {('qwen', g): SimpleNamespace(shape=(1, 2), max_split=2, micro_batch=g//2) for g in (4, 64)}
    monkeypatch.setattr(runner, 'predict', lambda: plans)
    monkeypatch.setattr(runner.sys, 'argv', ['run.py', '--defer', 'qwen:64'])
    failed = dict(id='qwen_g64_auto_r1', model='qwen', global_batch=64, micro_batch=32,
                  dp=2, shape='1x2', repeat=1, status='failed', returncode=124,
                  decode_tok_s='', decode_tok_s_user='', decode_ms='', log='logs/failed.log')
    runner.measurements([failed])
    calls = []

    def fake_run(command, **kwargs):
        calls.append(kwargs['global_batch'])
        return SimpleNamespace(returncode=0, log=kwargs['log'], ok=True, metrics=('10', '100', '400'))

    monkeypatch.setattr(runner, 'run_with_recovery', fake_run)
    assert runner.main() == 0
    assert calls == [4, 4, 4]
    status = json.loads((tmp_path / 'status.json').read_text())
    assert status['state'] == 'complete_with_gaps'
    assert status['failed'] == ['qwen_g64_auto_r1']
    assert status['deferred'] == ['qwen_g64_auto_r2', 'qwen_g64_auto_r3']
    rows = list(csv.DictReader((tmp_path / 'measurements.csv').open()))
    assert len(rows) == 4 and rows[0]['status'] == 'failed'


@pytest.mark.parametrize('allow, expected', [(False, False), (True, True)])
def test_reference_requires_explicit_acceptance_of_auto_gaps(tmp_path, monkeypatch, allow, expected):
    runner = load_runner('reference_sweep', 'global_batch_reference_20261023')
    monkeypatch.setattr(runner, 'AUTO', tmp_path)
    monkeypatch.setattr(runner, 'OUT', tmp_path / 'reference')
    runner.OUT.mkdir()
    (tmp_path / 'status.json').write_text(json.dumps({'state': 'complete_with_gaps'}))
    monkeypatch.setattr(runner.sys, 'argv', ['run.py'] + (['--allow-auto-gaps'] if allow else []))

    def exited(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(runner.os, 'kill', exited)
    assert runner.await_auto_sweep(123) is expected
