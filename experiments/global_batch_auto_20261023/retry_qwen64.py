"""Retry the three missing Qwen G64 samples after existing hardware queues finish.

Original benchmark settings; no Watcher or diagnostic model patches. A five-minute
attempt limit bounds the previously reproduced hang. Successful samples replace
only missing/failed canonical rows; every old CSV and attempt log is retained.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.device_recovery import reset_devices, run_with_recovery

RUN = OUT / 'logs' / 'qwen64_retry_20261026'
DEPENDENCIES = [
    Path('/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/generated/status.json'),
    ROOT / 'experiments/memory_first_20261025/generated/status.json',
]
TERMINAL = {'complete', 'complete_with_failures', 'complete_with_gaps'}


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def status(state, **extra):
    write_json(RUN/'status.json', dict(state=state, updated=datetime.now(timezone.utc).isoformat(), **extra))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_paths():
    paths = [ROOT/'conftest.py', ROOT/'pytest.ini', ROOT/'experiments/device_recovery.py']
    paths += list((ROOT/'models/tt_transformers').rglob('*.py'))
    paths += list((ROOT/'toy_problem').rglob('*.py'))
    return sorted(p for p in paths if p.is_file())


def dependency_states():
    states = {}
    for path in DEPENDENCIES:
        try:
            states[str(path)] = json.loads(path.read_text()).get('state', 'unknown')
        except (OSError, json.JSONDecodeError):
            states[str(path)] = 'unavailable'
    return states


def check_attempt_limits(command):
    # Do not allow a modified manifest to turn the known hang into an unbounded run.
    if command[:4] != ['timeout', '--signal=TERM', '--kill-after=30s', '5m']:
        raise ValueError('Qwen retry requires a five-minute timeout and 30-second forced-kill grace')


def stop_after_failure(item, result):
    # Still inside the hardware lock. After the last timeout, clear the wedged state
    # before handing the cards back. reset_devices refuses to reset any busy device.
    status('final_cleanup', current=item['id'], reason=result.reason)
    cleanup_log = RUN/f"{item['id']}.final-cleanup-{time.time_ns()}.reset.log"
    try:
        reset_devices(cleanup_log)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        status('halted', current=item['id'], reason=result.reason, cleanup_ok=False,
               cleanup_error=str(error), requires_hardware_check=True)
    else:
        status('halted', current=item['id'], reason=result.reason, cleanup_ok=True,
               requires_hardware_check=False)


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    target = RUN/'manifest.json'
    if target.exists():
        raise RuntimeError('retry already prepared; use --queue')
    manifest = json.loads((OUT/'manifest.json').read_text())
    items = [r for r in manifest if r['model']=='qwen' and r['global_batch']==64]
    assert len(items)==3
    for item in items:
        assert (item['shape'], item['dp'], item['micro_batch']) == ('1x2', 2, 32)
        item['command'] = ['5m' if x=='30m' else x for x in item['command']]
    write_json(target, dict(runs=items, dependencies=[str(p) for p in DEPENDENCIES],
                           source_hashes={str(p.relative_to(ROOT)):digest(p) for p in source_paths()}))
    status('prepared', repetitions=3)


def refresh(rows):
    auto = load('dp_auto_summary', OUT/'run.py')
    auto.measurements(rows)
    ref = load('dp_reference_summary', ROOT/'experiments/global_batch_reference_20261023/run.py')
    ref.update_reference(ref.read_rows(ref.OUT/'measurements.csv'))
    planned = {r['id'] for r in json.loads((OUT/'manifest.json').read_text())}
    recorded = {r['id'] for r in rows}
    failed = [r['id'] for r in rows if r['status']!='ok']
    missing = sorted(planned-recorded)
    write_json(OUT/'status.json', dict(state='complete_with_gaps' if failed or missing else 'complete',
               completed=len(rows), total=len(planned), failed=failed, deferred=missing))
    write_json(OUT/'deferred.json', dict(suite='dp', configurations=['qwen:64'] if missing else [],
               run_ids=missing, reason='Updated after normal-setting Qwen G64 retry; see logs/qwen64_retry_20261026.'))
    subprocess.run([sys.executable, str(ROOT/'experiments/export_dp_results.py')], cwd=ROOT, check=True)


def run(plan):
    # Fail closed if another editing session changed model code while this queue waited.
    for name, expected in plan['source_hashes'].items():
        if digest(ROOT/name) != expected:
            raise RuntimeError(f'source changed while queued: {name}; review before running')
    rows = list(csv.DictReader((OUT/'measurements.csv').open()))
    pending = [r for r in plan['runs'] if not any(x['id']==r['id'] and x['status']=='ok' for x in rows)]
    for item in pending:
        check_attempt_limits(item['command'])
    if not pending:
        status('complete', successful=3)
        return
    reset_devices(RUN/f'start-{time.time_ns()}.reset.log')
    for item in pending:
        status('running', current=item['id'])
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(('AUTO_SHARD_', 'FORCE_', 'TT_METAL_WATCHER', 'DP_DEBUG_')) or key in (
                'TT_MESH_GRAPH_DESC_PATH','PYTEST_ADDOPTS','CI','DISABLE_PREFILL_TRACE'):
                env.pop(key, None)
        env.update(item['environment'])
        env.update(AUTO_SHARD_OBJECTIVE='analytical', HF_HUB_OFFLINE='1', MPLCONFIGDIR='/tmp/tt-metal-mpl',
                   TT_METAL_HOME=str(ROOT), ARCH_NAME='wormhole_b0', PYTHONUNBUFFERED='1')
        result = run_with_recovery(item['command'], env=env, cwd=ROOT, log=RUN/(item['id']+'.log'),
            metadata=dict(item, retry_suite='dp_qwen64_20261026', instrumentation=False), global_batch=64,
            expected='picked (1, 2), data_parallel=2, micro_batch=32, global_batch=64',
            on_recovery=lambda attempt, log: status('recovering', current=item['id'], failed_attempt=attempt),
            max_attempts=3)
        with (RUN/'attempt_results.jsonl').open('a') as f:
            f.write(json.dumps(dict(id=item['id'], ok=result.ok, returncode=result.returncode,
                                   log=str(result.log), reason=result.reason))+'\n')
        if not result.ok:
            stop_after_failure(item, result)
            return
        shutil.copy2(OUT/'measurements.csv', RUN/f"before-{item['id']}-{time.time_ns()}.csv")
        ms,user,total = result.metrics
        row = {k:item[k] for k in ('id','model','global_batch','micro_batch','dp','shape','repeat')}
        row.update(status='ok',returncode=0,decode_tok_s=total,decode_tok_s_user=user,decode_ms=ms,
                   log=str(result.log.relative_to(OUT)))
        rows = [r for r in rows if r['id']!=item['id']] + [row]
        refresh(rows)
    status('complete', successful=3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--queue', action='store_true')
    args=parser.parse_args()
    if args.prepare:
        prepare()
        return
    if not args.queue:
        parser.error('use --prepare or --queue')
    plan=json.loads((RUN/'manifest.json').read_text())
    with (RUN/'queue.lock').open('a') as own:
        fcntl.flock(own, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            states=dependency_states()
            status('queued', waiting_for=states, repetitions=3)
            if all(s in TERMINAL for s in states.values()):
                status('waiting_for_hardware_lock')
                with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    # A predecessor could have restarted while we waited for the lock.
                    if all(s in TERMINAL for s in dependency_states().values()):
                        run(plan)
                        return
            time.sleep(30)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        if RUN.exists():
            status('halted', reason=str(error))
        raise
