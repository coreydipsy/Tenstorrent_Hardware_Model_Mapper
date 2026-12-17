import argparse
import csv
from datetime import datetime, timezone
import difflib
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tarfile
import time
import shutil
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.memory_first_20261025 import run as b
from experiments.gemma_memory_first_20261026 import execution as recovery
OUT=Path(__file__).resolve().parent
GENERATED=OUT/'generated'
SOURCE=Path('/tmp/tt-metal-model-workload')
CHECKOUT=Path('/tmp/tt-metal-gemma-heuristics')
ORIGINAL_PARSE=b.validation.parse_result
OBJECTIVES=['analytical','memory_first','max_tp_2x2','max_tp_1x4','workload_size','model_workload']
OWNED=False

def status(state, **extra):
    path = GENERATED / 'results.jsonl'
    rows = b.latest_results([json.loads(line) for line in path.read_text().splitlines()]) if path.exists() else []
    counts = dict(completed=len(rows), successful=sum(r['status'] == 'ok' for r in rows),
                  failed=sum(r['status'] != 'ok' for r in rows), total=126)
    counts.update(extra)
    b.validation.write_json(GENERATED / 'status.json', dict(
        state=state, controller_pid=os.getpid(), updated=datetime.now(timezone.utc).isoformat(), **counts))

def configure():
    b.OUT = OUT
    b.GENERATED = GENERATED
    b.CHECKOUT = CHECKOUT
    b.write_status = status
    recovery.status = status
    b.execute = execute
    b.reusable = lambda *args: None
    b.summarize = summarize
    b.validation.parse_result = parse_result

def validate_sources():
    for name, expected in json.loads((GENERATED / 'source_hashes.json').read_text()).items():
        if b.digest(name) != expected:
            raise RuntimeError('frozen source changed: ' + name)

def execute(item):
    validate_sources()
    row=recovery.execute(item)
    cleanup_caches(item)
    return row


def cleanup_caches(item):
    parent=GENERATED/'cache'/item['objective']/item['id']
    if not parent.exists():return
    root=(GENERATED/'cache').resolve()
    if parent.is_symlink() or not root.is_relative_to(GENERATED.resolve()) or not parent.resolve().is_relative_to(root):
        raise RuntimeError('refusing cache cleanup outside this experiment')
    files=[dict(path=str(p.relative_to(parent)),bytes=p.stat().st_size)
           for p in parent.rglob('*') if p.is_file()]
    with (GENERATED/'cache_cleanup.jsonl').open('a') as f:
        f.write(json.dumps(dict(id=item['id'],path=str(parent),time=time.time(),
                               bytes=sum(p['bytes'] for p in files),files=files))+'\n')
    shutil.rmtree(parent)

def acquire_hardware(plan, lock):
    while True:
        ready, states = dependencies_ready(plan)
        if not ready:
            status('queued', dependencies=states)
            time.sleep(30)
            continue
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status('waiting_for_hardware_lock')
            time.sleep(30)
            continue
        try:
            if not dependencies_ready(plan)[0]:
                raise RuntimeError('predecessor changed while obtaining hardware lock')
            b.validation.devices_idle()
        except RuntimeError as error:
            fcntl.flock(lock, fcntl.LOCK_UN)
            status('waiting_for_hardware_idle', reason=str(error))
            time.sleep(30)
            continue
        return

def interrupt(*args):
    raise KeyboardInterrupt('queue interrupted')


def validate(plan):
    b.validate(plan)
    assert len(plan['runs'])==126 and len({r['id'] for r in plan['runs']})==126
    audited={r['id']:r for r in audit_rows()}
    assert len(audited)==42 and all(r['status']=='ok' for r in audited.values())
    for r in plan['runs']:
        assert r['model']=='gemma' and r['sampling_policy']=='host'
        assert r['objective'] in OBJECTIVES and r['cwd']==str(CHECKOUT)
        assert r['environment']['MAX_PREFILL_CHUNK_SIZE']=='16'
        assert r['environment']['FORCE_HOST_SAMPLING']=='1'
        assert r['expected_mesh']==audited[r['id'].rsplit('_r',1)[0]+'_r1']['plan']['shape']


def audit_rows():
    return json.loads((GENERATED/'host_audit.json').read_text())


def parse_result(item,data,rc):
    row=ORIGINAL_PARSE(item,data,rc)
    reasons=[row['reason']] if row['reason'] else []
    if item['objective']!='analytical' and ('objective='+item['objective']) not in data:
        reasons.append('missing heuristic selection marker')
    if row['selected_mesh']!='x'.join(map(str,item['expected_mesh'])):
        reasons.append('selected mesh differs from host audit')
    for key in ('ttft_ms','decode_ms','decode_tok_s','decode_tok_s_user','timed_phase_proxy_ms'):
        if row[key] is None or not math.isfinite(row[key]) or row[key]<=0:reasons.append('invalid '+key)
    row.update(status='failed' if reasons else 'ok',reason='; '.join(reasons),sampling_policy='host')
    return row


def summarize(rows):
    if rows:
        tmp=GENERATED/'results.csv.tmp'
        with tmp.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader();w.writerows(rows)
        tmp.replace(GENERATED/'results.csv')
    stats=[];lines=['# Gemma heuristic comparison','','All results are fresh on the same repaired backend. Ratios require three successful repetitions.','','| Workload | Selector | Passed | Mesh | Cost / Auto-Shard |','|---|---|---:|---|---:|']
    for case in b.workloads.CORE:
        base=[r for r in rows if r['case']==case.name and r['objective']=='analytical' and r['status']=='ok']
        for objective in OBJECTIVES:
            good=[r for r in rows if r['case']==case.name and r['objective']==objective and r['status']=='ok']
            median=statistics.median(r['timed_phase_proxy_ms'] for r in good) if len(good)==3 else None
            ratio=median/statistics.median(r['timed_phase_proxy_ms'] for r in base) if median is not None and len(base)==3 else None
            meshes=sorted({r['selected_mesh'] for r in good})
            stats.append(dict(case=case.name,objective=objective,successful=len(good),meshes=meshes,median_ms=median,relative_to_auto=ratio))
            lines.append(f'| {case.name} | {objective} | {len(good)}/3 | {",".join(meshes)} | '+(f'{ratio:.3f}' if ratio is not None else 'pending')+' |')
    b.validation.write_json(GENERATED/'summary.json',stats)
    (OUT/'COMPARISON.md').write_text('\n'.join(lines)+'\n')


def dependencies_ready(plan):
    states={}
    for name in plan['dependencies']:
        try:
            state=json.loads(Path(name).read_text())
            states[name]=state.get('state','unavailable')
            if states[name]=='complete':
                rows=state.get('results',[])
                if not rows or any(r['status']!='ok' for r in rows):states[name]='invalid_results'
        except (OSError,json.JSONDecodeError):states[name]='unavailable'
    return all(s=='complete' for s in states.values()),states


def freeze(plan):
    validate(plan)
    old=json.loads((ROOT/'experiments/model_workload_20261109/generated/source_hashes.json').read_text())
    assert all(b.digest(name)==digest for name,digest in old.items()),'prior frozen sources changed'
    patches=[]
    for path in (CHECKOUT/'models').rglob('*.py'):
        relative=path.relative_to(CHECKOUT);prior=SOURCE/relative
        before=prior.read_text() if prior.exists() else '';after=path.read_text()
        if before!=after:patches.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=str(relative)+'.prior',tofile=str(relative)))
    (GENERATED/'repair.patch').write_text(''.join(patches))
    paths=[Path(__file__),OUT/'README.md',OUT/'audit.py',OUT/'launch.sh',Path(b.__file__),Path(b.validation.__file__),Path(b.workloads.__file__),Path(recovery.__file__),ROOT/'experiments/device_recovery.py',GENERATED/'manifest.json',GENERATED/'host_audit.json',GENERATED/'repair.patch',GENERATED/'regression.log',GENERATED/'joint_memory_regression.log',CHECKOUT/'conftest.py',CHECKOUT/'pytest.ini']
    paths += [OUT/'test_run.py',GENERATED/'runner_regression.log',GENERATED/'preflight.log']
    paths += list(GENERATED.glob('collection-*.log'))
    paths+=list((CHECKOUT/'models').rglob('*.py'))+list((CHECKOUT/'models/tt_transformers/model_params').rglob('*.json'))
    paths+=list((CHECKOUT/'tt_metal/fabric/mesh_graph_descriptors').glob('*.textproto'))+list((GENERATED/'prompts').rglob('*.json'))
    b.validation.write_json(GENERATED/'source_hashes.json',{str(p):b.digest(p) for p in paths})
    with tarfile.open(GENERATED/'sources.tar.gz','w:gz') as archive:
        for p in paths:archive.add(p,arcname=str(p).lstrip('/'))
    summarize([]);status('prepared');print('Frozen',len(paths),'source/input files')


def main():
    global OWNED
    parser=argparse.ArgumentParser()
    for name in ('preflight','freeze','dry-run','queue','retry-failed'):parser.add_argument('--'+name,action='store_true')
    args=parser.parse_args();configure()
    plan=json.loads((GENERATED/'manifest.json').read_text());validate(plan)
    if args.preflight:b.preflight(plan);return 0
    if args.freeze:freeze(plan);return 0
    validate_sources()
    if args.dry_run:print('Validated 126 frozen fresh Gemma runs and 42 host audits');return 0
    if not args.queue:parser.error('select an action')
    with (GENERATED/'queue.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);OWNED=True
        with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as hardware:
            acquire_hardware(plan,hardware);validate_sources()
            f=GENERATED/'results.jsonl';rows=b.latest_results([json.loads(x) for x in f.read_text().splitlines()]) if f.exists() else []
            done={r['id'] for r in rows if not args.retry_failed or r['status']=='ok'}
            if any(r['id'] not in done for r in plan['runs']):
                (GENERATED/'logs').mkdir(exist_ok=True);status('recovering',reason='initial guarded reset')
                recovery.reset_devices(GENERATED/'logs'/f'initial-{time.time_ns()}.reset.log')
            return b.run(plan,retry_failed=args.retry_failed)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupt)
    try:sys.exit(main())
    except BaseException as error:
        if OWNED and not isinstance(error,SystemExit):status('halted',reason=str(error))
        raise
