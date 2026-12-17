"""Qwen DP evaluation with FORCE_HOST_SAMPLING unset: auto picks plus all alternatives."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.device_recovery import reset_devices, run_with_recovery

PYTHON = '/home/abhi/miniforge3/envs/metalium/bin/python'
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)
FIELDS = ['id','model','global_batch','micro_batch','dp','shape','repeat','status','returncode',
          'decode_tok_s','decode_tok_s_user','decode_ms','log']
DEPENDENCIES = [
    Path('/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/generated/status.json'),
    ROOT/'experiments/memory_first_20261025/generated/status.json',
    ROOT/'experiments/global_batch_auto_20261023/logs/qwen64_retry_20261026/status.json',
]
TERMINAL = {'complete','complete_with_failures','complete_with_gaps'}


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def status(state, **extra):
    write_json(OUT/'status.json', dict(state=state, updated=datetime.now(timezone.utc).isoformat(), **extra))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(item):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('AUTO_SHARD_', 'FORCE_', 'DP_DEBUG_', 'TT_METAL_WATCHER')) or key in (
            'HF_MODEL','AUTO_DP','MESH_DEVICE','TT_MESH_GRAPH_DESC_PATH','TT_CACHE_PATH',
            'PYTEST_ADDOPTS','CI','DISABLE_PREFILL_TRACE'):
            env.pop(key,None)
    env.update(item['environment'])
    # Enforce absence even if someone accidentally adds it to a future manifest.
    env.pop('FORCE_HOST_SAMPLING',None)
    return env


def dependencies_ready():
    states = {}
    ready = True
    for path in DEPENDENCIES:
        try:
            value = json.loads(path.read_text())
        except (OSError,json.JSONDecodeError):
            value = {'state':'unavailable'}
        states[str(path)] = value.get('state','unknown')
        clean_retry_stop = path == DEPENDENCIES[-1] and value.get('state')=='halted' and value.get('cleanup_ok') is True
        ready &= value.get('state') in TERMINAL or clean_retry_stop
    return ready,states


def prepare():
    if (OUT/'manifest.json').exists():
        raise RuntimeError('already prepared; use --dry-run or --queue')
    os.environ.update(HF_MODEL='Qwen/Qwen2.5-7B',AUTO_DP='1',AUTO_SHARD_OBJECTIVE='analytical',HF_HUB_OFFLINE='1')
    os.environ.pop('FORCE_HOST_SAMPLING',None)
    os.environ.pop('FORCE_MESH',None)
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh
    prior = load('dp_prior', ROOT/'experiments/global_batch_20261022/run.py')
    candidates = []
    for batch in BATCHES:
        for rank,(plan,cost,placements) in enumerate(mesh.rank_global_batch(
                batch,workload=(824,200),max_seq_len=1024),1):
            candidates.append(dict(model='qwen',global_batch=batch,rank=rank,
                shape='x'.join(map(str,plan.shape)),dp=plan.max_split,micro_batch=plan.micro_batch,
                predicted_completion_ms=cost*1000,plan=asdict(plan),
                placements={k:asdict(v) for k,v in placements.items()}))
    write_json(OUT/'candidates.json',candidates)
    runs=[]
    for stage in ('auto','reference'):
        (OUT/stage/'logs').mkdir(parents=True,exist_ok=True)
        for repeat in range(1,4):
            for index,c in enumerate(candidates):
                if (c['rank']==1) != (stage=='auto'):
                    continue
                row={key:c[key] for key in ('model','global_batch','micro_batch','dp','shape')}
                row.update(repeat=repeat,id=f"qwen_default_g{c['global_batch']}_{stage}_{c['shape']}_dp{c['dp']}_r{repeat}")
                command=prior.command(row)
                command[3]='5m'
                i=command.index('--batch_size')
                command[i:i+2]=['--global_batch_size',str(c['global_batch'])]
                if stage=='reference':
                    i=command.index('-m')
                    command[i:i+2]=[str(ROOT/'experiments/global_batch_reference_20261023/run_candidate.py'),
                                     str(OUT/'candidates.json'),str(index)]
                env=prior.environment(row)
                selected={k:env[k] for k in ('HF_MODEL','MESH_DEVICE','AUTO_DP','TT_CACHE_PATH')}
                selected.update(AUTO_SHARD_OBJECTIVE='analytical',HF_HUB_OFFLINE='1',
                    PYTHONPATH=str(ROOT/'toy_problem')+':'+str(ROOT),TT_METAL_HOME=str(ROOT),
                    ARCH_NAME='wormhole_b0',MPLCONFIGDIR='/tmp/tt-metal-mpl',PYTHONUNBUFFERED='1',
                    TOKENIZERS_PARALLELISM='false',PATH=str(Path(PYTHON).parent)+':'+os.environ.get('PATH',''))
                runs.append(dict(row,stage=stage,candidate_index=index,command=command,environment=selected,
                    sampling_policy='default',unset_environment=['FORCE_HOST_SAMPLING','FORCE_MESH','TT_METAL_WATCHER*']))
    paths=list((ROOT/'models/tt_transformers').rglob('*.py'))+list((ROOT/'toy_problem').rglob('*.py'))
    paths += [ROOT/'conftest.py',ROOT/'pytest.ini',ROOT/'experiments/device_recovery.py',
              ROOT/'experiments/global_batch_reference_20261023/run_candidate.py',
              ROOT/'models/tt_transformers/demo/sample_prompts/input_data_questions_prefill_128.json']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths if p.is_file()}
    write_json(OUT/'manifest.json',dict(suite='dp',sampling_policy='default',runs=runs,source_hashes=hashes))
    status('prepared',total=len(runs))
    summarize([])
    print(f'Prepared {len(runs)} runs: {sum(r["stage"]=="auto" for r in runs)} auto, '
          f'{sum(r["stage"]=="reference" for r in runs)} alternatives.')


def read_rows():
    rows=[]
    for stage in ('auto','reference'):
        path=OUT/stage/'measurements.csv'
        if path.exists():
            rows += [dict(row,stage=stage) for row in csv.DictReader(path.open())]
    return rows


def save_rows(rows, stage):
    path=OUT/stage/'measurements.csv'
    temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        writer.writerows({key:r[key] for key in FIELDS} for r in rows if r['stage']==stage)
    temp.replace(path)


def summarize(rows):
    candidates=json.loads((OUT/'candidates.json').read_text())
    lines=['# Qwen DP: default sampling policy','',
        '`FORCE_HOST_SAMPLING` is unset. This is not a device-only sampling experiment: '
        'the model uses host fallback where required. Separate from all forced-host measurements.','',
        'Median aggregate decode throughput; three successful repeats per complete candidate. '
        'The optimizer estimates prefill plus decode time.','',
        '| Global batch | Auto mesh / DP | Auto successful | Auto tok/s | Best observed mesh / DP | Best tok/s | Complete candidates |',
        '|---:|---|---:|---:|---|---:|---:|']
    for batch in BATCHES:
        records=[c for c in candidates if c['global_batch']==batch]
        auto=next(c for c in records if c['rank']==1)
        speeds={};complete=0; auto_count=0
        for c in records:
            values=[float(r['decode_tok_s']) for r in rows if r['status']=='ok' and int(r['global_batch'])==batch
                    and r['shape']==c['shape'] and int(r['dp'])==c['dp']]
            if values: speeds[(c['shape'],c['dp'])]=statistics.median(values)
            complete += len(values)==3
            if c['rank']==1:auto_count=len(values)
        auto_key=(auto['shape'],auto['dp'])
        auto_speed=f'{speeds[auto_key]:.2f}' if auto_key in speeds else 'pending'
        best=max(speeds,key=speeds.get) if speeds else None
        best_label=f'{best[0]} / DP{best[1]}' if best else 'pending'
        best_speed=f'{speeds[best]:.2f}' if best else 'pending'
        lines.append(f"| {batch} | {auto['shape']} / DP{auto['dp']} | {auto_count}/3 | {auto_speed} | "
                     f'{best_label} | {best_speed} | {complete}/{len(records)} |')
    tmp=OUT/'SUMMARY.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(OUT/'SUMMARY.md')


def key(item):
    return (item['model'],int(item['global_batch']),item['shape'],int(item['dp']))


def cleanup(item, reason):
    status('final_cleanup',current=item['id'],reason=reason)
    try:
        reset_devices(OUT/item['stage']/'logs'/f"{item['id']}.cleanup-{time.time_ns()}.reset.log")
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:
        status('halted',reason=str(error),cleanup_ok=False,requires_hardware_check=True)
        return False
    return True


def validate(plan):
    assert len(plan['runs'])==126 and len({r['id'] for r in plan['runs']})==126
    for item in plan['runs']:
        assert item['command'][:4]==['timeout','--signal=TERM','--kill-after=30s','5m']
        assert item['micro_batch']*item['dp']==item['global_batch']
        assert 'FORCE_HOST_SAMPLING' not in item['environment']
        assert item['environment']['AUTO_SHARD_OBJECTIVE']=='analytical'
    for name,expected in plan['source_hashes'].items():
        if digest(ROOT/name)!=expected:raise RuntimeError(f'source changed since preparation: {name}')


def execute(plan):
    validate(plan)
    rows=read_rows();done={r['id'] for r in rows}
    failed_keys={key(r) for r in rows if r['status']!='ok'}
    skipped=[]
    reset_devices(OUT/f'logs/start-{time.time_ns()}.reset.log')
    for item in plan['runs']:
        if item['id'] in done:continue
        if key(item) in failed_keys:
            skipped.append(item['id'])
            write_json(OUT/'deferred.json',dict(run_ids=skipped,reason='Same configuration exhausted retries; other configurations continue.'))
            continue
        validate(plan)
        status('running',current=item['id'],stage=item['stage'],completed=len(rows),total=len(plan['runs']))
        print(datetime.now(timezone.utc).isoformat(),'START',item['id'],flush=True)
        shape=tuple(map(int,item['shape'].split('x')))
        expected=f"picked {shape}, data_parallel={item['dp']}, micro_batch={item['micro_batch']}, global_batch={item['global_batch']}"
        try:
            result=run_with_recovery(item['command'],env=environment(item),cwd=ROOT,
                log=OUT/item['stage']/'logs'/(item['id']+'.log'),metadata=item,global_batch=item['global_batch'],
                expected=expected,max_attempts=3,on_recovery=lambda attempt,log:status(
                    'recovering',current=item['id'],failed_attempt=attempt,completed=len(rows),total=len(plan['runs'])))
        except Exception as error:
            cleanup(item,str(error))
            raise
        ms,user,total=result.metrics
        row={k:item[k] for k in FIELDS[:7]}
        row.update(stage=item['stage'],status='ok' if result.ok else 'failed',returncode=result.returncode,
                   decode_tok_s=total,decode_tok_s_user=user,decode_ms=ms,
                   log=str(result.log.relative_to(OUT/item['stage'])))
        # Clean up an exhausted hang before doing result aggregation or releasing the hardware lock.
        clean=True
        if not result.ok:
            failed_keys.add(key(item))
            clean=cleanup(item,result.reason)
        rows.append(row);save_rows(rows,item['stage']);summarize(rows)
        print('END',item['id'],row['status'],'tok/s',total,flush=True)
        if not clean:return
    status('complete_with_gaps' if failed_keys or skipped else 'complete',completed=len(rows),total=len(plan['runs']),
           successful=sum(r['status']=='ok' for r in rows),failed=[r['id'] for r in rows if r['status']!='ok'],deferred=skipped)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--queue',action='store_true');args=parser.parse_args()
    (OUT/'logs').mkdir(exist_ok=True)
    if args.prepare:prepare();return
    plan=json.loads((OUT/'manifest.json').read_text());validate(plan)
    if args.dry_run:print('Validated 126 runs, default sampling, bounded attempts and source hashes.');return
    if not args.queue:parser.error('use --prepare, --dry-run, or --queue')
    with (OUT/'queue.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            ready,states=dependencies_ready()
            status('queued',waiting_for=states,total=len(plan['runs']))
            if ready:
                with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if dependencies_ready()[0]:execute(plan);return
            time.sleep(30)


if __name__=='__main__':
    try:main()
    except Exception as error:
        current=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else {}
        current.update(state='halted',reason=str(error))
        write_json(OUT/'status.json',current)
        raise
