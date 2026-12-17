#!/usr/bin/env python3
"""Llama 1B memory-first and Qwen default-sampling heuristics, after active work."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.memory_first_20261025 import run as b
from experiments.gemma_memory_first_20261026 import execution as recovery

OUT=Path(__file__).resolve().parent
GENERATED=OUT/'generated'
CHECKOUT=Path('/tmp/tt-metal-heuristic-followups')
SOURCE=Path('/tmp/tt-metal-max-tp')
DEPENDENCIES=[ROOT/'experiments/qwen_phase_calibrated_20261028/generated/status.json']
TERMINAL={'complete','complete_with_failures','complete_with_gaps'}
BASE_PARSE=b.validation.parse_result
PLAN=None
OWNED=False


def status(state,**extra):
    path=GENERATED/'results.jsonl'
    rows=b.latest_results([json.loads(line) for line in path.read_text().splitlines()]) if path.exists() else []
    counts=dict(completed=len(rows),successful=sum(r['status']=='ok' for r in rows),
                failed=sum(r['status']!='ok' for r in rows),total=len(PLAN['runs']) if PLAN else 63)
    counts.update(extra)
    b.validation.write_json(GENERATED/'status.json',dict(state=state,updated=datetime.now(timezone.utc).isoformat(),**counts))


def configure():
    b.OUT=OUT;b.GENERATED=GENERATED;b.CHECKOUT=CHECKOUT
    b.write_status=status;recovery.status=status
    b.execute=execute;b.reusable=lambda *a:None;b.summarize=summarize
    b.validation.parse_result=parse_result


def transformed(item,objective,sampling):
    row=json.loads(json.dumps(item))
    row['source_id']=item['id']
    row['objective']=objective;row['sampling_policy']=sampling
    row['group']='llama1b_memory_first' if item['model']=='llama1b' else 'qwen_default'
    row['id']=f"{row['model']}_{sampling}_{row['case']['name']}_{objective}_r{row['repeat']}"
    row['cwd']=str(CHECKOUT)
    row['environment'].update(AUTO_SHARD_OBJECTIVE=objective,PYTHONPATH=str(CHECKOUT),
                              TT_CACHE_PATH=str(GENERATED/'cache'/objective/row['model']))
    row['unset_environment']=list(dict.fromkeys([*row['unset_environment'],'PAD_MLP_CORES']))
    if sampling=='default':row['environment'].pop('FORCE_HOST_SAMPLING',None)
    else:row['environment']['FORCE_HOST_SAMPLING']='1'
    return row


def prepare():
    global PLAN
    GENERATED.mkdir(parents=True,exist_ok=True)
    if (GENERATED/'manifest.json').exists():raise RuntimeError('manifest already exists')
    sources=[ROOT/'experiments/max_tp_20261026/llama1b/generated/manifest.json',ROOT/'experiments/max_tp_20261026/generated/manifest.json']
    runs=[]
    for path in sources:
        for item in json.loads(path.read_text())['runs']:
            if item['objective']!='max_tp':continue
            if path==sources[0]:
                runs.append(transformed(item,'memory_first','host'))
            elif item['model']=='qwen':
                for obj in (('memory_first','max_tp') if item['repeat']%2 else ('max_tp','memory_first')):
                    runs.append(transformed(item,obj,'default'))
    prompts={}
    for row in runs:
        index=row['command'].index('--input_prompts')+1
        source=Path(row['command'][index]);target=GENERATED/'prompts'/row['model']/source.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert target.read_bytes()==source.read_bytes()
        else:target.write_bytes(source.read_bytes())
        row['command'][index]=str(target)
        prompts[str(target)]={'source':str(source),'sha256':b.digest(target)}
    PLAN=dict(runs=runs,tokenizer_verification='passed',prompt_provenance=prompts,
              source_manifests={str(p):b.digest(p) for p in sources},dependencies=list(map(str,DEPENDENCIES)),
              policy='21 Llama 1B memory-first host-sampling + 42 Qwen default-policy heuristic runs; all fresh')
    b.validation.write_json(GENERATED/'manifest.json',PLAN)
    validate(PLAN);status('prepared');print('Prepared',len(runs),'fresh runs',flush=True)


def validate(plan):
    b.validate(plan)
    assert len(plan['runs'])==63
    counts={}
    for item in plan['runs']:
        env=b.validation.environment(item,ROOT)
        key=item['model'],item['objective'];counts[key]=counts.get(key,0)+1
        assert item['cwd']==str(CHECKOUT)
        assert env.get('AUTO_DP')=='0' and env['AUTO_SHARD_OBJECTIVE']==item['objective']
        assert 'FORCE_MESH' not in env and 'PAD_MLP_CORES' not in env
        if item['model']=='qwen':
            assert item['sampling_policy']=='default' and 'FORCE_HOST_SAMPLING' not in env
        else:assert item['sampling_policy']=='host' and env['FORCE_HOST_SAMPLING']=='1'
    assert counts=={('llama1b','memory_first'):21,('qwen','memory_first'):21,('qwen','max_tp'):21}


def ready(plan):
    states={}
    for name in plan['dependencies']:
        try:states[name]=json.loads(Path(name).read_text()).get('state','unavailable')
        except (OSError,json.JSONDecodeError):states[name]='unavailable'
    return all(state in TERMINAL for state in states.values()),states


def audit_rows():
    return [r for model in ('llama1b','qwen') for r in json.loads((GENERATED/f'host_audit-{model}.json').read_text())]


def parse_result(item,data,rc):
    row=BASE_PARSE(item,data,rc)
    reasons=[row['reason']] if row['reason'] else []
    if f"objective={item['objective']}" not in data:reasons.append('missing heuristic selection marker')
    expected=next(r for r in audit_rows() if r['id']==item['id'].rsplit('_r',1)[0]+'_r1')
    if row['selected_mesh']!='x'.join(map(str,expected['plan']['shape'])):reasons.append('selected mesh differs from host audit')
    for key in ('ttft_ms','decode_ms','decode_tok_s','timed_phase_proxy_ms'):
        if row[key] is None or not math.isfinite(row[key]) or row[key]<=0:reasons.append('invalid '+key)
    row.update(status='failed' if reasons else 'ok',reason='; '.join(reasons),group=item['group'],sampling_policy=item['sampling_policy'])
    return row


def freeze():
    # Require the prior, proven heuristic backend unchanged, including both objectives.
    prior=ROOT/'experiments/max_tp_20261026/generated/source_hashes.json'
    for name,expected in json.loads(prior.read_text()).items():
        if b.digest(name)!=expected:raise RuntimeError('prior frozen source changed: '+name)
    for path in (SOURCE/'models').rglob('*.py'):
        other=CHECKOUT/path.relative_to(SOURCE)
        if path.read_bytes()!=other.read_bytes():raise RuntimeError('backend differs: '+str(other))
    audits=audit_rows()
    assert len(audits)==21 and all(r['status']=='ok' for r in audits)
    assert len({r['id'] for r in audits})==21
    paths=[Path(__file__).resolve(),OUT/'audit.py',OUT/'README.md',Path(b.__file__),Path(b.validation.__file__),Path(b.workloads.__file__),Path(recovery.__file__),ROOT/'experiments/device_recovery.py',GENERATED/'manifest.json']
    paths+=list((CHECKOUT/'models').rglob('*.py'))
    paths+=list((GENERATED/'prompts').rglob('*.json'))+list(GENERATED.glob('host_audit-*.json'))
    paths+=[CHECKOUT/'conftest.py',CHECKOUT/'pytest.ini']
    paths+=list((CHECKOUT/'models/tt_transformers/model_params').rglob('*.json'))
    paths+=list((CHECKOUT/'tt_metal/fabric/mesh_graph_descriptors').glob('*.textproto'))
    hashes={str(p):b.digest(p) for p in paths}
    b.validation.write_json(GENERATED/'source_hashes.json',hashes)
    with tarfile.open(GENERATED/'sources.tar.gz','w:gz') as tar:
        for p in paths:tar.add(p,arcname=str(p).lstrip('/'))
    print('Frozen',len(hashes),'source/input files')


def validate_sources():
    for name,expected in json.loads((GENERATED/'source_hashes.json').read_text()).items():
        if b.digest(name)!=expected:raise RuntimeError('frozen source changed: '+name)


def execute(item):
    validate_sources()
    return recovery.execute(item)


def summarize(rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (GENERATED/'results.csv.tmp').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (GENERATED/'results.csv.tmp').replace(GENERATED/'results.csv')
    stats=[]
    lines=['# Heuristic follow-up results','',
           'Fresh runs only. Three successful repetitions are required per configuration. '
           'Timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT; excludes compilation and first decode step.','',
           '| Model | Sampling | Case | Objective | Successful/resolved | Meshes | Median TTFT ms | Median TPOT ms | Median timed-phase ms |',
           '|---|---|---|---|---:|---|---:|---:|---:|']
    for model,obj in [('llama1b','memory_first'),('qwen','memory_first'),('qwen','max_tp')]:
        for case in b.workloads.CORE:
            group=[r for r in rows if r['model']==model and r['objective']==obj and r['case']==case.name]
            good=[r for r in group if r['status']=='ok']
            record=dict(model=model,objective=obj,case=case.name,sampling_policy='default' if model=='qwen' else 'host',successful=len(good),resolved=len(group))
            for metric in ('ttft_ms','decode_ms','decode_tok_s','timed_phase_proxy_ms'):
                values=[r[metric] for r in good]
                record[metric+'_median']=statistics.median(values) if values else None
                record[metric+'_stdev']=statistics.stdev(values) if len(values)>1 else None
            meshes=','.join(sorted({r['selected_mesh'] for r in good}))
            fmt=lambda metric: f"{record[metric+'_median']:.3f}" if good else 'pending'
            lines.append(f"| {model} | {record['sampling_policy']} | {case.name} | {obj} | {len(good)}/{len(group)} | {meshes} | {fmt('ttft_ms')} | {fmt('decode_ms')} | {fmt('timed_phase_proxy_ms')} |")
            stats.append(record)
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    b.validation.write_json(GENERATED/'summary.json',stats)


def main():
    global PLAN,OWNED
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('prepare','preflight','freeze','dry-run','queue','retry-failed'):parser.add_argument('--'+arg,action='store_true')
    args=parser.parse_args();configure()
    if args.prepare:prepare();return 0
    PLAN=json.loads((GENERATED/'manifest.json').read_text());validate(PLAN)
    if args.preflight:b.preflight(PLAN);return 0
    if args.freeze:freeze();return 0
    validate_sources()
    if args.dry_run:print('Validated 63 fresh runs and recovery-enabled queue; no hardware accessed');return 0
    if not args.queue:parser.error('select an action')
    with (GENERATED/'queue.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);OWNED=True
        while True:
            ok,states=ready(PLAN)
            status('queued',dependencies=states)
            if ok:break
            time.sleep(30)
        with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as hardware:
            status('waiting_for_hardware_lock');fcntl.flock(hardware,fcntl.LOCK_EX)
            if not ready(PLAN)[0]:raise RuntimeError('predecessor restarted while waiting for hardware')
            validate_sources();b.validation.devices_idle()
            rows_path=GENERATED/'results.jsonl'
            rows=b.latest_results([json.loads(x) for x in rows_path.read_text().splitlines()]) if rows_path.exists() else []
            done={r['id'] for r in rows if not args.retry_failed or r['status']=='ok'}
            if any(r['id'] not in done for r in PLAN['runs']):
                (GENERATED/'logs').mkdir(exist_ok=True)
                status('recovering',reason='initial reset before heuristic follow-ups')
                recovery.reset_devices(GENERATED/'logs'/f'initial-{time.time_ns()}.reset.log')
            return b.run(PLAN,retry_failed=args.retry_failed)


def interrupt(*args):raise KeyboardInterrupt('queue interrupted')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupt)
    try:sys.exit(main())
    except BaseException as error:
        if OWNED and not isinstance(error,SystemExit):status('halted',reason=str(error))
        raise
