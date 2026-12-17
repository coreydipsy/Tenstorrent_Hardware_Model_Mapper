#!/usr/bin/env python3
"""Matched max-TP comparison on the frozen memory-first execution backend."""
import argparse
import csv
from datetime import datetime, timezone
import difflib
import fcntl
import json
from pathlib import Path
import signal
import statistics
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.memory_first_20261025 import run as b, workloads as w
from experiments.gemma_memory_first_20261026 import execution as e

BASE=Path(__file__).resolve().parent
OLD=ROOT/'experiments/memory_first_20261025/generated'
OLD_CHECKOUT=Path('/tmp/tt-metal-memory-first')
CHECKOUT=Path('/tmp/tt-metal-max-tp')
MODELS={'llama':'meta-llama/Llama-3.1-8B','qwen':'Qwen/Qwen2.5-7B','phi':'microsoft/Phi-3.5-mini-instruct','llama1b':'meta-llama/Llama-3.2-1B'}
ORIGINAL_REUSE=b.reusable
ORIGINAL_PARSE=b.validation.parse_result
OUT=BASE
GENERATED=OUT/'generated'
PLAN=None
OWNED=False


def status(state,**extra):
    path=GENERATED/'results.jsonl'
    rows=b.latest_results([json.loads(x) for x in path.read_text().splitlines()]) if path.exists() else []
    counts=dict(completed=len(rows),successful=sum(r['status']=='ok' for r in rows),
                failed=sum(r['status']!='ok' for r in rows),total=len(PLAN['runs']) if PLAN else 0)
    counts.update(extra)
    b.validation.write_json(GENERATED/'status.json',dict(state=state,updated=datetime.now(timezone.utc).isoformat(),**counts))


def parse_result(item,data,rc):
    row=ORIGINAL_PARSE(item,data,rc)
    if item['objective']=='max_tp' and 'objective=max_tp' not in data:
        row.update(status='failed',reason=row['reason']+'; missing max-TP selection marker')
    return row


def configure(group):
    global OUT,GENERATED
    OUT=BASE if group=='existing' else BASE/'llama1b'
    GENERATED=OUT/'generated'
    GENERATED.mkdir(parents=True,exist_ok=True)
    w.MODELS={k:v for k,v in MODELS.items() if (k=='llama1b')==(group=='llama1b')}
    w.ROOT=CHECKOUT;w.VARIANTS=('auto',)
    b.OUT=OUT;b.GENERATED=GENERATED;b.CHECKOUT=CHECKOUT;b.DEPENDENCY=OLD
    b.write_status=status;e.status=status
    b.execute=e.execute;b.reusable=reusable;b.summarize=summarize
    b.validation.parse_result=parse_result


def prepare():
    global PLAN
    if (GENERATED/'manifest.json').exists():raise RuntimeError('manifest already exists')
    lengths,verified=w.prepare_prompts(w.MODELS,w.CORE,GENERATED)
    runs=[]
    for item in w.make_plan(w.MODELS,w.CORE,3,GENERATED,b.PYTHON):
        for objective in (('max_tp','analytical') if item['repeat']%2 else ('analytical','max_tp')):
            row=json.loads(json.dumps(item))
            row['source_id']=item['id'].replace('_auto_','_analytical_')
            row['id']=item['id'].replace('_auto_',f'_{objective}_');row['objective']=objective
            row['environment']['AUTO_SHARD_OBJECTIVE']=objective
            row['environment']['TT_CACHE_PATH']=str(GENERATED/'cache'/objective/item['model'])
            runs.append(row)
    PLAN=dict(runs=runs,models=w.MODELS,tokenizer_verification='passed',tokenizer_source_lengths=lengths,
              prepared_prompt_lengths=verified,dependency_manifest_sha256=b.digest(OLD/'manifest.json'))
    b.validation.write_json(GENERATED/'manifest.json',PLAN)
    status('prepared')
    print('Prepared',len(runs),'matched entries',flush=True)


def verify_backend():
    """Require exactly the reviewed objective-only delta from the prior backend."""
    prefixes=('models/tt_transformers','models/demos/multimodal/gemma3')
    edits={
      'models/tt_transformers/tt/auto_shard/cost_model/memory_first.py':None,
      'models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py':(
        'logger.info("auto-mesh: objective=memory_first (chips, nominal communication seconds)")',
        'logger.info(f"auto-mesh: objective={memory_first.objective()} (mesh-size priority, nominal communication seconds)")'),
      'models/tt_transformers/tt/auto_shard/cost_model/sharding.py':('key = (memory_first.enabled(),','key = (memory_first.objective(),'),
    }
    frozen=json.loads((OLD/'source_hashes.json').read_text())
    for name,expected in frozen.items():
        if b.digest(name)!=expected:raise RuntimeError('prior evaluation source changed: '+name)
    patches=[]
    for prefix in prefixes:
        for old in (OLD_CHECKOUT/prefix).rglob('*.py'):
            rel=str(old.relative_to(OLD_CHECKOUT));new=CHECKOUT/rel
            before=old.read_text();after=new.read_text()
            if rel not in edits:
                if before!=after:raise RuntimeError('unexpected backend change: '+rel)
            elif edits[rel] is not None:
                if before.replace(*edits[rel])!=after:raise RuntimeError('unexpected policy change: '+rel)
            else:
                # The shared uncalibrated formula must be byte-identical.
                if before[before.index('def nominal_bandwidth'):before.index('def ranking_key')] != after[after.index('def nominal_bandwidth'):after.index('def ranking_key')]:
                    raise RuntimeError('communication formula changed')
            if before!=after:patches.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=rel+'.previous',tofile=rel))
    (GENERATED/'objective.patch').write_text(''.join(patches))


def freeze():
    verify_backend()
    paths=[Path(__file__).resolve(),BASE/'audit.py',BASE/'wait_for_llama1b.py',Path(e.__file__),Path(b.__file__),Path(b.validation.__file__),Path(w.__file__),ROOT/'experiments/device_recovery.py',GENERATED/'manifest.json']
    paths+=list((CHECKOUT/'models/tt_transformers').rglob('*.py'))
    paths+=list((CHECKOUT/'models/demos/multimodal/gemma3').rglob('*.py'))
    paths+=list((GENERATED/'prompts').rglob('*.json'))
    paths += [CHECKOUT/'conftest.py',CHECKOUT/'pytest.ini']
    b.validation.write_json(GENERATED/'source_hashes.json',{str(p):b.digest(p) for p in paths})
    with tarfile.open(GENERATED/'sources.tar.gz','w:gz') as archive:
        for p in paths:archive.add(p,arcname=str(p).lstrip('/'))


def validate_sources():
    for name,expected in json.loads((GENERATED/'source_hashes.json').read_text()).items():
        if b.digest(name)!=expected:raise RuntimeError('frozen source changed: '+name)


def reusable(item,plan):
    return ORIGINAL_REUSE(item,plan)


def summarize(rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (GENERATED/'results.csv.tmp').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (GENERATED/'results.csv.tmp').replace(GENERATED/'results.csv')
    lines=['# Max-TP versus Auto-Shard','',
           'Ratio > 1 means max-TP is slower. Median timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT. '
           'Compilation and the first decode iteration are excluded. Fewer than 3 successful samples is incomplete.','',
           '| Model | Case | Max-TP ok/resolved | Auto ok/resolved | Max-TP / Auto time | Max-TP meshes | Auto meshes |',
           '|---|---|---:|---:|---:|---|---|']
    stats=[]
    for model in w.MODELS:
        for case in w.CORE:
            groups=[[r for r in rows if r['model']==model and r['case']==case.name and r['objective']==obj] for obj in ('max_tp','analytical')]
            good=[[r for r in group if r['status']=='ok'] for group in groups]
            ratio=f"{statistics.median(r['timed_phase_proxy_ms'] for r in good[0])/statistics.median(r['timed_phase_proxy_ms'] for r in good[1]):.3f}" if all(good) else 'pending'
            meshes=[','.join(sorted({r['selected_mesh'] for r in group})) for group in good]
            lines.append(f'| {model} | {case.name} | {len(good[0])}/{len(groups[0])} | {len(good[1])}/{len(groups[1])} | {ratio} | {meshes[0]} | {meshes[1]} |')
            for obj,group in zip(('max_tp','analytical'),good):
                if not group:continue
                record=dict(model=model,case=case.name,objective=obj,successful=len(group),reused=sum(r['reused'] for r in group))
                for metric in ('ttft_ms','decode_ms','decode_tok_s','timed_phase_proxy_ms'):
                    values=[r[metric] for r in group]
                    record[metric+'_median']=statistics.median(values)
                    record[metric+'_stdev']=statistics.stdev(values) if len(values)>1 else None
                stats.append(record)
    (OUT/'COMPARISON.md').write_text('\n'.join(lines)+'\n')
    b.validation.write_json(GENERATED/'summary.json',stats)


def main():
    global PLAN,OWNED
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=('existing','llama1b'),default='existing')
    for name in ('prepare','freeze','dry-run','preflight','queue','retry-failed'):parser.add_argument('--'+name,action='store_true')
    args=parser.parse_args();configure(args.group)
    if args.prepare:prepare();return 0
    PLAN=json.loads((GENERATED/'manifest.json').read_text());b.validate(PLAN)
    if args.freeze:freeze();return 0
    if args.preflight:b.preflight(PLAN);return 0
    validate_sources()
    if args.dry_run:
        reused=sum(reusable(item,PLAN) is not None for item in PLAN['runs'])
        print(f"Validated {len(PLAN['runs'])} entries: {reused} reusable, {len(PLAN['runs'])-reused} fresh");return 0
    if not args.queue:parser.error('select an action')
    with (GENERATED/'queue.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);OWNED=True
        with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as lock:
            status('waiting_for_hardware_lock');fcntl.flock(lock,fcntl.LOCK_EX)
            validate_sources();b.validation.devices_idle()
            (GENERATED/'logs').mkdir(exist_ok=True)
            status('recovering',reason='initial reset before max-TP suite')
            e.reset_devices(GENERATED/'logs'/f'initial-{time.time_ns()}.reset.log')
            return b.run(PLAN,retry_failed=args.retry_failed)


def interrupt(signum,frame):raise KeyboardInterrupt(f'signal {signum}')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupt)
    try:sys.exit(main())
    except BaseException as error:
        if OWNED and not isinstance(error,SystemExit):status('halted',reason=str(error))
        raise
