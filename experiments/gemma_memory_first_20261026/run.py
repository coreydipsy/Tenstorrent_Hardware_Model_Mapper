#!/usr/bin/env python3
"""Gemma-3-27B comparison using the frozen, Gemma-dispatched Auto-Shard backend."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.memory_first_20261025 import run as baseline
from experiments.memory_first_20261025 import workloads
from experiments.gemma_memory_first_20261026 import execution
OUT=Path(__file__).resolve().parent
GENERATED=OUT/'generated'
DEPENDENCY=ROOT/'experiments/qwen_default_sampling_20261026/status.json'
MODEL='google/gemma-3-27b-it'


def configure():
    baseline.CHECKOUT=Path('/tmp/tt-metal-gemma-memory-first')
    baseline.execute=execution.execute
    baseline.write_status=execution.status
    baseline.OUT=OUT
    baseline.GENERATED=GENERATED
    workloads.MODELS={'gemma':MODEL}
    workloads.ROOT=baseline.CHECKOUT
    workloads.VARIANTS=('auto',)


def prepare():
    if (GENERATED/'manifest.json').exists(): raise RuntimeError('already prepared')
    lengths,verified=workloads.prepare_prompts(['gemma'],workloads.CORE,GENERATED)
    runs=[]
    for item in workloads.make_plan(['gemma'],workloads.CORE,3,GENERATED,baseline.PYTHON):
        for objective in (('memory_first','analytical') if item['repeat']%2 else ('analytical','memory_first')):
            row=json.loads(json.dumps(item));row['source_id']=item['id'];row['objective']=objective
            row['id']=item['id'].replace('_auto_',f'_{objective}_')
            row['environment']['AUTO_SHARD_OBJECTIVE']=objective
            row['environment']['TT_CACHE_PATH']=str(GENERATED/'cache'/objective/'gemma')
            runs.append(row)
    plan=dict(runs=runs,tokenizer_verification='passed',tokenizer_source_lengths=lengths,
              prepared_prompt_lengths=verified,model=MODEL,dependency=str(DEPENDENCY))
    baseline.validation.write_json(GENERATED/'manifest.json',plan)
    baseline.write_status('prepared',total=len(runs))
    print('Prepared',len(runs),'Gemma runs; no hardware accessed')


def freeze():
    sources=[ROOT/'experiments/memory_first_20261025'/x for x in ('run.py','validation.py','workloads.py')]
    sources += [Path(__file__).resolve(),OUT/'audit.py',OUT/'execution.py',ROOT/'experiments/device_recovery.py',GENERATED/'manifest.json']
    sources += list((baseline.CHECKOUT/'models/tt_transformers').rglob('*.py'))
    sources += list((baseline.CHECKOUT/'models/demos/multimodal/gemma3').rglob('*.py'))
    sources += list((GENERATED/'prompts').rglob('*.json'))
    hashes={str(p):baseline.digest(p) for p in sources}
    baseline.validation.write_json(GENERATED/'source_hashes.json',hashes)
    import tarfile
    with tarfile.open(GENERATED/'sources.tar.gz','w:gz') as archive:
        for p in sources:
            archive.add(p,arcname=('checkout/'+str(p.relative_to(baseline.CHECKOUT))) if p.is_relative_to(baseline.CHECKOUT) else 'workspace/'+str(p.relative_to(ROOT)))


def ready():
    state=json.loads(DEPENDENCY.read_text()).get('state')
    return state in ('complete','complete_with_failures','complete_with_gaps'),state


def main():
    configure()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--queue',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare();return 0
    plan=json.loads((GENERATED/'manifest.json').read_text());baseline.validate(plan)
    if args.preflight:
        for item in plan['runs']:
            item['command'].append('--timeout=1800')
        baseline.preflight(plan);return 0
    if args.dry_run:
        print('Validated',len(plan['runs']),'commands');return 0
    if not args.queue:parser.error('select a mode')
    with (GENERATED/'queue.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            ok,state=ready()
            baseline.write_status('waiting_for_qwen_default_sampling',dependency_state=state,total=len(plan['runs']))
            if ok:break
            time.sleep(30)
        with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as lock:
            baseline.write_status('waiting_for_hardware_lock')
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not ready()[0]:raise RuntimeError('predecessor restarted while waiting for hardware')
            for name,value in json.loads((GENERATED/'source_hashes.json').read_text()).items():
                if baseline.digest(name)!=value:raise RuntimeError('frozen source changed: '+name)
            baseline.validation.devices_idle()
            results=GENERATED/'results.jsonl'
            rows=baseline.latest_results([json.loads(x) for x in results.read_text().splitlines()]) if results.exists() else []
            done={r['id'] for r in rows if not args.retry_failed or r['status']=='ok'}
            if any(item['id'] not in done for item in plan['runs']):
                (GENERATED/'logs').mkdir(exist_ok=True)
                baseline.write_status('recovering',reason='initial reset before Gemma suite')
                execution.reset_devices(GENERATED/'logs'/f'initial-{time.time_ns()}.reset.log')
            # Historical Gemma measurements lack these exact prompts/context/precision controls.
            baseline.reusable=lambda item,plan:None
            return baseline.run(plan,retry_failed=args.retry_failed)


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as error:
        if GENERATED.exists():baseline.write_status('halted',reason=str(error))
        raise
