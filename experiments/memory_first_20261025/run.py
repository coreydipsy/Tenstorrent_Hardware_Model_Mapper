#!/usr/bin/env python3
"""Serial matched comparison, queued behind the frozen long-context suite."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.memory_first_20261025 import workloads, validation
from experiments.device_recovery import reset_devices

OUT = Path(__file__).resolve().parent
GENERATED = OUT / 'generated'
CHECKOUT = Path('/tmp/tt-metal-memory-first')
DEPENDENCY = Path('/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/generated')
PYTHON = '/home/abhi/miniforge3/envs/metalium/bin/python'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_status(state, **extra):
    validation.write_json(GENERATED / 'status.json', dict(state=state, updated=datetime.now(timezone.utc).isoformat(), **extra))


def prepare():
    if (GENERATED / 'manifest.json').exists():
        raise RuntimeError('manifest exists; use --dry-run to validate or --queue to resume')
    workloads.ROOT = CHECKOUT
    workloads.VARIANTS = ('auto',)
    lengths, prepared = workloads.prepare_prompts(workloads.MODELS, workloads.CORE, GENERATED)
    base = workloads.make_plan(workloads.MODELS, workloads.CORE, 3, GENERATED, PYTHON)
    items = []
    for item in base:
        for objective in (('memory_first', 'analytical') if item['repeat'] % 2 else ('analytical', 'memory_first')):
            entry = json.loads(json.dumps(item))
            entry['objective'] = objective
            entry['source_id'] = item['id']
            entry['id'] = item['id'].replace('_auto_', f'_{objective}_')
            entry['environment']['AUTO_SHARD_OBJECTIVE'] = objective
            entry['environment']['TT_CACHE_PATH'] = str(GENERATED / 'cache' / objective / item['model'])
            items.append(entry)
    source = subprocess.check_output(['git', 'diff', 'HEAD', '--binary'], cwd=DEPENDENCY.parents[2])
    if source != (DEPENDENCY / 'source.patch').read_bytes():
        raise RuntimeError('long-context source changed since launch; cannot reuse its measurements')
    (GENERATED / 'long_context_source.patch').write_bytes(source)
    manifest = dict(runs=items, tokenizer_verification='passed', tokenizer_source_lengths=lengths,
                    prepared_prompt_lengths=prepared, dependency=str(DEPENDENCY),
                    dependency_manifest_sha256=digest(DEPENDENCY/'manifest.json'),
                    dependency_source_sha256=digest(DEPENDENCY/'source.patch'))
    validation.write_json(GENERATED/'manifest.json', manifest)
    write_status('prepared', total=len(items))
    print(f'Prepared {len(items)} comparison entries (63 heuristic, 63 analytical; reuse eligible analytical results).')


def validate(plan):
    assert plan['tokenizer_verification'] == 'passed'
    assert len({x['id'] for x in plan['runs']}) == len(plan['runs'])
    for item in plan['runs']:
        assert item['environment']['AUTO_DP'] == '0'
        assert item['environment']['AUTO_SHARD_OBJECTIVE'] == item['objective']
        assert Path(item['command'][item['command'].index('--input_prompts')+1]).is_file()
        assert Path(item['cwd']).is_dir()


def dependency_ready(plan):
    state = json.loads((DEPENDENCY/'status.json').read_text()).get('state')
    # A halted queue may resume: never steal its hardware slot or reset its cards.
    if state not in ('complete', 'complete_with_failures', 'complete_with_gaps'):
        return False, state
    if digest(DEPENDENCY/'manifest.json') != plan['dependency_manifest_sha256'] or digest(DEPENDENCY/'source.patch') != plan['dependency_source_sha256']:
        raise RuntimeError('dependency provenance changed')
    return True, state


def reusable(item, plan):
    if item['objective'] != 'analytical' or not (DEPENDENCY/'results.jsonl').exists():
        return None
    old_plan = json.loads((DEPENDENCY/'manifest.json').read_text())
    old = next((x for x in old_plan['runs'] if x['id'] == item['source_id']), None)
    if old is None or old['case'] != item['case'] or old['expected'] != item['expected']:
        return None
    # All command settings except interpreter and prompt pathname must match.
    def normalized(command):
        value = list(command[1:])
        value[value.index('--input_prompts')+1] = '<prompt>'
        return value
    if normalized(old['command']) != normalized(item['command']):
        return None
    ignore = {'PYTHONPATH', 'TT_CACHE_PATH', 'AUTO_SHARD_OBJECTIVE'}
    if {k:v for k,v in old['environment'].items() if k not in ignore} != {k:v for k,v in item['environment'].items() if k not in ignore}:
        return None
    old_prompt = old['command'][old['command'].index('--input_prompts')+1]
    new_prompt = item['command'][item['command'].index('--input_prompts')+1]
    if digest(old_prompt) != digest(new_prompt):
        return None
    candidates = [json.loads(line) for line in (DEPENDENCY/'results.jsonl').read_text().splitlines()]
    for row in reversed(candidates):
        if row['id'] == item['source_id'] and row['status'] == 'ok':
            log = Path(row['log'])
            checked = validation.parse_result(item, log.read_text(errors='replace'), row['returncode'])
            if checked['status'] == 'ok':
                return dict(checked, log=str(log), reused=True, attempts=0, objective=item['objective'],
                            ended=row['ended'], source_manifest_sha256=plan['dependency_manifest_sha256'])
    return None


def summarize(rows):
    with (GENERATED/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines=['# Memory-first versus Auto-Shard', '',
           'Three repetitions per selector/case. Ratio > 1 means memory-first is slower. '
           'Timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT; excludes compilation and the first decode step.', '',
           '| Model | Case | Heuristic ok/attempted | Auto-Shard ok/attempted | Heuristic / Auto time | Heuristic chips | Auto chips |',
           '|---|---|---:|---:|---:|---|---|']
    stats=[]
    for model in workloads.MODELS:
        for case in workloads.CORE:
            groups=[[r for r in rows if r['model']==model and r['case']==case.name and r['objective']==obj]
                    for obj in ('memory_first','analytical')]
            good=[[r for r in group if r['status']=='ok'] for group in groups]
            ratio=statistics.median(r['timed_phase_proxy_ms'] for r in good[0])/statistics.median(r['timed_phase_proxy_ms'] for r in good[1]) if all(good) else None
            chips=[sorted({int(r['selected_mesh'].split('x')[0])*int(r['selected_mesh'].split('x')[1]) for r in group}) for group in good]
            lines.append(f'| {model} | {case.name} | {len(good[0])}/{len(groups[0])} | {len(good[1])}/{len(groups[1])} | {ratio:.3f} | {chips[0]} | {chips[1]} |' if ratio is not None else
                         f'| {model} | {case.name} | {len(good[0])}/{len(groups[0])} | {len(good[1])}/{len(groups[1])} | pending | {chips[0]} | {chips[1]} |')
            for obj, group in zip(('memory_first','analytical'),good):
                if group:
                    record=dict(model=model,case=case.name,objective=obj,successful=len(group))
                    for metric in ('ttft_ms','decode_ms','decode_tok_s','timed_phase_proxy_ms'):
                        values=[r[metric] for r in group]
                        record[metric+'_median']=statistics.median(values)
                        record[metric+'_stdev']=statistics.stdev(values) if len(values)>1 else None
                    stats.append(record)
    (OUT/'COMPARISON.md').write_text('\n'.join(lines)+'\n')
    validation.write_json(GENERATED/'summary.json',stats)


def execution_command(item):
    """Keep pytest's path-valued arguments inside its own checkout.

    Pytest probes existing CLI paths for initial conftests before parsing custom
    options. A prompt in the runtime checkout loads that checkout's conftest too.
    Preserve manifest inputs, but stage identical bytes beside the test source.
    """
    command = list(item['command'])
    index = command.index('--input_prompts') + 1
    source = Path(command[index])
    target = CHECKOUT / 'experiments/memory_first_inputs' / item['model'] / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open('xb') as stream:
            stream.write(source.read_bytes())
    if digest(source) != digest(target):
        raise RuntimeError(f'staged prompt differs from manifest: {target}')
    command[index] = str(target)
    return command


def preflight(plan):
    """Collect one case per model/objective without opening accelerator devices."""
    seen = set()
    for item in plan['runs']:
        key = (item['model'], item['objective'])
        if key in seen:
            continue
        seen.add(key)
        log = GENERATED / f"collection-{item['model']}-{item['objective']}.log"
        command = ['timeout', '120s', *execution_command(item), '--collect-only']
        with log.open('w') as stream:
            rc = subprocess.run(command, cwd=CHECKOUT, env=validation.environment(item, ROOT),
                                stdout=stream, stderr=subprocess.STDOUT).returncode
        data = log.read_text(errors='replace')
        if rc != 0 or '1/44 tests collected' not in data:
            # Pytest versions vary in their wording, but exactly one selected test is required.
            import re
            if rc != 0 or not re.search(r'44 tests collected / 43 deselected / 1 selected', data):
                raise RuntimeError(f'pytest collection failed: {log}')
        print('COLLECTION OK', *key, flush=True)


def latest_results(rows):
    return list({row['id']: row for row in rows}.values())


def execute(item):
    command=['timeout','--signal=TERM','--kill-after=30s','30m',*execution_command(item)]
    env=validation.environment(item,ROOT)
    for attempt in range(1,4):
        validation.devices_idle()
        log=GENERATED/'logs'/f"{item['id']}.attempt-{attempt}-{time.time_ns()}.log"
        with log.open('x') as stream:
            stream.write(json.dumps(dict(item, executed_command=command))+'\n');stream.flush()
            rc=subprocess.run(command,cwd=CHECKOUT,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
        data=log.read_text(errors='replace')
        row=validation.parse_result(item,data,rc)
        if item['objective']=='memory_first' and 'objective=memory_first' not in data:
            row.update(status='failed',reason=row['reason'] + '; missing heuristic selection marker')
        row.update(log=str(log),reused=False,attempts=attempt,objective=item['objective'],
                   ended=datetime.now(timezone.utc).isoformat(),source_manifest_sha256='')
        if "option names" in data and "already added" in data or 'ImportError while loading conftest' in data:
            row['reason'] += '; pytest setup failure: no hardware retry'
            return row
        if row['status']=='ok' or attempt==3:
            return row
        write_status('recovering',current=item['id'],attempt=attempt)
        # Same bounded, idle-device-guarded recovery used by the DP sweeps.
        try:
            reset_devices(log.with_suffix('.reset.log'))
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            row['reason'] += '; recovery stopped: ' + str(error)
            return row
    raise AssertionError('unreachable')


def run(plan, retry_failed=False):
    path=GENERATED/'results.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    rows=latest_results(rows)
    done={r['id'] for r in rows if not retry_failed or r['status']=='ok'}
    (GENERATED/'logs').mkdir(exist_ok=True)
    failures=0
    for item in plan['runs']:
        if item['id'] in done: continue
        write_status('running',current=item['id'],completed=len(rows),total=len(plan['runs']))
        print(datetime.now(timezone.utc).isoformat(),'START',item['id'],flush=True)
        row=reusable(item,plan) or execute(item)
        rows=latest_results([*rows, row])
        with path.open('a') as stream: stream.write(json.dumps(row)+'\n')
        summarize(rows)
        print('END',item['id'],row['status'],'reused',row['reused'],flush=True)
        if not row['reused']:
            failures=failures+1 if row['status']!='ok' else 0
        if failures>=2 or 'recovery stopped:' in row['reason'] or 'pytest setup failure:' in row['reason']:
            write_status('halted',reason='setup/recovery failure or two consecutive exhausted hardware runs',completed=len(rows))
            return 1
    write_status('complete_with_failures' if any(r['status']!='ok' for r in rows) else 'complete',completed=len(rows))
    return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--queue',action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args=parser.parse_args()
    if args.prepare: prepare(); return 0
    plan=json.loads((GENERATED/'manifest.json').read_text());validate(plan)
    if args.preflight:
        preflight(plan); return 0
    if args.dry_run:
        print(f"Validated {len(plan['runs'])} commands; no hardware accessed.");return 0
    if not args.queue: parser.error('use --prepare, --dry-run, or --queue')
    with (GENERATED/'queue.lock').open('a') as own_lock:
        fcntl.flock(own_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            ready,state=dependency_ready(plan)
            write_status('waiting_for_long_context',dependency_state=state,total=len(plan['runs']))
            if ready: break
            time.sleep(30)
        with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as hardware_lock:
            # The predecessor releases this only after it has exited its run loop.
            fcntl.flock(hardware_lock,fcntl.LOCK_EX)
            hashes=json.loads((GENERATED/'source_hashes.json').read_text())
            for name, expected in hashes.items():
                if digest(name) != expected:
                    raise RuntimeError(f'frozen evaluation source changed: {name}')
            validation.devices_idle()
            return run(plan, retry_failed=args.retry_failed)


if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as error:
        if GENERATED.exists(): write_status('halted',reason=str(error))
        raise
