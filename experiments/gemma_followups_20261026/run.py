#!/usr/bin/env python3
"""Serial Gemma long-context and DP follow-ups, sharing the existing hardware lock."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.memory_first_20261025 import run as baseline
from experiments.gemma_memory_first_20261026 import execution

OUT = Path(__file__).resolve().parent
CHECKOUT = Path('/tmp/tt-metal-gemma-memory-first')
TERMINAL = {'complete', 'complete_with_failures', 'complete_with_gaps'}
ORIGINAL_PARSE = baseline.validation.parse_result
QUEUE_OWNED = False


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    baseline.validation.write_json(path, value)


def dependency(suite):
    return (ROOT/'experiments/gemma_memory_first_20261026/generated/status.json'
            if suite == 'long_context' else OUT/'long_context/status.json')


def ready(suite):
    try:
        data = json.loads(dependency(suite).read_text())
    except (OSError, json.JSONDecodeError):
        data = {'state': 'unavailable'}
    return data.get('state') in TERMINAL, data.get('state')


def configure(suite, plan):
    target = OUT/suite
    baseline.OUT = target
    baseline.GENERATED = target
    baseline.CHECKOUT = CHECKOUT
    baseline.execute = execution.execute
    baseline.reusable = lambda item, plan: None

    def status(state, **extra):
        path = target/'results.jsonl'
        rows = baseline.latest_results([json.loads(x) for x in path.read_text().splitlines()]) if path.exists() else []
        counts = dict(completed=len(rows), total=len(plan['runs']),
                      successful=sum(r['status'] == 'ok' for r in rows),
                      failed=sum(r['status'] != 'ok' for r in rows))
        counts.update(extra)
        write_json(target/'status.json', dict(state=state, updated=datetime.now(timezone.utc).isoformat(), **counts))

    baseline.write_status = status
    execution.status = status
    baseline.summarize = lambda rows: summarize(target, rows)
    baseline.validation.parse_result = parse_dp if suite == 'dp' else ORIGINAL_PARSE


def parse_dp(item, data, returncode):
    """Require the frozen plan, actual prepared workload and one passing pytest case."""
    data = re.sub(r'\x1b\[[0-9;]*m', '', data)
    speeds = re.findall(r'Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)', data)
    ttfts = re.findall(r'Average Time to First Token \(TTFT\):\s*([\d.]+)ms', data)
    shape = tuple(map(int, item['shape'].split('x')))
    expected = f"picked {shape}, data_parallel={item['dp']}, micro_batch={item['micro_batch']}, global_batch={item['global_batch']}"
    prepared = (f"auto-shard: prepared DP={item['dp']}, 1 batches, prompt tokens min=128, max=128, "
                f"mean=128.00; cost workload prefill_len=128.0, decode_steps=200")
    # Workload summary may render its integral prefill length with or without .0.
    prepared_ok = prepared in data or prepared.replace('prefill_len=128.0', 'prefill_len=128') in data
    reasons = []
    if returncode != 0: reasons.append(f'process exit {returncode}')
    if not re.search(r'\b1 passed\b', data): reasons.append('expected one passing pytest case')
    if expected not in data: reasons.append('selected mesh/DP differs from manifest')
    if not prepared_ok: reasons.append('prepared workload differs from manifest')
    if len(speeds) != 1 or len(ttfts) != 1: reasons.append('missing or duplicate timing summary')
    ms, user, total = map(float, speeds[0]) if len(speeds) == 1 else (None, None, None)
    if user is not None and (user <= 0 or abs(total/user-item['global_batch']) > .1):
        reasons.append('throughput does not match global batch')
    return dict(id=item['id'], model='gemma', case=item['case']['name'], variant=item['variant'],
                repeat=item['repeat'], global_batch=item['global_batch'], micro_batch=item['micro_batch'],
                dp=item['dp'], selected_mesh=item['shape'], status='failed' if reasons else 'ok',
                reason='; '.join(reasons), returncode=returncode, decode_ms=ms,
                decode_tok_s_user=user, decode_tok_s=total, ttft_ms=float(ttfts[0]) if len(ttfts)==1 else None)


def summarize(target, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = target/'results.csv.tmp'
    with temporary.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target/'results.csv')


def validate(suite, plan):
    assert plan['suite'] == suite and plan['runs']
    assert len({r['id'] for r in plan['runs']}) == len(plan['runs'])
    for row in plan['runs']:
        assert row['cwd'] == str(CHECKOUT)
        assert row['environment']['HF_MODEL'] == 'google/gemma-3-27b-it'
        assert row['environment']['AUTO_SHARD_OBJECTIVE'] == 'analytical'
        assert row['environment']['FORCE_HOST_SAMPLING'] == '1'
        assert Path(row['command'][row['command'].index('--input_prompts')+1]).is_file()
        assert row['environment']['AUTO_DP'] == ('1' if suite == 'dp' else '0')
        if suite == 'dp': assert row['micro_batch'] * row['dp'] == row['global_batch']
    for path, expected in json.loads((OUT/suite/'source_hashes.json').read_text()).items():
        if digest(path) != expected: raise RuntimeError('frozen source changed: '+path)


def main():
    global QUEUE_OWNED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=('long_context', 'dp'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--queue', action='store_true')
    args = parser.parse_args()
    plan = json.loads((OUT/args.suite/'manifest.json').read_text())
    configure(args.suite, plan)
    validate(args.suite, plan)
    if args.dry_run:
        print(f"Validated {args.suite}: {len(plan['runs'])} runs; predecessor {dependency(args.suite)}")
        return 0
    if args.preflight:
        # Collect auto and forced entrypoints, without accessing accelerators.
        seen = set()
        for item in plan['runs']:
            entrypoint = item['variant'] == 'auto'
            if entrypoint in seen: continue
            seen.add(entrypoint)
            baseline.preflight({'runs': [item]})
        return 0
    if not args.queue: parser.error('select --dry-run, --preflight or --queue')
    with (OUT/args.suite/'queue.lock').open('a') as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        QUEUE_OWNED = True
        while True:
            ok, state = ready(args.suite)
            baseline.write_status('queued', dependency=str(dependency(args.suite)), dependency_state=state)
            if ok: break
            time.sleep(30)
        with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as hardware:
            baseline.write_status('waiting_for_hardware_lock')
            fcntl.flock(hardware, fcntl.LOCK_EX)
            if not ready(args.suite)[0]: raise RuntimeError('predecessor restarted while waiting for hardware')
            validate(args.suite, plan)
            baseline.validation.devices_idle()
            (OUT/args.suite/'logs').mkdir(exist_ok=True)
            baseline.write_status('recovering', reason='initial reset')
            execution.reset_devices(OUT/args.suite/'logs'/f'initial-{time.time_ns()}.reset.log')
            return baseline.run(plan)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        # Do not overwrite a live queue's status when a duplicate launcher fails its lock.
        if QUEUE_OWNED: baseline.write_status('halted', reason=str(error))
        raise
