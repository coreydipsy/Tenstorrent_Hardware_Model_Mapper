#!/usr/bin/env python3
"""Serial, resumable matched-global-batch hardware sweep."""
import csv
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
PYTHON = '/home/abhi/miniforge3/envs/metalium/bin/python'
MODELS = {'llama': 'meta-llama/Llama-3.1-8B', 'qwen': 'Qwen/Qwen2.5-7B',
          'phi': 'microsoft/Phi-3.5-mini-instruct'}
FIELDS = ['id', 'model', 'global_batch', 'micro_batch', 'dp', 'shape', 'repeat',
          'status', 'returncode', 'decode_tok_s', 'decode_tok_s_user', 'decode_ms', 'log']

def matrix():
    # Rotate plan order between repetitions to reduce ordering bias.
    plans = [('1x4', 1), ('1x2', 2), ('1x1', 4)]
    rows = []
    for repeat in range(1, 4):
        for model in MODELS:
            for batch in (4, 8):
                for shape, dp in plans[repeat-1:] + plans[:repeat-1]:
                    rows.append(dict(id=f'{model}_g{batch}_tp{4//dp}_dp{dp}_r{repeat}',
                                     model=model, global_batch=batch, micro_batch=batch//dp,
                                     dp=dp, shape=shape, repeat=repeat))
    return rows

def command(row):
    return ['timeout', '--signal=TERM', '--kill-after=30s', '30m', PYTHON, '-m', 'pytest',
            'models/tt_transformers/demo/simple_text_demo_auto_shard.py',
            '-k', 'performance and batch-1', '-s', '-v', '--max_seq_len', '1024',
            '--max_generated_tokens', '200', '--batch_size', str(row['micro_batch']),
            '--stop_at_eos', '0', '--enable_trace', '--page_params',
            json.dumps({'page_block_size': 32, 'page_max_num_blocks_per_dp':
                        32 * row['micro_batch']})]

def environment(row):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('AUTO_SHARD_', 'FORCE_')) or key in (
            'TT_MESH_GRAPH_DESC_PATH', 'TT_CACHE_PATH', 'HF_MODEL', 'AUTO_DP', 'MESH_DEVICE',
            'PYTEST_ADDOPTS', 'CI'):
            env.pop(key, None)
    env.update(HF_MODEL=MODELS[row['model']], TT_METAL_HOME=str(ROOT), ARCH_NAME='wormhole_b0',
               MESH_DEVICE='AUTO', AUTO_DP='1', FORCE_MESH=row['shape'], FORCE_HOST_SAMPLING='1',
               TT_CACHE_PATH=str(OUT / 'cache' / row['model'] / f"{row['shape']}_dp{row['dp']}"),
               PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
               PATH=str(Path(PYTHON).parent) + ':' + env.get('PATH', ''),
               PYTHONPATH=str(ROOT) + ':' + env.get('PYTHONPATH', ''))
    return env

def summarize(rows):
    with (OUT / 'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Matched global batch: measured decode throughput', '',
             'Global batch = micro batch × DP. Four chips used in every plan. '
             'Medians of successful repetitions; failures remain visible in results.csv.', '',
             '| Model | Global batch | TP | DP | Micro batch | Successful runs | Median tok/s | Min–max tok/s |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        for batch in (4, 8):
            for dp in (1, 2, 4):
                values = [float(r['decode_tok_s']) for r in rows if r['model'] == model
                          and int(r['global_batch']) == batch and int(r['dp']) == dp
                          and r['status'] == 'ok']
                if values:
                    lines.append(f'| {model} | {batch} | {4//dp} | {dp} | {batch//dp} | {len(values)}/3 | '
                                 f'{statistics.median(values):.2f} | {min(values):.2f}–{max(values):.2f} |')
    (OUT / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')

def main():
    plan = matrix()
    (OUT / 'manifest.json').write_text(json.dumps([
        dict(r, command=command(r), environment={k: environment(r)[k] for k in (
            'HF_MODEL', 'MESH_DEVICE', 'AUTO_DP', 'FORCE_MESH', 'FORCE_HOST_SAMPLING', 'TT_CACHE_PATH')})
        for r in plan], indent=2) + '\n')
    if '--dry-run' in sys.argv:
        print(f'Validated manifest: {len(plan)} runs; every micro_batch * dp == global_batch')
        assert all(r['micro_batch'] * r['dp'] == r['global_batch'] for r in plan)
        return
    rows = list(csv.DictReader((OUT / 'results.csv').open())) if (OUT / 'results.csv').exists() else []
    done = {r['id'] for r in rows}
    failures = 0
    for row in plan:
        if row['id'] in done:
            continue
        log = OUT / 'logs' / (row['id'] + '.log')
        print(datetime.now(timezone.utc).isoformat(), 'START', row['id'], flush=True)
        (OUT / 'status.json').write_text(json.dumps({'state': 'running', 'current': row['id'], 'completed': len(rows)}))
        with log.open('w') as f:
            f.write(json.dumps(dict(row, command=command(row))) + '\n')
            f.flush()
            rc = subprocess.run(command(row), cwd=ROOT, env=environment(row), stdout=f, stderr=subprocess.STDOUT).returncode
        data = log.read_text(errors='replace')
        matches = re.findall(r'Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)', data)
        # Verify that the auto-DP parameter rewrite really happened for replicated plans.
        dp_ok = row['dp'] == 1 or f"data_parallel 1 -> {row['dp']} " in data
        ok = rc == 0 and len(matches) == 1 and dp_ok
        ms, user, total = matches[-1] if matches else ('', '', '')
        if ok:
            ok = abs(float(total) / float(user) - row['global_batch']) < 0.05
        rows.append(dict(row, status='ok' if ok else 'failed', returncode=rc,
                         decode_tok_s=total, decode_tok_s_user=user, decode_ms=ms,
                         log=str(log.relative_to(OUT))))
        summarize(rows)
        failures = 0 if ok else failures + 1
        print('END', row['id'], rows[-1]['status'], 'tok/s', total, flush=True)
        if rc in (124, 137) or failures >= 2:
            (OUT / 'status.json').write_text(json.dumps({'state': 'halted', 'reason': 'timeout or consecutive failures; inspect logs before resume', 'completed': len(rows)}))
            return 1
    (OUT / 'status.json').write_text(json.dumps({'state': 'complete', 'completed': len(rows)}))
    return 0

if __name__ == '__main__':
    sys.exit(main())
