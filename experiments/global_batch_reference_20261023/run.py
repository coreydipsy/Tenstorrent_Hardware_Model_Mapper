#!/usr/bin/env python3
"""Queue all non-winning candidates and compare their measured throughput with auto picks."""
import csv
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.device_recovery import run_with_recovery
AUTO = ROOT / 'experiments/global_batch_auto_20261023'
PRIOR = ROOT / 'experiments/global_batch_20261022'
spec = importlib.util.spec_from_file_location('prior_sweep', PRIOR / 'run.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def write_status(state, **extra):
    path = OUT / 'status.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(state=state, **extra)) + '\n')
    temporary.replace(path)


def build_manifest():
    records = json.loads((OUT / 'candidates.json').read_text())
    manifest = []
    for repeat in range(1, 4):
        # Rotate order across repetitions, while keeping each model's configurations together.
        for model in prior.MODELS:
            indices = [i for i, r in enumerate(records) if r['model'] == model and r['rank'] > 1]
            indices = indices[repeat-1:] + indices[:repeat-1]
            for index in indices:
                record = records[index]
                row = {key: record[key] for key in ('model', 'global_batch', 'micro_batch', 'dp', 'shape')}
                row.update(id=f"{model}_g{row['global_batch']}_{row['shape']}_dp{row['dp']}_r{repeat}", repeat=repeat)
                command = prior.command(row)
                position = command.index('--batch_size')
                command[position:position+2] = ['--global_batch_size', str(row['global_batch'])]
                position = command.index('-m')
                command[position:position+2] = [str(OUT / 'run_candidate.py'), str(OUT / 'candidates.json'), str(index)]
                env = prior.environment(row)
                env.pop('FORCE_MESH', None)
                env.update(PYTHONPATH=str(ROOT / 'toy_problem') + ':' + str(ROOT), HF_HUB_OFFLINE='1')
                selected = {key: env[key] for key in (
                    'HF_MODEL', 'MESH_DEVICE', 'AUTO_DP', 'FORCE_HOST_SAMPLING', 'TT_CACHE_PATH', 'PYTHONPATH', 'HF_HUB_OFFLINE'
                )}
                manifest.append(dict(row, candidate_index=index, command=command, environment=selected))
    return manifest


def read_rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def update_reference(rows):
    if rows:
        with (OUT / 'measurements.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    automatic = read_rows(AUTO / 'measurements.csv')
    all_rows = automatic + rows
    records = json.loads((OUT / 'candidates.json').read_text())
    lines = ['# Measured best-candidate reference', '',
             'Metric: median aggregate decode throughput. Auto-pick samples come from the preceding sweep; '
             'alternative-plan samples come from this queued sweep. Three repetitions per plan.',
             'Best observed is not a complete reference until every candidate has three successful samples. '
             'Model selection estimates prefill plus decode, whereas this comparison measures decode throughput.', '',
             '| Model | Global batch | Complete candidates / total | Best observed mesh / DP | Best tok/s | Auto pick | Auto tok/s | Gap to best |',
             '|---|---:|---:|---|---:|---|---:|---:|']
    for model in prior.MODELS:
        for batch in (1, 2, 4, 8, 16, 32, 64, 128):
            candidates = [r for r in records if r['model'] == model and r['global_batch'] == batch]
            measured, complete = {}, 0
            for candidate in candidates:
                key = (candidate['shape'], candidate['dp'])
                values = [float(r['decode_tok_s']) for r in all_rows
                          if r['status'] == 'ok' and r['model'] == model and int(r['global_batch']) == batch
                          and r['shape'] == key[0] and int(r['dp']) == key[1]]
                complete += len(values) >= 3
                if values:
                    measured[key] = statistics.median(values)
            auto = next(r for r in candidates if r['rank'] == 1)
            auto_key = (auto['shape'], auto['dp'])
            if not measured:
                continue
            best = max(measured, key=measured.get)
            auto_speed = measured.get(auto_key)
            gap = f'{100 * (measured[best] - auto_speed) / measured[best]:.2f}%' if auto_speed else 'pending'
            speed_text = f'{auto_speed:.2f}' if auto_speed else 'pending'
            lines.append(f'| {model} | {batch} | {complete}/{len(candidates)} | {best[0]} / DP{best[1]} | '
                         f'{measured[best]:.2f} | {auto_key[0]} / DP{auto_key[1]} | {speed_text} | {gap} |')
    (OUT / 'REFERENCE.md').write_text('\n'.join(lines) + '\n')


def await_auto_sweep(producer_pid):
    write_status('queued', waiting_for=str(AUTO / 'status.json'), total=306)
    print('Waiting for automatic-selection sweep to complete.', flush=True)
    while True:
        try:
            status = json.loads((AUTO / 'status.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            status = {}
        alive = True
        try:
            os.kill(producer_pid, 0)
        except ProcessLookupError:
            alive = False
        finished = status.get('state') == 'complete' or (
            status.get('state') == 'complete_with_gaps' and '--allow-auto-gaps' in sys.argv
        )
        if finished and not alive:
            if status.get('state') == 'complete_with_gaps':
                print('Auto sweep has failed/deferred samples; reference coverage remains incomplete.', flush=True)
            return True
        if status.get('state') == 'halted' or not alive:
            write_status('blocked', reason='preceding sweep did not finish successfully; inspect before resuming')
            return False
        time.sleep(15)


def main():
    manifest = build_manifest()
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if '--dry-run' in sys.argv:
        print(f'{len(manifest)} queued alternative-plan runs; rank-1 samples reused from the auto sweep.')
        return 0
    if '--wait-pid' not in sys.argv:
        raise ValueError('provide --wait-pid for the preceding sweep to avoid overlapping accelerator runs')
    pid = int(sys.argv[sys.argv.index('--wait-pid') + 1])
    if not await_auto_sweep(pid):
        return 1
    (OUT / 'logs').mkdir(exist_ok=True)
    rows = read_rows(OUT / 'measurements.csv')
    done = {r['id'] for r in rows}
    update_reference(rows)
    for item in manifest:
        if item['id'] in done:
            continue
        row = {key: item[key] for key in ('id', 'model', 'global_batch', 'micro_batch', 'dp', 'shape', 'repeat')}
        write_status('running', current=row['id'], completed=len(rows), total=len(manifest))
        print(datetime.now(timezone.utc).isoformat(), 'START', row['id'], flush=True)
        log = OUT / 'logs' / f"{row['id']}.log"
        env = prior.environment(row)
        env.pop('FORCE_MESH', None)
        env.update(item['environment'])
        shape = tuple(map(int, row['shape'].split('x')))
        expected = f"reference: picked {shape}, data_parallel={row['dp']}, micro_batch={row['micro_batch']}, global_batch={row['global_batch']}"
        def recovering(attempt, attempt_log):
            write_status('recovering', current=row['id'], completed=len(rows), total=len(manifest),
                         failed_attempt=attempt, log=str(attempt_log.relative_to(OUT)))
        result = run_with_recovery(
            item['command'], env=env, cwd=ROOT, log=log, metadata=item,
            global_batch=row['global_batch'], expected=expected, on_recovery=recovering,
        )
        rc, log, ok = result.returncode, result.log, result.ok
        ms, user, total = result.metrics
        rows.append(dict(row, status='ok' if ok else 'failed', returncode=rc,
                         decode_tok_s=total, decode_tok_s_user=user, decode_ms=ms, log=str(log.relative_to(OUT))))
        update_reference(rows)
        print('END', row['id'], rows[-1]['status'], 'tok/s', total, flush=True)
        if not ok:
            write_status('halted', completed=len(rows), total=len(manifest), reason=result.reason)
            return 1
    write_status('complete', completed=len(rows), total=len(manifest))
    return 0


if __name__ == '__main__':
    sys.exit(main())
