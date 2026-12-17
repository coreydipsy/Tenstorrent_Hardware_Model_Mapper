#!/usr/bin/env python3
"""Export canonical DP measurements with experiment IDs and portable source paths."""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['suite', 'experiment_id', 'stage', 'selection_mode', 'id', 'model',
          'global_batch', 'micro_batch', 'dp', 'shape', 'repeat', 'status', 'returncode',
          'decode_tok_s', 'decode_tok_s_user', 'decode_ms', 'source_csv', 'source_log']
SOURCE_FIELDS = FIELDS[4:16] + ['log']


def read_snapshot(path):
    """Avoid reading a CSV while a runner rewrites it after a completed repetition."""
    for _ in range(10):
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns) and data.endswith(b'\n'):
            reader = csv.DictReader(io.StringIO(data.decode()))
            if reader.fieldnames != SOURCE_FIELDS:
                raise ValueError(f'{path}: unexpected CSV columns: {reader.fieldnames}')
            rows = list(reader)
            if all(None not in row and all(value is not None for value in row.values()) for row in rows):
                return rows
        time.sleep(0.05)
    raise RuntimeError(f'{path} is being rewritten; retry the export')


def collect():
    catalog = json.loads((ROOT / 'experiments/dp_catalog.json').read_text())
    combined, coverage, keys = [], [], set()
    for experiment in catalog['experiments']:
        source = experiment['canonical_csv']
        if source is None:
            coverage.append(dict(experiment_id=experiment['experiment_id'], state='markdown_only', rows=0))
            continue
        path = ROOT / source
        if not path.exists():
            coverage.append(dict(experiment_id=experiment['experiment_id'], state='not_started', rows=0))
            continue
        rows = read_snapshot(path)
        for row in rows:
            key = (experiment['experiment_id'], row['id'])
            if key in keys:
                raise ValueError(f'duplicate run: {key}')
            keys.add(key)
            if int(row['micro_batch']) * int(row['dp']) != int(row['global_batch']):
                raise ValueError(f'inconsistent batch sizes: {key}')
            if row['status'] not in ('ok', 'failed'):
                raise ValueError(f'unrecognized run status: {key}')
            if row['status'] == 'ok':
                if int(row['returncode']) != 0 or any(float(row[field]) <= 0 for field in ('decode_tok_s', 'decode_tok_s_user', 'decode_ms')):
                    raise ValueError(f'invalid successful measurement: {key}')
            source_log = (path.parent / row.pop('log')).relative_to(ROOT).as_posix()
            combined.append(dict(suite='dp', experiment_id=experiment['experiment_id'],
                                 stage=experiment['stage'], selection_mode=experiment['selection_mode'],
                                 **row, source_csv=source, source_log=source_log))
        coverage.append(dict(experiment_id=experiment['experiment_id'], state='available', rows=len(rows),
                             successful=sum(r['status'] == 'ok' for r in rows), planned_runs=experiment['planned_runs']))
    return combined, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/dp_results/measurements.csv')
    args = parser.parse_args()
    rows, coverage = collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(args.output)
    meta = dict(schema_version=1, suite='dp', exported_at_utc=datetime.now(timezone.utc).isoformat(),
                rows=len(rows), experiments=coverage)
    args.output.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'Exported {len(rows)} DP measurements to {args.output}')
    for item in coverage:
        print(f"  {item['experiment_id']}: {item['rows']} rows ({item['state']})")


if __name__ == '__main__':
    main()
