#!/usr/bin/env python3
"""Read-only result audit. Prints JSON; never starts tests or changes runner state."""
import collections
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'experiments'
EXTERNAL = Path('/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads')
SUITES = [
    ('Gemma repaired heuristics', 'gemma_heuristics_20261110/generated', ['results.csv'], 126),
    ('Model-weighted workload heuristic', 'model_workload_20261109/generated', ['results.csv'], 105),
    ('Workload-size heuristic', 'workload_size_20261105/generated', ['results.csv'], 105),
    ('Llama 1B DP', 'llama1b_dp_20261104/generated', ['results.csv'], 126),
    ('Max-TP 1x4 rerun', 'max_tp_1x4_20261102/generated', ['results.csv'], 105),
    ('Fixed global batch', 'global_batch_20261022', ['results.csv'], 54),
    ('Original AUTO DP', 'global_batch_auto_20261023', ['measurements.csv'], 72),
    ('Original reference DP', 'global_batch_reference_20261023', ['measurements.csv'], 306),
    ('Qwen original default sampling', 'qwen_default_sampling_20261026',
     ['auto/measurements.csv', 'reference/measurements.csv'], 126),
    ('Original long context', str(EXTERNAL / 'generated'), ['results.csv'], 210),
    ('Memory-first', 'memory_first_20261025/generated', ['results.csv'], 126),
    ('Max-TP three models', 'max_tp_20261026/generated', ['results.csv'], 126),
    ('Max-TP Llama 1B', 'max_tp_20261026/llama1b/generated', ['results.csv'], 42),
    ('Gemma memory-first', 'gemma_memory_first_20261026/generated', ['results.csv'], 42),
    ('Gemma long context', 'gemma_followups_20261026/long_context', ['results.csv'], 57),
    ('Gemma DP', 'gemma_followups_20261026/dp', ['results.csv'], 33),
    ('Qwen revised DP', 'qwen_sampling_ranking_20261026/generated/dp', ['results.csv'], 126),
    ('Qwen revised long context', 'qwen_sampling_ranking_20261026/generated/long_context', ['results.csv'], 105),
    ('Qwen phase calibration', 'qwen_phase_calibrated_20261028/generated/long_context', ['results.csv'], 105),
    ('Heuristic follow-ups', 'heuristic_followups_20261028/generated', ['results.csv'], 63),
]


def stable_text(path):
    for _ in range(3):
        before = path.stat()
        data = path.read_text()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return data
    raise RuntimeError(f'File changing during read; rerun audit: {path}')


def load(path):
    return json.loads(stable_text(path))


def audit():
    report = dict(observed_at_utc=datetime.now(timezone.utc).isoformat(), suites=[], issues=[])
    known = set()
    for name, directory, filenames, total in SUITES:
        base = EXP / directory
        status_path = base / 'status.json'
        known.add(status_path)
        state = load(status_path) if status_path.exists() else {'state': 'no_status_yet'}
        rows, issues, paths = [], [], []
        manifest_path = base / 'manifest.json'
        manifest_ids = None
        if manifest_path.exists():
            manifest = load(manifest_path)
            runs = manifest if isinstance(manifest, list) else manifest.get('runs', [])
            manifest_ids = {r['id'] for r in runs}
            if len(manifest_ids) != len(runs):
                issues.append('duplicate manifest IDs')
        for filename in filenames:
            path = base / filename
            if not path.exists():
                continue
            paths.append(str(path))
            current = list(csv.DictReader(io.StringIO(stable_text(path))))
            rows.extend(current)
            for row in current:
                run_id = row.get('id', '<missing>')
                if None in row or any(v is None for v in row.values()):
                    issues.append(f'{run_id}: malformed CSV row')
                if manifest_ids is not None and run_id not in manifest_ids:
                    issues.append(f'{run_id}: not in manifest')
                for field in ('log', 'heartbeat_log'):
                    value = row.get(field)
                    if value and not (path.parent / value).is_file():
                        issues.append(f'{run_id}: missing {field}: {value}')
                if row.get('status') == 'ok':
                    if row.get('returncode') != '0' or not row.get('log'):
                        issues.append(f'{run_id}: success missing zero exit/raw log')
                    for field in ('decode_ms', 'decode_tok_s', 'decode_tok_s_user', 'ttft_ms', 'timed_phase_proxy_ms'):
                        if field not in row:
                            continue
                        try:
                            value = float(row[field])
                            valid = math.isfinite(value) and value > 0
                        except (ValueError, TypeError):
                            valid = False
                        if not valid:
                            issues.append(f'{run_id}: invalid successful metric {field}')
            journal = path.with_suffix('.jsonl')
            if journal.exists():
                latest = {r['id']: r for r in map(json.loads, stable_text(journal).splitlines())}
                csv_rows = {r['id']: r for r in current}
                if latest.keys() != csv_rows.keys():
                    issues.append(f'{filename}: journal/CSV ID mismatch (rerun if active)')
                for run_id in latest.keys() & csv_rows.keys():
                    for field, value in csv_rows[run_id].items():
                        expected = latest[run_id].get(field)
                        if value != ('' if expected is None else str(expected)):
                            issues.append(f'{run_id}: journal/CSV mismatch: {field}')
        history_counts = {}
        for filename in ('results.jsonl', 'attempts.jsonl'):
            journal = base / filename
            if not journal.exists():
                continue
            history = [json.loads(line) for line in stable_text(journal).splitlines()]
            history_counts[filename] = len(history)
            for row in history:
                for field in ('log', 'heartbeat_log', 'reset_log'):
                    value = row.get(field)
                    if value and not (base / value).is_file():
                        issues.append(f'{filename}/{row.get("id")}: missing {field}: {value}')
        ids = [r.get('id') for r in rows]
        if len(ids) != len(set(ids)):
            issues.append('duplicate canonical result IDs')
        if state.get('completed', len(rows)) != len(rows):
            issues.append('status completed count differs from canonical rows (rerun if active)')
        counts = dict(collections.Counter(r.get('status') for r in rows))
        item = dict(name=name, directory=str(base), state=state, total=total,
                    canonical_csvs=paths, rows=len(rows), outcomes=counts,
                    reused=sum(str(r.get('reused', '')).lower() == 'true' for r in rows),
                    remaining_without_row=total-len(rows), history_rows=history_counts, issues=issues)
        report['suites'].append(item)
        report['issues'].extend(f'{name}: {issue}' for issue in issues)
    # Includes ignored files and intentionally lists diagnostics/snapshots separately.
    report['other_status_files'] = [str(p) for root in (EXP, EXTERNAL)
                                    for p in sorted(root.rglob('status.json')) if p not in known]
    report['new_manifest_directories_to_review'] = [
        str(p.parent) for p in sorted(EXP.rglob('manifest.json'))
        if p.parent / 'status.json' not in known
        and not any(part in ('data', 'logs', 'setup_attempts', 'long_context_archive_20261028')
                    or part.startswith(('requeue-', 'runner_repair')) for part in p.parts)
    ]
    return report


if __name__ == '__main__':
    result = audit()
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['issues']))
