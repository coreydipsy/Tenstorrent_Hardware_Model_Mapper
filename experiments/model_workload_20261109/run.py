#!/usr/bin/env python3
"""Model-weighted workload heuristic sweep using frozen thresholds and guarded recovery."""
import argparse
import csv
from datetime import datetime, timezone
import difflib
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.memory_first_20261025 import run as b
from experiments.gemma_memory_first_20261026 import execution as recovery

OUT = Path(__file__).resolve().parent
GENERATED = OUT / 'generated'
SOURCE = Path('/tmp/tt-metal-workload-size')
CHECKOUT = Path('/tmp/tt-metal-model-workload')
ORIGINAL_PARSE = b.validation.parse_result
MODEL_GROUPS = [('llama', 'host'), ('qwen', 'host'), ('phi', 'host'),
                ('llama1b', 'host'), ('qwen', 'default')]
PARENTS = [ROOT / 'experiments' / name / 'generated' for name in
           ('max_tp_20261026', 'max_tp_20261026/llama1b', 'heuristic_followups_20261028')]
PLAN = None
OWNED = False


def status(state, **extra):
    path = GENERATED / 'results.jsonl'
    rows = b.latest_results([json.loads(line) for line in path.read_text().splitlines()]) if path.exists() else []
    counts = dict(completed=len(rows), successful=sum(r['status'] == 'ok' for r in rows),
                  failed=sum(r['status'] != 'ok' for r in rows), total=105)
    counts.update(extra)
    b.validation.write_json(GENERATED / 'status.json', dict(
        state=state, controller_pid=os.getpid(), updated=datetime.now(timezone.utc).isoformat(), **counts))


def configure():
    b.OUT = OUT
    b.GENERATED = GENERATED
    b.CHECKOUT = CHECKOUT
    b.write_status = status
    recovery.status = status
    b.execute = execute
    b.reusable = lambda *args: None
    b.summarize = summarize
    b.validation.parse_result = parse_result


BUDGET = 8192 * 10**9  # Dense parameter-token products per chip; frozen before timing.


def dense_parameters(config):
    d = config['hidden_size']
    heads = config['num_attention_heads']
    head_dim = config.get('head_dim') or d // heads
    qkv = head_dim * (heads + 2 * config.get('num_key_value_heads', heads))
    return config['num_hidden_layers'] * (d*qkv + heads*head_dim*d + 3*d*config['intermediate_size']) + d*config['vocab_size']


def expected_shape(case, parameters):
    score = parameters * case['batch'] * case['prompt_tokens']
    return [1, next((n for n in (1,2,4) if score <= BUDGET*n),4)]


def prepare():
    if (GENERATED / 'manifest.json').exists():
        raise RuntimeError('manifest exists; use --dry-run or --queue')
    template_path = ROOT / 'experiments/max_tp_1x4_20261102/generated/manifest.json'
    template = json.loads(template_path.read_text())
    baseline_paths = [ROOT / 'experiments/max_tp_20261026/generated/results.csv',
                      ROOT / 'experiments/max_tp_20261026/llama1b/generated/results.csv',
                      ROOT / 'experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv']
    baselines = []
    hashes = {str(template_path): b.digest(template_path)}
    for path in baseline_paths:
        hashes[str(path)] = b.digest(path)
        for row in csv.DictReader(path.open()):
            if row.get('objective') == 'analytical' or (not row.get('objective') and row.get('variant') == 'auto'):
                baselines.append(dict(row, sampling_policy=row.get('sampling_policy') or 'host',
                                      source_csv=str(path)))
    runs, prompts, configs = [], {}, {}
    from transformers import AutoConfig
    for original in template['runs']:
        row = json.loads(json.dumps(original))
        row['source_id'] = original['id']
        row['objective'] = 'model_workload'
        row['id'] = original['id'].replace('_max_tp_1x4_', '_model_workload_')
        row['cwd'] = str(CHECKOUT)
        model = row['environment']['HF_MODEL']
        if model not in configs:
            configs[model] = AutoConfig.from_pretrained(model, local_files_only=True).to_dict()
        row['dense_parameters'] = dense_parameters(configs[model])
        row['expected_mesh'] = expected_shape(row['case'],row['dense_parameters'])
        row['environment'].update(AUTO_SHARD_OBJECTIVE='model_workload', PYTHONPATH=str(CHECKOUT),
                                  TT_CACHE_PATH=str(GENERATED / 'cache' / row['id']))
        index = row['command'].index('--input_prompts') + 1
        source = Path(row['command'][index]);target = GENERATED / 'prompts' / row['model'] / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes());row['command'][index] = str(target)
        prompts[str(target)] = dict(source=str(source), sha256=b.digest(source))
        runs.append(row)
    assert len(baselines) == 105
    dependencies = [ROOT/'experiments'/name/'generated/status.json' for name in
                    ('workload_size_20261105',)]
    plan = dict(runs=runs,tokenizer_verification='passed',prompt_provenance=prompts,
                source_artifact_hashes=hashes,dependencies=list(map(str,dependencies)),
                policy='Q=P_dense*B*S; smallest n in {1,2,4} with Q/n<=8192e9, capped at4; prefer1xn. 84 host +21 Qwen default; all fresh.',
                budget_parameter_tokens=BUDGET, model_configs=configs,baseline_policy='Historical AUTO snapshots; not fresh or selector-only controlled for calibrated Qwen.')
    validate(plan)
    b.validation.write_json(GENERATED/'manifest.json',plan)
    b.validation.write_json(GENERATED/'previous_results.json',baselines)
    summarize([]);status('prepared')
    print('Prepared 105 fresh model-workload runs; historical AUTO baselines stored separately',flush=True)


def validate(plan):
    b.validate(plan)
    counts = {}
    for row in plan['runs']:
        env = b.validation.environment(row, ROOT)
        group = row['model'], row['sampling_policy']
        counts[group] = counts.get(group, 0) + 1
        assert row['cwd'] == str(CHECKOUT) and row['objective'] == 'model_workload'
        assert row['expected_mesh'] == expected_shape(row['case'],row['dense_parameters'])
        assert 'FORCE_MESH' not in env and 'PAD_MLP_CORES' not in env
        assert (env.get('FORCE_HOST_SAMPLING') == '1' if group[1] == 'host'
                else 'FORCE_HOST_SAMPLING' not in env)
    assert counts == {group: 21 for group in MODEL_GROUPS}


def audit_rows():
    return [row for model in ('llama', 'qwen', 'phi', 'llama1b')
            for row in json.loads((GENERATED / f'host_audit-{model}.json').read_text())]


def parse_result(item, data, rc):
    row = ORIGINAL_PARSE(item, data, rc)
    reasons = [row['reason']] if row['reason'] else []
    if 'objective=model_workload' not in data:
        reasons.append('missing model-workload selection marker')
    expected = next(r for r in audit_rows() if r['id'] == item['id'].rsplit('_r', 1)[0] + '_r1')
    if row['selected_mesh'] != 'x'.join(map(str, expected['plan']['shape'])):
        reasons.append('selected mesh differs from host audit')
    for key in ('ttft_ms', 'decode_ms', 'decode_tok_s', 'decode_tok_s_user', 'timed_phase_proxy_ms'):
        if row[key] is None or not math.isfinite(row[key]) or row[key] <= 0:
            reasons.append('invalid ' + key)
    row.update(status='failed' if reasons else 'ok', reason='; '.join(reasons),
               sampling_policy=item['sampling_policy'])
    return row


def preflight(plan):
    # Collection per model AND sampling policy, with hardware access forbidden in host audits.
    for sampling in ('host', 'default'):
        subset = dict(plan, runs=[r for r in plan['runs'] if r['sampling_policy'] == sampling])
        b.preflight(subset)
        for model in {r['model'] for r in subset['runs']}:
            path = GENERATED / f'collection-{model}-model_workload.log'
            path.rename(GENERATED / f'collection-{model}-{sampling}.log')
    for model in ('llama', 'qwen', 'phi', 'llama1b'):
        item = next(r for r in plan['runs'] if r['model'] == model)
        with (GENERATED / f'host_audit-{model}.log').open('w') as log:
            subprocess.run([b.PYTHON, str(OUT / 'audit.py'), str(GENERATED / 'manifest.json'), model],
                           cwd=CHECKOUT, env=b.validation.environment(item, ROOT),
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        print('HOST AUDIT OK', model, flush=True)


def freeze(plan):
    prior_hashes = ROOT / 'experiments/workload_size_20261105/generated/source_hashes.json'
    for name, expected in json.loads(prior_hashes.read_text()).items():
        if b.digest(name) != expected:
            raise RuntimeError('prior frozen source changed: ' + name)
    for name, expected in plan['source_artifact_hashes'].items():
        if b.digest(name) != expected:
            raise RuntimeError('prior artifact changed: ' + name)
    allowed = {'models/tt_transformers/tt/auto_shard/cost_model/memory_first.py',
               'models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py'}
    patches = []
    for path in (SOURCE / 'models').rglob('*.py'):
        relative = str(path.relative_to(SOURCE))
        before, after = path.read_text(), (CHECKOUT / relative).read_text()
        if before != after:
            if relative not in allowed:
                raise RuntimeError('unexpected backend change: ' + relative)
            patches.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                              fromfile=relative + '.previous', tofile=relative))
    (GENERATED / 'objective.patch').write_text(''.join(patches))
    audits = audit_rows()
    assert len(audits) == 35 and len({r['id'] for r in audits}) == 35
    expected = {r['id']: r['expected_mesh'] for r in plan['runs']}
    assert all(r['status'] == 'ok' and r['plan']['shape'] == expected[r['id']] for r in audits)
    assert {tuple(r['plan']['shape']) for r in audits} == {(1,1),(1,2),(1,4)}
    paths = [Path(__file__), OUT / 'audit.py', OUT / 'README.md', OUT / 'test_run.py', OUT / 'launch.sh',
             GENERATED / 'regression.log', GENERATED / 'preflight.log', Path(b.__file__),
             Path(b.validation.__file__), Path(b.workloads.__file__), Path(recovery.__file__),
             ROOT / 'experiments/device_recovery.py', GENERATED / 'manifest.json',
             GENERATED / 'previous_results.json', GENERATED / 'objective.patch',
             CHECKOUT / 'conftest.py', CHECKOUT / 'pytest.ini']
    paths += list((CHECKOUT / 'models').rglob('*.py'))
    paths += list((CHECKOUT / 'models/tt_transformers/model_params').rglob('*.json'))
    paths += list((CHECKOUT / 'tt_metal/fabric/mesh_graph_descriptors').glob('*.textproto'))
    paths += list((GENERATED / 'prompts').rglob('*.json')) + list(GENERATED.glob('host_audit-*.json'))
    b.validation.write_json(GENERATED / 'source_hashes.json', {str(p): b.digest(p) for p in paths})
    with tarfile.open(GENERATED / 'sources.tar.gz', 'w:gz') as archive:
        for path in paths:
            archive.add(path, arcname=str(path).lstrip('/'))
    print('Frozen', len(paths), 'source/input files', flush=True)


def validate_sources():
    for name, expected in json.loads((GENERATED / 'source_hashes.json').read_text()).items():
        if b.digest(name) != expected:
            raise RuntimeError('frozen source changed: ' + name)


def execute(item):
    validate_sources()
    return recovery.execute(item)


def summarize(rows):
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        temporary = GENERATED / 'results.csv.tmp'
        with temporary.open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(GENERATED / 'results.csv')
    old = json.loads((GENERATED / 'previous_results.json').read_text())
    lines = ['# Model-weighted workload heuristic versus historical AUTO', '',
             'All new rows are fresh. Prior observations remain separate and temporally separated. '
             'Ratios require three successful repetitions on both sides; ratio > 1 means slower. '
             'Timed-phase proxy = batch × TTFT + (D − 1) × TPOT, excluding compilation and first decode.', '',
             '| Model | Sampling | Case | New ok/resolved | New mesh | AUTO mesh | Heuristic/AUTO timed-phase |',
             '|---|---|---|---:|---|---|---:|']
    stats = []
    for model, sampling in MODEL_GROUPS:
        for case in b.workloads.CORE:
            group = [r for r in rows if (r['model'], r['sampling_policy'], r['case']) == (model, sampling, case.name)]
            good = [r for r in group if r['status'] == 'ok']
            prior = [r for r in old if (r['model'], r['sampling_policy'], r['case']) == (model, sampling, case.name)]
            ratio = statistics.median(r['timed_phase_proxy_ms'] for r in good) / statistics.median(float(r['timed_phase_proxy_ms']) for r in prior) if len(good) == len(prior) == 3 else None
            new_mesh = ','.join(sorted({r['selected_mesh'] for r in good}))
            old_mesh = ','.join(sorted({r['selected_mesh'] for r in prior}))
            value = f'{ratio:.3f}' if ratio is not None else 'pending'
            lines.append(f'| {model} | {sampling} | {case.name} | {len(good)}/{len(group)} | {new_mesh} | {old_mesh} | {value} |')
            record = dict(model=model, sampling_policy=sampling, case=case.name, successful=len(good),
                          resolved=len(group), heuristic_auto_time_ratio=ratio)
            for metric in ('ttft_ms', 'decode_ms', 'decode_tok_s', 'timed_phase_proxy_ms'):
                values = [r[metric] for r in good]
                record[metric + '_median'] = statistics.median(values) if values else None
                record[metric + '_stdev'] = statistics.stdev(values) if len(values) > 1 else None
            stats.append(record)
    (OUT / 'COMPARISON.md').write_text('\n'.join(lines) + '\n')
    b.validation.write_json(GENERATED / 'summary.json', stats)


def dependencies_ready(plan):
    states = {}
    for name in plan['dependencies']:
        try:
            states[name] = json.loads(Path(name).read_text()).get('state', 'unavailable')
        except (OSError, json.JSONDecodeError):
            states[name] = 'unavailable'
    return all(state == 'complete' for state in states.values()), states


def acquire_hardware(plan, lock):
    while True:
        ready, states = dependencies_ready(plan)
        if not ready:
            status('queued', dependencies=states)
            time.sleep(30)
            continue
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status('waiting_for_hardware_lock')
            time.sleep(30)
            continue
        try:
            if not dependencies_ready(plan)[0]:
                raise RuntimeError('predecessor changed while obtaining hardware lock')
            b.validation.devices_idle()
        except RuntimeError as error:
            fcntl.flock(lock, fcntl.LOCK_UN)
            status('waiting_for_hardware_idle', reason=str(error))
            time.sleep(30)
            continue
        return


def main():
    global PLAN, OWNED
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepare', 'preflight', 'freeze', 'dry-run', 'queue', 'retry-failed'):
        parser.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    configure()
    if args.prepare:
        prepare()
        return 0
    PLAN = json.loads((GENERATED / 'manifest.json').read_text())
    validate(PLAN)
    if args.preflight:
        preflight(PLAN)
        return 0
    if args.freeze:
        freeze(PLAN)
        return 0
    validate_sources()
    if args.dry_run:
        print('Validated 105 frozen fresh runs, 35 host-audited variable-mesh configurations; no hardware accessed')
        return 0
    if not args.queue:
        parser.error('select an action')
    with (GENERATED / 'queue.lock').open('a') as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OWNED = True
        with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as hardware:
            acquire_hardware(PLAN, hardware)
            validate_sources()
            path = GENERATED / 'results.jsonl'
            rows = b.latest_results([json.loads(line) for line in path.read_text().splitlines()]) if path.exists() else []
            done = {r['id'] for r in rows if not args.retry_failed or r['status'] == 'ok'}
            if any(r['id'] not in done for r in PLAN['runs']):
                (GENERATED / 'logs').mkdir(exist_ok=True)
                status('recovering', reason='initial idle-guarded reset before model-workload sweep')
                recovery.reset_devices(GENERATED / 'logs' / f'initial-{time.time_ns()}.reset.log')
            return b.run(PLAN, retry_failed=args.retry_failed)


def interrupt(*args):
    raise KeyboardInterrupt('queue interrupted')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt)
    try:
        sys.exit(main())
    except BaseException as error:
        if OWNED and not isinstance(error, SystemExit):
            status('halted', reason=str(error))
        raise
