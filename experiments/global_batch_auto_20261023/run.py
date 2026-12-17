#!/usr/bin/env python3
"""Predict supported global batches, compare prior measurements, then measure auto picks."""
import csv
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
sys.path.insert(0, str(ROOT))
from experiments.device_recovery import run_with_recovery
PRIOR = ROOT / 'experiments/global_batch_20261022'
spec = importlib.util.spec_from_file_location('prior_sweep', PRIOR / 'run.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
GLOBAL_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)


def predict():
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh
    os.environ.update(AUTO_DP='1', FORCE_HOST_SAMPLING='1', ARCH_NAME='wormhole_b0')
    os.environ.pop('FORCE_MESH', None)
    old = list(csv.DictReader((PRIOR / 'results.csv').open()))
    rows, details, comparisons = [], [], []
    winners = {}
    for name, hf_model in prior.MODELS.items():
        os.environ['HF_MODEL'] = hf_model
        model = mesh.model_shapes()
        for batch in GLOBAL_BATCHES:
            ranked = mesh.rank_global_batch(batch, workload=(824, 200), max_seq_len=1024, model=model)
            winners[name, batch] = ranked[0][0]
            for index, (plan, cost, placements) in enumerate(ranked, 1):
                rows.append(dict(model=name, global_batch=batch, rank=index,
                                 shape='x'.join(map(str, plan.shape)), dp=plan.max_split,
                                 micro_batch=plan.micro_batch, predicted_completion_ms=round(cost * 1000, 3)))
                details.append(dict(rows[-1], plan=asdict(plan), placements={k:asdict(v) for k,v in placements.items()}))
            if batch in (4, 8):
                measured = {}
                for dp in (1, 2, 4):
                    values = [float(r['decode_tok_s']) for r in old if r['status']=='ok'
                              and r['model']==name and int(r['global_batch'])==batch and int(r['dp'])==dp]
                    measured[dp] = statistics.median(values)
                best = max(measured, key=measured.get)
                selected = ranked[0][0]
                matches = selected.max_split == best and selected.shape == (1, 4 // best)
                comparisons.append(f'| {name} | {batch} | {selected.shape}, DP{selected.max_split} | '
                                   f'TP{4//best}/DP{best} | {measured[best]:.2f} | {"yes" if matches else "no / outside measured plans"} |')
    with (OUT/'predictions.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    (OUT/'rankings.json').write_text(json.dumps(details,indent=2)+'\n')
    lines=['# Automatic selection predictions', '',
           'All candidates are costed at micro batch = global batch / DP. Lower predicted completion time wins.',
           'Workload proxy: 824 prefill tokens and 200 decode steps, matching the demo sizing for max_seq_len=1024.',
           'Measured prompts come from the same input file as the prior sweep; their actual token lengths can differ from this proxy.', '',
           '| Model | Global batch | Picked mesh | DP | Micro batch |', '|---|---:|---|---:|---:|']
    for (name,batch),p in winners.items():
        lines.append(f'| {name} | {batch} | {p.shape} | {p.max_split} | {p.micro_batch} |')
    lines += ['', '## Comparison with completed fixed-global-batch experiments', '',
              'Agreement is checked against the three measured four-chip plans, not every candidate the optimizer considers.',
              'Predicted time includes prefill; the previous measured metric is decode throughput, so agreement is a ranking check only.', '',
              '| Model | Global batch | Predicted pick | Measured winner | Median decode tok/s | Match |',
              '|---|---:|---|---|---:|---|'] + comparisons
    (OUT/'PREDICTIONS.md').write_text('\n'.join(lines)+'\n')
    return winners


def measurements(rows):
    with (OUT/'measurements.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    lines=['# Measured automatic selections', '',
           '| Model | Global batch | Mesh | DP | Micro batch | Completed successful runs | Median decode tok/s |',
           '|---|---:|---|---:|---:|---:|---:|']
    for name in prior.MODELS:
        for batch in GLOBAL_BATCHES:
            group=[r for r in rows if r['model']==name and int(r['global_batch'])==batch and r['status']=='ok']
            if group:
                r=group[-1]
                lines.append(f"| {name} | {batch} | {r['shape']} | {r['dp']} | {r['micro_batch']} | {len(group)}/3 | "
                             f"{statistics.median(float(v['decode_tok_s']) for v in group):.2f} |")
    (OUT/'MEASUREMENTS.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predict-only', action='store_true')
    parser.add_argument('--defer', action='append', default=[], metavar='MODEL:GLOBAL_BATCH',
                        help='Defer a diagnosed failing configuration; retain existing results and report missing coverage.')
    options = parser.parse_args()
    allowed = {f'{model}:{batch}' for model in prior.MODELS for batch in GLOBAL_BATCHES}
    if set(options.defer) - allowed:
        parser.error('unknown deferred configuration: ' + ', '.join(sorted(set(options.defer) - allowed)))
    OUT.mkdir(exist_ok=True)
    winners=predict()
    if options.predict_only:
        print(f'Ranked {len(winners)} model/global-batch combinations.')
        return
    (OUT/'logs').mkdir(exist_ok=True)
    rows=list(csv.DictReader((OUT/'measurements.csv').open())) if (OUT/'measurements.csv').exists() else []
    done={r['id'] for r in rows}
    manifest=[]
    for repeat in range(1,4):
        for name in prior.MODELS:
            for batch in GLOBAL_BATCHES:
                plan=winners[name,batch]
                row=dict(id=f'{name}_g{batch}_auto_r{repeat}',model=name,global_batch=batch,
                         micro_batch=plan.micro_batch,dp=plan.max_split,
                         shape='x'.join(map(str,plan.shape)),repeat=repeat)
                cmd=prior.command(row)
                i=cmd.index('--batch_size')
                cmd[i:i+2]=['--global_batch_size',str(batch)]
                env=prior.environment(row)
                env.pop('FORCE_MESH',None)
                env['PYTHONPATH']=str(ROOT/'toy_problem')+':'+str(ROOT)
                manifest.append(dict(row,command=cmd,environment={k:env[k] for k in (
                    'HF_MODEL','MESH_DEVICE','AUTO_DP','FORCE_HOST_SAMPLING','TT_CACHE_PATH','PYTHONPATH')},
                    _env=env))
    # Only save explicitly selected variables; never dump inherited credentials.
    (OUT/'manifest.json').write_text(json.dumps([{k:v for k,v in m.items() if k!='_env'} for m in manifest],indent=2)+'\n')
    deferred = [m['id'] for m in manifest
                if f"{m['model']}:{m['global_batch']}" in options.defer and m['id'] not in done]
    (OUT/'deferred.json').write_text(json.dumps(dict(
        suite='dp', configurations=options.defer, run_ids=deferred,
        reason='Explicit diagnostic deferral; these runs have no measurement and must not be treated as successful.',
    ), indent=2)+'\n')
    for item in manifest:
        if item['id'] in done or item['id'] in deferred:
            continue
        row={k:item[k] for k in ('id','model','global_batch','micro_batch','dp','shape','repeat')}
        (OUT/'status.json').write_text(json.dumps(dict(state='running',current=row['id'],completed=len(rows),total=len(manifest))))
        print(datetime.now(timezone.utc).isoformat(),'START',row['id'],flush=True)
        log=OUT/'logs'/f"{row['id']}.log"
        shape=tuple(map(int,row['shape'].split('x')))
        expected=f"picked {shape}, data_parallel={row['dp']}, micro_batch={row['micro_batch']}, global_batch={row['global_batch']}"
        def recovering(attempt, attempt_log):
            (OUT/'status.json').write_text(json.dumps(dict(
                state='recovering', current=row['id'], completed=len(rows), total=len(manifest),
                failed_attempt=attempt, log=str(attempt_log.relative_to(OUT)),
            )))
        result=run_with_recovery(
            item['command'], env=item['_env'], cwd=ROOT, log=log,
            metadata={k:v for k,v in item.items() if k!='_env'},
            global_batch=row['global_batch'], expected=expected, on_recovery=recovering,
        )
        rc, log, ok = result.returncode, result.log, result.ok
        ms,user,total=result.metrics
        rows.append(dict(row,status='ok' if ok else 'failed',returncode=rc,
                         decode_tok_s=total,decode_tok_s_user=user,decode_ms=ms,log=str(log.relative_to(OUT))))
        measurements(rows)
        print('END',row['id'],rows[-1]['status'],'tok/s',total,flush=True)
        if not ok:
            (OUT/'status.json').write_text(json.dumps(dict(state='halted',completed=len(rows),total=len(manifest),reason=result.reason)))
            return 1
    failed = [r['id'] for r in rows if r['status'] != 'ok']
    state = 'complete_with_gaps' if failed or deferred else 'complete'
    (OUT/'status.json').write_text(json.dumps(dict(
        state=state, completed=len(rows), total=len(manifest), failed=failed, deferred=deferred,
    )))
    return 0


if __name__=='__main__':
    sys.exit(main())
