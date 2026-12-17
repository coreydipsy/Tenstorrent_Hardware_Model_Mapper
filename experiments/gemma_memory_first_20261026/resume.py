"""Resume remaining coverage; retain deterministic runtime failures as explicit gaps."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.gemma_memory_first_20261026 import run as suite
b=suite.baseline


def failure_kind(row):
    if row['status']!='failed' or not row.get('cleanup_ok',False):return None
    data=Path(row['log']).read_text(errors='replace')
    if 'NotImplementedError: Sliding window not supported for chunked prefill SDPA' in data:
        return 'unsupported sliding-window chunked prefill'
    if 'TT_FATAL: Out of Memory: Not enough space to allocate' in data:
        return 'runtime DRAM out of memory'
    return None


def config_key(row):
    return row['model'],row['case'],row['objective']


def continue_run(plan,retry_failed=False):
    path=b.GENERATED/'results.jsonl'
    rows=b.latest_results([json.loads(x) for x in path.read_text().splitlines()]) if path.exists() else []
    known={config_key(r):(r,failure_kind(r)) for r in rows if failure_kind(r)}
    done={r['id'] for r in rows if r['status'] in ('ok','deferred') or failure_kind(r) or not retry_failed}
    failures=0
    for item in plan['runs']:
        if item['id'] in done:continue
        key=(item['model'],item['case']['name'],item['objective'])
        b.write_status('running',current=item['id'])
        if key in known:
            previous,kind=known[key]
            row=dict(previous,id=item['id'],repeat=item['repeat'],status='deferred',attempts=0,
                     ended=datetime.now(timezone.utc).isoformat(),
                     reason=f'Not executed: identical configuration previously exhausted retries ({kind}); evidence: {previous["id"]}')
        else:
            print(datetime.now(timezone.utc).isoformat(),'START',item['id'],flush=True)
            row=b.execute(item)
            kind=failure_kind(row)
            if kind:known[key]=(row,kind)
            failures=0 if row['status']=='ok' or kind else failures+1
        rows=b.latest_results([*rows,row])
        with path.open('a') as stream:stream.write(json.dumps(row)+'\n')
        b.summarize(rows)
        report=b.OUT/'COMPARISON.md'
        text=report.read_text().replace('ok/attempted','ok/resolved')
        report.write_text(text+'\nResolved includes explicit deferrals after a matching configuration exhausted retries; deferrals are not timings. See generated/coverage_gaps.json.\n')
        gaps=[dict(id=r['id'],status=r['status'],reason=r['reason'],log=r['log']) for r in rows if r['status']!='ok']
        b.validation.write_json(b.GENERATED/'coverage_gaps.json',gaps)
        print('END',item['id'],row['status'],flush=True)
        if failures>=2 or not row.get('cleanup_ok',True) or 'pytest setup failure:' in row['reason']:
            b.write_status('halted',reason='unexpected failures or unsafe device recovery',current=item['id'])
            return 1
    b.write_status('complete_with_gaps' if any(r['status']!='ok' for r in rows) else 'complete',
                   deferred=sum(r['status']=='deferred' for r in rows),
                   failed=sum(r['status']=='failed' for r in rows),
                   reason='All entries resolved; runtime OOM and unsupported operations remain explicit gaps')
    return 0


if __name__=='__main__':
    b.run=continue_run
    try:sys.exit(suite.main())
    except Exception as error:
        if suite.GENERATED.exists():b.write_status('halted',reason=str(error))
        raise
