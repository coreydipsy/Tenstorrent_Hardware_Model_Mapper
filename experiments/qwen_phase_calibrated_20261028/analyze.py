"""Validate complete fresh coverage and report exact winners separately from near ties."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np

OUT=Path(__file__).resolve().parent
BASE=OUT/'generated/long_context'
CASES=['short','medium','long','very_long','short_long_output','long_short_output','batch4']
MESHES=['1x1','1x2','2x2','1x4']

def analyze():
    status=json.loads((BASE/'status.json').read_text())
    assert status['state']=='complete', status
    data=pd.read_csv(BASE/'results.csv')
    manifest=json.loads((BASE/'manifest.json').read_text())
    assert len(data)==105 and set(data.id)=={r['id'] for r in manifest['runs']}
    assert data.status.eq('ok').all() and data.sampling_policy.eq('default').all()
    assert data.groupby(['case','variant']).size().eq(3).all()
    assert data.groupby(['case','variant']).selected_mesh.nunique().eq(1).all()
    np.testing.assert_allclose(data.timed_phase_proxy_ms,data.batch*data.ttft_ms+(data.decode_steps-1)*data.decode_ms)
    records=[]
    for case in CASES:
        group=data[data.case.eq(case)]
        costs=group.groupby('variant').timed_phase_proxy_ms.agg(['median','min','max'])
        forced=costs.loc[MESHES]
        selected=group[group.variant.eq('auto')].selected_mesh.unique().item()
        best=forced['median'].idxmin()
        observed=group.iloc[0]
        regret=float(forced.loc[selected,'median']/forced.loc[best,'median']-1)
        overlap=max(forced.loc[selected,'min'],forced.loc[best,'min'])<=min(forced.loc[selected,'max'],forced.loc[best,'max'])
        records.append(dict(case=case,S=int(observed.prompt_tokens),D=int(observed.decode_steps),B=int(observed.batch),
                            auto_mesh=selected,best_mesh=best,exact_winner=selected==best,
                            selected_forced_ms=float(forced.loc[selected,'median']),best_forced_ms=float(forced.loc[best,'median']),
                            extra_cost_fraction=regret,within_one_percent=regret<=0.01,
                            observed_ranges_overlap=bool(overlap),actual_auto_ms=float(costs.loc['auto','median']),
                            forced_costs=forced.to_dict('index')))
    result=dict(total=105,successful=105,exact_winners=sum(r['exact_winner'] for r in records),
                within_one_percent=sum(r['within_one_percent'] for r in records),
                maximum_extra_cost_fraction=max(r['extra_cost_fraction'] for r in records),
                exact_goal_passed=all(r['exact_winner'] for r in records),
                tolerance_goal_passed=all(r['within_one_percent'] for r in records),
                source_sha256=hashlib.sha256((BASE/'results.csv').read_bytes()).hexdigest(),selection=records)
    (BASE/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__': analyze()
