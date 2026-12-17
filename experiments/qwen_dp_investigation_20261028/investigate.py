"""CPU-only G16 DP ranking sensitivity and measurement stability investigation."""
import os,sys,json,hashlib,itertools
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
ROOT=Path('/home/abhi/tt-metal');SOURCE=Path('/tmp/tt-metal-long-context-runs');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE))
os.environ.update(TT_METAL_HOME=str(ROOT),TT_METAL_RUNTIME_ROOT=str(ROOT),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_MODEL='Qwen/Qwen2.5-7B',ARCH_NAME='wormhole_b0',AUTO_DP='1',MPLCONFIGDIR='/tmp/tt-metal-mpl')
os.environ.pop('FORCE_HOST_SAMPLING',None)
import ttnn
def forbidden(*a,**kw):raise RuntimeError('Hardware is forbidden during this CPU investigation')
ttnn.get_arch_name=lambda:'wormhole_b0'
for name in ['get_device_ids','get_pcie_device_ids','get_num_devices','open_mesh_device','open_device','using_distributed_env']:setattr(ttnn,name,forbidden)
ttnn.cluster.serialize_cluster_descriptor=forbidden;ttnn.cluster.get_cluster_type=forbidden
from loguru import logger
logger.remove()
from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh,cost_models as cm
from models.tt_transformers.tt.auto_shard.cost_model.workload import Workload,SequenceWorkload,AttentionLayer
base=mesh.model_shapes()
BASE=ROOT/'experiments/qwen_sampling_ranking_20261026/generated/dp'
df=pd.read_csv(BASE/'results.csv');audits=json.loads((BASE/'host_audit.json').read_text());frozen=json.loads((BASE/'candidates.json').read_text())
BATCHES=[1,2,4,8,16,32,64,128]
expected={b:((1,2),1) if b<=32 else ((1,2),2) if b==64 else ((1,1),4) for b in BATCHES};target=dict(expected);target[16]=((2,2),1)
workloads={b:[a for a in audits if a['global_batch']==b][0]['prompt_lengths'] for b in BATCHES}
def work(b,copies):return Workload((tuple(SequenceWorkload(n,128,n) for n in workloads[b]),),200,copies,(AttentionLayer(),)*28,((1,4096),(2,4096),(4,4096)))

def evaluate():
 winners={};records=[]
 for batch in BATCHES:
  ranked=mesh.rank_global_batch(batch,lambda copies:work(batch,copies),1024,base)
  winners[batch]=(ranked[0][0].shape,ranked[0][0].max_split)
  for rank,(p,cost,chosen) in enumerate(ranked,1):
   records.append(dict(global_batch=batch,rank=rank,shape='x'.join(map(str,p.shape)),dp=p.max_split,micro_batch=p.micro_batch,predicted_completion_ms=cost*1000,placements={k:str(v) for k,v in chosen.items()}))
 return winners,records

winners,records=evaluate()
assert winners==expected,(winners,expected)
for row in records:
 original=next(r for r in frozen if r['global_batch']==row['global_batch'] and 'x'.join(map(str,r['plan']['shape']))==row['shape'] and r['plan']['max_split']==row['dp'])
 assert abs(original['predicted_completion_ms']-row['predicted_completion_ms'])<1e-5,(row,original)
(OUT/'baseline_predictions.json').write_text(json.dumps(records,indent=2)+'\n')
print('BASELINE REPRODUCED',winners,flush=True)
# Candidate parameters are varied one at a time. No frozen files are modified.
scans=[]
for owner,key,values in [(cm,'ALPHA',np.linspace(.5,1.5,21)*cm.ALPHA),
                         (cm,'TFLOPS_DECODE',np.linspace(.5,1.5,21)*cm.TFLOPS_DECODE),
                         (cm,'DECODE_OP_S',np.linspace(.5,1.5,21)*cm.DECODE_OP_S),
                         (mesh,'_RANKING_TIE_FRACTION',np.linspace(0,.02,21)),
                         (mesh,'_SAMPLING_HOST_GATHER_2D_S',np.linspace(-.001,.001,41))]:
 original=getattr(owner,key)
 for value in values:
  setattr(owner,key,float(value));choices,predictions=evaluate()
  scans.append(dict(parameter=key,value=float(value),winners={str(k):[list(v[0]),v[1]] for k,v in choices.items()},matches_target=choices==target,
                    g16_predicted={r['shape']+':dp'+str(r['dp']):r['predicted_completion_ms'] for r in predictions if r['global_batch']==16}))
 setattr(owner,key,original)
 print('SCAN',key,'exact target matches',sum(r['matches_target'] for r in scans if r['parameter']==key),flush=True)
(OUT/'parameter_sensitivity.json').write_text(json.dumps(scans,indent=2)+'\n')
# Independently retain old and new sweeps; do not pool temporally separated runs.
comparison=[]
for label,frame in [('revised_dp',df),('original_default_reference',pd.read_csv(ROOT/'experiments/qwen_default_sampling_20261026/reference/measurements.csv'))]:
 group=frame[frame.global_batch.eq(16)&frame.dp.eq(1)&frame['shape'].isin(['1x2','2x2'])]
 a=group[group['shape'].eq('1x2')].sort_values('repeat').decode_tok_s.to_numpy();b=group[group['shape'].eq('2x2')].sort_values('repeat').decode_tok_s.to_numpy()
 bootstrap_a=np.array([np.median(a[list(ix)]) for ix in itertools.product(range(3),repeat=3)])
 bootstrap_b=np.array([np.median(b[list(ix)]) for ix in itertools.product(range(3),repeat=3)])
 delta=bootstrap_b[:,None]-bootstrap_a[None,:]
 loo=[float(np.median(np.delete(b,j))-np.median(np.delete(a,i))) for i in range(3) for j in range(3)]
 comparison.append(dict(sweep=label,one_by_two_tok_s=a.tolist(),two_by_two_tok_s=b.tolist(),median_gain_tok_s=float(np.median(b)-np.median(a)),
                        median_gain_pct=float(100*(np.median(b)/np.median(a)-1)),mean_gain_tok_s=float(b.mean()-a.mean()),
                        two_by_two_bootstrap_win_fraction=float(np.mean(delta>0)),bootstrap_percentiles_tok_s=np.percentile(delta,[2.5,50,97.5]).tolist(),
                        leave_one_out_gain_tok_s=loo,note='Descriptive n=3 bootstrap only; not strong inferential confidence.',rows=group.to_dict('records')))
(OUT/'measurement_stability.json').write_text(json.dumps(comparison,indent=2)+'\n')
print('MEASUREMENTS',json.dumps([{k:v for k,v in r.items() if k!='rows'} for r in comparison]),flush=True)
summary=[]
for batch,g in df.groupby('global_batch'):
 med=g.groupby(['shape','dp']).decode_tok_s.median();best=med.idxmax();a=g[g.variant.eq('auto')].iloc[0];choice=(a['shape'],int(a.dp))
 summary.append(dict(global_batch=int(batch),selected=list(choice),best=[best[0],int(best[1])],selected_tok_s=float(med.loc[choice]),best_tok_s=float(med.loc[best]),gap_fraction=float(1-med.loc[choice]/med.loc[best])))
(OUT/'summary.json').write_text(json.dumps(dict(cpu_only=True,hardware_launched=False,frozen_source_changed=False,source_sha256=hashlib.sha256((BASE/'results.csv').read_bytes()).hexdigest(),total_runs=len(df),all_runs_passed=bool(df.status.eq('ok').all()),decisions=summary,baseline_reproduced=True,parameter_scan_count=len(scans),target_matching_scans=[r for r in scans if r['matches_target']]),indent=2)+'\n')
