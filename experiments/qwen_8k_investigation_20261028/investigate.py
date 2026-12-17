"""Read-only CPU sensitivity study. Does not alter frozen source or access hardware."""
import os,sys,json,hashlib,itertools
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
ROOT=Path('/home/abhi/tt-metal');SOURCE=Path('/tmp/tt-metal-qwen-phase-calibrated');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE))
os.environ.update(TT_METAL_HOME=str(ROOT),TT_METAL_RUNTIME_ROOT=str(ROOT),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_MODEL='Qwen/Qwen2.5-7B',ARCH_NAME='wormhole_b0',AUTO_DP='0',MPLCONFIGDIR='/tmp/tt-metal-mpl')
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
PATH=ROOT/'experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv'
df=pd.read_csv(PATH)
CASES=['short','medium','long','very_long','short_long_output','long_short_output','batch4']
expected={case:'1x4' if case in ['very_long','long_short_output'] else '2x2' if case=='long' else '1x2' for case in CASES}
workloads={}
for case in CASES:
 r=df[df.case.eq(case)].iloc[0];s=int(r.prompt_tokens);d=int(r.decode_steps);b=int(r.batch)
 workloads[case]=(Workload((tuple(SequenceWorkload(s,s,s) for _ in range(b)),),d,attention_layers=(AttentionLayer(),)*28,prefill_chunk_limits=((1,4096),(2,32768),(4,4096))),s,d,b)

def evaluate(decompose=False):
 records=[];winners={}
 for case,(w,s,d,b) in workloads.items():
  ranked=[]
  for shape,plan in mesh.PLANS.items():
   model=mesh._candidate_model(base,w,shape)
   mem=mesh.default_memory_params(model,b,1 << (s+d-1).bit_length())
   total,chosen=mesh.mesh_cost(shape,model,memory_params=mem,batch_size=b,workload=w,normalize_by_dp=False)
   ranked.append((replace(plan,max_split=1),total,chosen))
   record=dict(case=case,shape='x'.join(map(str,shape)),predicted_total_ms=total*1000,attn=str(chosen['attn']),mlp=str(chosen['mlp']))
   if decompose:
    for phase,work in [('prefill',replace(w,decode_steps=0)),('decode',replace(w,batches=(tuple(replace(seq,prefill_length=0) for seq in w.batches[0]),)))]:
     value=sum(cm.placement_cost(chosen[k],shapes,shape,mesh._beta(shape),workload=work) for k,shapes in [('attn',model.attn),('mlp',model.mlp)])*28
     if phase=='decode':value+=d*mesh.fixed_decode_cost(shape,model);value/=d
     record['predicted_'+phase+'_ms']=value*1000
    vals=df[df.case.eq(case)&df.variant.eq(record['shape'])]
    record.update(measured_total_ms=vals.timed_phase_proxy_ms.median(),measured_prefill_ms=b*vals.ttft_ms.median(),measured_decode_ms=vals.decode_ms.median())
   records.append(record)
  winner=mesh._rank_candidates(ranked)[0][0].shape
  winners[case]='x'.join(map(str,winner))
 return winners,records

winners,records=evaluate(True);pd.DataFrame(records).to_csv(OUT/'decomposition.csv',index=False)
print('BASELINE',winners,flush=True)
print(pd.DataFrame(records)[lambda f:f['case'].isin(['medium','long','batch4','very_long'])].to_string(index=False),flush=True)
original=cm.pf.TWO_AXIS_COMPUTE_SCALE
sensitivity=[]
for value in np.linspace(.5,1.5,201):
 cm.pf.TWO_AXIS_COMPUTE_SCALE=float(value)
 chosen,records=evaluate()
 sensitivity.append(dict(two_axis_scale=float(value),winners=chosen,all_match=chosen==expected,
                         costs={case:{r['shape']:r['predicted_total_ms'] for r in records if r['case']==case} for case in CASES}))
cm.pf.TWO_AXIS_COMPUTE_SCALE=original
(OUT/'two_axis_sensitivity.json').write_text(json.dumps(sensitivity,indent=2)+'\n')
matched=[r for r in sensitivity if r['all_match']]
print('ONE_PARAM_MATCHES',len(matched),[r['two_axis_scale'] for r in matched],flush=True)
# All 27x27 exhaustive n=3 bootstrap median pairs, describing sample instability only.
comparison=[]
for case in ['long','medium','batch4']:
 g=df[df.case.eq(case)];one=g[g.variant.eq('1x2')];two=g[g.variant.eq('2x2')]
 a=one.timed_phase_proxy_ms.to_numpy();b=two.timed_phase_proxy_ms.to_numpy()
 draws_a=np.array([np.median(a[list(ix)]) for ix in itertools.product(range(3),repeat=3)])
 draws_b=np.array([np.median(b[list(ix)]) for ix in itertools.product(range(3),repeat=3)])
 delta=draws_a[:,None]-draws_b[None,:]
 leaves=[float(np.median(np.delete(a,i))-np.median(np.delete(b,j))) for i in range(3) for j in range(3)]
 comparison.append(dict(case=case,one_by_two=a.tolist(),two_by_two=b.tolist(),median_gap_ms=float(np.median(a)-np.median(b)),
                        mean_gap_ms=float(a.mean()-b.mean()),exhaustive_bootstrap_positive_fraction=float(np.mean(delta>0)),
                        exhaustive_bootstrap_percentiles_ms=np.percentile(delta,[2.5,50,97.5]).tolist(),leave_one_out_median_gaps_ms=leaves,
                        note='Descriptive bootstrap on n=3, not strong confidence evidence; all measured repetitions retained.',
                        phases=g[g.variant.isin(['1x2','2x2'])][['variant','repeat','ttft_ms','decode_ms','timed_phase_proxy_ms']].to_dict('records')))
(OUT/'measurement_stability.json').write_text(json.dumps(comparison,indent=2)+'\n')
print('STABILITY',json.dumps(comparison),flush=True)
(OUT/'provenance.json').write_text(json.dumps(dict(data=str(PATH),sha256=hashlib.sha256(PATH.read_bytes()).hexdigest(),cpu_only=True,frozen_source_changed=False),indent=2)+'\n')
