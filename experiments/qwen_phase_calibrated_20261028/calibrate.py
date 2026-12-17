"""CPU-only decomposition of the frozen Qwen long-context cost model; no edits to runtime."""
import sys,os,json
from pathlib import Path
from dataclasses import replace
import pandas as pd
ROOT=Path('/home/abhi/tt-metal'); SOURCE=Path('/tmp/tt-metal-qwen-phase-calibrated')
sys.path.insert(0,str(SOURCE))
os.environ.update(TT_METAL_HOME=str(ROOT),TT_METAL_RUNTIME_ROOT=str(ROOT),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_MODEL='Qwen/Qwen2.5-7B',ARCH_NAME='wormhole_b0',AUTO_DP='0')
os.environ.pop('FORCE_HOST_SAMPLING',None)
import ttnn
ttnn.get_arch_name=lambda:'wormhole_b0'
def forbidden(*a,**kw):raise RuntimeError('Hardware is forbidden in this CPU-only diagnostic')
for name in ['get_device_ids','get_pcie_device_ids','get_num_devices','open_mesh_device','open_device','using_distributed_env']:setattr(ttnn,name,forbidden)
ttnn.cluster.serialize_cluster_descriptor=forbidden;ttnn.cluster.get_cluster_type=forbidden
from loguru import logger
logger.remove()
from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh,cost_models as cm
from models.tt_transformers.tt.auto_shard.cost_model.workload import Workload,SequenceWorkload,AttentionLayer
base=mesh.model_shapes()
df=pd.read_csv(ROOT/'experiments/qwen_sampling_ranking_20261026/generated/long_context/results.csv')
import numpy as np
from scipy.optimize import nnls
rows=[]
original=cm._regime
cm.pf.ATTENTION_SCALE=1.0
cm._prefill_regime=lambda p,shapes,shape,tokens,beta:cm._regime(p,shapes,shape,tokens,cm.TFLOPS_PREFILL,False,beta)
for case,g in df.groupby('case',sort=False):
 r=g.iloc[0];s=int(r.prompt_tokens);d=int(r.decode_steps);b=int(r.batch)
 w=Workload((tuple(SequenceWorkload(s,s,s) for _ in range(b)),),d,attention_layers=(AttentionLayer(),)*28,prefill_chunk_limits=((1,4096),(2,32768),(4,4096)))
 for shape in mesh.PLANS:
  model=mesh._candidate_model(base,w,shape)
  mem=mesh.default_memory_params(model,b,1 << (s+d-1).bit_length())
  total,chosen=mesh.mesh_cost(shape,model,memory_params=mem,batch_size=b,workload=w,normalize_by_dp=False)
  pf=replace(w,decode_steps=0)
  features=[]
  for feature in ['compute','comm','two_axis_compute','attention','anchor']:
   def regime(p,shapes,mesh_shape,tokens,tflops,latency_bound,beta):
    if latency_bound:return 0.
    i=cm._axis_size(mesh_shape,p.intermediate_axis);m=cm._axis_size(mesh_shape,p.model_axis)
    anchor=min(tokens,128)
    compute=(tokens-anchor)*cm._flops_and_comm(shapes)[0]/(i*m*tflops)
    base=original(p,shapes,mesh_shape,anchor,tflops,False,beta) if tokens else 0.
    full=original(p,shapes,mesh_shape,tokens,tflops,False,beta)-base
    return {'compute':compute,'comm':full-compute,'two_axis_compute':compute*(m-1)*(i>1),'attention':0.,'anchor':base}[feature]
   cm._regime=regime
   val=sum(cm.placement_cost(chosen[k],shapes,shape,mesh._beta(shape),workload=pf) for k,shapes in [('attn',model.attn),('mlp',model.mlp)])*28
   features.append(val)
  # each feature includes the same attention extension: subtract it from other columns
  features=np.array(features);features[[0,1,2,4]]-=features[3]
  cm._regime=original
  meas=g[g.variant.eq('x'.join(map(str,shape)))]
  rows.append(dict(case=case,shape='x'.join(map(str,shape)),features=features,target=b*meas.ttft_ms.median()/1000))
X=np.array([r['features'] for r in rows]);offset=X[:,4].copy();X=X[:,:4];y=np.array([r['target'] for r in rows])
train=np.array([r['case'] in ('medium','long') for r in rows])
# fractional residuals keep the long examples from dominating
coef,error=nnls(X[train]/y[train,None],(y[train]-offset[train])/y[train])
print('COEFFICIENTS',coef)
for r,pred in zip(rows,X@coef+offset):print(r['case'],r['shape'],'observed',round(r['target']*1000,2),'predicted',round(pred*1000,2))

import hashlib
from datetime import datetime,timezone
source=ROOT/'experiments/qwen_sampling_ranking_20261026/generated/long_context/results.csv'
record=dict(created=datetime.now(timezone.utc).isoformat(),source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
 coefficients=dict(zip(['projection_scale','collective_scale','two_axis_compute_scale','attention_scale'],map(float,coef))),
 training_cases=['medium','long'],training_metric='median forced prefill; relative residual NNLS',
 rows=[dict(case=r['case'],shape=r['shape'],features=r['features'].tolist(),measured_prefill_s=r['target'],predicted_prefill_s=float(pred),training=bool(flag)) for r,pred,flag in zip(rows,X@coef+offset,train)])
Path(__file__).with_name('calibration.json').write_text(json.dumps(record,indent=2)+'\n')
