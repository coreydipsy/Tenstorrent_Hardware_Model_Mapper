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
rows=[]
for case,g in df.groupby('case',sort=False):
 r=g.iloc[0];s=int(r.prompt_tokens);d=int(r.decode_steps);b=int(r.batch)
 w=Workload((tuple(SequenceWorkload(s,s,s) for _ in range(b)),),d,attention_layers=(AttentionLayer(),)*28,prefill_chunk_limits=((1,4096),(2,32768),(4,4096)))
 ranked=mesh.rank_meshes(workload=w) if False else None
 for shape in mesh.PLANS:
  model=mesh._candidate_model(base,w,shape)
  mem=mesh.default_memory_params(model,b,1 << (s+d-1).bit_length())
  total,chosen=mesh.mesh_cost(shape,model,memory_params=mem,batch_size=b,workload=w,normalize_by_dp=False)
  pf=replace(w,decode_steps=0)
  dec=replace(w,batches=(tuple(replace(seq,prefill_length=0) for seq in w.batches[0]),))
  phases={}
  for phase,work in [('prefill',pf),('decode',dec)]:
   phases[phase]=sum(cm.placement_cost(chosen[k],shapes,shape,mesh._beta(shape),workload=work) for k,shapes in [('attn',model.attn),('mlp',model.mlp)])*28
  phases['decode']+=d*mesh.fixed_decode_cost(shape,model)
  assert abs(total-phases['prefill']-phases['decode'])<1e-9
  shape_name='x'.join(map(str,shape));meas=g[g.variant.eq(shape_name)]
  rows.append(dict(case=case,shape=shape_name,predicted_total_ms=total*1000,predicted_prefill_ms=phases['prefill']*1000,predicted_decode_ms=phases['decode']*1000/d,measured_total_ms=meas.timed_phase_proxy_ms.median(),measured_prefill_ms=b*meas.ttft_ms.median(),measured_decode_ms=meas.decode_ms.median(),attn=str(chosen['attn']),mlp=str(chosen['mlp'])))
out=Path(__file__).resolve().parent
pd.DataFrame(rows).to_csv(out/'decomposition.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
