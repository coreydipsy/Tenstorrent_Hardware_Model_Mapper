"""CPU-only search for mesh-selection tests; every accelerator query is forbidden."""
import os
import sys
native='--native-sampling' in sys.argv
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', AUTO_DP='0', FORCE_HOST_SAMPLING='0' if native else '1', ARCH_NAME='wormhole_b0')
os.environ.pop('FORCE_MESH',None)
os.environ.pop('MAX_PREFILL_CHUNK_SIZE',None)
import sys
sys.path.insert(0,'/tmp/tt-metal-long-context-runs')
import ttnn
def forbidden(*args,**kwargs):
    raise AssertionError('Hardware access forbidden in this CPU probe')
for name in ('get_device_ids','get_pcie_device_ids','get_num_devices','open_mesh_device','open_device','using_distributed_env','get_fabric_routing_plane_channels','get_routing_planes_along_axis'):
    if hasattr(ttnn,name):setattr(ttnn,name,forbidden)
ttnn.get_arch_name=lambda:'wormhole_b0'
ttnn.cluster.serialize_cluster_descriptor=forbidden
ttnn.cluster.get_cluster_type=forbidden
ttnn.device.is_blackhole=forbidden
ttnn.device.is_wormhole_b0=forbidden
from pathlib import Path
import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from loguru import logger
logger.remove()
from transformers import AutoConfig
from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh
from models.tt_transformers.tt.auto_shard.cost_model.sharding import AttentionShapes, MLPShapes, MemoryParams, _BYTES_PER_ELEM, _device_dram_bytes
from models.tt_transformers.tt.auto_shard.cost_model.workload import AttentionLayer,SequenceWorkload,Workload
from models.tt_transformers.tt.model_config import ModelArgs,DecodersPrecision,TensorGroup
from models.tt_transformers.tt.common import get_base_model_name
from models.tt_transformers.tt.auto_shard.cost_model.workload_config import attention_layers_from_config,chunk_limits_from_config

names=['meta-llama/Llama-3.1-8B','Qwen/Qwen2.5-7B','microsoft/Phi-3.5-mini-instruct','microsoft/phi-4','Qwen/Qwen2.5-32B','Qwen/Qwen3-32B','google/gemma-3-27b-it']
if native:names=['meta-llama/Llama-3.1-8B','Qwen/Qwen2.5-7B','microsoft/phi-4']
if '--small-models' in sys.argv:names=['meta-llama/Llama-3.2-1B-Instruct','meta-llama/Llama-3.2-3B-Instruct']
destination=Path('/tmp/no_dp_mesh_diversity_native.json' if native else '/tmp/no_dp_mesh_diversity.json')
if '--small-models' in sys.argv:destination=Path('/tmp/no_dp_mesh_diversity_small.json')
rows=[]
for name in names:
    local=Path('/tmp/tt-metal-long-context-runs/models/tt_transformers/model_params')/name.split('/')[-1]/'config.json'
    config=json.loads(local.read_text()) if '--small-models' in sys.argv else AutoConfig.from_pretrained(name,local_files_only=True).to_dict()
    c={**config.get('text_config',{}),**{k:v for k,v in config.items() if k!='text_config'}}
    dim,heads,kv,layers,ff=c['hidden_size'],c['num_attention_heads'],c['num_key_value_heads'],c['num_hidden_layers'],c['intermediate_size']
    hd=c.get('head_dim') or dim//heads
    model=mesh.ModelShapes(AttentionShapes(heads,kv,hd,dim,hd*(heads+2*kv)),MLPShapes(dim,ff),layers,c['vocab_size'])
    label=name.split('/')[-1]
    if label.lower()=='phi-4':label='Phi-4'
    precision=DecodersPrecision.performance(layers,label)
    layer_types=c.get('layer_types')
    if layer_types is None and 'gemma' in label:
        layer_types=['full_attention' if (i+1)%6==0 else 'sliding_attention' for i in range(layers)]
    desc=SimpleNamespace(n_layers=layers,layer_types=layer_types,sliding_window=c.get('sliding_window'),decoders_optimizations=precision)
    profile=attention_layers_from_config(desc)
    chunk=[]
    for n,device in ((1,'N150'),(2,'N300'),(4,'N150x4')):
        conf=SimpleNamespace(model_name=label,base_model_name=get_base_model_name(label),device_name=device)
        try:chunk.append((n,ModelArgs.get_max_prefill_chunk_size(conf)))
        except AssertionError:pass
    def size(group):
        values=[_BYTES_PER_ELEM[str(precision.get_tensor_dtype(i,group) or ttnn.bfloat16).rsplit('.',1)[-1].lower()] for i in range(layers)]
        return max(values)
    for batch in (1,4,16,32):
        for prompt in (16,128,2048,8192,16384,32768):
            for decode in (32,128,512):
                cap=1<<(prompt+decode-1).bit_length()
                limit=c.get('max_position_embeddings') or 131072
                if cap>limit:continue
                w=Workload((tuple(SequenceWorkload(prompt,max(128,1<<(prompt-1).bit_length()),prompt) for _ in range(batch)),),decode,
                           attention_layers=profile,prefill_chunk_limits=tuple(chunk))
                for memory_kind in ('selector_defaults','actual_precision'):
                    memory=mesh.default_memory_params(model,batch,cap)
                    memory=replace(memory,kv_bytes=max(p.kv_bytes for p in profile))
                    if memory_kind=='actual_precision':
                        memory=replace(memory,wqkv_bytes=size(TensorGroup.WQKV),wo_bytes=size(TensorGroup.WO),
                                       ff1_3_bytes=size(TensorGroup.FF1_FF3),ff2_bytes=size(TensorGroup.FF2))
                    scores={}
                    rejected={}
                    for shape in mesh.PLANS:
                        key='x'.join(map(str,shape))
                        try:
                            cost,placements=mesh.mesh_cost(shape,model,workload=w,memory_params=memory,batch_size=batch)
                            scores[key]=dict(ms=cost*1000,placements={k:dict(i=v.intermediate_axis,m=v.model_axis) for k,v in placements.items()},
                                             modelargs_head_check=(heads%shape[1]==0 and kv%shape[1]==0))
                        except ValueError as e:rejected[key]=str(e)
                    if not scores:continue
                    best=min(scores,key=lambda s:scores[s]['ms'])
                    row=dict(model=name,batch=batch,prompt=prompt,decode=decode,max_seq_len=cap,memory=memory_kind,
                             winner=best,heads=heads,kv_heads=kv,head_dim=hd,scores=scores,rejected=rejected)
                    rows.append(row)
    wins=Counter(r['winner'] for r in rows if r['model']==name and r['memory']=='selector_defaults')
    print(label,dict(wins),flush=True)
    destination.write_text(json.dumps(dict(hardware_accessed=False,force_host_sampling=not native,rows=rows),indent=2)+'\n')
path=destination
path.write_text(json.dumps(dict(hardware_accessed=False,rows=rows),indent=2)+'\n')
print('SAVED',path,flush=True)
