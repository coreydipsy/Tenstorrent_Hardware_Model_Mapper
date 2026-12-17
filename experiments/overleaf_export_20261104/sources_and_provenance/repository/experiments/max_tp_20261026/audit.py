"""Exercise actual host preparation with all accelerator access forbidden."""
import json
import os
from pathlib import Path
import sys
from dataclasses import asdict
manifest=Path(sys.argv[1]);model=sys.argv[2]
items=[r for r in json.loads(manifest.read_text())['runs'] if r['model']==model and r['repeat']==1]
os.environ.update(items[0]['environment'])
import ttnn

def forbidden(*a,**k):raise AssertionError('hardware API accessed during host audit')
ttnn.get_arch_name=lambda:'wormhole_b0'
for name in ('get_device_ids','get_pcie_device_ids','get_num_devices','open_mesh_device','open_device','using_distributed_env'):
    setattr(ttnn,name,forbidden)
ttnn.cluster.serialize_cluster_descriptor=forbidden
import models.tt_transformers.demo.simple_text_demo_auto_shard as demo
from models.tt_transformers.tt.model_config import DecodersPrecision
results=[]
for item in items:
    os.environ.update(item['environment'])
    cmd=item['command'];arg=lambda name:cmd[cmd.index(name)+1]
    options=dict(zip(demo._DEMO_PARAMS.split(', '),demo._DEMO_CASES[0]))
    options.update(input_prompts=arg('--input_prompts'),instruct=False,max_seq_len=int(arg('--max_seq_len')),
                   max_generated_tokens=int(arg('--max_generated_tokens')),batch_size=item['case']['batch'],
                   paged_attention=True,page_params=json.loads(arg('--page_params')),stop_at_eos=False,
                   explicit_data_parallel=1,data_parallel=1,global_batch_size=None,repeat_batches=1,mode='full',
                   optimizations=lambda args:DecodersPrecision.performance(args.n_layers,args.model_name),token_accuracy=False)
    prepared=demo._prepare_auto_shard_run(options)
    lengths=[seq.prompt_length for batch in prepared.inputs.workload.batches for seq in batch]
    assert set(lengths)=={item['case']['prompt_tokens']},(item['id'],lengths)
    assert prepared.plan.max_split==1
    if item['objective']=='max_tp':assert prepared.plan.shape[0]*prepared.plan.shape[1]==4
    results.append(dict(id=item['id'],status='ok',plan=asdict(prepared.plan),prompt_lengths=lengths,
                        layers=len(prepared.inputs.workload.attention_layers)))
(manifest.parent/f'host_audit-{model}.json').write_text(json.dumps(results,indent=2)+'\n')
print('HOST AUDIT PASSED',model,len(results))
