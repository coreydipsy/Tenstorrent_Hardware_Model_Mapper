"""Exercise the real Gemma dispatch and workload preparation without device access."""
import json,os
from pathlib import Path
from dataclasses import asdict
import sys
from pathlib import Path
import ttnn

def forbidden(*a,**k):raise AssertionError('hardware API accessed during host audit')
ttnn.get_arch_name=lambda:'wormhole_b0'
ttnn.cluster.serialize_cluster_descriptor=forbidden
for name in ('get_device_ids','get_pcie_device_ids','get_num_devices','open_mesh_device','open_device','using_distributed_env'):
    setattr(ttnn,name,forbidden)
import models.tt_transformers.demo.simple_text_demo_auto_shard as demo
from models.tt_transformers.tt import model_config,gemma_dispatch
from models.tt_transformers.tt.auto_shard.decoder_gemma_auto_shard import GemmaTransformerBlock
from models.tt_transformers.tt import model
assert model_config.ModelArgs is gemma_dispatch.ModelArgs
assert model.TransformerBlock is GemmaTransformerBlock
from models.tt_transformers.tt.model_config import DecodersPrecision
out=Path('/home/abhi/tt-metal/experiments/gemma_heuristics_20261110/generated')
manifest=json.loads((out/'manifest.json').read_text())
results=[]
for item in manifest['runs']:
    if item['repeat']!=1:continue
    os.environ['AUTO_SHARD_OBJECTIVE']=item['objective']
    cmd=item['command']
    arg=lambda name:cmd[cmd.index(name)+1]
    options=dict(zip(demo._DEMO_PARAMS.split(', '),demo._DEMO_CASES[0]))
    options.update(input_prompts=arg('--input_prompts'),instruct=False,max_seq_len=int(arg('--max_seq_len')),
                   max_generated_tokens=int(arg('--max_generated_tokens')),batch_size=item['case']['batch'],
                   paged_attention=True,page_params=json.loads(arg('--page_params')),stop_at_eos=False,
                   explicit_data_parallel=1,data_parallel=1,global_batch_size=None,repeat_batches=1,mode='full',
                   optimizations=lambda args:DecodersPrecision.performance(args.n_layers,args.model_name),token_accuracy=False)
    try:
        prepared=demo._prepare_auto_shard_run(options)
        lengths=[seq.prompt_length for batch in prepared.inputs.workload.batches for seq in batch]
        assert set(lengths)=={item['case']['prompt_tokens']},(item['id'],lengths)
        layers=prepared.inputs.workload.attention_layers
        assert all(v>=16384 for _,v in prepared.inputs.workload.prefill_chunk_limits)
        assert len(layers)==62
        assert all(x.kv_bytes==2 for x in layers)
        results.append(dict(id=item['id'],status='ok',plan=asdict(prepared.plan),prompt_lengths=lengths,
                            layers=len(layers),sliding_layers=sum(x.sliding_window is not None for x in layers),
                            kv_bytes=sorted({x.kv_bytes for x in layers})))
    except ValueError as error:
        results.append(dict(id=item['id'],status='infeasible',reason=str(error)))
(out/'host_audit.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
