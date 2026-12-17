"""Llama-3.2-1B DP sweep with frozen sources and established guarded recovery."""
import argparse,csv,fcntl,json,math,os,re,signal,statistics,subprocess,sys,tarfile,time
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.memory_first_20261025 import run as b
from experiments.gemma_memory_first_20261026 import execution as recovery
from experiments.qwen_sampling_ranking_20261026 import run as dp_validation

OUT=Path(__file__).resolve().parent;GENERATED=OUT/'generated'
CHECKOUT=Path('/tmp/tt-metal-llama1b-dp');SOURCE=Path('/tmp/tt-metal-max-tp')
PYTHON=b.PYTHON;BATCHES=(1,2,4,8,16,32,64,128);COUNTS=(4,6,7,7,7,7,3,1)
PLAN=None;OWNED=False
DEPENDENCY=ROOT/'experiments/max_tp_1x4_20261102/generated/status.json'

def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);b.validation.write_json(path,value)

def rows():
 path=GENERATED/'results.jsonl'
 return b.latest_results([json.loads(x) for x in path.read_text().splitlines()]) if path.exists() else []

def status(state,**extra):
 rr=rows();counts=dict(completed=len(rr),successful=sum(r['status']=='ok' for r in rr),failed=sum(r['status']!='ok' for r in rr),total=126)
 counts.update(extra)
 write(GENERATED/'status.json',dict(state=state,updated=datetime.now(timezone.utc).isoformat(),controller_pid=os.getpid(),**counts))

def configure():
 b.OUT=OUT;b.GENERATED=GENERATED;b.CHECKOUT=CHECKOUT
 b.write_status=status;recovery.status=status;b.execute=execute;b.reusable=lambda *a:None
 b.summarize=summarize;b.validation.parse_result=parse_result
 b.execution_command=lambda item:list(item['command'])

def env_fields():
 return dict(HF_MODEL='meta-llama/Llama-3.2-1B',MESH_DEVICE='AUTO',AUTO_DP='1',
             AUTO_SHARD_OBJECTIVE='analytical',AUTO_SHARD_OPTIMIZED='0',FORCE_HOST_SAMPLING='1',
             TT_CACHE_PATH=str(GENERATED/'cache'),PYTHONPATH=str(CHECKOUT),PYTHONUNBUFFERED='1',
             TOKENIZERS_PARALLELISM='false',LOGURU_LEVEL='INFO')

def prepare():
 if (GENERATED/'manifest.json').exists():raise RuntimeError('already prepared; use --dry-run or --queue')
 GENERATED.mkdir(parents=True,exist_ok=True)
 for key in list(os.environ):
  if key.startswith(('FORCE_','AUTO_SHARD_')) or key in dp_validation.old_unset():os.environ.pop(key,None)
 os.environ.update(env_fields(),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TT_METAL_HOME=str(ROOT),TT_METAL_RUNTIME_ROOT=str(ROOT),ARCH_NAME='wormhole_b0')
 sys.path.insert(0,str(CHECKOUT));dp_validation.cpu_guard()
 from models.tt_transformers.demo import simple_text_demo_auto_shard as demo
 from models.tt_transformers.tt.model_config import DecodersPrecision
 from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh
 assert Path(mesh.__file__).is_relative_to(CHECKOUT)
 prompt=CHECKOUT/'models/tt_transformers/demo/sample_prompts/input_data_questions_prefill_128.json'
 original=demo.select_mesh_plan;records=[];audits=[]
 def options(batch,micro=1):
  opt=dict(zip(demo._DEMO_PARAMS.split(', '),demo._DEMO_CASES[0]))
  opt.update(input_prompts=str(prompt),instruct=False,max_seq_len=1024,max_generated_tokens=200,
             global_batch_size=batch,batch_size=1,data_parallel=1,repeat_batches=1,mode='full',stop_at_eos=False,
             paged_attention=True,page_params={'page_block_size':32,'page_max_num_blocks_per_dp':32*micro},
             explicit_page_params=False,explicit_data_parallel=None,token_accuracy=False,
             optimizations=lambda args:DecodersPrecision.performance(args.n_layers,args.model_name))
  return opt
 for batch,count in zip(BATCHES,COUNTS):
  captured=[]
  def select(workload=None,memory=None,global_batch_size=None):
   ranked=mesh.rank_global_batch(global_batch_size,workload,memory[1])
   for rank,(plan,cost,chosen) in enumerate(ranked,1):
    captured.append(dict(global_batch=batch,rank=rank,plan=asdict(plan),predicted_completion_ms=cost*1000,
                         placements={k:asdict(v) for k,v in chosen.items() if k!='replicas'}))
   return original(workload,memory,global_batch_size)
  demo.select_mesh_plan=select;prepared=demo._prepare_auto_shard_run(options(batch))
  assert len(captured)==count,(batch,len(captured))
  assert asdict(prepared.plan)==captured[0]['plan']
  for record in captured:
   fields=record['plan'].copy()
   for key in ('shape','open_shape','submesh','dp_source'):
    if isinstance(fields[key],tuple) or isinstance(fields[key],list):fields[key]=tuple(fields[key])
   plan=mesh.MeshPlan(**fields)
   def forced(workload=None,memory=None,global_batch_size=None):
    assert global_batch_size==batch and plan.micro_batch*plan.max_split==batch
    return plan
   demo.select_mesh_plan=forced;candidate=demo._prepare_auto_shard_run(options(batch,plan.micro_batch))
   workload=candidate.inputs.workload;lengths=[seq.prompt_length for bb in workload.batches for seq in bb]
   assert len(lengths)==batch and workload.decode_steps==200 and len(workload.attention_layers)==16
   assert candidate.plan.shape==plan.shape and workload.data_parallel==plan.max_split
   record['prompt_lengths']=lengths
   audits.append(dict(global_batch=batch,rank=record['rank'],plan=asdict(plan),prompt_lengths=lengths,layers=16,decode_steps=200,status='ok'))
  records.extend(captured)
 demo.select_mesh_plan=original
 write(GENERATED/'candidates.json',records);write(GENERATED/'host_audit.json',audits)
 runs=[]
 for repeat in range(1,4):
  for batch in BATCHES:
   group=[(i,r) for i,r in enumerate(records) if r['global_batch']==batch]
   shift=(repeat-1)%len(group)
   for index,r in group[shift:]+group[:shift]:
    plan=r['plan'];shape='x'.join(map(str,plan['shape']));copies=plan['max_split'];micro=plan['micro_batch']
    variant='auto' if r['rank']==1 else shape
    command=[PYTHON,'-m','pytest','models/tt_transformers/demo/simple_text_demo_auto_shard.py',
             '-k','performance and batch-1 and not ci','-s','-v','--input_prompts',str(prompt),'--instruct','0',
             '--mode','full','--max_seq_len','1024','--max_generated_tokens','200','--global_batch_size',str(batch),
             '--repeat_batches','1','--stop_at_eos','0','--enable_trace','--page_params',
             json.dumps({'page_block_size':32,'page_max_num_blocks_per_dp':32*micro})]
    if variant!='auto':command[1:3]=[str(OUT/'run_candidate.py'),str(GENERATED/'candidates.json'),str(index)]
    runs.append(dict(id=f'llama1b_host_g{batch}_{variant}_dp{copies}_r{repeat}',model='llama1b',variant=variant,
                     repeat=repeat,global_batch=batch,dp=copies,micro_batch=micro,shape=shape,objective='analytical',
                     candidate_index=index,case=dict(name=f'g{batch}',batch=micro,decode_steps=200),
                     expected=dict(prompt_lengths=r['prompt_lengths']),sampling_policy='host',cwd=str(CHECKOUT),
                     command=command,environment=env_fields(),unset_environment=list(dp_validation.old_unset())))
 manifest=dict(runs=runs,tokenizer_verification='passed',sampling_policy='host',source_backend=str(SOURCE),
               dependency=str(DEPENDENCY),policy='All supported DP plans; 8 batches; 3 repeats; 24 actual AUTO and 102 forced-plan runs; no reused measurements.')
 validate(manifest);write(GENERATED/'manifest.json',manifest);status('prepared')
 print('Prepared 126 fresh runs, 42 host-audited configurations; Llama 1B full 16 layers',flush=True)
 print('AUTO picks:',[(r['global_batch'],r['plan']['shape'],r['plan']['max_split']) for r in records if r['rank']==1],flush=True)

def validate(plan):
 assert len(plan['runs'])==126 and len({r['id'] for r in plan['runs']})==126
 for item in plan['runs']:
  assert item['global_batch']==item['dp']*item['micro_batch'] and item['micro_batch'] in (1,2,4,8,16,32)
  assert item['sampling_policy']=='host' and item['environment']['FORCE_HOST_SAMPLING']=='1'
  assert item['environment']['AUTO_DP']=='1' and item['environment']['AUTO_SHARD_OBJECTIVE']=='analytical'
  assert item['model']=='llama1b' and item['case']['decode_steps']==200
  assert len(item['expected']['prompt_lengths'])==item['global_batch']
 assert sum(r['variant']=='auto' for r in plan['runs'])==24

def preflight(plan):
 code="""import importlib.util,sys,json,runpy
spec=importlib.util.spec_from_file_location('dp_runner',sys.argv[1]);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
sys.path.insert(0,str(r.CHECKOUT));r.dp_validation.cpu_guard();cmd=json.loads(sys.argv[2])
if cmd[1:3]==['-m','pytest']:
 import pytest
 sys.argv=['pytest',*cmd[3:],'--collect-only'];raise SystemExit(pytest.main(sys.argv[1:]))
sys.argv=[*cmd[1:],'--collect-only'];runpy.run_path(cmd[1],run_name='__main__')
"""
 for auto in (True,False):
  item=next(r for r in plan['runs'] if (r['variant']=='auto')==auto)
  log=GENERATED/f'collection-{auto}.log'
  with log.open('w') as f:
   rc=subprocess.run(['timeout','120s',PYTHON,'-c',code,str(Path(__file__)),json.dumps(item['command'])],
                     cwd=CHECKOUT,env=b.validation.environment(item,ROOT),stdout=f,stderr=subprocess.STDOUT).returncode
  data=log.read_text()
  if rc or not re.search(r'\b1 selected\b',data):raise RuntimeError('collection failed: '+str(log))
 write(GENERATED/'preflight.json',dict(passed=True,entrypoints=['auto','forced'],host_audited_configurations=42))
 print('AUTO and forced-plan collection passed without hardware',flush=True)

def freeze():
 assert json.loads((GENERATED/'preflight.json').read_text())['passed']
 for path in (SOURCE/'models').rglob('*.py'):
  assert path.read_bytes()==(CHECKOUT/path.relative_to(SOURCE)).read_bytes(),str(path)
 paths=list(OUT.glob('*.py'))+[OUT/'README.md',Path(b.__file__),Path(b.validation.__file__),Path(b.workloads.__file__),
        Path(recovery.__file__),Path(dp_validation.__file__),Path(dp_validation.backend.__file__),
        ROOT/'experiments/device_recovery.py',CHECKOUT/'conftest.py',CHECKOUT/'pytest.ini']
 paths+=list((CHECKOUT/'models').rglob('*.py'))+list((CHECKOUT/'models/tt_transformers/model_params').rglob('*.json'))
 paths+=list((CHECKOUT/'tt_metal/fabric/mesh_graph_descriptors').glob('*.textproto'))
 paths+=[CHECKOUT/'models/tt_transformers/demo/sample_prompts/input_data_questions_prefill_128.json']
 paths+=[GENERATED/name for name in ('manifest.json','candidates.json','host_audit.json','preflight.json')]
 write(GENERATED/'source_hashes.json',{str(p):b.digest(p) for p in sorted(set(paths))})
 with tarfile.open(GENERATED/'sources.tar.gz','w:gz') as archive:
  for p in sorted(set(paths)):archive.add(p,arcname=str(p).lstrip('/'))
 print('Frozen',len(set(paths)),'sources and inputs',flush=True)

def validate_sources():
 for path,expected in json.loads((GENERATED/'source_hashes.json').read_text()).items():
  if b.digest(path)!=expected:raise RuntimeError('frozen source changed: '+path)

def parse_result(item,data,rc):
 row=dp_validation.parse_result(item,data,rc);reasons=[row['reason']] if row['reason'] else []
 for key in ('ttft_ms','decode_ms','decode_tok_s_user','decode_tok_s','timed_phase_proxy_ms'):
  if row[key] is None or not math.isfinite(row[key]) or row[key]<=0:reasons.append('invalid '+key)
 row.update(sampling_policy='host',status='failed' if reasons else 'ok',reason='; '.join(reasons))
 return row

def execute(item):
 validate_sources();return recovery.execute(item)

def summarize(rr):
 if rr:
  fields=list(dict.fromkeys(k for r in rr for k in r));tmp=GENERATED/'results.csv.tmp'
  with tmp.open('w') as stream:
   writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rr)
  tmp.replace(GENERATED/'results.csv')
 summaries=[];lines=['# Llama 1B DP results','','Forced host sampling. Median aggregate decode throughput; three successes required per plan.',
 'Selection estimates prefill plus decode; best measured is restricted to this candidate set. Batch 128 has one supported plan.','',
 '| Batch | Complete plans | AUTO mesh / DP | AUTO tok/s | Best mesh / DP | Best tok/s | AUTO gap |',
 '|---|---:|---|---:|---|---:|---:|']
 candidates=json.loads((GENERATED/'candidates.json').read_text())
 for batch,count in zip(BATCHES,COUNTS):
  groups={}
  for r in rr:
   if r['global_batch']==batch and r['status']=='ok':groups.setdefault((r['shape'],r['dp']),[]).append(r)
  complete={key:vals for key,vals in groups.items() if len(vals)==3}
  auto=next(c for c in candidates if c['global_batch']==batch and c['rank']==1)
  key=('x'.join(map(str,auto['plan']['shape'])),auto['plan']['max_split'])
  med={k:statistics.median(r['decode_tok_s'] for r in v) for k,v in complete.items()}
  best=max(med,key=med.get) if med else None;gap=100*(1-med[key]/med[best]) if best and key in med and len(complete)==count else None
  summaries.append(dict(global_batch=batch,complete_candidates=len(complete),expected_candidates=count,
                        auto_mesh=key[0],auto_dp=key[1],auto_tok_s=med.get(key),best_mesh=best[0] if best else None,
                        best_dp=best[1] if best else None,best_tok_s=med.get(best),gap_percent=gap))
  fmt=lambda v:'pending' if v is None else f'{v:.2f}'
  lines.append(f'| {batch} | {len(complete)}/{count} | {key[0]} / DP{key[1]} | {fmt(med.get(key))} | '+
               (f'{best[0]} / DP{best[1]}' if best else 'pending')+f' | {fmt(med.get(best))} | {fmt(gap)} |')
 write(GENERATED/'summary.json',summaries);(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
 full=all(r['complete_candidates']==r['expected_candidates'] for r in summaries)
 write(GENERATED/'validation.json',dict(complete=full,within_one_percent=full and all(r['gap_percent']<=1 for r in summaries),
                                      results=summaries))

def queue(retry_failed):
 global OWNED
 with (GENERATED/'queue.lock').open('a') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);OWNED=True
  with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as hardware:
   while True:
    if json.loads(DEPENDENCY.read_text()).get('state')!='complete':
     status('queued',reason='waiting for preceding max-TP suite');time.sleep(30);continue
    try:fcntl.flock(hardware,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:status('waiting_for_hardware_lock');time.sleep(30);continue
    try:b.validation.devices_idle()
    except RuntimeError as error:
     fcntl.flock(hardware,fcntl.LOCK_UN);status('waiting_for_hardware_idle',reason=str(error));time.sleep(30);continue
    break
   validate_sources();done={r['id'] for r in rows() if not retry_failed or r['status']=='ok'}
   if any(r['id'] not in done for r in PLAN['runs']):
    (GENERATED/'logs').mkdir(exist_ok=True);status('recovering',reason='initial idle-guarded reset')
    recovery.reset_devices(GENERATED/'logs'/f'initial-{time.time_ns()}.reset.log')
   return b.run(PLAN,retry_failed=retry_failed)

def main():
 global PLAN
 parser=argparse.ArgumentParser(description=__doc__)
 for name in ('prepare','preflight','freeze','dry-run','queue','retry-failed'):parser.add_argument('--'+name,action='store_true')
 args=parser.parse_args();configure()
 if args.prepare:prepare();return 0
 PLAN=json.loads((GENERATED/'manifest.json').read_text());validate(PLAN)
 if args.preflight:preflight(PLAN);return 0
 if args.freeze:freeze();return 0
 validate_sources()
 if args.dry_run:print('Validated 126 frozen host-sampling DP runs; no hardware accessed');return 0
 if args.queue:return queue(args.retry_failed)
 parser.error('choose an action')

if __name__=='__main__':
 signal.signal(signal.SIGTERM,lambda *a:(_ for _ in ()).throw(KeyboardInterrupt('terminated')))
 try:sys.exit(main())
 except BaseException as error:
  if OWNED and not isinstance(error,SystemExit):status('halted',reason=str(error))
  raise
