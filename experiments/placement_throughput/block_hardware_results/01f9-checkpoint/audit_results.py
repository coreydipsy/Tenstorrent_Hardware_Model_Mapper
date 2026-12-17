"""Independent arithmetic/coverage audit. Does not import the scorer or fitter."""
from pathlib import Path
import hashlib,json,math,statistics,sys
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[3]
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11),(a,b)
ALLOW_MISSING='--allow-missing-snapshots' in sys.argv
CHECKPOINT='--checkpoint' in sys.argv
def audit(name):
 p=BASE/name;m=read(p/'manifest.json');a=read(p/'admission.json');v=read(p/'validation.json') if (p/'validation.json').exists() else None;profile=read(p/'profile-provisional.json');freeze=read(p/'freeze.json');identity=read(p/'probe.json')['identity'];rows=[];snapshots=0;missing_snapshots=0;unfinished=[]
 assert a['complete'] and a['identity']==identity and set(profile['coefficients'])==set(a['eligible'])
 for key,file in [('profile_sha256','profile-provisional.json'),('admission_sha256','admission.json'),('study_manifest_sha256','manifest.json')]:assert freeze[key]==sha(p/file)
 if v is not None:assert v['frozen_profile_sha256']==freeze['profile_sha256']
 else:assert CHECKPOINT and read(BASE/'checkpoint-park.json')['freeze']==freeze
 assert profile['identity']==identity and profile['evaluation']['passed'] is False
 for path,digest in {**m['sources'],**m['measurement_sources']}.items():assert sha(ROOT/path)==digest,path
 for f in (p/'runs').glob('*/state.json'):
  s=read(f);spec=s['spec']
  if s['status']=='running':
   assert CHECKPOINT and v is None;unfinished.append(s['run_id']);continue
  r=read(f.parent/'result.json')
  assert s['result']==r and s['result_sha256']==sha(f.parent/'result.json') and read(f.parent/'spec.json')==spec
  assert s['status'] in ('passed','rejected')
  if 'tensor_sha256' in r:
   snapshot=p/'correctness'/Path(spec['tensor_output']).name
   if snapshot.exists():assert sha(snapshot)==r['tensor_sha256'];snapshots+=1
   else:assert ALLOW_MISSING;missing_snapshots+=1
  if s['status']!='passed':continue
  assert r['identity']==identity
  if spec['mode']!='probe':assert r['positions']==list(range(spec['prompt_length'],spec['prompt_length']+128))
  if spec['mode'] in ('timing','automatic','smoke'):
   assert r['timed_steps']==len(r['per_step_ms'])==127
   close(r['tpot_ms'],sum(r['per_step_ms'])/127)
   feature=sum(2*identity['n_kv_heads']*identity['head_dim']*math.ceil(min(h,layer['sliding_window'])/32 if layer['sliding_window'] else h/32)*32*layer['kv_bytes'] for h in range(spec['prompt_length']+2,spec['prompt_length']+129) for layer in identity['attention_layers'])/127/1e6
   close(feature,r['feature_mb'])
  rows.append(s)
 dev={s['run_id']:s['result_sha256'] for s in rows if s['spec']['mode']=='timing' and s['spec']['prompt_length'] in m['development']}
 assert dev==profile['development_results'] and len(dev)==len(a['eligible'])*12
 recomputed=[]
 for P in (m['heldout'] if v is not None else [256]):
  groups={name:[s for s in rows if s['spec']['prompt_length']==P and (s['spec']['mode']=='automatic' if name=='automatic' else s['spec']['mode']=='timing' and s['spec']['candidate']==name)] for name in a['eligible']+['automatic']}
  for g in groups.values():assert len(g) in ((3,5) if v is not None else (1,)) and sorted(s['spec']['repetition'] for s in g)==list(range(len(g)))
  values={n:[s['result']['tpot_ms'] for s in g] for n,g in groups.items()};med={n:statistics.median(x) for n,x in values.items()};feature=groups['automatic'][0]['result']['feature_mb']
  pred={n:c['intercept_ms']+c['ms_per_mb']*feature for n,c in profile['coefficients'].items()};choice=min(pred,key=lambda n:(pred[n],n));best=min(a['eligible'],key=lambda n:(med[n],n))
  assert all(s['result']['decision']['candidate']==choice for s in groups['automatic'])
  gap=med['automatic']/med[best]-1;lo=min(values['automatic'])/max(values[best])-1;hi=max(values['automatic'])/min(values[best])-1;uncertain=lo<=.03<hi
  errors={n:abs(pred[n]/med[n]-1) for n in pred}
  if v is not None:
   saved=next(x for x in v['workloads'] if x['prompt_length']==P)
   assert saved['predicted_choice']==choice and saved['measured_best']==best and saved['inconclusive']==uncertain and saved['passed']==(gap<=.03 and not uncertain)
   close(saved['median_regret'],gap)
   for x,y in zip(saved['observed_regret_range'],[lo,hi]):close(x,y)
   for n in pred:close(saved['candidate_prediction_errors'][n],abs(pred[n]/med[n]-1))
  recomputed.append(dict(prompt_length=P,selected=choice,measured_best=best,automatic_gap=gap,manual_plan_regret=med[choice]/med[best]-1,worst_candidate_error=max(errors.values())))
 if v is not None:
  promoted=read(p/'profile-validated.json');assert promoted['evaluation']==v and {k:x for k,x in promoted.items() if k!='evaluation'}=={k:x for k,x in profile.items() if k!='evaluation'}
  assert v['passed'] and all(x['passed'] for x in v['workloads']) and any(s['spec']['mode']=='smoke' for s in rows)
 else:assert not (p/'profile-validated.json').exists()
 out=dict(audit_passed=True,study=name,passed_runs=len(rows),verified_snapshots=snapshots,missing_snapshots=missing_snapshots,validation_complete=v is not None,unused_interrupted_runs=unfinished,development_cases=len(dev),heldout=recomputed,freeze=freeze)
 (BASE/(name+'-independent-audit.json')).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
for name in sys.argv[1:]:
 if not name.startswith('--'):audit(name)
