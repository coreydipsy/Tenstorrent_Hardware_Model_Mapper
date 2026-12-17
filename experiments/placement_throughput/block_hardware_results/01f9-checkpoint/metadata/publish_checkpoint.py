from pathlib import Path
from collections import Counter
import hashlib,json,shutil,statistics,tarfile
ROOT=Path('/home/corey/tt-metal-mapper');BASE=ROOT/'experiments/placement_throughput/generated/block-hw-01f9-attempt4';PUB=ROOT/'experiments/placement_throughput/block_hardware_results/01f9-checkpoint';PUB.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())
def compact(info):return None if {'tensor-cache','correctness','__pycache__'}.intersection(Path(info.name).parts) else info
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for name in ('qwen7b-interleaved','qwen15-interleaved','qwen7b-expanded'):
 p=BASE/name;rows=[read(f) for f in (p/'runs').glob('*/state.json')];admission=read(p/'admission.json');complete=(p/'profile-validated.json').exists()
 summary={'study':name,'validation_complete':complete,'status_counts':dict(Counter(s['status'] for s in rows)),'mode_counts':dict(Counter(s['spec']['mode'] for s in rows)),'admission':admission,'freeze':read(p/'freeze.json'),'validation':read(p/'validation.json') if complete else None,'checkpoint':read(BASE/'checkpoint-park.json') if not complete else None,'snapshots_path':str(p/'correctness'),'contexts':[]}
 for P in (128,512,1024,2048,256,768,1536):
  groups={}
  for plan in admission['eligible']+['automatic']:
   cases=[s for s in rows if s['status']=='passed' and s['spec'].get('prompt_length')==P and (s['spec']['mode']=='automatic' if plan=='automatic' else s['spec']['mode']=='timing' and s['spec'].get('candidate')==plan)]
   if cases:
    cases.sort(key=lambda s:s['spec']['repetition']);values=[s['result']['tpot_ms'] for s in cases];groups[plan]={'repetitions':[s['spec']['repetition'] for s in cases],'raw_tpot_ms':values,'median_tpot_ms':statistics.median(values),'min_tpot_ms':min(values),'max_tpot_ms':max(values)}
  summary['contexts'].append({'prompt_length':P,'split':'development' if P in (128,512,1024,2048) else 'heldout','plans':groups})
 (PUB/(name+'-summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
 shutil.copy2(BASE/(name+'-independent-audit.json'),PUB/(name+'-independent-audit.json'))
 with tarfile.open(PUB/(name+'-results.tar.gz'),'w:gz') as tar:
  tar.add(p,arcname=name,filter=compact)
  for f in BASE.glob(name+'-*.log'):tar.add(f,arcname='stage-logs/'+f.name)
  tar.add(BASE/'source-snapshots',arcname='publication/source-snapshots')
 profiles=PUB/'profiles';profiles.mkdir(exist_ok=True)
 shutil.copy2(p/('profile-validated.json' if complete else 'profile-provisional.json'),profiles/(name+('-validated.json' if complete else '-provisional.json')))
with tarfile.open(PUB/'setup-attempts-results.tar.gz','w:gz') as tar:
 for attempt in (1,2,3):
  p=BASE.parent/f'block-hw-01f9-attempt{attempt}';tar.add(p,arcname=p.name,filter=compact)
meta=PUB/'metadata';meta.mkdir(exist_ok=True)
for p in BASE.glob('*.json'):
 if p.name.endswith(('-summary.json','-independent-audit.json')):continue
 shutil.copy2(p,meta/p.name)
for name in ('fixes.patch','run_serial.py','park_at_checkpoint.py','publish_study.py'):shutil.copy2(BASE/name,meta/name)
shutil.copy2(BASE/'audit_results.py',PUB/'audit_results.py')
(PUB/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(PUB)}\n' for p in sorted(PUB.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))
for p in sorted(PUB.glob('*.tar.gz')):
 with tarfile.open(p) as tar:
  names=tar.getnames();assert not any({'tensor-cache','correctness'}.intersection(Path(n).parts) or n.endswith(('.safetensors','.tensorbin','.pt')) for n in names)
 print(p.name,p.stat().st_size,'bytes')
print('Published checkpoint total bytes',sum(p.stat().st_size for p in PUB.rglob('*') if p.is_file()))
