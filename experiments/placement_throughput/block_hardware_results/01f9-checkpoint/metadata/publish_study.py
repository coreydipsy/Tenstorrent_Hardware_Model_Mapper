"""Summarize and package one completed study without weights or tensor snapshots."""
from pathlib import Path
from collections import Counter
import json,statistics,sys,tarfile
base=Path(__file__).resolve().parent
name=sys.argv[1];p=base/name
rows=[json.loads(x.read_text()) for x in (p/'runs').glob('*/state.json')]
validation=json.loads((p/'validation.json').read_text())
assert validation['passed'] and (p/'profile-validated.json').exists()
assert any(x['spec']['mode']=='smoke' and x['status']=='passed' for x in rows)
summary={'study':p.name,'status_counts':dict(Counter(x['status'] for x in rows)),'mode_counts':dict(Counter(x['spec']['mode'] for x in rows)),'admission':json.loads((p/'admission.json').read_text()),'validation':validation,'contexts':[],'snapshots_path':str((p/'correctness').resolve())}
for length in (128,512,1024,2048,256,768,1536):
 plans={}
 for plan in summary['admission']['eligible']+['automatic']:
  r=[x for x in rows if x['status']=='passed' and x['spec'].get('prompt_length')==length and (x['spec']['mode']=='automatic' if plan=='automatic' else x['spec']['mode']=='timing' and x['spec'].get('candidate')==plan)]
  if r:
   vals=[x['result']['tpot_ms'] for x in sorted(r,key=lambda x:x['spec']['repetition'])]
   plans[plan]={'raw_tpot_ms':vals,'median_tpot_ms':statistics.median(vals),'min_tpot_ms':min(vals),'max_tpot_ms':max(vals)}
 summary['contexts'].append({'prompt_length':length,'split':'development' if length in (128,512,1024,2048) else 'heldout','plans':plans})
(base/(name+'-summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
archive=base/(name+'-results.tar.gz')
def compact(info):return None if {'tensor-cache','correctness'}.intersection(Path(info.name).parts) else info
with tarfile.open(archive,'w:gz') as tar:
 tar.add(p,arcname=p.name,filter=compact)
 for f in base.glob(name+'-*.log'):tar.add(f,arcname='stage-logs/'+f.name)
 for n in ('fixes.patch','prior-setup-notes.json','snapshot-retention-fix.json','user-interruption.json',name+'-summary.json','publish_study.py'):
  tar.add(base/n,arcname='publication/'+n)
 tar.add(base/'source-snapshots',arcname='publication/source-snapshots')
print('Saved',archive,'bytes',archive.stat().st_size)
print('Status counts',summary['status_counts'],'mode counts',summary['mode_counts'])
for c in summary['contexts']:
 if c['split']=='heldout':print(c['prompt_length'],{k:round(v['median_tpot_ms'],4) for k,v in c['plans'].items()})
