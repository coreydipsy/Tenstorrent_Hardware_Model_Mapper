"""Park only our queue after a complete first held-out context; never kill device workers."""
from pathlib import Path
import hashlib,json,os,signal,shutil,time
BASE=Path(__file__).resolve().parent;STUDY=BASE/'qwen7b-expanded'
def read(p):return json.loads(p.read_text())
def own_command(pid):
 p=Path('/proc')/str(pid)
 assert p.stat().st_uid==os.getuid()
 return (p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
def find(fragment):
 found=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   if p.stat().st_uid==os.getuid() and fragment in own_command(int(p.name)):found.append(int(p.name))
  except (OSError,AssertionError):pass
 assert len(found)==1,(fragment,found)
 return found[0]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
controller=find('block_placement.py validate --directory '+str(STUDY));driver=find('python experiments/placement_throughput/generated/block-hw-01f9-attempt4/run_serial.py')
deadline=time.monotonic()+300
while True:
 for f in (STUDY/'runs').glob('*/state.json'):
  s=read(f);spec=s['spec']
  if spec['mode']=='automatic' and spec.get('prompt_length')==256 and spec.get('repetition')==0 and s['status']=='passed':
   assert s['result_sha256']==sha(f.parent/'result.json')
   assert s['result']['identity']==read(STUDY/'probe.json')['identity']
   assert spec['profile_sha256']==read(STUDY/'freeze.json')['profile_sha256']
   target=s;break
 else:
  assert time.monotonic()<deadline,'Checkpoint not reached; inspect worker health, no process was interrupted'
  time.sleep(.05);continue
 break
os.kill(controller,signal.SIGSTOP);os.kill(driver,signal.SIGSTOP)
print('Controllers stopped; allowing any already-launched hardware worker to finish',flush=True)
children=Path(f'/proc/{controller}/task/{controller}/children')
observed=children.read_text().split() if children.exists() else []
deadline=time.monotonic()+180
for child in observed:
 while True:
  try:
   state=Path('/proc',child,'stat').read_text().split(') ',1)[1].split()[0]
   if state in ('Z','X'):break
  except FileNotFoundError:break
  if time.monotonic()>deadline:raise RuntimeError('Child did not finish: controllers remain parked; inspect hardware, no worker was killed')
  time.sleep(.2)
for pid in (controller,driver):
 try:os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
 except ProcessLookupError:pass
journal=BASE/'driver-state.json';shutil.copy2(journal,BASE/'driver-state-before-checkpoint-park.json');data=read(journal)
for row in data:
 if row['status']=='running':row.update(status='parked_by_user_priority',reason='User requested a meaningful checkpoint followed by attention-sharding capability work; no device failure')
journal.write_text(json.dumps(data,indent=2)+'\n')
rows=[read(f) for f in (STUDY/'runs').glob('*/state.json')]
completed=[s for s in rows if s['status']=='passed' and s['spec']['prompt_length']==256 and s['spec']['mode'] in ('timing','automatic') and s['spec']['repetition']==0]
assert len(completed)==14
result={'status':'parked_by_user_priority','checkpoint':'All 156 development timings, frozen fit, and first held-out 256-token comparison (13 manual + one automatic)','first_context_passed_processes':14,'automatic_run_id':target['run_id'],'automatic_decision':target['result']['decision'],'automatic_tpot_ms':target['result']['tpot_ms'],'freeze':read(STUDY/'freeze.json'),'validated_profile_created':(STUDY/'profile-validated.json').exists(),'extra_child_allowed_to_finish':observed,'remaining_studies':'Remaining expanded Qwen7B validation and Qwen1.5B expanded study are intentionally deferred.','resume':'Existing unchanged-source resume can reuse completed results and retry any intentionally interrupted controller state. Do not fit against these held-out measurements.'}
(BASE/'checkpoint-park.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
