"""Run isolated diagnostics with the established hardware ownership and recovery rules."""
import fcntl,json,os,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.memory_first_20261025 import run as b
from experiments.gemma_memory_first_20261026 import execution as recovery

manifest=Path(sys.argv[1]).resolve();plan=json.loads(manifest.read_text())
out=manifest.parent/manifest.stem;out.mkdir(exist_ok=True)
b.GENERATED=out;b.CHECKOUT=Path(plan['runs'][0]['cwd'])
b.reusable=lambda *a:None
def status(state,**extra):
    b.validation.write_json(out/'status.json',dict(state=state,controller_pid=os.getpid(),updated=time.time(),**extra))
b.write_status=status;recovery.status=status
paths=list((b.CHECKOUT/'models').rglob('*.py'))+[manifest,Path(__file__)]
hashes={str(p):b.digest(p) for p in paths}
b.validation.write_json(out/'source_hashes.json',hashes)
with (out/'queue.lock').open('a') as own:
    fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with Path('/tmp/tt-metal-hardware-experiments.lock').open('a') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                status('waiting_for_hardware_lock');time.sleep(30);continue
            try:b.validation.devices_idle()
            except RuntimeError:
                fcntl.flock(lock,fcntl.LOCK_UN);status('waiting_for_idle');time.sleep(30);continue
            break
        try:
            (out/'logs').mkdir(exist_ok=True)
            recovery.reset_devices(out/'logs'/f'initial-{time.time_ns()}.reset.log')
            rows=[]
            for item in plan['runs']:
                assert all(b.digest(name)==digest for name,digest in hashes.items()),'source changed during diagnostic'
                row=recovery.execute(item);rows.append(row)
                with (out/'results.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                if row['status']!='ok':break
            status('complete' if len(rows)==len(plan['runs']) and all(r['status']=='ok' for r in rows) else 'failed',results=rows)
        except BaseException as e:
            status('halted',reason=str(e));raise
