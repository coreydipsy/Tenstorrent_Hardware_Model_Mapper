#!/usr/bin/env python3
"""Wait behind the other models, then retry the approved-access checkpoint download."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OUT=BASE/'llama1b/generated'
OUT.mkdir(parents=True,exist_ok=True)
PYTHON='/home/abhi/miniforge3/envs/metalium/bin/python'
CHECKOUT='/tmp/tt-metal-max-tp'

def status(state,**extra):
    temporary=OUT/'status.tmp'
    temporary.write_text(json.dumps(dict(state=state,updated=datetime.now(timezone.utc).isoformat(),total=42,**extra),indent=2)+'\n')
    temporary.replace(OUT/'status.json')

def run(*args):
    subprocess.run([PYTHON,str(BASE/'run.py'),'--group','llama1b',*args],cwd=ROOT,check=True)


def main():
    import fcntl
    with (OUT/'waiter.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            path=BASE/'generated/status.json'
            state=json.loads(path.read_text()).get('state') if path.exists() else 'unavailable'
            if state in ('complete','complete_with_failures'):break
            status('queued',dependency_state=state,reason='Run the three cached models first')
            time.sleep(30)
        from huggingface_hub import snapshot_download
        while True:
            status('waiting_for_model_access',model='meta-llama/Llama-3.2-1B',retry_seconds=600)
            try:
                snapshot=snapshot_download('meta-llama/Llama-3.2-1B',allow_patterns=['*.json','*.safetensors','tokenizer.model','*.jinja'])
                (OUT/'model_snapshot.json').write_text(json.dumps({'model':'meta-llama/Llama-3.2-1B','snapshot':snapshot},indent=2)+'\n')
                break
            except Exception as error:
                # No hardware is held while access is pending.
                status('waiting_for_model_access',reason=str(error),retry_seconds=600)
                print(type(error).__name__,str(error),flush=True)
                time.sleep(600)
        if not (OUT/'manifest.json').exists():run('--prepare')
        with (OUT/'host_audit.log').open('a') as log:
            subprocess.run([PYTHON,str(BASE/'audit.py'),str(OUT/'manifest.json'),'llama1b'],cwd=CHECKOUT,
                env=dict(os.environ,PYTHONPATH=CHECKOUT,TT_METAL_HOME=str(ROOT),TT_METAL_RUNTIME_ROOT=str(ROOT),ARCH_NAME='wormhole_b0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
        run('--preflight')
        if not (OUT/'source_hashes.json').exists():run('--freeze')
        run('--dry-run')
        run('--queue')


if __name__=='__main__':
    try:main()
    except Exception as error:
        status('halted',reason=str(error));raise
