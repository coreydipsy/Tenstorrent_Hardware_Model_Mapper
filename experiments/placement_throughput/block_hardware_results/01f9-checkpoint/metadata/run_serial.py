from pathlib import Path
import datetime, json, os, subprocess, sys
ROOT=Path('/home/corey/tt-metal-mapper')
BASE=ROOT/'experiments/placement_throughput/generated/block-hw-01f9-attempt4'
PYTHON='/home/abhi/miniforge3/envs/metalium/bin/python'
RUNNER=ROOT/'experiments/placement_throughput/block_placement.py'
env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',TT_METAL_CACHE='/home/corey/.cache/tt-metal-residency')
journal=json.loads((BASE/"driver-state.json").read_text()) if (BASE/"driver-state.json").exists() else []
def save(): (BASE/'driver-state.json').write_text(json.dumps(journal,indent=2)+'\n')
def stage(name,stage,extra=()):
    argv=[PYTHON,str(RUNNER),stage,'--directory',str(BASE/name),*extra]
    row=dict(study=name,stage=stage,argv=argv,start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='running')
    journal.append(row);save();print('STAGE',name,stage,flush=True)
    with (BASE/f'{name}-{stage}.log').open('a') as log:
        code=subprocess.run(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    row.update(exit_code=code,status='passed' if code==0 else 'failed',end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
    if code: raise RuntimeError(f'{name}/{stage} failed; inspect stage and worker logs; no further hardware launched')
    if stage=='validate':
        validation=json.loads((BASE/name/'validation.json').read_text())
        if not validation['passed'] or not (BASE/name/'profile-validated.json').exists():
            row['status']='not-promoted';save();raise RuntimeError(f'{name}: validation failed or inconclusive; not promoted')
try:
    for model in ('qwen7b','qwen15'):
        name=model+'-interleaved'
        checkpoint='/home/corey/models/'+('Qwen2.5-7B' if model=='qwen7b' else 'Qwen2.5-1.5B')
        if model=='qwen15':
            stage(name,'plan')
            stage(name,'probe',['--checkpoint',checkpoint,'--python',PYTHON,'--runtime-root','/home/abhi/tt-metal'])
        for step in ('admit','collect','fit','validate','smoke'):stage(name,step)
    for model in ('qwen7b','qwen15'):
        name=model+'-expanded'
        checkpoint='/home/corey/models/'+('Qwen2.5-7B' if model=='qwen7b' else 'Qwen2.5-1.5B')
        cache=json.loads((BASE/(model+'-interleaved')/'manifest.json').read_text())['config']['cache_dir']
        stage(name,'plan',['--include-shards'])
        stage(name,'probe',['--checkpoint',checkpoint,'--python',PYTHON,'--runtime-root','/home/abhi/tt-metal','--cache-dir',cache,'--include-shards'])
        for step in ('admit','collect','fit','validate','smoke'):stage(name,step)
except BaseException as exc:
    (BASE/'driver-error.txt').write_text(str(exc)+'\n');raise
print('ALL STUDIES COMPLETED',flush=True)
