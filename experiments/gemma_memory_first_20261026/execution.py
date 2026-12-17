"""Gemma attempt tracker and the long-context suite's guarded recovery policy."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from experiments.memory_first_20261025 import run as baseline
from experiments.device_recovery import reset_devices

HEARTBEAT_FAILURE=re.compile(
    r'\b(?:ETH|Ethernet)(?: core)? heartbeat\b[^\n]*(?:failed|timed out|stuck)|timed out[^\n]*\bETH heartbeat\b',
    re.IGNORECASE)
_original_status=baseline.write_status


def status(state,**extra):
    path=baseline.GENERATED/'results.jsonl'
    rows=baseline.latest_results([json.loads(x) for x in path.read_text().splitlines()]) if path.exists() else []
    counts=dict(completed=len(rows),successful=sum(r['status']=='ok' for r in rows),
                failed=sum(r['status']!='ok' for r in rows),total=42)
    counts.update(extra)
    _original_status(state,**counts)


def heartbeat_check(item,env,log):
    command=['timeout','--signal=TERM','--kill-after=10s','120s',item['command'][0],'-c',
             "import ttnn; ttnn.cluster.serialize_cluster_descriptor(); print('ETH_HEARTBEAT_CHECK_PASSED')"]
    with log.open('x') as stream:
        rc=subprocess.run(command,cwd=baseline.CHECKOUT,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
    data=log.read_text(errors='replace')
    return rc==0 and 'ETH_HEARTBEAT_CHECK_PASSED' in data and not HEARTBEAT_FAILURE.search(data)


def tracked_process(command,env,stream,item,attempt,log):
    started=time.monotonic()
    with subprocess.Popen(command,cwd=baseline.CHECKOUT,env=env,stdout=stream,
                          stderr=subprocess.STDOUT,start_new_session=True) as process:
        try:
            while True:
                status('running',current=item['id'],attempt=attempt,max_attempts=3,pid=process.pid,
                       elapsed_seconds=round(time.monotonic()-started),log=str(log),
                       log_size_bytes=log.stat().st_size,log_modified=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(log.stat().st_mtime)))
                try:return process.wait(timeout=10)
                except subprocess.TimeoutExpired:continue
        except BaseException:
            # Terminate only our owned process group, never unrelated hardware users.
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise


def reset(log,item,attempt):
    status('recovering',current=item['id'],attempt=attempt,max_attempts=3,reset_log=str(log))
    reset_devices(log)


def execute(item):
    env=baseline.validation.environment(item,baseline.ROOT)
    for attempt in range(1,4):
        baseline.validation.devices_idle()
        stamp=time.time_ns()
        log=baseline.GENERATED/'logs'/f"{item['id']}.attempt-{attempt}-{stamp}.log"
        heartbeat=log.with_suffix('.heartbeat.log')
        # A new cache per attempt gives the same isolation as long-context's cache
        # clearing, without deleting caches or any prior diagnostics.
        cache=baseline.GENERATED/'cache'/item['objective']/item['id']/str(stamp)
        cache.mkdir(parents=True,exist_ok=False);env['TT_CACHE_PATH']=str(cache)
        status('checking_ethernet',current=item['id'],attempt=attempt,max_attempts=3,heartbeat_log=str(heartbeat))
        healthy=heartbeat_check(item,env,heartbeat)
        command=['timeout','--signal=TERM','--kill-after=30s','30m',*baseline.execution_command(item),'--timeout=1800']
        with log.open('x') as stream:
            stream.write(json.dumps(dict(item,executed_command=command,attempt_cache=str(cache),heartbeat_log=str(heartbeat)))+'\n');stream.flush()
            if healthy:
                baseline.validation.devices_idle()
                try:rc=tracked_process(command,env,stream,item,attempt,log)
                except BaseException:
                    reset(log.with_suffix('.interrupted.reset.log'),item,attempt)
                    raise
            else:
                stream.write('Ethernet heartbeat preflight failed; model not started.\n');rc=1
        data=log.read_text(errors='replace')
        row=baseline.validation.parse_result(item,data,rc)
        if item['objective']=='memory_first' and 'objective=memory_first' not in data:
            row.update(status='failed',reason=row['reason']+'; missing heuristic selection marker')
        if not healthy or HEARTBEAT_FAILURE.search(data):
            row.update(status='failed',reason=row['reason']+'; Ethernet heartbeat failed')
        row.update(log=str(log),reused=False,attempts=attempt,objective=item['objective'],
                   ended=datetime.now(timezone.utc).isoformat(),source_manifest_sha256='',
                   heartbeat_log=str(heartbeat),attempt_cache=str(cache),cleanup_ok=True)
        setup_failure=('option names' in data and 'already added' in data) or 'ImportError while loading conftest' in data
        if row['status']!='ok' and not setup_failure:
            # Recover even after the LAST failed attempt, before releasing the lock
            # or allowing the next test to inherit the device state.
            try:reset(log.with_suffix('.reset.log'),item,attempt)
            except (OSError,RuntimeError,subprocess.TimeoutExpired) as error:
                row['cleanup_ok']=False;row['reason']+='; recovery stopped: '+str(error)
        if setup_failure:row['reason']+='; pytest setup failure: no hardware retry'
        with (baseline.GENERATED/'attempts.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        if row['status']=='ok' or setup_failure or not row['cleanup_ok'] or attempt==3:
            return row
    raise AssertionError('unreachable')
