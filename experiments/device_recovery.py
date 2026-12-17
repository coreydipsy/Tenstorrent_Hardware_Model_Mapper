"""Bounded hardware recovery for the serial DP benchmark runners."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess


@dataclass
class Result:
    returncode: int
    log: Path
    ok: bool
    metrics: tuple
    reason: str = ''


def parse_metrics(data, global_batch, expected):
    matches = re.findall(
        r'Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)', data
    )
    metrics = matches[-1] if matches else ('', '', '')
    valid = len(matches) == 1 and expected in data
    if valid:
        valid = float(metrics[1]) > 0 and abs(float(metrics[2]) / float(metrics[1]) - global_batch) < 0.1
    return valid, metrics


def reset_devices(log, device_root=Path('/dev/tenstorrent')):
    """Reset the two Boromir PCIe cards only when neither has a device-file user."""
    devices = [str(device_root / str(index)) for index in (0, 1)]
    if not all(Path(device).exists() for device in devices):
        raise RuntimeError('accelerator device files are not accessible')
    with Path(log).open('x') as out:
        users = subprocess.run(['fuser', *devices], capture_output=True, text=True, timeout=10)
        out.write(f'fuser exit={users.returncode}\n{users.stdout}{users.stderr}\n')
        out.flush()
        # fuser uses 1 for "no users". Anything else, or diagnostic output, is not a clean idle check.
        if users.returncode != 1 or users.stdout.strip() or users.stderr.strip():
            raise RuntimeError('devices are busy or their users could not be checked; reset skipped')
        # tt-smi uses system Python. A stale user-site tt_tools_common can shadow its
        # installed dependency and break reset; isolate this utility from the model env.
        reset_env = dict(os.environ, PYTHONNOUSERSITE='1')
        reset_env.pop('PYTHONPATH', None)
        for backend in ([], ['--use_luwen']):
            if backend:
                # Some wedged states crash the UMD reset backend. The installed utility's
                # alternate backend can recover them, provided its system dependencies are used.
                users = subprocess.run(['fuser', *devices], capture_output=True, text=True, timeout=10)
                if users.returncode != 1 or users.stdout.strip() or users.stderr.strip():
                    raise RuntimeError('devices are busy after reset failure; alternate reset skipped')
                out.write('Retrying reset with the Luwen backend.\n')
                out.flush()
            result = subprocess.run(
                ['timeout', '--signal=TERM', '--kill-after=10s', '60s', 'tt-smi', *backend, '-r', '0,1'],
                stdout=out, stderr=subprocess.STDOUT, env=reset_env,
            )
            if result.returncode == 0:
                return
            out.write(f'Reset backend {backend or "UMD"} exited {result.returncode}.\n')
            out.flush()
        raise RuntimeError(f'both device reset backends failed; last exit code {result.returncode}')


def run_with_recovery(command, *, env, cwd, log, metadata, global_batch, expected, on_recovery=None, max_attempts=3):
    """One result per repetition; preserve all attempts and reset output, retry at most twice."""
    if max_attempts < 1:
        raise ValueError('max_attempts must be positive')
    log = Path(log)
    for attempt in range(1, max_attempts + 1):
        number = 1
        candidate = log
        while candidate.exists():
            candidate = log.with_name(f'{log.stem}.attempt-{number:02d}{log.suffix}')
            number += 1
        with candidate.open('x') as out:
            out.write(json.dumps(metadata) + '\n')
            out.flush()
            rc = subprocess.run(command, env=env, cwd=cwd, stdout=out, stderr=subprocess.STDOUT).returncode
        valid, metrics = parse_metrics(candidate.read_text(errors='replace'), global_batch, expected)
        result = Result(rc, candidate, rc == 0 and valid, metrics)
        if result.ok:
            return result
        if attempt == max_attempts:
            result.reason = f'all {max_attempts} attempts failed'
            return result
        if on_recovery:
            on_recovery(attempt, candidate)
        print(f'RECOVERY: {candidate.name} failed; resetting cards 0,1 before retry {attempt + 1}/{max_attempts}', flush=True)
        try:
            reset_devices(candidate.with_suffix('.reset.log'))
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            result.reason = str(error)
            return result
