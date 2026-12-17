#!/usr/bin/env python3
"""Queue the prepared Llama 1B suite after the three-model max-TP comparison."""
import fcntl
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.max_tp_20261026 import run as suite
WAIT_OWNED = False


def main():
    global WAIT_OWNED
    suite.configure('llama1b')
    suite.PLAN = json.loads((suite.GENERATED / 'manifest.json').read_text())
    suite.b.validate(suite.PLAN)
    suite.validate_sources()
    dependency = suite.BASE / 'generated/status.json'
    with (suite.GENERATED / 'waiter.lock').open('a') as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        WAIT_OWNED = True
        while True:
            state = json.loads(dependency.read_text()).get('state')
            if state in ('complete', 'complete_with_failures'):
                break
            suite.status('queued', dependency=str(dependency), dependency_state=state,
                         model_ready=True, reason='Prepared; waiting for the three-model suite')
            time.sleep(30)
        sys.argv = [str(suite.BASE / 'run.py'), '--group', 'llama1b', '--queue']
        return suite.main()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, suite.interrupt)
    try:
        sys.exit(main())
    except BaseException as error:
        if WAIT_OWNED and not isinstance(error, SystemExit):
            suite.status('halted', reason=str(error))
        raise
