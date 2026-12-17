"""CPU checks for follow-up queue dependencies and DP result acceptance."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiments.gemma_followups_20261026 import run


class RunnerTests(unittest.TestCase):
    def test_dependency_chain(self):
        self.assertEqual(run.dependency('long_context'), run.ROOT/'experiments/gemma_memory_first_20261026/generated/status.json')
        self.assertEqual(run.dependency('dp'), run.OUT/'long_context/status.json')

    def test_only_finished_predecessors_release_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'status.json'
            with patch.object(run, 'dependency', return_value=path):
                self.assertFalse(run.ready('dp')[0])
                for state in ('running', 'queued', 'halted', 'recovering'):
                    path.write_text(json.dumps({'state':state}))
                    self.assertFalse(run.ready('dp')[0])
                for state in run.TERMINAL:
                    path.write_text(json.dumps({'state':state}))
                    self.assertTrue(run.ready('dp')[0])

    def test_dp_result_requires_matching_plan_workload_and_pass(self):
        item = dict(id='example',shape='1x4',dp=1,micro_batch=4,global_batch=4,
                    case={'name':'g4'},variant='auto',repeat=1)
        data = ('auto-mesh: picked (1, 4), data_parallel=1, micro_batch=4, global_batch=4\n'
                'auto-shard: prepared DP=1, 1 batches, prompt tokens min=128, max=128, '
                'mean=128.00; cost workload prefill_len=128.0, decode_steps=200\n'
                'Average speed: 100ms @ 10 tok/s/user (40 tok/s throughput)\n'
                'Average Time to First Token (TTFT): 10ms\n1 passed\n')
        self.assertEqual(run.parse_dp(item,data,0)['status'],'ok')
        self.assertEqual(run.parse_dp(item,data,1)['status'],'failed')
        for old, new in (('1 passed','1 skipped'),('global_batch=4','global_batch=8'),
                         ('min=128','min=127'),('(40 tok/s','(20 tok/s')):
            self.assertEqual(run.parse_dp(item,data.replace(old,new),0)['status'],'failed')


if __name__ == '__main__': unittest.main()
