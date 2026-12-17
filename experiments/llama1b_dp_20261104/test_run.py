import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('llama_dp_runner',Path(__file__).with_name('run.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

ITEM=dict(id='llama1b_test',model='llama1b',variant='auto',repeat=1,global_batch=4,dp=4,
          micro_batch=1,shape='1x1',case={'name':'g4'},expected={'prompt_lengths':[80,67,74,74]})
LOG='\n'.join([
 'auto-shard: prepared DP=4, 1 batches, prompt tokens min=67, max=80, mean=73.75; cost workload prefill_len=73.75, decode_steps=200',
 'auto-mesh: picked (1, 1), data_parallel=4, micro_batch=1, global_batch=4',
 'Average speed: 10.0ms @ 100.0 tok/s/user (400.0 tok/s throughput)',
 'Average Time to First Token (TTFT): 20.0ms','1 passed'])

def test_accept_valid_host_result():
 row=r.parse_result(ITEM,LOG,0)
 assert row['status']=='ok' and row['sampling_policy']=='host'
 assert row['timed_phase_proxy_ms']==2070

@pytest.mark.parametrize('data,rc',[
 (LOG.replace('min=67','min=66'),0),
 (LOG.replace('picked (1, 1)','picked (1, 2)'),0),
 (LOG.replace('data_parallel=4','data_parallel=2'),0),
 (LOG.replace('1 passed','1 skipped'),0),
 (LOG+'\nETH core heartbeat check failed',0),
 (LOG,1),
 (LOG+'\nAverage Time to First Token (TTFT): 20.0ms',0),
 (LOG.replace('400.0 tok/s throughput','200.0 tok/s throughput'),0),
 (LOG.replace('10.0ms','0.0ms'),0),
])
def test_reject_invalid_or_incomplete_measurement(data,rc):
 assert r.parse_result(ITEM,data,rc)['status']=='failed'

def test_inherited_overrides_are_cleared(monkeypatch):
 monkeypatch.setenv('FORCE_MESH','2x2');monkeypatch.setenv('AUTO_SHARD_OBJECTIVE','max_tp')
 monkeypatch.setenv('PAD_MLP_CORES','8')
 item={'command':[r.PYTHON],'unset_environment':list(r.dp_validation.old_unset()),'environment':r.env_fields()}
 env=r.b.validation.environment(item,r.ROOT)
 assert env['FORCE_HOST_SAMPLING']=='1' and env['AUTO_SHARD_OBJECTIVE']=='analytical'
 assert 'FORCE_MESH' not in env and 'PAD_MLP_CORES' not in env
