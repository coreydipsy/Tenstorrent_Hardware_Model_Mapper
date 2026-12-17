#!/usr/bin/env python3
"""Prepare and audit both Gemma follow-up suites on the CPU only."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.gemma_followups_20261026 import run
from experiments.memory_first_20261025 import workloads

OUT = run.OUT
CHECKOUT = run.CHECKOUT
os.environ.update(HF_MODEL='google/gemma-3-27b-it', MESH_DEVICE='AUTO', AUTO_DP='0',
                  AUTO_SHARD_OBJECTIVE='analytical', AUTO_SHARD_OPTIMIZED='0', FORCE_HOST_SAMPLING='1',
                  TT_METAL_HOME=str(ROOT), TT_METAL_RUNTIME_ROOT=str(ROOT), ARCH_NAME='wormhole_b0',
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
os.environ.pop('FORCE_MESH', None)
sys.path.insert(0, str(CHECKOUT))
import ttnn


def forbidden(*args, **kwargs):
    raise AssertionError('hardware API accessed during host preparation')


ttnn.get_arch_name = lambda: 'wormhole_b0'
for name in ('get_device_ids', 'get_pcie_device_ids', 'get_num_devices', 'open_mesh_device',
             'open_device', 'using_distributed_env'):
    setattr(ttnn, name, forbidden)
import models.tt_transformers.demo.simple_text_demo_auto_shard as demo
from models.tt_transformers.tt import model_config, gemma_dispatch
from models.tt_transformers.tt.model_config import DecodersPrecision
from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh
assert model_config.ModelArgs is gemma_dispatch.ModelArgs
assert Path(demo.__file__).is_relative_to(CHECKOUT)


def options(item, global_batch=None):
    command = item['command']
    arg = lambda key: command[command.index(key)+1]
    result = dict(zip(demo._DEMO_PARAMS.split(', '), demo._DEMO_CASES[0]))
    result.update(input_prompts=arg('--input_prompts'), instruct=False,
                  max_seq_len=int(arg('--max_seq_len')), max_generated_tokens=int(arg('--max_generated_tokens')),
                  batch_size=item['case']['batch'] if global_batch is None else 1,
                  paged_attention=True, page_params=json.loads(arg('--page_params')), explicit_page_params=False,
                  stop_at_eos=False, explicit_data_parallel=1 if global_batch is None else None,
                  data_parallel=1, global_batch_size=global_batch, repeat_batches=1, mode='full',
                  optimizations=lambda args: DecodersPrecision.performance(args.n_layers,args.model_name),
                  token_accuracy=False)
    return result


def prepare_directory(suite):
    target = OUT/suite
    if (target/'manifest.json').exists(): raise RuntimeError('already prepared: '+suite)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT/'experiments/gemma_memory_first_20261026/generated/prompts', target/'prompts', dirs_exist_ok=True)
    return target


def freeze(suite, plan):
    target = OUT/suite
    run.write_json(target/'manifest.json', plan)
    paths = set(json.loads((ROOT/'experiments/gemma_memory_first_20261026/generated/source_hashes.json').read_text()))
    paths.update(str(p) for p in OUT.glob('*.py'))
    paths.update(str(p) for p in (target/'prompts').rglob('*.json'))
    paths.update(str(p) for p in (target/'manifest.json', target/'host_audit.json'))
    if suite == 'dp':
        paths.update((str(target/'candidates.json'), str(CHECKOUT/'experiments/gemma_followups/run_candidate.py')))
    hashes = {p: run.digest(p) for p in sorted(paths)}
    run.write_json(target/'source_hashes.json', hashes)
    with tarfile.open(target/'sources.tar.gz', 'w:gz') as archive:
        for p in paths: archive.add(p, arcname=p.lstrip('/'))
    run.write_json(target/'status.json', dict(state='prepared', completed=0, total=len(plan['runs']),
                   dependency=str(run.dependency(suite))))


def main():
    workloads.MODELS = {'gemma': 'google/gemma-3-27b-it'}
    workloads.ROOT = CHECKOUT
    workloads.VARIANTS = ('auto', '1x1', '1x2', '2x2', '1x4')
    target = prepare_directory('long_context')
    proposed = workloads.make_plan(['gemma'], workloads.CORE, 3, target, run.baseline.PYTHON)
    audit = []
    feasible = set()
    for item in proposed:
        item['objective'] = 'analytical'
        item['environment']['AUTO_SHARD_OBJECTIVE'] = 'analytical'
        if item['repeat'] != 1: continue
        os.environ.pop('FORCE_MESH', None)
        if item['variant'] != 'auto': os.environ['FORCE_MESH'] = item['variant']
        try:
            prepared = demo._prepare_auto_shard_run(options(item))
            lengths = {s.prompt_length for b in prepared.inputs.workload.batches for s in b}
            assert lengths == {item['case']['prompt_tokens']}
            assert len(prepared.inputs.workload.attention_layers) == 62
            feasible.add((item['case']['name'], item['variant']))
            audit.append(dict(id=item['id'], status='feasible', plan=asdict(prepared.plan)))
        except ValueError as error:
            audit.append(dict(id=item['id'], status='infeasible', reason=str(error)))
    runs = [r for r in proposed if (r['case']['name'], r['variant']) in feasible]
    excluded = [r for r in proposed if (r['case']['name'], r['variant']) not in feasible]
    run.write_json(target/'host_audit.json', audit)
    freeze('long_context', dict(suite='long_context', model='google/gemma-3-27b-it', runs=runs,
                               excluded=excluded, tokenizer_verification='passed'))
    print(f'Long-context: {len(runs)} hardware runs, {len(excluded)} pre-open infeasible entries', flush=True)

    target = prepare_directory('dp')
    wrapper = CHECKOUT/'experiments/gemma_followups/run_candidate.py'
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/'experiments/global_batch_reference_20261023/run_candidate.py', wrapper)
    os.environ.pop('FORCE_MESH', None)
    os.environ['AUTO_DP'] = '1'
    workloads.VARIANTS = ('auto',)
    template = workloads.make_plan(['gemma'], [workloads.Case('dp',128,200)], 1, target, run.baseline.PYTHON)[0]
    template['command'][template['command'].index('--max_seq_len')+1] = '1024'
    candidates, audit = [], []

    def capture(workload=None, memory=None, global_batch_size=None):
        ranked = mesh.rank_global_batch(global_batch_size, workload, memory[1])
        for rank, (plan, cost, placements) in enumerate(ranked, 1):
            candidates.append(dict(model='gemma', global_batch=global_batch_size, rank=rank,
                                   shape='x'.join(map(str, plan.shape)), dp=plan.max_split,
                                   micro_batch=plan.micro_batch, predicted_completion_ms=cost*1000,
                                   plan=asdict(plan)))
        return ranked[0][0]

    demo.select_mesh_plan = capture
    for batch in (1,2,4,8,16,32,64,128):
        try:
            prepared = demo._prepare_auto_shard_run(options(template, batch))
            assert {s.prompt_length for b in prepared.inputs.workload.batches for s in b} == {128}
            audit.append(dict(global_batch=batch, status='feasible', plan=asdict(prepared.plan)))
        except ValueError as error:
            audit.append(dict(global_batch=batch, status='infeasible', reason=str(error)))
    run.write_json(target/'candidates.json', candidates)
    run.write_json(target/'host_audit.json', audit)
    runs = []
    for repeat in range(1,4):
        for index, candidate in enumerate(candidates):
            row = json.loads(json.dumps(template))
            row.update({key:candidate[key] for key in ('global_batch','micro_batch','dp','shape')})
            row.update(objective='analytical', repeat=repeat,
                       variant='auto' if candidate['rank']==1 else 'reference',
                       case=dict(name=f"g{candidate['global_batch']}", prompt_tokens=128, decode_steps=200,
                                 batch=candidate['global_batch']))
            row['id'] = f"gemma_g{row['global_batch']}_{row['variant']}_{row['shape']}_dp{row['dp']}_r{repeat}"
            row['environment'].update(AUTO_DP='1', AUTO_SHARD_OBJECTIVE='analytical')
            cmd = row['command']
            for flag in ('--data_parallel','--batch_size','--page_params'):
                i = cmd.index(flag); del cmd[i:i+2]
            cmd.extend(['--global_batch_size',str(row['global_batch'])])
            if row['variant']=='reference':
                cmd[1:3] = [str(wrapper),str(target/'candidates.json'),str(index)]
            runs.append(row)
    freeze('dp', dict(suite='dp', model='google/gemma-3-27b-it', runs=runs,
                      sampling_policy='forced_host', tokenizer_verification='passed'))
    print(f'DP: {len(runs)} hardware runs across {len(candidates)} feasible candidates', flush=True)


if __name__ == '__main__': main()
