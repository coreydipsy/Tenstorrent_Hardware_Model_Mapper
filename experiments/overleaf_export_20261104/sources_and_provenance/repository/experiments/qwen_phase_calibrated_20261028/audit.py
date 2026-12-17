"""Exercise every prepared configuration with accelerator access forbidden."""

from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location("qwen_validation_audit", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
os.chdir(runner.SOURCE)
os.environ.update(
    MESH_DEVICE="AUTO",
    AUTO_DP="1",
    AUTO_SHARD_OPTIMIZED="0",
    TT_METAL_HOME=str(runner.ROOT),
    TT_METAL_RUNTIME_ROOT=str(runner.ROOT),
    HF_MODEL="Qwen/Qwen2.5-7B",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    ARCH_NAME="wormhole_b0",
)
runner.cpu_guard()
from models.tt_transformers.demo import simple_text_demo_auto_shard as demo
from models.tt_transformers.tt.model_config import DecodersPrecision
from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

original = demo.select_mesh_plan
for suite in ("long_context",):
    items = [
        r for r in json.loads((runner.GENERATED / suite / "manifest.json").read_text())["runs"] if r["repeat"] == 1
    ]
    records = []
    candidates = []
    for item in items:
        env = runner.backend.environment(item, runner.ROOT)
        os.environ.clear()
        os.environ.update(env)
        cmd = item["command"]
        arg = lambda name: cmd[cmd.index(name) + 1]
        options = dict(zip(demo._DEMO_PARAMS.split(", "), demo._DEMO_CASES[0]))
        options.update(
            max_seq_len=int(arg("--max_seq_len")),
            max_generated_tokens=int(arg("--max_generated_tokens")),
            repeat_batches=1,
            mode="full",
            stop_at_eos=False,
            token_accuracy=False,
            paged_attention=True,
            explicit_page_params=True,
            page_params=json.loads(arg("--page_params")),
            optimizations=lambda args: DecodersPrecision.performance(args.n_layers, args.model_name),
        )
        demo.select_mesh_plan = original
        if suite == "dp":
            options.update(
                global_batch_size=item["global_batch"], batch_size=1, data_parallel=1, explicit_data_parallel=None
            )
            if item["variant"] != "auto":
                record = next(
                    c
                    for c in candidates
                    if c["global_batch"] == item["global_batch"]
                    and "x".join(map(str, c["plan"]["shape"])) == item["shape"]
                    and c["plan"]["max_split"] == item["dp"]
                )
                fields = record["plan"].copy()
                for key in ("shape", "open_shape", "submesh", "dp_source"):
                    if isinstance(fields[key], list):
                        fields[key] = tuple(fields[key])
                frozen = mesh.MeshPlan(**fields)
                demo.select_mesh_plan = lambda *a, **kw: frozen
        else:
            options.update(
                input_prompts=arg("--input_prompts"),
                instruct=False,
                global_batch_size=None,
                batch_size=item["case"]["batch"],
                data_parallel=1,
                explicit_data_parallel=1,
            )
        prepared = demo._prepare_auto_shard_run(options)
        lengths = [s.prompt_length for batch in prepared.inputs.workload.batches for s in batch]
        shape = "x".join(map(str, prepared.plan.shape))
        if suite == "dp":
            assert shape == item["shape"] and prepared.plan.max_split == item["dp"]
            assert lengths == item["expected"]["prompt_lengths"]
        else:
            assert set(lengths) == {item["case"]["prompt_tokens"]}
            assert prepared.plan.max_split == 1
            if item["variant"] != "auto":
                assert shape == item["variant"]
        if item['variant'] == 'auto':
            expected = '1x4' if item['case']['name'] in ('very_long','long_short_output') else '1x2'
            assert shape == expected, (item['case']['name'], shape, expected)
        records.append(
            dict(
                id=item["id"],
                selected=asdict(prepared.plan),
                prompt_lengths=lengths,
                decode_steps=prepared.inputs.workload.decode_steps,
                host_sampling=mesh.uses_host_sampling(prepared.plan.shape, mesh.model_shapes()),
            )
        )
    runner.write(runner.GENERATED / suite / "full_host_audit.json", records)
    print("CPU HOST AUDIT PASSED", suite, len(records), flush=True)
demo.select_mesh_plan = original
