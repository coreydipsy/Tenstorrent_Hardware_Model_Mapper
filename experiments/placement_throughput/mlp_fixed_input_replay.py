#!/usr/bin/env python3
"""Replay a saved decode MLP input with a pinned local width-shard mapping.

This diagnostic is for old-versus-current source comparisons. It uses the
same activation tensor and checkpoint weights, runs DRAM and one explicitly
pinned S grid in the same process, and records the actual TTNN linear program
arguments. It is not a full-decoder correctness or performance test.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(os.environ["REGRESSION_REPO_ROOT"]).resolve()
sys.path.insert(0, str(ROOT))


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def metrics(actual, reference):
    a, b = actual.float().flatten(), reference.float().flatten()
    return {
        "exact": bool(torch.equal(a, b)),
        "pcc": float(torch.corrcoef(torch.stack((a, b)))[0, 1]),
        "nrmse": float(torch.sqrt(torch.mean((a - b) ** 2)) / torch.sqrt(torch.mean(b**2))),
    }


def main():
    import ttnn
    from safetensors import safe_open
    from models.tt_transformers.tt.model_config import ModelArgs, DecodersPrecision
    from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
    from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
    from models.tt_transformers.tt.common import Mode
    from experiments.activation_residency.synthetic_hardware import idle_lock

    checkpoint = Path(os.environ["REGRESSION_CHECKPOINT"])
    stages_path = Path(os.environ["REGRESSION_STAGES"])
    output_path = Path(os.environ["REGRESSION_OUTPUT"])
    layer = int(os.environ.get("REGRESSION_LAYER", "0"))
    grid = tuple(int(v) for v in os.environ.get("REGRESSION_GRID", "2x4").split("x"))
    budget = int(os.environ.get("REGRESSION_BUDGET", "262144"))
    os.environ["HF_MODEL"] = str(checkpoint.resolve())
    os.environ["AUTO_SHARD_OBJECTIVE"] = "memory_first"
    stages = torch.load(stages_path, map_location="cpu", weights_only=True)
    host_input = stages["000/mlp_input"].contiguous()
    input_hash = sha(host_input)

    lock = idle_lock()
    mesh = None
    try:
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0])
        mesh.enable_program_cache()
        args = ModelArgs(
            mesh,
            instruct=False,
            dummy_weights=False,
            max_batch_size=1,
            max_seq_len=256,
            max_generated_tokens=128,
            optimizations=lambda conf: DecodersPrecision.performance(conf.n_layers, conf.model_name),
        )
        args.auto_shard_residency = ActivationResidency("dram")
        args.auto_shard_workload = (128, 128)
        index_path = checkpoint / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text())["weight_map"]
        else:
            weight_map = None
        state = {}
        for local, hf in (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")):
            key = f"model.layers.{layer}.mlp.{hf}.weight"
            filename = weight_map[key] if weight_map else "model.safetensors"
            with safe_open(str(checkpoint / filename), framework="pt", device="cpu") as reader:
                state[f"mlp.{local}.weight"] = reader.get_tensor(key)
        module = MLP(
            mesh, None, args, state, None, layer, ttnn.bfloat8_b,
            args.get_model_config(), state_dict_prefix="mlp",
        )
        mapper = ttnn.ReplicateTensorToMesh(mesh)
        persistent = ttnn.from_torch(
            host_input,
            device=mesh,
            mesh_mapper=mapper,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        uploaded = ttnn.to_torch(ttnn.get_device_tensors(persistent)[0]).float()
        if not torch.equal(uploaded, host_input):
            raise RuntimeError("Saved activation did not round-trip exactly as BF16")

        rows = {}
        linear_calls = []
        original_linear = ttnn.linear

        def capture_linear(*call_args, **kwargs):
            result = original_linear(*call_args, **kwargs)
            linear_calls.append({
                "input_shape": list(call_args[0].shape),
                "weight_shape": list(call_args[1].shape),
                "input_dtype": str(call_args[0].dtype),
                "input_memory": str(call_args[0].memory_config()),
                "output_dtype": str(kwargs.get("dtype")),
                "output_memory": str(result.memory_config()),
                "program_config": str(kwargs.get("program_config")),
                "compute_kernel_config": str(kwargs.get("compute_kernel_config")),
            })
            return result

        with patch.object(ttnn, "linear", capture_linear):
            for name in ("dram", "width_sharded"):
                if name == "dram":
                    module.residency = ActivationResidency("dram")
                else:
                    module.residency = ActivationResidency(
                        "l1", mlp_layout="width_sharded", mlp_core_grid=grid,
                        mlp_l1_tensor_budget_bytes=budget,
                    )
                before = len(linear_calls)
                inp = ttnn.clone(persistent, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                result = module(inp, Mode.DECODE)
                observed = ttnn.to_torch(ttnn.get_device_tensors(result)[0]).float()
                rows[name] = {
                    "output_sha256": sha(observed),
                    "output_shape": list(observed.shape),
                    "output_memory": str(result.memory_config()),
                    "program_calls": linear_calls[before:],
                    "layout_plan": getattr(getattr(module, "local_layout_plan", None), "as_dict", lambda: None)(),
                }
                if name == "dram":
                    baseline = observed[..., :1, :].clone() if observed.ndim >= 2 and observed.shape[-2] == 32 else observed.clone()
                else:
                    logical = observed[..., :1, :] if observed.ndim >= 2 and observed.shape[-2] == 32 else observed
                    rows[name]["vs_dram"] = metrics(logical, baseline)
                ttnn.deallocate(result)

        report = {
            "source_commit": __import__("subprocess").check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "source_root": str(ROOT),
            "checkpoint": str(checkpoint),
            "model": args.model_name,
            "mesh": [1, 1],
            "layer": layer,
            "grid": list(grid),
            "budget_bytes": budget,
            "input_shape": list(host_input.shape),
            "input_dtype": "bfloat16",
            "input_sha256": input_hash,
            "gate": {"pcc_min": 0.999, "nrmse_max": 0.05},
            "results": rows,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({
            "source_commit": report["source_commit"],
            "input_sha256": input_hash,
            "dram": rows["dram"],
            "width_sharded": rows["width_sharded"],
        }, indent=2), flush=True)
    finally:
        if mesh is not None:
            ttnn.close_mesh_device(mesh)
        lock.close()


if __name__ == "__main__":
    main()
