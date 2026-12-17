#!/home/abhi/miniforge3/envs/metalium/bin/python
"""Capture real DRAM-baseline decode MLP inputs/outputs; not a timing run."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    if sys.argv[1:3] != ["-m", "pytest"]:
        raise ValueError("Only -m pytest is supported")
    import torch
    import ttnn
    from models.tt_transformers.tt.generator import Generator
    from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP

    output = Path(os.environ["MLP_CAPTURE_DIR"])
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(os.environ["HF_MODEL"])
    config = json.loads((checkpoint / "config.json").read_text())
    count = config["num_hidden_layers"]
    if count < 3:
        raise ValueError("Capture needs at least three decoder layers")
    layers, positions = (0, (count - 1) // 2, count - 1), (128, 143, 191)
    samples = {}
    context = {}
    forward, decode = MLP.forward, Generator.decode_forward
    signature = inspect.signature(decode)

    def decode_hook(self, *a, **kw):
        bound = signature.bind(self, *a, **kw)
        bound.arguments["enable_trace"] = False
        pos = bound.arguments["start_pos"].flatten().tolist()
        context.update(position=int(pos[0]), tokens=bound.arguments["tokens"].tolist())
        try:
            return decode(*bound.args, **bound.kwargs)
        finally:
            context.clear()

    def mlp_hook(self, x, mode):
        position = context.get("position")
        capture = getattr(mode, "value", mode) == "decode" and self.layer_num in layers and position in positions
        if capture:
            if self.residency.memory != "dram" or self.residency.mlp_layout != "interleaved":
                raise ValueError("Capture requires the DRAM-interleaved baseline")
            host_input = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float().clone()
        result = forward(self, x, mode)
        if capture:
            key = f"layer{self.layer_num}-pos{position}"
            samples[key] = dict(
                layer=self.layer_num,
                position=position,
                tokens=context["tokens"],
                input=host_input,
                output=ttnn.to_torch(ttnn.get_device_tensors(result)[0]).float().clone(),
                input_dtype=str(x.dtype),
                projection_dtype=str(self.ccl_dtype),
                product_dtype=str(self.activation_dtype),
            )
            torch.save(samples, output / "samples.pt")
            print("MLP_CAPTURE", key, flush=True)
        return result

    sys.argv = ["pytest", *sys.argv[3:]]
    try:
        with patch.object(Generator, "decode_forward", decode_hook), patch.object(MLP, "forward", mlp_hook):
            runpy.run_module("pytest", run_name="__main__")
    finally:
        expected = {f"layer{layer}-pos{pos}" for layer in layers for pos in positions}
        manifest = dict(
            status="complete" if set(samples) == expected else "incomplete",
            layers=layers,
            positions=positions,
            samples=sorted(samples),
            decode_trace=False,
            checkpoint=str(checkpoint),
            config_sha256=hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
            scope="real normalized MLP inputs and outputs from full-model DRAM baseline; not throughput",
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            samples_sha256=hashlib.sha256((output / "samples.pt").read_bytes()).hexdigest() if samples else None,
        )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if set(samples) != expected:
            raise RuntimeError(f"Missing captures: {expected - set(samples)}")


if __name__ == "__main__":
    main()
