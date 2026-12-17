"""Read standard single-file or indexed HF safetensors checkpoint metadata."""

import json
from pathlib import Path


def weight_files(checkpoint):
    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping or any(not isinstance(v, str) for v in mapping.values()):
            raise ValueError("Invalid checkpoint weight_map")
        names = sorted(set(mapping.values()))
    else:
        names = ["model.safetensors"]
    for name in names:
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)
    return names


def weight_map(checkpoint):
    checkpoint = Path(checkpoint)
    names = weight_files(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    from safetensors import safe_open

    with safe_open(str(checkpoint / names[0]), framework="pt", device="cpu") as tensors:
        return {name: names[0] for name in tensors.keys()}
