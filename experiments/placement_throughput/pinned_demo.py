#!/usr/bin/env python3
"""Run the ordinary demo with a fixed physical-device order.

This wrapper changes only device opening. It does not instrument timing or
change the model, so default, sequential, and joint demos use the same path.
"""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def pin_mesh_open(runtime, device_ids):
    original = runtime.open_mesh_device
    device_ids = list(device_ids)

    def pinned(*args, **kwargs):
        requested = kwargs.get("physical_device_ids")
        if requested is not None and list(requested) != device_ids:
            raise ValueError(f"Demo requested device order {requested}, expected {device_ids}")
        return original(*args, **dict(kwargs, physical_device_ids=device_ids))

    runtime.open_mesh_device = pinned
    return original


def main():
    import pytest
    import ttnn

    device_ids = json.loads(os.environ["PINNED_DEVICE_IDS"])
    if not isinstance(device_ids, list) or len(device_ids) != 4 or sorted(device_ids) != [0, 1, 2, 3]:
        raise ValueError("Expected one permutation of the four calibrated physical devices")
    original = pin_mesh_open(ttnn, device_ids)
    try:
        code = pytest.main(sys.argv[1:])
    finally:
        ttnn.open_mesh_device = original
    raise SystemExit(int(code))


if __name__ == "__main__":
    main()
