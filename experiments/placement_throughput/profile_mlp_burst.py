#!/usr/bin/env python3
"""Native 50-replay burst diagnostic using the unchanged stage harness and MLP."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import profile_mlp_stages as harness
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model


def main():
    import ttnn

    execute = ttnn.execute_trace

    def burst(mesh, trace, *args, **kwargs):
        if kwargs.get("blocking") is not True:
            return execute(mesh, trace, *args, **kwargs)
        options = dict(kwargs, blocking=False)
        for _ in range(50):
            execute(mesh, trace, *args, **options)
        ttnn.synchronize_device(mesh)

    assert "--profiled" in sys.argv
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    assert not output.exists()
    harness.PAIRS = ((512, 2048), (512, 1024))
    model.CANDIDATES = (model.CANDIDATES[0], model.CANDIDATES[-1])
    ttnn.execute_trace = burst
    try:
        harness.main()
    finally:
        ttnn.execute_trace = execute
    data = json.loads(output.read_text())
    data.update(
        trace_replays_per_sample=50,
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note="Each profiled_traces wall_ms is the complete 50-replay burst, not one replay. Isolated eager stages are unchanged.",
    )
    output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
