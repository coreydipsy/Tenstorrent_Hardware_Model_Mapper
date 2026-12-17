#!/usr/bin/env python3
"""Ten unchanged MLP calls per trace, with one clone and output per MLP."""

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
    from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP

    original_forward = MLP.forward
    original_clone = ttnn.clone
    begin, end = ttnn.begin_trace_capture, ttnn.end_trace_capture
    capturing = False
    captured_source = None

    def prepared_clone(tensor, *args, **kwargs):
        nonlocal captured_source
        if capturing:
            captured_source = tensor
        return original_clone(tensor, *args, **kwargs)

    def begin_capture(*args, **kwargs):
        nonlocal capturing
        result = begin(*args, **kwargs)
        capturing = True
        return result

    def end_capture(*args, **kwargs):
        nonlocal capturing
        result = end(*args, **kwargs)
        capturing = False
        return result

    def packed(module, x, mode):
        if not capturing:
            return original_forward(module, x, mode)
        # The caller cloned the persistent uploaded input for the first invocation.
        # Every later invocation clones that same persistent source, matching run().
        assert captured_source is not None
        output = original_forward(module, x, mode)
        for _ in range(9):
            ttnn.deallocate(output)
            output = original_forward(
                module, original_clone(captured_source, memory_config=ttnn.DRAM_MEMORY_CONFIG), mode
            )
        return output

    assert "--profiled" not in sys.argv
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    assert not output.exists()
    harness.PAIRS = ((512, 2048), (512, 1024))
    model.CANDIDATES = (model.CANDIDATES[0], model.CANDIDATES[-1])
    MLP.forward = packed
    ttnn.clone = prepared_clone
    ttnn.begin_trace_capture = begin_capture
    ttnn.end_trace_capture = end_capture
    try:
        harness.main()
    finally:
        MLP.forward = original_forward
        ttnn.clone = original_clone
        ttnn.begin_trace_capture = begin
        ttnn.end_trace_capture = end
    data = json.loads(output.read_text())
    data.update(
        mlps_per_trace=10,
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note="trace_bursts timings are per ten-MLP trace; divide by ten for per-MLP latency. Isolated stages remain single MLP.",
    )
    output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
