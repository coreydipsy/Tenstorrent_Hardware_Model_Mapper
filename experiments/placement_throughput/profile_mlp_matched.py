#!/usr/bin/env python3
"""Match 50/200 total MLPs while launching five/twenty ten-MLP traces."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import profile_mlp_packed as packed


def main():
    import ttnn

    execute = ttnn.execute_trace
    calls = {}

    def counted(mesh, trace, *args, **kwargs):
        calls[str(trace)] = calls.get(str(trace), 0) + 1
        return execute(mesh, trace, *args, **kwargs)

    # The unchanged harness divides elapsed time by count=50/200. Run count/10
    # traces, each with ten MLPs, so that divisor is now the true total MLP count.
    # Other loops (five timing blocks, three isolated-stage repetitions) are intact.
    packed.harness.range = lambda count: range({50: 5, 200: 20}.get(count, count))
    ttnn.execute_trace = counted
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    assert not output.exists()
    try:
        packed.main()
    finally:
        ttnn.execute_trace = execute
        del packed.harness.range
    data = json.loads(output.read_text())
    # Per candidate: one validation replay + 5*(1+5+20) timed replays.
    assert len(calls) == 4 and set(calls.values()) == {131}, calls
    data.update(
        matched_total_work=True,
        total_mlps_per_block={"1": 10, "50": 50, "200": 200},
        trace_replays_per_block={"1": 1, "50": 5, "200": 20},
        execute_trace_calls_by_id=calls,
        controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note="For keys 50/200 the recorded timings are already per MLP; do not divide by ten. Key 1 is a ten-MLP trace and is excluded from matched-work comparisons.",
    )
    output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
