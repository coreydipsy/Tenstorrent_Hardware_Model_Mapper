# Gemma repair validation

The two historical failure modes now have successful full-model hardware probes:

| Probe | Result | Mesh | TTFT | Decode per token | Attempts |
|---|---|---|---:|---:|---:|
| 16K prompt, 128 requested output tokens; supported full-prefill path | passed | 1x4 | 6659.53 ms | 93.00 ms | 1 |
| Memory-first, 128-token prompt/output; jointly feasible placements | passed | 2x2 | 159.16 ms | 107.15 ms | 1 |

Both retain all62 layers, the Gemma precision settings and sliding-window
attention. The 2x2 case selects attention i0/m1 and MLP i1/no-model-axis;
the old independently selected i1/no-model-axis pair overflowed DRAM.
These are diagnostic single observations, not three-run benchmark medians.

95 distinct selector/memory/recovery regression checks pass (the initial new
monotonicity test used unhashable Placement objects; corrected and its26-test
file passed). Six queue/parser/cache-retention tests pass. All42 host audits and
all six selector collection checks pass. Earlier unsuccessful checks are retained.

The full 126-run fresh comparison is queued in gemma-heuristics-20261110. It is
gated on the paired-memory diagnostic group also passing the16K and batch4 cases
on the final backend. See diagnostics/paired_memory_probe/status.json for the
current gate state and generated/status.json for the full sweep. A failed gate
does not start the sweep. The old paused Gemma DP/forced-mesh queues are unchanged.

Sources: generated/repair.patch, source_hashes.json and sources.tar.gz. Complete
diagnostic attempts and recovery evidence remain in diagnostics/. Only regenerable
tensor caches from completed probes have been removed, with cleanup receipts.

## Full-sweep admission

All four diagnostic invocations passed on their first attempt, including the final
backend 16K-prompt and batch4 checks. The full sweep began 2026-11-09T23:53:41Z.
Live progress is generated/status.json. Remaining completed diagnostic tensor
caches were removed with cleanup receipts; all measurements and logs retained.
