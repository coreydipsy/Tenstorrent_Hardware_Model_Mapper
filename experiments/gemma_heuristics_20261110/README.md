# Gemma-3-27B heuristic repair and evaluation

Model: google/gemma-3-27b-it, the same 62-layer checkpoint used in the October
Gemma experiments. Fresh within-Gemma comparison: seven unchanged workloads,
six selectors (Auto-Shard, memory-first, max-TP 2x2, max-TP 1x4, workload-size,
model-weighted workload), three repetitions each: 126 fresh runs, host sampling.
Original Gemma prompt bytes, generation lengths, page capacities, full layers,
trace and performance precision are retained. Earlier failures are not overwritten.

## Root causes and shared repairs

1. The old memory check reserved the minimum possible MLP footprint, while the
   heuristic independently selected a larger MLP placement. Gemma short/2x2
   exhausted DRAM loading w2 around layer56. Both Auto-Shard and all heuristics
   now select an attention/MLP pair subject to one combined memory budget, at
   Gemma's actual precision. Account for embedding and output-head storage too.
   This is feasibility, not a new performance calibration. Other models retain
   their old selection path.
2. Chunked prefill explicitly rejects sliding-window SDPA. A diagnostic tests
   MAX_PREFILL_CHUNK_SIZE=16 so all seven tested workloads use the supported
   full-prefill sliding-window path. Sliding attention remains enabled. Every
   selector receives the same setting; no prompt, layer or KV capacity reduction.
3. Preserve the Gemma ModelArgs subclass during host chunk-limit resolution,
   as in the earlier Gemma-specific preparation fix.

Diagnostics run independently before admission of the full suite, using shared
hardware ownership and the established reset/retry policy. Their results are not
benchmark repetitions. Diagnostic manifests, source hashes, raw logs, heartbeat,
reset records and outcomes are in diagnostics/. Full suite code is isolated in
/tmp/tt-metal-gemma-heuristics; changes relative to the frozen model-workload
backend are retained in generated/repair.patch and sources.tar.gz.

## Guarded execution and acceptance

Shared /tmp/tt-metal-hardware-experiments.lock, idle-device check before reset,
UMD reset with guarded Luwen fallback, fresh Ethernet heartbeat and tensor cache
per attempt, 30-minute process/pytest timeouts, at most three attempts. Reset
also after a final failed attempt. Setup/recovery failures or two consecutive
exhausted runs stop the queue. Successful IDs and all raw attempts survive resume.
The full suite requires successful diagnostics and frozen host-audited sources.

Acceptance: one passing pytest, exact workload markers, audited mesh, positive
finite metrics, batch-consistent throughput, no failed heartbeat. Each figure
cell requires three successful repeats. All Auto-Shard baselines are fresh on
the same repaired backend. Timed cost = B*TTFT + (D-1)*decode latency.
Synthetic prompts establish workload/timing behavior, not generation accuracy.

Fresh tensor caches are removed after each resolved hardware case to bound disk
usage; filenames/sizes are retained in generated/cache_cleanup.jsonl. Measurements,
raw attempts, reset/heartbeat logs, prompts and source snapshots remain intact.
The initial waiting-queue snapshot predating this retention change is preserved
in generated/prequeue_v1; no benchmark measurements were made with that snapshot.

Progress: generated/status.json and queue.log. Canonical results: results.csv;
append-only journals: results.jsonl and attempts.jsonl; raw evidence: logs/.
Protocol checks: generated/regression.log, joint_memory_regression.log,
host_audit.json, collection logs, source_hashes.json and repair.patch.

Use /home/abhi/miniforge3/envs/metalium/bin/python:

```bash
python experiments/gemma_heuristics_20261110/run.py --dry-run
python experiments/gemma_heuristics_20261110/run.py --queue
# Only after diagnosis; retains successful IDs and all prior attempts:
python experiments/gemma_heuristics_20261110/run.py --queue --retry-failed
```

This task does not resume the old paused Gemma DP or forced-mesh sweeps.
