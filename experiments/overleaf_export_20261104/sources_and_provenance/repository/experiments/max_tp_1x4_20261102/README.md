# Max-TP rerun: prefer 1x4 over 2x2

The max-TP objective now ranks feasible meshes by `(-TP chips, shape != (1,4),
communication seconds, replicas, shape)`. It selects 1x4 ahead of 2x2 when both
are feasible, while retaining 2x2 as a fallback. Larger TP meshes still win.
Legality, memory feasibility, placement communication cost, and the analytical
and memory-first policies are unchanged.

105 fresh max-TP invocations: four models (Llama 3.1 8B, Qwen 2.5 7B, Phi 3.5
mini, Llama 3.2 1B) × seven cases × three repeats with forced host sampling,
plus the 21 Qwen default-sampling max-TP cases from the later heuristic suite.
The seven cases are 128/128, 128/512, 2048/128, 8192/128, 16384/128,
16384/32 prompt/decode tokens at batch 1, and 2048/128 at batch 4.

Manifests and byte-identical prompts are copied from the completed suites.
Full models, precision, trace, fixed generation, DP disabled, and sampling
settings are retained. The isolated `/tmp/tt-metal-max-tp-1x4` checkout copies
the proven `/tmp/tt-metal-max-tp` backend with only the reviewed ranking and
regression-test changes. Earlier results and source checkouts remain intact.
AUTO and memory-first are not rerun; previous max-TP results are stored separately
in `generated/previous_results.json` for a matched before/after comparison.

## Checks and recovery

Before launch: model/sampling pytest collection, hardware-forbidden actual host
preparation for all 35 configurations, exact prompt lengths, DP=1, and 1x4 mesh
selection. Freeze sources, inputs, audit results, and runner helpers; validate
hashes before launch, after acquiring the hardware lock, and before each case.

The queue waits for completed predecessor suites, the shared hardware lock, and
idle device files. It releases the lock and waits if an unrelated device owner
is present. No reset occurs while waiting. Initial and failure recovery use the
existing idle-guarded UMD/Luwen helper with bounded resets. Each case gets fresh
Ethernet heartbeat checks, a fresh tensor cache, 30-minute process/pytest limits,
and at most three attempts. Final failed attempts also get cleanup. Setup errors,
failed/refused recovery, or two consecutively exhausted cases halt the queue.

Acceptance requires a passing pytest case and zero exit, exact workload markers,
one timing summary, the audited mesh, finite positive timings, correct aggregate
throughput, and healthy Ethernet. Raw attempts, reset logs, journals, canonical
CSV, live status, and comparisons are retained under this directory. Ratios
require three successful repetitions and keep host/default sampling separate.

## Commands

From `/home/abhi/tt-metal`, using `/home/abhi/miniforge3/envs/metalium/bin/python`:

```bash
python experiments/max_tp_1x4_20261102/run.py --dry-run
python experiments/max_tp_1x4_20261102/run.py --queue
# After diagnosing a halted run; preserves successes and attempt history:
python experiments/max_tp_1x4_20261102/run.py --queue --retry-failed
cat experiments/max_tp_1x4_20261102/generated/status.json
tmux capture-pane -p -t max-tp-1x4-20261102 -S -40
```

Session: `max-tp-1x4-20261102`. Controller output: `generated/queue.log`.
See [comparison](COMPARISON.md), [live status](generated/status.json), and
[shared operating procedures](../TEST_RUN_TRACKING.md).
