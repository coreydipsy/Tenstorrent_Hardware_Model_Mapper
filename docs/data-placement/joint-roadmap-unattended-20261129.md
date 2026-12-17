# Unattended joint-search follow-up

The read-only verification agent approved the staged plan with strict gates:
keep the active Qwen core-MLP calibration source frozen; require a validated,
matching profile before using a local correction; observe the complete joint
plan and actual decoder placements; stop on baseline/device failures.

`experiments/placement_throughput/joint_roadmap_queue.py` waits for the active
`core-mlp-cross-model-20261129-v2` queue to finish. It checks the upstream
source and measurement hashes and then, for each promoted Qwen2.5-7B/1.5B
profile, runs:

1. An untimed 1×4 joint smoke. `joint_plan_observe.py` records the selected
   mesh, DP, weight placements and local policy plus observed decode outputs
   and per-layer placements. A DRAM analytical winner is valid; the report
   makes that explicit. The wrapper pins the calibrated physical device order
   before the mesh opens; runtime identity remains strict.
2. Separate, uninstrumented default Auto-Shard, sequential local selection,
   and joint selection demos on the same 256/768/1536-token prompt fixtures,
   with 128 decode iterations, host sampling, trace, and two repetitions.
   These measurements are exploratory comparison data, not calibration input
   or a replacement for the frozen held-out gate.
   All three modes use `pinned_demo.py` to open the same physical chips in the
   same order without adding timing instrumentation.
3. Manual baseline and attention-placement admission for installed Qwen3-8B
   and Mistral-7B-Instruct-v0.3 checkpoints, using the existing capability
   harness. This neither fits profiles nor enables those families in the
   automatic selector. A baseline or device failure stops the queue.

Before the cross-family checks, it also runs a single Qwen2.5-1.5B DRAM
baseline smoke on the supported 1×2 line as an alternate topology. Passing
that smoke would permit a later, separate 1×2 calibration; it is not itself
a validated local profile or a joint cross-mesh comparison.

Each direct demo holds the shared hardware lock across the process. The
capability harness locks its own hardware workers. Results have a frozen
`plan.json`, per-stage `status.json`, logs, comparison rows and an observation
JSON under `experiments/placement_throughput/generated/joint-roadmap-20261129-v5/`.
Direct demo runs archive and retry a recognized Ethernet heartbeat failure at
most three times; other hardware failures stop immediately.

The 2×2 DRAM baseline fabric-routing failure and Qwen2.5-14B four-chip load
OOM are recorded as blocked gates. DP>1 local corrections are also blocked by
the current batch-1/DP-1 admission scope. No unattended job silently weakens
these constraints or launches a full calibration past them. After this queue,
the next code task is to resolve a second topology baseline (or choose a
different working topology), then separately validate DP and new-family local
execution before extending `joint_selection._local_scope`.

## Resumed run

The upstream v2 study promoted the Qwen2.5-7B 1×4 core-MLP profile. Its
Qwen2.5-1.5B two-core/block-1 MLP candidate ran but failed the unchanged
strict PCC gate at a KV-cache observation (PCC 0.998823, NRMSE 0.048699);
that model's new shard was not fitted or promoted. The follow-up treats its
missing profile as a blocked model-specific stage.
An offline comparison of the saved eager snapshots found differences already
at the first decoder block's hidden output (PCC 0.999867, NRMSE 0.016290).
The error accumulates across layers and tokens; this is a real numerical
execution difference, not another geometry rejection. The separate MLP
kernel/precision investigation remains future work and does not change this
queue's admission decision.

The first follow-up attempt stopped before hardware because the observation
wrapper did not add the repository root to Python's import path. The next
attempt exposed a real exact-profile mismatch: the ordinary demo opened the
same four devices in order `[1,2,3,0]` while the validated study used
`[0,1,2,3]`. The v4 wrapper pins the recorded order for observed smoke and
all three uninstrumented comparison modes. No identity field was weakened.
The v4 joint smoke selected the Qwen7 profile's interleaved MLP-L1 policy and
observed matching attention/MLP placements on all 28 layers. Its comparison
completed all 18 matched demo runs. A Qwen2.5-1.5B DRAM baseline also passed
on the 1×2 line. The Qwen3 capability run then exhausted filesystem space
while writing a converted tensor cache. The v5 controller reuses the completed
comparison and baseline logs, checks disk headroom, and starts Qwen3 capability
admission in a fresh directory. The failed v4 study remains archived.

Storage cleanup removed 48 regenerable `tensor-cache` directories under the
generated studies, totaling 200.6 GiB. Checkpoints, results, profiles,
correctness artifacts, and logs were retained. The path and byte-count list is
`experiments/placement_throughput/generated/cache-cleanup-20261129.json`.

## Completed follow-up and next capability queue

The v5 controller completed with its planned blockers intact. Qwen3-8B and
Mistral-7B-Instruct-v0.3 both passed manual DRAM and interleaved-attention-L1
admission, exact trace checks, and baseline generation. Their median TPOTs
were 32.442/32.621 ms (DRAM/L1) and 25.560/25.545 ms, respectively. These
manual results did not create validated profiles or automatic selection for
either family. The 1×2 Qwen2.5-1.5B DRAM smoke passed at 15.31 ms TPOT.

The next serial capability queue is in
`experiments/placement_throughput/generated/joint-family-attention-shards-20261129-v1/`.
It checks core-sharded attention on Qwen3-8B, then Mistral-7B, with the
existing strict numerical and exact trace gates. The queue stops on a failed
baseline or run. It does not fit or promote profiles. This isolates the
new-family local execution gate before any cost-model expansion.
