# General-purpose joint Auto-Shard data-placement checklist

This checklist is the persistent execution plan for the capability and
evaluation goal. `pass` means measured evidence exists; `partial` means the
scope is narrower than the acceptance criterion; `blocked` is reserved for a
reproducible infrastructure or resource blocker.

## Capability coverage

| Task | Status | Acceptance evidence / next action |
|---|---|---|
| Gemma 3 27B 2x2, eight interleaved residency combinations | pass (capability) | `results/gemma3-2x2-residency-matrix-20261206.md`; repeat timing sweep in progress |
| Gemma 3 27B 1x4, eight combinations | partial | Existing sweep covers the registered candidate matrix; reconcile eight role combinations with the paper-matched pair and document missing layouts |
| Llama 3.1 8B, Llama 3.2 1B, Qwen2.5-7B, Phi-3.5-mini | partial | Existing matrix has decode capability cells; repeat eight-role checks and verify shape-driven grid/program observations per mesh |
| Shape-driven residual, MLP, and attention grids | pass (host/runtime path) | Retain all legal grids/program tuples; add hardware evidence for each paper-model mesh cell |
| Core-sharded layouts beyond interleaved | partial | Validate residual first, then MLP/attention, preserving alternatives for ranking |
| Direct-L1 QKV | partial / experimental | Width-sharded path executes on selected cells; independent reference and remaining meshes are required before promotion |
| Prefill and batch >1 | untested | Add workload-specific lifetime/capacity validation; do not infer from decode |
| DP and alternate weight placements | untested / scoped | Calibrate each mesh + TP/DP + weight identity; do not extrapolate topology profiles |

## Numerical validation

| Task | Status | Next action |
|---|---|---|
| Streaming teacher-forced NLL | pass (host instrumentation) | Run paired DRAM/L1 sequences on each prioritized family |
| Independent higher-precision reference | partial | Produce CPU/FP32 reference logits/NLL for multiple held-out sequences and compare both DRAM and L1 |
| Earliest divergent operation | untested | Add layer/operation checkpoints for substantial discrepancies |
| Quality-tolerant experimental admission | pass (policy) | Keep explicit opt-in and preserve strict metrics; document evidence per candidate |

## Cost model and ranking

| Task | Status | Next action |
|---|---|---|
| Analytical local traffic/capacity terms | partial | Extend terms with active-core count, tile padding, block/subblock geometry, and conversion/workspace costs |
| Candidate-level ranking | partial | Keep all feasible tuples and compare predicted versus repeated measured latency |
| Joint mesh/TP-DP/local plan freezing | pass (architecture) | Validate exact selected plan is executed across additional meshes/weight pairs |
| Repeated timing and regret | partial | Gemma 2x2 completed 24/24 runs with all eight candidates measured three times; all candidates were within 2.88% of the measured winner. Llama 3.1 1x1 completed 21/21 admitted-candidate runs with 0.43% selector regret, Llama 3.1 1x4 completed 18/18 strict-admitted runs with 0.29%, Phi-3.5-mini 1x1 completed 24/24 with 0.29%, Phi-3.5-mini 1x4 completed 24/24 with 0.75%, Llama 3.2 1x1 completed 24/24 with 1.27%, Llama 3.2 1x4 completed 24/24 with 0.85%, Qwen2.5-7B 1x1 completed 12/12 strict-admitted runs with 0.40%, Qwen2.5-7B 1x4 completed 24/24 with 0.00%, and Qwen2.5-7B 2x2 completed 24/24 with 3.02%. Repeat the same evidence for the remaining paper-model meshes and untested candidates. |
| End-to-end report | pending | Generate after repeated runs and numerical-reference studies are complete |

## Reliability

- Run bounded topology/health checks before and after every multi-chip study.
- Serialize hardware through `/tmp/tt-metal-hardware-experiments.lock` and record
  retry logs without classifying heartbeat faults as placement failures.
- Preserve source identity, target plans, predictions, logs, and health evidence
  for every run.
- Commit and push each validated milestone; never overwrite unrelated files or
  the pre-existing `TT_Workshop (5).pdf`.
