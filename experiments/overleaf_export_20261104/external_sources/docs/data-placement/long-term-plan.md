# Long-term plan: residency-aware auto-sharding

## Goal

Choose a complete execution plan for a model and workload: device mesh, tensor
sharding, compatible kernels, and where data lives or is staged within each chip.
The first milestone is [manual activation selection](short-term-plan.md).
Later stages are a roadmap, not implementation commitments in the current change.

## Stages

### 1. Establish executable activation choices

Make manual DRAM/L1 decode activation selection reliable, observable and tested.
Measure both choices with identical model, mesh, sharding, precision and sampling.
Establish correctness and trace behavior before drawing performance conclusions.

### 2. Expand patterns using measurements

Investigate separate residual, attention and MLP activation policies. Add a
pattern only with a defined entry/exit contract and supported execution kernels.
Study prefill separately: its larger activations may require chunking or staging.

Investigate projection weights and KV-cache residency separately. Full objects
may exceed L1 capacity; useful alternatives can involve tiles, selected layers,
cache portions or bounded windows staged from DRAM. Streaming/prefetch may require
new schedules or kernels. Do not treat these as simple global memory switches.

Deliverable: a small, explicit inventory of executable patterns with correctness
coverage and clear unsupported cases. Keep the reference implementation usable.

### 3. Model feasibility and tensor lifetimes

Track padded local tensor shapes, dtype, interleaved/core-sharded layout, per-core
allocation, simultaneous tensor lifetimes, kernel circular buffers, collective
buffers, alignment and trace-persistent allocations. Include reserved memory and
fragmentation/headroom where relevant. Capacity is not total tensor bytes divided
by chip count. Validate estimates against runtime allocation observations.

Express kernel-specific constraints and transfer/conversion requirements. Reject
infeasible candidates before execution where possible. Conservative checks do not
replace runtime error reporting; never silently change an explicitly forced plan.

### 4. Build reproducible evidence

Benchmark execution patterns across model sizes, prompt/generation lengths,
batches, mesh shapes and supported hardware. Separate prefill, decode, transfers
and setup/compilation. Record actual residency, memory peaks, source/runtime
versions, selected kernels and failures. Preserve raw attempts and use independent
process repetitions where appropriate.

Use separate calibration and held-out validation workloads/models. Existing
historical results are evidence for their frozen source versions, not automatic
validation of a new residency implementation. Do not fit and validate on the same
measurements or mix sampling/precision policies in comparisons.

### 5. Extend the cost model

Only after patterns execute and measurements exist, estimate compute time,
DRAM/L1 movement, layout conversions, communication, launches and any demonstrated
overlap. Avoid double-counting costs already included in fitted constants.

Rank only feasible patterns for the actual workload and optimize a clearly named
objective, such as decode throughput or prefill-plus-decode latency. Retain manual
forcing, explain selected plans, and report prediction error and measured regret
on held-out cases. Revisit calibration per hardware/backend version as necessary.

### 6. Select sharding and residency together

Mesh and sharding change local shapes and memory demand; kernel choices change
legal layouts and transfer requirements. Search these dimensions jointly or use a
bounded staged search with explicit pruning. Keep policy/plan identities in any
placement/program caches whose contents depend on them. Preserve reproducibility
and avoid runtime lookups of benchmark winners.

### 7. Broaden support and keep it dependable

Extend to more models, longer contexts, batches, DP replicas, hardware generations
and backend paths only with compatibility and correctness evidence. Maintain CPU
selection tests and hardware checks for numerical quality, actual memory usage,
trace replay, failures and performance regressions. Record unsupported patterns
and provide an explicit, documented automatic fallback policy if one is added.
Manual forcing should continue to expose failures.

## Decisions to revisit

- Which residency patterns show enough benefit to justify their complexity?
- What telemetry can measure per-core peaks and persistent allocations reliably?
- Which objects need staging kernels rather than new allocation settings?
- What objective, prediction uncertainty and search budget should guide selection?
- How should plans be serialized, logged and versioned for reproducible experiments?

Success is a selector that chooses feasible, correct plans with measured benefit
across held-out workloads. It is not the number of tensors moved into L1.
