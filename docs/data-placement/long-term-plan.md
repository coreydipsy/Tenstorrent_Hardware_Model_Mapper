# Long-term plan: residency-aware auto-sharding

## Goal

Choose a complete execution plan for a model and workload: device mesh, tensor
sharding, compatible kernels, and where data lives or is staged within each chip.
The current implementation includes default joint mesh/TP/DP and local
activation ranking for a limited, admitted set of model/kernel combinations.
This document records the broader goal and the work required to make those
capabilities dependable across supported models and meshes. It is a roadmap,
not a claim that every stage is complete.

## Current checkpoint (2026-12-03)

- The joint selector ranks complete plans before device open when
  `MESH_DEVICE=AUTO`; `AUTO_SHARD_JOINT_SELECTION=0` restores the mesh-first
  path. A legal analytical DRAM plan remains available without local
  calibration.
- Activation residency is represented independently for residual, attention,
  and MLP. Some model/kernel paths also have core-sharded local layouts.
  Attention weights and KV cache retain their existing placement contracts;
  the broader goal here is local activation placement, not moving those large
  objects into L1.
- Local selection currently applies only inside its validated batch-1,
  DP-1, reference, traced, host-sampling scope. Local layouts for other model
  families and meshes are still being admitted. A missing allowlist entry is
  not proof of a physical capacity limit.
- Existing 2x2 attention comparisons cover Qwen2.5-1.5B and 7B. Qwen2.5-7B's
  direct-L1-QKV candidate was more than 5% slower than the measured best at
  two calibration prompt lengths despite ranking first; that is a known
  ranking issue, separate from whether the candidate can execute.
- A measured attention-Wo two-core candidate exceeded its current per-core L1
  budget on Qwen3-8B and Mistral-7B. Four- and eight-core variants passed in
  the tested 1x4 scope. Other missing placements remain untested until admitted.

The immediate work is to test omitted local candidates through a narrow
capability-admission path, record whether each is admitted or why it fails,
and only then expand the automatic allowlist. Keep strict numerical and trace
checks unchanged except for candidates already covered by an explicitly
approved experimental quality policy. The detailed sequence and artifacts are
in [the local-cost and eligibility validation plan](local-cost-model-validation-plan.md).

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

Use separate development and held-out workloads/models when measuring ranking
quality. Existing results are evidence for their frozen source versions, not
automatic validation of a changed execution path. Do not fit and validate on
the same measurements or mix sampling/precision policies in comparisons.

### 5. Extend the cost model

Use the existing Auto-Shard analytical methodology to estimate compute,
DRAM/L1 movement, layout conversions, communication, launches, and demonstrated
overlap. Measurements validate assumptions and expose missing terms; do not
require a model-specific benchmark profile before every candidate can enter
the search. Avoid double-counting costs already included in the cross-chip
baseline or fitted constants.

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

Success is a selector that exposes feasible choices, rejects truly unsupported
ones with actionable reasons, and executes the exact selected plan across the
documented model/mesh scope. When ranking quality is evaluated, the chosen plan
should remain within 5% of the measured fastest eligible plan; exact ordering
inside that band is not required. L1 does not need to outperform DRAM for the
capability to be useful. The goal is dependable choice and execution, not the
number of tensors moved into L1.
