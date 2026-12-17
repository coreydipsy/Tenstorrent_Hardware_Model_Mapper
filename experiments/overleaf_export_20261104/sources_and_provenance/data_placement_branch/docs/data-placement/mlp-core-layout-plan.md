# Plan: executable core-sharded decode MLP choices

## Purpose and fit with auto-shard

Auto-shard chooses a mesh and splits model/intermediate dimensions across chips.
Its next placement dimension is a supported local execution plan for each chip's
resulting tensors. This milestone adds a manually forced, shape-validated MLP
candidate to that future search space. It does not change ranking or claim a
speedup. Existing residual local-layout work remains intact and uncommitted.

## Supported candidate and interface

Add frozen policy fields `mlp_layout="interleaved"`, `mlp_core_grid=None` and
`mlp_l1_tensor_budget_bytes=262144`. Environment equivalents:
`AUTO_SHARD_MLP_LAYOUT`, `AUTO_SHARD_MLP_CORE_GRID=XxY`, and
`AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES`. Only `interleaved` and `width_sharded`
are supported for MLP compute initially. Core sharding requires MLP memory L1
and an explicit grid. Reject unknown values, malformed grids, DRAM+sharded,
conflicting legacy MLP_FF13_CORES/MLP_FF2_CORES overrides, or geometry the kernels
cannot execute. Explicit policies ignore environment inputs as before.

Decode only. Prefill, attention, KV, weights, cost models, stock execution and
existing default behavior retain their contracts. Both reference and optimized
MLP support the candidate. No C++ kernel changes are planned.

## Shape-aware plan

Build a small immutable plan from actual per-device padded input/weight shapes,
selected grid and dtypes. Require identical local shapes, tile alignment, matching
contractions, and widths divisible by grid core count in full tiles. Validate
physical grid bounds. Decode flattened padded height is initially exactly 32;
reject larger decode matrices explicitly rather than selecting another kernel.

Produce explicit width-sharded configs and matching 1D multicast matmul program
configs for each projection. Reuse the supported TTNN 1D matmul route, with
fuse_batch=True, mcast_in0=True, per_core_M=1 and in0_block_w=1 to divide local
K shards. Use a single grid throughout the local chain; no auto-shrinking grid.
The pure geometry/budget planner is separately testable and reusable by a future
selector; it does not inspect benchmark files.

## Execution and layout boundaries

Reference path:

1. Convert prepared interleaved input to width-sharded L1.
2. Gate/up linears produce width-sharded L1; their elementwise activation/product
   consumes matching shards and produces width-sharded L1.
3. Down projection consumes the sharded product and produces sharded output.
4. Preserve sharded tensors over size-one/no-op mesh reductions. For an active
   mesh collective, explicitly stage to existing L1 interleaved CCL input/output,
   then derive/apply the post-collective local layout (reduce-scatter changes width).
5. Return interleaved MLP-role memory to preserve the existing module/decoder
   handoff contract. Decoder residual additions independently select local layout.

Optimized path uses the same plan/execution helper with the existing packed
fused gate/up weights. The fused projection produces real width-sharded output.
Explicitly stage that tensor interleaved for its two slices, then width-shard
both halves on the same grid before activation/product/down projection. This
avoids assuming fused half-slices preserve shard geometry. The down path is the
same as reference. Existing fused reduce-scatter prefill path remains untouched.
Deallocate owned intermediates after their last use; do not free borrowed aliases.

## Capacity check and honest limits

Before MLP tensor conversion/compute, estimate a conservative per-core live-tensor
peak using padded tile sizes (BF16=2048, BFP8=1088, BFP4=576 bytes per 32x32 tile).
Include simultaneous gate/up/product, input/down output, fused full+interleaved
split copies/halves and staging copies. Use a pessimistic stage/lifetime envelope;
retain its breakdown in the plan for review. Compare against the explicit tensor
budget. Additionally reserve 1 MiB per core for kernel/code/other working memory
and reject when tensor envelope + reserve exceeds runtime worker-L1 unreserved
capacity. This is a conservative scoped guard, not a complete allocator model:
other live model buffers, fragmentation and kernel-specific working sets may
still cause allocation failure, which must remain visible with no fallback.
Do not present the reserve as a measured or exact kernel-CB requirement.

## Files and tests

- `act_layout.py`: frozen fields, parsing/validation/logging and compatibility.
- New `mlp_local_layout.py`: pure plan/byte envelope, runtime configs, sharded
  execution and explicit collective/slicing boundaries for both modules.
- Both MLP modules: opt-in decode dispatch; legacy path preserved.
- CPU tests: policy precedence/invalid cases, local geometry and contraction
  validation, budget rejection, defaults/prefill, both module dispatches,
  sharded matmul/product configurations, active/no-op collective boundaries,
  fused splitting, and composition with residual layout.
- Synthetic decoder harness: MLP layout/grid/budget flags; actual per-operation
  shard configs, norms/module return contracts and plan breakdown recorded.
  Preserve preceding harness snapshot and evidence.
- Usage, file guide and verification/results documentation.

## Completion gates

1. Verification agent approves both technical feasibility and alignment with
   auto-shard's future legal-candidate search before implementation.
2. Existing and new CPU checks pass; invalid forced candidates fail clearly.
3. Actual hardware: both decoder backends, matched L1 interleaved baseline,
   selected core-sharded MLP with interleaved and core-sharded residuals; 36 eager
   changing-input steps + 36 trace replays per case across a KV page boundary.
   Inspect actual linear/product configs, CPU output/KV agreement and baseline
   differences. Add a second legal grid/shape if needed to check plan generality.
4. Preserve every failed hardware attempt and setup issue; no device resets or
   silent substitution. Record source/runtime identities and plan estimates.
5. Agent reviews completed implementation and evidence. Scope hardware claims
   to tested single-chip cases; multi-chip staging gets CPU control-flow proof
   until separately validated on hardware. Leave manual selection and stock/
   automatic ranking behavior unchanged.

## Review and numerical validation refinement

The agent approved the plan and its alignment with future local candidate search.
Source review caught an input-lifetime undercount; implementation releases the
owned interleaved input after conversion and the sharded input after projections,
before reductions/slicing. A large-input/narrow-hidden regression test covers it.
The agent approved that fix and independently passed 41 CPU tests.

A first 36-step reference hardware run passed independent CPU/KV and exact trace
checks but failed the inherited memory-only elementwise baseline tolerance (31 of
2048 elements on its first comparison, max difference0.140625). Different matmul
programs change reduction/quantization order. The failed run/harness is preserved.
Agent review approved a separate, explicitly requested compute comparison before
fresh runs: baseline PCC>=0.999 and NRMSE<=0.05, where NRMSE is
RMS(candidate-baseline)/RMS(baseline). Additionally require candidate CPU NRMSE
minus baseline CPU NRMSE<=0.01. Require exactly matching independent CPU vectors,
backend, profile and sequence history. Record every metric and maximum difference.
Memory-only comparison keeps its existing elementwise tolerance. Matched BF16/
HIFI4 checks on both backends retain that stricter elementwise gate. Numerical
agreement for changed compute is approximate; trace agreement remains exact.

Explicit Python policies ignore legacy core environment variables. Environment-
resolved MLP sharding rejects legacy MLP_FF13_CORES/MLP_FF2_CORES conflicts.

## Completion evidence

Implemented both auto-shard MLP dispatches and the pure/local execution planner.
CPU suite41passes. Main hardware matrix12successfulcases304eager/304exacttrace:
both backends on8x1/8x2, residual composition, and matched BF16 strict checks.
The BF16 optimized8x1 case requires an explicit524288-byte tensor budget; its
rejected default-budget attempt is preserved. See the
[full report](../../experiments/activation_residency/MLP_LOCAL_LAYOUT_RESULTS.md)
for numerical differences, fixed acceptance gates, all failures and tested scope.

Final independent review approved the implementation and hardware evidence,
including exact trace agreement, approximate compute-baseline agreement, preserved
failed attempts and the limits of the capacity guard. The reviewer explicitly
confirmed alignment with auto-shard's future supported-candidate search.
