# Data-placement capability failure analysis

This document records the investigation performed after the first cross-model
capability sweep. It is intentionally an analysis document: it does not relax
admission thresholds, add selector eligibility, tune cost coefficients, or
rewrite kernels.

## Scope and evidence

The source of truth is the per-cell `admission.json` produced by the 67-candidate
matrix studies, together with the local geometry planners in
`models/tt_transformers/tt/auto_shard/{attention_local_layout,mlp_local_layout}.py`.
Each completed executable cell classified every candidate as an execution pass,
runtime rejection, or software-feasibility exclusion. DRAM-relative PCC/NRMSE
and eager/trace status are separate fields.

Across the four non-Gemma paper models and three meshes, the candidates that
executed in every cell were the DRAM baseline, the interleaved residency
combinations, the validated `attention_qkv_dram` path, and W8 weight-sharded
variants. This is evidence that basic residency selection generalizes. It does
not imply that every specialized local layout is currently implemented.

## Failure taxonomy

### 1. Model/mesh DRAM capacity

Gemma 3 27B has text dimensions hidden=5,376, intermediate=21,504, 62 layers,
32 attention heads, 16 KV heads, and 128-dimensional heads. Its checkpoint
contains 54,864,813,280 bytes of BF16 weights (about 51.1 GiB on disk).

The 1x1 baseline failed before candidate admission: the sharding planner
reported that MLP weights alone require 14.60 GiB against 11.40 GiB of usable
DRAM. The 2x2 probe succeeded, but the baseline failed during allocation with
only 485,376 bytes free in a bank while allocating a 61,415,424-byte buffer.
The 1x4 baseline and candidates ran successfully because the model-axis split
reduces the per-device weight footprint. These two failures are hardware/model
capacity under the selected topology, not L1 feasibility-model errors.

Potential general solutions are quantized weights, a different TP/DP placement,
or a topology with a smaller per-device replica. Data-placement policy alone
cannot make an over-capacity baseline executable.

### 2. MLP core-shard geometry and L1 envelope

`plan_mlp()` requires padded local height 32, whole-tile divisibility of input,
hidden, and output widths by `prod(core_grid)*32`, and divisibility of the
post-reduce-scatter output by the row-reduction factor. It then estimates live
stages for input conversion, gate/up, product, down, output staging, optional
fused split staging, and collective staging.

The reported exclusions have several meanings:

* `MLP geometry or tensor envelope`: the local shape cannot use that grid or the
  planner's live-stage estimate exceeds the configured budget.
* `Post-reduce-scatter MLP width cannot use requested core grid`: the output
  width cannot be evenly distributed after the mesh collective.
* `MLP tensor envelope plus workspace reserve exceeds unreserved L1`: the
  planner peak fits its logical budget but not measured TTNN unreserved worker
  L1 after the fixed 1 MiB reserve.
* Qwen 7B 2x2 reports a 696,320-byte local envelope against a 524,288-byte
  configured budget. This is a planner estimate, not an allocator failure.

The fixed candidate grids (2/4/8) and block widths (b1/b2) are therefore not a
complete search of legal layouts. A general solution should enumerate grid
factors of the actual local tensor widths, derive block widths from the number
of local tiles, and model row-reduction separately. It must still reserve
space for actual collective and kernel buffers. The right next experiment is a
host-side shape enumerator that produces all mathematically legal grids and
program block tuples; no hardware admission policy should change until those
tuples are tested.

### 3. W2/W4 weight-sharding and circular-buffer overlap

Many W2/W4 candidates reach TTNN program compilation and fail the allocator's
static check: a LayerNorm/RMSNorm program's circular buffers overlap an L1
activation or weight buffer. This is a kernel/program resource conflict. It is
not a fabric failure and not proof that the tensor placement is physically
impossible.

The exact operation is the normalization program launched while the selected
weight-shard and local-activation buffers are live. A general solution requires
resource-aware program configuration: smaller circular-buffer tile depth,
different norm program settings, or explicit lifetime/reuse of temporary L1
buffers. The feasibility model should eventually account for these measured
program requirements rather than treating the current overlap as a generic
candidate property. No candidate should be admitted until a changed program
configuration passes hardware execution and trace checks.

### 4. Width-sharded attention and Wo variants

`plan_attention()` checks head grouping, tile-aligned head dimension, local
height 32, whole-tile projection widths, contraction block divisibility, and a
live envelope containing QKV, BF16 head staging, output projection, and output
staging. The current width-sharded `l1w2` candidates exceed the 262,144-byte
per-core logical attention budget on many model/mesh shapes. Wo variants also
show genuine tile-divisibility failures for particular local widths.

These are not interchangeable failures. Envelope failures may be solvable by
smaller contraction blocks, streaming, or buffer reuse; tile-divisibility
failures require a different legal grid/block tuple. Increasing the budget
without measuring the actual worker-L1 allocation would be unsafe. A general
solution is shape-driven tile/block enumeration followed by a runtime resource
check, not model-name special cases.

### 5. Direct-L1 QKV

The earlier successful Qwen path was named `attention_l1_qkv_dram`: it places
the attention activation/output in L1 but keeps QKV projection on the existing
DRAM-oriented path. It therefore does not, by itself, demonstrate direct
QKV-in-L1.

The direct candidate (`attention_qkv_memory=l1`) is more nuanced than a blanket
kernel limitation. It executes on the measured Llama 3.2 1B and Qwen2.5 7B
cells (with quality-tolerant status), because their estimated envelopes are
917,504 and 1,310,720 bytes/core versus 1,465,568 bytes/core of measured
unreserved worker L1. Llama 3.1 8B (1,572,864 bytes/core), Phi-3.5
(1,835,008), and Gemma 3 27B (1,998,848) exceed that estimate; Gemma also
fails the tiled grouped-head geometry predicate. Thus the current envelope is
model-shape-sensitive, and reducing copies/streaming could make some currently
rejected shapes feasible without a new kernel. The next investigation should
compare actual QKV program allocations, dtype, block configuration, and live
lifetimes across the successful and rejected shapes. Only if an existing TTNN
matmul cannot consume the generated legal L1 layout should a new kernel path be
considered.

### 6. Numerical discrepancies

Some candidates execute and match requested memory placement but fail the
existing DRAM-relative PCC/NRMSE thresholds. Recurring examples are BF16 L1
attention, MLP `sharded_2_b1`, and direct-L1 or width-sharded attention. DRAM is
not numerical ground truth: kernels can differ in accumulation order, tiling,
and rounding.

These remain execution-valid/quality-pending. The strict metrics must stay in
the matrix. Any future automatic admission requires comparison of both DRAM
and L1 against a higher-precision reference and, where needed, teacher-forced
NLL or task-quality measurements. A close-miss tolerance must remain an
explicit candidate policy, not a global threshold change.

### 7. Eager/trace mismatches

The small number of trace mismatches are a separate state-restoration or
layout-consistency problem. They should be reproduced with the same prompt
length and inspected at KV-cache/device-shard boundaries. They must not be
folded into numerical-quality results or hidden by relaxing PCC/NRMSE.

## General decision framework

For every candidate, retain four independent states:

1. **Execution-valid:** the requested operation completed.
2. **Placement-valid:** observed memory/layout matched the request.
3. **Replay-valid:** eager and trace behavior agree.
4. **Quality-valid:** reference-based numerical/quality policy passes.

Only a candidate satisfying the required states for its execution scope should
enter automatic selector eligibility. Capacity failures remain infeasible;
planner failures remain candidates for shape-driven feasibility improvements;
kernel-resource failures require program changes; and quality discrepancies
remain explicitly recorded until independently evaluated.

## Investigation conclusions

The first implementation-order decision should wait for two host-side studies:

1. Enumerate legal core grids and matmul block dimensions from actual local
   tensor shapes, including row-reduction and tile constraints.
2. Build an operation-level L1 resource ledger from measured TTNN allocations
   for norm, matmul, collective, and conversion stages.

Those studies will tell us which current exclusions are conservative planner
artifacts and which require new TTNN programs. No permanent exclusion or
selector expansion is justified solely from the current fixed 2/4/8 candidate
registry.

## First investigation implementation

The pure helpers `legal_core_grids()` / `enumerate_mlp_plans()` and
`legal_attention_core_grids()` / `enumerate_attention_plans()` now enumerate
shape-compatible rectangular grids and block factors within a supplied
physical grid. The helpers operate on per-device tensor shapes and optionally
apply the existing conservative capacity estimate; they do not import a
device, alter automatic selection, or claim that a TTNN program will compile.
The plan records now include the generated block factors so a later execution
adapter can pin the exact tuple.

Host tests cover tile divisibility, physical-grid bounds, non-registry grids,
and generated attention/MLP plans. The existing residency tests plus the new
enumeration tests pass (17 tests, 45 parameterized subtests). Hardware
admission of generated tuples is intentionally still outstanding.
