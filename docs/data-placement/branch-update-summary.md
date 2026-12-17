# Data-placement branch update

This is a short account of the 13 commits added after `data-placement` diverged
from `main` at `68b13de272`. It covers commits through `183868c227`. The detailed
[experiment summary](experiment-summary.md) contains methods, full tables and
links to the saved measurements.

At the branch point, Auto-Shard already chose cross-chip meshes and weight
sharding, and `main` already had the `analytical`, `memory_first` and `max_tp`
mesh objectives. Those are context for this work, not new data-placement results.
This branch mainly asks a different question: **where should decoder activations
live and how should local MLP work be laid out on each chip?** The final commit
also adds a separate, fixed-mesh mapping baseline.

## What changed in execution

1. **Consistent activation residency.** A caller can select DRAM or on-core L1
   for supported decode activations. The policy is resolved before model
   construction and carried through the model, decoder, attention, MLP and
   normalization code. It covers reference and optimized modules and Gemma's
   separate decoder wiring. Default DRAM behavior remains available; required
   attention staging, weights, KV cache and prefill are outside this choice.
2. **Independent roles.** Residual, attention and MLP activations can each use
   DRAM or L1. The decoder converts tensors at module boundaries so mixed
   choices compose. Explicit core-sharded residual layouts were added for
   supported width, height and block geometries, with shape/grid checks and
   interleaved staging where existing kernels require it.
3. **A real core-sharded MLP option.** A width-sharded L1 decode MLP can run on
   an explicit core grid. A local planner checks geometry and a live-tensor
   budget before selecting its program. This is a new execution candidate, not
   just a memory flag: its matmul programs and conversions differ from the
   interleaved path. The candidate is opt-in; the default MLP path remains.

The [usage guide](README.md) explains the environment switches and supported
boundaries. The [file-change guide](file-change-guide.md) traces the implementation
through the model stack.

## What the hardware experiments found

Synthetic single-chip Wormhole tests checked actual memory configurations,
numerical agreement and eager/trace replay for the supported decoder paths.
They include normal rotary and performance precision, independent memory roles,
core-sharded residuals and the sharded MLP candidate. These are correctness and
execution checks; multi-chip activation-placement validation remains open.

The first controlled full-model Qwen2.5-7B comparison used three fresh process
runs per configuration on one chip. Median decode throughput was **26.05 tok/s**
for DRAM interleaved, **26.89 tok/s** for L1 interleaved across residual,
attention and MLP (+3.22%), and **26.68 tok/s** for MLP-role L1 (+2.42%). The
tested width-sharded MLP paths reached **16.26–16.18 tok/s**, about 38% slower
than DRAM. These numbers apply to the recorded short, batch-1 workload and
specific programs; they do not establish a general L1 win or a model-quality
result. See the [Qwen throughput report](../../experiments/placement_throughput/QWEN_RESULTS.md).

Program tuning narrowed the gap but exposed numerical failures in some faster
sharded candidates. Later real-input checks kept only candidates that met the
numerical gates. An 8-core/block-2 candidate passed the expanded captured-input
set; the faster 16-core options did not. See the [real-input validation](../../experiments/placement_throughput/REAL_MLP_VALIDATION.md).

## What changed in planning

An **opt-in local MLP scorer** now ranks eligible DRAM, L1 interleaved and
core-sharded execution candidates *after* the cross-chip placement is chosen.
It does not replace Auto-Shard's mesh/weight-sharding cost model. V1, v2 and v3
are successive calibrated estimators for the same execution candidates, with
model, precision, geometry and runtime restrictions. Manual choices still take
precedence, and unsupported domains keep the established execution path.

The bounded v3 study tested seven fresh in-range geometry pairs: worst latency
prediction error **12.12%**, five of seven exact winner matches, and at most
**0.240%** measured selection regret. A separate Qwen2.5-1.5B transfer check
used real weights and captured inputs; v2 matched all 27 measured winners with
6.37% worst error and zero regret. Its geometry had appeared in synthetic
development, so this was real-input transfer rather than an unseen-shape test.
Full-model automatic selection chose L1 for all 28 layers in the tested Qwen
models. These results support the declared domains, not general model coverage.
See the [local cost-model results](../../experiments/placement_throughput/MLP_ACCURACY_REFINEMENT_RESULTS.md)
and [Qwen1.5B validation](../../experiments/placement_throughput/SECOND_MODEL_RESULTS.md).

Profiling showed why a weight-byte-only estimate was limited: equal weight
bytes can use different numbers of compute cores, and trace replay boundaries
can change observed latency. A subsequent context-specific geometry estimator
reduced worst fresh error to **11.14%** for single-MLP traces and **7.33%** for
packed ten-MLP traces. It remains experiment-only. Packed repeated MLP traces
are not equivalent to a decoder containing attention, norms, residuals and
different layer weights. See the [profiling](../../experiments/placement_throughput/MLP_STAGE_PROFILING_RESULTS.md)
and [context calibration](../../experiments/placement_throughput/MLP_CONTEXT_CALIBRATION_RESULTS.md).

## Fixed-mesh baseline added last

`AUTO_SHARD_OBJECTIVE=fixed_mesh_lb` adds a controlled mapping comparison on a
fixed device mesh. It uses the same legal placements, memory filters and
attention/MLP execution path as the analytical objective. It prefers placements
with the most distinct weight shards, then breaks ties using the branch's
uncalibrated collective-bytes / nominal-link-bandwidth score. `MESH_DEVICE=AUTO`
requires `FORCE_MESH` and `AUTO_DP=0`; a directly fixed `MESH_DEVICE` also works.
This isolates **within-mesh placement policy** from mesh selection. The host
Auto-Shard suites passed with **193 tests and 148 subtests** in this checkout.
No Tenstorrent throughput result has been collected for this new objective.
See the [baseline protocol](../../models/tt_transformers/tt/auto_shard/cost_model/FIXED_MESH_LB.md).

## What remains

- Run matched, fresh-process hardware comparisons of `fixed_mesh_lb` and
  `analytical` on the same mesh, model, prompt, precision, execution backend,
  runtime and links. Record selected placements, actual kernel configurations,
  correctness, timing samples and failures.
- Validate activation placement beyond the tested single-chip Qwen decode
  domains, especially multi-chip collectives and other models/profiles.
- Calibrate local MLP cost against actual decoder traces before considering the
  context-specific estimator for production. Keep experimental fitted errors
  separate from full-model throughput and numerical accuracy claims.

The saved measurements and historical source identities are part of the
[detailed report](experiment-summary.md). They should not be relabeled as new
measurements from this branch head or combined across overlapping studies.
