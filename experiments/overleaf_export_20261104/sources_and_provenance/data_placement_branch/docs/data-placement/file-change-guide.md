# Activation residency: a guide to the files we changed

This guide explains the work on `data-placement` relative to the main branch we
cloned at `68b13de272`. Read the overview first, then follow the runtime files in
order. Tests, experiment scripts and reports come afterward.

The feature is **manual choice of DRAM or L1 for selectable decode activations**.
It does not make the cost model choose residency. Weights and KV caches retain
their existing placement; some attention operations still need specific staging
layouts regardless of the selected activation memory.

## A few terms

- **Activation:** an intermediate tensor produced while a model runs.
- **Decode:** generating one token per request at a time, using previous attention history.
- **Prefill:** processing the initial prompt and building that history.
- **KV cache:** attention's stored keys and values for previous tokens.
- **Residual:** the activation carried around attention/MLP and added to their output.
- **Mesh/sharding:** how tensors and computations are distributed across chips.
- **Residency:** which memory holds a tensor within each chip: DRAM or L1 here.
- **Trace:** a recorded device execution that can be replayed with persistent input buffers.

A simplified execution path is:

```text
Demo prepares a run and fixes the residency choice
    -> model factory builds the Transformer
        -> Transformer prepares the decoder-stack input
            -> each decoder block:
               norm -> attention -> residual add -> norm -> MLP -> residual add
        -> established final norm / output-head handoff
```

`act_layout.py` supplies the policy used along this path. We reuse the existing
model implementation rather than maintaining another copy for each memory choice.

## What existed before this branch

The original code already had `AUTO_SHARD_ACT_MEM=dram|l1` and used it for many
attention/MLP output allocations. The gaps were inconsistent boundaries: skipped
collectives could leave an input in its old memory, norms/additions could inherit
placement implicitly, Gemma's decoder omitted some settings, and execution kept
reading the environment. String and enum forms of decode were handled differently.

Our implementation makes that existing control explicit, stable during a model's
lifetime, and consistently applied in the declared scope. The public switch is
still the same; DRAM is still the default. Correcting a previously bypassed DRAM
boundary can change historical timing, so preserving the default setting does
not mean every historical allocation remains identical.

## Runtime code: the 11 modified production files

All links below point to this checkout. `auto_shard/` is under
`models/tt_transformers/tt/`.

### 1. The demo: `simple_text_demo_auto_shard.py`

[Open file](../../models/tt_transformers/demo/simple_text_demo_auto_shard.py).

**Purpose:** the user-facing pytest demo that prepares inputs, selects a mesh and
builds model replicas for execution.

**Change:** resolves residency during host preparation, before device opening,
and passes the same fixed policy through `prepare_generator_args` to every
replica. The prepared run keeps the resolved policy.

**Why:** invalid values should fail early, and all replicas in a run must use the
same choice even if the environment changes later. This is where the user's
setting enters the normal demo path.

### 2. The model factory: `common.py`

[Open file](../../models/tt_transformers/tt/common.py).

**Purpose:** shared transformer utilities; `create_tt_model` builds model arguments,
loads or receives weights, and constructs a Transformer.

**Change:** adds the optional `auto_shard_residency` argument and attaches it to
model arguments before constructing the model.

**Why:** the policy needs to reach layers through the existing construction path.
This avoids adding constructor parameters to every model-specific `ModelArgs`
subclass. Setting this field on a stock model does not activate auto-shard.

### 3. The policy: `auto_shard/act_layout.py`

[Open file](../../models/tt_transformers/tt/auto_shard/act_layout.py).

**Purpose:** the central decision about selectable activation memory.

**Change:** introduces immutable `ActivationResidency`, validates `dram|l1`,
resolves explicit input before the environment/default, normalizes string/enum
execution modes, and provides helpers for output configs and boundary conversion.
Execution modules use the resolved policy rather than rereading the environment.

**Why:** a single definition prevents modules from interpreting the setting
inconsistently. Explicit conversion works even when a gather or partition does
nothing. Conversions preserve dtype and do not force-free caller-owned aliases.
The policy has no cost-model logic.

### 4. The Transformer wrapper: `auto_shard/model_auto_shard.py`

[Open file](../../models/tt_transformers/tt/auto_shard/model_auto_shard.py).

**Purpose:** adapts the stock Transformer to the auto-shard decoder and its
replicated/fractured residual stream. It connects the stack to embedding, final
normalization and the output head.

**Change:** freezes and logs residency before the parent constructor builds
layers. Enforces decoder-stack input residency independently of the initial
gather, then exits the controlled decode stream to DRAM before final norm/LM head.

**Why:** the gather may be skipped for a fractured stack or become a no-op on one
chip. It cannot be the only operation responsible for moving the input. The final
head has an existing layout contract that this feature should preserve.

### 5. The decoder block: `auto_shard/decoder_auto_shard.py`

[Open file](../../models/tt_transformers/tt/auto_shard/decoder_auto_shard.py).

**Purpose:** wires normalization, attention, MLP and residual additions into one
transformer block. It supports replicated, fused-residual and stack-fractured paths.

**Change:** consumes the fixed policy, enforces the block input boundary, and
requests explicit decode output memory for norms and residual additions. Existing
collective calls receive the policy. Prefill output overrides are omitted; the
existing input-release convention is retained while modes are normalized.

**Why:** correct attention/MLP allocations alone do not guarantee a consistent
activation stream between them. The block is where those intermediate results
meet the residual and feed the next module.

### 6. Gemma's block: `auto_shard/decoder_gemma_auto_shard.py`

[Open file](../../models/tt_transformers/tt/auto_shard/decoder_gemma_auto_shard.py).

**Purpose:** Gemma uses additional norms and a different norm/residual ordering,
so it overrides the standard decoder forward method.

**Change:** applies the same policy to its input, norms, residual additions,
partitions and gathers.

**Why:** changing the parent block does not update an overridden forward method.
Without this change, Gemma could bypass parts of the feature. CPU wiring is
checked; Gemma hardware validation is still separate work.

### 7. Reference attention: `auto_shard/attention_auto_shard.py`

[Open file](../../models/tt_transformers/tt/auto_shard/attention_auto_shard.py).

**Purpose:** Q/K/V projection, head preparation, rotary position handling,
KV-cache updates, attention computation and output projection. It also performs
collectives required by the chosen mesh sharding.

**Change:** stores the construction-time policy, enforces decode input residency,
and uses the policy for selectable projection/collective outputs. Normalizes
public mode dispatch. Required QKV/head/rotary/SDPA staging remains in place.

**Why:** attention crosses several different layouts. Residency must govern the
parts that are selectable without overriding kernel-required layouts or moving
the KV cache into L1.

### 8. Optimized attention: `auto_shard/attention_auto_shard_optimized.py`

[Open file](../../models/tt_transformers/tt/auto_shard/attention_auto_shard_optimized.py).

**Purpose:** an alternative attention backend with gated matmul/collective
optimizations. Some operations fall back depending on topology and execution phase.

**Change:** mirrors the reference attention policy plumbing and decode boundary
handling.

**Why:** users can select this backend; the residency feature must work with it
as well. It is not a second residency pattern, and selecting it does not guarantee
that every fusion runs.

### 9. Reference MLP: `auto_shard/mlp_auto_shard.py`

[Open file](../../models/tt_transformers/tt/auto_shard/mlp_auto_shard.py).

**Purpose:** the feed-forward part of a block: gate and up projections,
activation/multiplication, then down projection and associated collectives.

**Change:** stores the policy, normalizes execution mode, enforces decode input
residency and requests the selected memory for its intermediates and outputs.

**Why:** these intermediate tensors are a direct target of activation residency.
Weights remain in DRAM; the feature changes activation memory, not weight layout.

### 10. Optimized MLP: `auto_shard/mlp_auto_shard_optimized.py`

[Open file](../../models/tt_transformers/tt/auto_shard/mlp_auto_shard_optimized.py).

**Purpose:** combines gate/up weights and uses the existing optimized execution
helpers, with fallbacks when fusion is unsupported or disabled.

**Change:** mirrors reference MLP policy handling around its fused intermediates.

**Why:** its intermediate layout differs, so updating only the reference path
would leave the optimized backend inconsistent.

### 11. Normalization: `auto_shard/rmsnorm_auto_shard.py`

[Open file](../../models/tt_transformers/tt/auto_shard/rmsnorm_auto_shard.py).

**Purpose:** RMS normalization for a replicated activation or a fractured
activation whose statistics need gathering across a mesh axis.

**Change:** accepts optional output `memory_config` and passes it to the real
normalization operation. Existing callers that omit it retain operator defaults.

**Why:** normalization is between major modules. Its output must follow the
selected decode stream instead of accidentally relying on inherited placement.
The small statistics tensors are not a new residency choice.

## CPU tests: four new files

These live in `models/tt_transformers/tt/auto_shard/tests/residency/`.
They use a recording runtime to verify control flow and requested configurations,
not accelerator kernel legality or numerical quality.

| File | Purpose and change | Why it is needed |
|---|---|---|
| [runtime.py](../../models/tt_transformers/tt/auto_shard/tests/residency/runtime.py) | Test-only tensors/operators and isolated module loading. | Runs production forward methods without an installed accelerator runtime; never used for inference. |
| [test_policy.py](../../models/tt_transformers/tt/auto_shard/tests/residency/test_policy.py) | Tests defaults, parsing, precedence, immutable selection, modes and conversions. | Catches mistakes in interpreting or freezing the user's choice. |
| [test_execution.py](../../models/tt_transformers/tt/auto_shard/tests/residency/test_execution.py) | Executes production forward methods with recording dependencies. | Checks decoder paths, Gemma, both backends, skipped collectives and final-head handoff. |
| [test_host_preparation.py](../../models/tt_transformers/tt/auto_shard/tests/residency/test_host_preparation.py) | Executes unchanged demo/factory function bodies loaded from source AST. | Checks early rejection and propagation to all replicas without importing heavyweight device fixtures. |

All 19 CPU tests passed. These checks complement the real-hardware experiments;
they do not substitute for them.

## Hardware experiment code: two new files

### `experiments/activation_residency/synthetic_hardware.py`

[Open file](../../experiments/activation_residency/synthetic_hardware.py).

**Purpose/change:** a standalone, bounded hardware harness assembling production
normalization → MLP → residual operations with deterministic random weights.
It checks actual tensor memory, CPU-reference agreement, both MLP backends,
prefill/decode and fixed-input trace replay at two widths.

**Why:** this was the smallest way to test the new behavior on real hardware
without downloading a pretrained model. It acquires the shared hardware lock,
checks idle devices and does not reset them. Its helper functions are reused by
the attention/decoder harness. It is an experiment, not a new model backend.

### `experiments/activation_residency/synthetic_decoder.py`

[Open file](../../experiments/activation_residency/synthetic_decoder.py).

**Purpose/change:** constructs production attention or a complete decoder block,
with real model configuration, synthetic weights and external paged KV caches.
It compares outputs/cache contents with CPU math and trace replay with eager
execution while changing inputs and token positions, including a cache page boundary.

**Why:** isolated MLP tests do not exercise attention's special layouts, cache
updates or the block's real module-to-module wiring. The focused extension
adds the `default_performance` profile using the existing Meta/fused-QK rotary
path, native performance precision and native KV-cache dtype; its results are
recorded separately from BF16/HF-style rotary evidence. All four normal-profile cases passed; see
[the results](../../experiments/activation_residency/DEFAULT_PROFILE_RESULTS.md). The harness also validates
step capacity and matching baseline trajectory lengths/profiles.

The earlier exact harness is preserved at
[snapshots/synthetic_decoder_bf16_hf.py](../../experiments/activation_residency/snapshots/synthetic_decoder_bf16_hf.py).
It is an archival source snapshot matching the old result hashes, not another
production backend. Keeping it prevents later harness extensions from obscuring
what code produced earlier evidence.

## Saved hardware evidence

| File | What it contains | Why keep it |
|---|---|---|
| [RESULTS.md](../../experiments/activation_residency/RESULTS.md) | Human-readable component-test setup, results, thresholds and limitations. | Explains what the first hardware checks actually establish. |
| [results-small-memoryfirst.json](../../experiments/activation_residency/results-small-memoryfirst.json) | Measurements and observed memory configs for 256/1024-width components. | Machine-readable evidence for the small cases. |
| [results-width2048.json](../../experiments/activation_residency/results-width2048.json) | The same evidence at 2048/8192 width. | Checks a more realistic tensor size. |
| [DECODER_RESULTS.md](../../experiments/activation_residency/DECODER_RESULTS.md) | Attention/block test methods, CPU comparisons, cache/trace checks and exclusions. | Makes the next validation stage reviewable without reading raw logs. |
| [decoder-results.json](../../experiments/activation_residency/decoder-results.json) | Ten configurations, 104 eager positions and 104 changing-input trace replays, with metrics and source hashes. | Preserves detailed evidence behind the decoder report. |
| [DEFAULT_PROFILE_RESULTS.md](../../experiments/activation_residency/DEFAULT_PROFILE_RESULTS.md) | Four normal rotary/performance-precision decoder cases, each with 36 eager/trace positions. | Verifies that the feature also works with the existing common execution profile. |
| [default-profile-results.json](../../experiments/activation_residency/default-profile-results.json) | Actual dtype settings, metrics, residency observations and hashes for those four cases. | Keeps the normal-profile evidence separate from earlier BF16/HF results. |

Raw logs, intermediate JSON and output tensors are local under
`experiments/activation_residency/generated/` and Git-ignored. They are test
artifacts, not model weights or an implementation dependency.

## Planning and orientation documents

| File | Purpose and why it exists |
|---|---|
| [README.md](README.md) | Entry point: how to select residency, what is supported, and where tests/evidence live. |
| [short-term-plan.md](short-term-plan.md) | Defines the activation-only milestone and its acceptance boundaries. |
| [long-term-plan.md](long-term-plan.md) | Roadmap for more patterns, feasibility/lifetimes, measurement and eventual cost-model selection. It is not implemented by this change. |
| [verification.md](verification.md) | Tracks independent reviews, CPU/hardware evidence and remaining gaps. |
| [file-change-guide.md](file-change-guide.md) | This file: an explanation of how the changes fit together. |

## Files worth knowing that we did not change

- [cost_model/](../../models/tt_transformers/tt/auto_shard/cost_model/): chooses
  mesh/sharding using existing objectives. It does not choose residency yet.
- [ccl_auto_shard.py](../../models/tt_transformers/tt/auto_shard/ccl_auto_shard.py):
  collective/partition helpers. We handle residency at boundaries rather than
  globally changing the semantics of no-op collectives.
- [model_config.py](../../models/tt_transformers/tt/model_config.py): the existing
  shapes, precision profiles, kernel/layout configuration and model arguments.
- [rope.py](../../models/tt_transformers/tt/rope.py): the existing rotary position
  implementations. We use these paths in tests rather than inventing substitutes.
- Compiled TTNN/Metalium runtime: we use the existing installation for hardware
  operations. Python model code comes from this branch through `PYTHONPATH`.

## What to read first

1. This overview and `act_layout.py` for the central idea.
2. The demo → `common.create_tt_model` → Transformer wrapper for policy propagation.
3. The decoder forward method for how the model pieces connect.
4. Reference attention and MLP, then their optimized variants when needed.
5. The results reports for what we have actually checked.

The implementation is not a speedup claim. It first gives us dependable execution
choices so future measurements and automatic selection have something concrete
to compare.

## Independent role selection follow-up

The next change extends the same policy rather than adding a second execution backend.

| File (under auto_shard unless otherwise shown) | Purpose and reason for change |
|---|---|
| `act_layout.py` | Resolves immutable residual/attention/MLP choices, environment overrides and explicit mappings; returns role-specific memory configs and converts boundaries without changing dtype or distribution. |
| `model_auto_shard.py` | Places stack inputs in residual memory and logs effective roles, making mixed policies visible. |
| `attention_auto_shard.py`, `attention_auto_shard_optimized.py` | Request attention memory at module input and selectable projection/collective outputs. |
| `mlp_auto_shard.py`, `mlp_auto_shard_optimized.py` | Request MLP memory for inputs, intermediates and output. |
| `decoder_auto_shard.py` | Makes input norms write consumer memory; converts module outputs to residual memory before joins in replicated, fused and fractured paths. |
| `decoder_gemma_auto_shard.py` | Applies the same boundary contract while preserving Gemma's optional post-module normalization order. |
| `tests/residency/test_policy.py` | Checks parsing, precedence, inheritance, invalid inputs and all eight policies. |
| `tests/residency/test_host_preparation.py` | Checks resolved role policies propagate to replicas and invalid role settings fail early. |
| `tests/residency/test_execution.py` | Checks actual module methods select their own role even when the shared fallback differs. |
| `tests/residency/test_granular_execution.py` | Exercises all eight policies across residual paths and Gemma norm branches, asserting consumer inputs and both residual operands. |
| `experiments/activation_residency/synthetic_decoder.py` | Adds three role flags and checks actual hardware module boundaries, norms, projections, products and joins against each role. |
| `experiments/activation_residency/snapshots/synthetic_decoder_default_profile.py` | Preserves the exact preceding harness so historical evidence remains reproducible. |
| `docs/data-placement/granular-activation-plan.md` | Records the reviewed design, compatibility rules, boundaries and completion checks. |

The factory/demo already pass the policy object, and RMSNorm already accepts an
output memory config, so those interfaces need no new implementation. Cost
models, weights, KV cache and prefill remain outside this follow-up.

## Local residual core layouts

| File | Purpose and change |
|---|---|
| `auto_shard/act_layout.py` | Adds immutable residual layout/grid settings, environment/mapping parsing and host validation; interleaved defaults remain compatible. |
| `auto_shard/local_layout.py` (new) | Calculates exact local shard geometry, checks grid/device shapes, converts residual operands and performs additions on the requested shards. |
| `auto_shard/decoder_auto_shard.py` | Applies local layouts at entry/joins; stages norm and mesh-operation inputs as interleaved; recalculates fused residual geometry after partitioning. |
| `auto_shard/decoder_gemma_auto_shard.py` | Applies the same shard contract around Gemma's separate norm ordering. |
| `auto_shard/model_auto_shard.py` | Normalizes local layouts before final gathers and slicing. |
| `tests/residency/test_local_layout.py` (new) | Verifies policy errors, geometry, physical-grid bounds, local shape selection, norm staging and sharded joins across decoder branches. |
| `experiments/activation_residency/synthetic_decoder.py` | Exposes layout/grid test flags and asserts actual residual shard configs while retaining interleaved consumer checks. |
| `experiments/activation_residency/synthetic_local_layout.py` (new) | Tests real height/width/block-sharded additions, mixed dtype inputs and changing-input trace replay. |
| `experiments/activation_residency/snapshots/synthetic_decoder_granular.py` (new) | Preserves the preceding granular-residency harness and its historical evidence. |
| Local layout plan and result documents | Explain scope, supported settings, verification and hardware evidence, including setup failures. |

No C++ kernel, KV-cache, weight placement or cost-model change is needed for
these supported residual layouts. Existing TTNN conversions and additions provide
the implementation; attention/MLP core-sharded computation is future work.

## Core-sharded MLP execution follow-up

| File | Purpose and change |
|---|---|
| `auto_shard/act_layout.py` | Adds frozen MLP layout/grid/tensor-budget fields, strict environment/mapping resolution and effective-policy logging. |
| `auto_shard/mlp_local_layout.py` (new) | Defines a pure shape/byte planner and runs width-sharded matmuls/product using matching 1D programs; handles collective/slicing boundaries and input lifetimes. |
| Both auto-shard MLP modules | Dispatch only explicitly selected decode candidates to the shared helper; preserve default and prefill code. |
| `tests/residency/test_mlp_local_layout.py` (new) | Checks policy precedence, geometry, memory rejection before allocation, real method dispatch, sharded compute, CCL stages, input ownership/lifetimes and prefill. |
| `experiments/activation_residency/synthetic_decoder.py` | Adds MLP candidate flags/plan reporting, actual shard assertions and explicit compute-versus-memory baseline comparison modes. Saves tensors before comparison failures. |
| `snapshots/synthetic_decoder_local_layout.py` | Freezes the preceding residual-layout harness. |
| `snapshots/synthetic_decoder_mlp_initial.py` | Preserves the initial MLP harness and the strict-baseline failure that motivated separate compute numerical checks. |
| MLP plan/results and usage docs | Explain fit with auto-shard, capacity-estimate limits and hardware evidence with all attempts preserved. |

The agent found a lifetime mismatch during review: the input and conversion copy
originally lived longer than the byte plan counted. The fix releases owned input
copies before collective/splitting stages. A targeted large-input/narrow-hidden
case and recording execution test cover this behavior.
