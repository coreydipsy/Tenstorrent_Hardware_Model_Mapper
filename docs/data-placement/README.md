# Data placement in auto-shard

Auto-Shard's joint selector is the default when `MESH_DEVICE=AUTO`; set
`AUTO_SHARD_JOINT_SELECTION=0` to use the previous mesh-first path. It ranks
complete mesh, TP/DP, weight-sharding, and supported local activation plans
before opening devices. The local analytical correction does not require a
per-model latency profile, and the analytical DRAM plan remains available as
the fallback. See [joint mesh and local placement](joint-optimizer.md).

Local placement is activation-focused: residual, attention, and MLP residency
can be selected independently among DRAM and L1 for admitted model/kernel
combinations, with selected core layouts also represented. The feature is not
yet admitted for every model, mesh, batch, or DP case. In particular, local
selection is currently gated to batch-1, DP-1, traced, host-sampled reference
execution; hardware validation applies only to individually admitted
candidates. Absence from the model allowlist means “not yet admitted,” not
necessarily “cannot fit.” The
[validation plan](local-cost-model-validation-plan.md) tracks known exclusions,
hardware evidence, and the next cross-model checks.

Current goal: make each supported placement reliably selectable and execute
the exact selected plan, with clear reasons for candidates that are not
eligible. We do not require L1 to be faster than DRAM. The practical ranking
target is to stay within 5% of the measured fastest eligible plan when we
evaluate ranking quality. The existing attention and role studies are
source-scoped evidence; they do not prove all-model coverage or validate every
local cost term. The broader roadmap is in [long-term-plan.md](long-term-plan.md).

- [Consolidated experiment summary](experiment-summary.md): implementation,
  hardware correctness, model throughput, v1/v2/v3 calibration, device profiling,
  context-specific experiments, failures and remaining limitations.
- [Branch update summary](branch-update-summary.md): a shorter account of what
  changed after branching from `main`, what was measured, and what remains.
- [Status slides and complete handoff (November 1, 2026)](status-update-2026-11-01/README.md):
  PowerPoint/PDF, speaker notes, figures, raw samples and the current development handoff.
- [Shared block selector hardware handoff](block-selector-handoff.md): optional
  whole-decoder selection infrastructure, local checks, and the hardware admission/calibration workflow.
- [Context-specific geometry calibration](../../experiments/placement_throughput/MLP_CONTEXT_CALIBRATION_RESULTS.md)
  and [native profiling results](../../experiments/placement_throughput/MLP_STAGE_PROFILING_RESULTS.md).
- [Local MLP cost-model plan](mlp-cost-model-plan.md)
- [Small-shape/grid refinement plan](mlp-cost-model-v2-plan.md) and
  [v2 results](../../experiments/placement_throughput/MLP_COST_MODEL_V2_RESULTS.md)
- [Calibration, scope and hardware results](../../experiments/placement_throughput/MLP_COST_MODEL_RESULTS.md)

- [Core-sharded MLP execution plan](mlp-core-layout-plan.md)
- [Core-sharded residual layout plan](local-layout-plan.md)
- [Independent-role implementation plan](granular-activation-plan.md)
- [Per-file change guide](file-change-guide.md)
- [Short-term implementation plan](short-term-plan.md)
- [Long-term roadmap](long-term-plan.md)
- [Independent reviews and validation evidence](verification.md)

## Manual selection

Use the existing environment variable before starting a new demo process:

```bash
export AUTO_SHARD_ACT_MEM=dram  # default: DRAM interleaved decoder activations
# Or, in a separate run:
export AUTO_SHARD_ACT_MEM=l1    # L1 interleaved decoder activations
```

For example, on a configured machine with supported checkpoints, `HF_MODEL`,
compiled runtime and device permissions already set up, run the same command
under each setting:

```bash
AUTO_SHARD_ACT_MEM=dram MESH_DEVICE=N150 AUTO_DP=0 \
  python -m pytest models/tt_transformers/demo/simple_text_demo_auto_shard.py \
  -k 'performance and batch-1 and not ci' \
  --data_parallel 1 --max_generated_tokens 32 --repeat_batches 1 --stop_at_eos 0

AUTO_SHARD_ACT_MEM=l1 MESH_DEVICE=N150 AUTO_DP=0 \
  python -m pytest models/tt_transformers/demo/simple_text_demo_auto_shard.py \
  -k 'performance and batch-1 and not ci' \
  --data_parallel 1 --max_generated_tokens 32 --repeat_batches 1 --stop_at_eos 0
```

These commands are hardware-run templates, not measurements performed in this
checkout. Choose a model that fits the selected device. Keep mesh, input,
precision, fusion, sampling and generation settings identical when comparing.

Python callers of the existing auto-shard-wired `create_tt_model` or
`prepare_generator_args` can pass `auto_shard_residency="dram"` or `"l1"`.
An explicit value overrides the environment. `ActivationResidency("l1")` from
`models.tt_transformers.tt.auto_shard.act_layout` is the immutable policy form.
Direct auto-shard model/module callers can set `args.auto_shard_residency` before
construction. Setting it on a stock model does not activate auto-shard.

The demo resolves the policy during host preparation and passes the same policy
to all replicas. Each model logs `auto-shard: decode activation residency=...`.
Changing the environment afterward does not alter that model or a captured trace.
Construct a new model/process to change residency. Invalid settings raise an
error; allocation failures are not silently replaced by a DRAM execution.

## Independent activation roles

Each decode role now has an optional override:

```bash
AUTO_SHARD_ACT_MEM=dram AUTO_SHARD_MLP_MEM=l1
AUTO_SHARD_RESIDUAL_MEM=l1 AUTO_SHARD_ATTENTION_MEM=dram AUTO_SHARD_MLP_MEM=l1
```

`AUTO_SHARD_RESIDUAL_MEM` controls the residual stream and additions;
`AUTO_SHARD_ATTENTION_MEM` controls attention and its input norm;
`AUTO_SHARD_MLP_MEM` controls MLP and its input norm. Unspecified roles inherit
`AUTO_SHARD_ACT_MEM`, whose default is DRAM. All eight combinations are selectable.
The decoder converts module outputs to residual memory before additions.

Python callers can pass an immutable policy or mapping through the existing argument:

```python
auto_shard_residency={"memory": "dram", "mlp": "l1"}
# Equivalent policy:
ActivationResidency(memory="dram", mlp="l1")
```

Explicit policies, mappings and strings ignore environment settings. Missing
mapping roles inherit its `memory` field (default DRAM). Invalid keys or values
fail during host preparation. Policies are fixed for the constructed model and
its traces. Gemma's optional post-module norms write residual memory.

## Core-sharded residual layouts

Decode residual storage and additions can now use an explicit core layout:

```bash
export AUTO_SHARD_RESIDUAL_MEM=l1
export AUTO_SHARD_RESIDUAL_LAYOUT=width_sharded
export AUTO_SHARD_RESIDUAL_CORE_GRID=4x1
```

The existing factory argument also accepts:

```python
auto_shard_residency={
    "residual": "l1",
    "residual_layout": "width_sharded",
    "residual_core_grid": (4, 1),
}
```

Supported residual layouts are `interleaved` (default), `width_sharded`,
`height_sharded` and `block_sharded`. Core-sharded choices require L1 and an
explicit positive `(x,y)` grid within device bounds, anchored at (0,0), with
row-major mapping. Geometry is computed from each device's padded tensor shape;
all local shapes must match. Exact shard height and width must be multiples of
32. Invalid settings/geometries raise errors, with no silent fallback or padding.
A padded matrix of 32x2048 supports width sharding on 4x1 (32x512 per core),
but cannot height-shard across four cores. No grid may accompany `interleaved`.

The residual additions execute on the selected shards. Norms, attention, MLP
and mesh collectives retain their interleaved contracts, with explicit staging.
Fused mesh paths recompute local shard geometry after partitions; final model
handoff normalizes before gathers/slicing. Prefill is unchanged. These settings
do not select attention/MLP core-sharded kernels or change across-chip sharding.
The policy's `memory_config()` and `output_kwargs()` describe interleaved staging;
`local_layout.py` supplies shape-aware residual configs.

[Hardware evidence](../../experiments/activation_residency/LOCAL_LAYOUT_RESULTS.md)
covers both decoder implementations plus height/block component checks.

## Core-sharded decode MLP execution

An optional MLP candidate uses actual width-sharded L1 inputs, projection outputs,
activation/product and down projection on an explicit core grid:

```bash
export AUTO_SHARD_MLP_MEM=l1
export AUTO_SHARD_MLP_LAYOUT=width_sharded
export AUTO_SHARD_MLP_CORE_GRID=8x1
```

Equivalent factory policy fields are `mlp="l1"`, `mlp_layout="width_sharded"`,
`mlp_core_grid=(8,1)`. Default `mlp_layout="interleaved"` preserves existing
execution; DRAM cannot be combined with the new sharded compute layout. Explicit
policies ignore environment variables, including legacy core-count knobs. For
environment-resolved policies, remove `MLP_FF13_CORES` and `MLP_FF2_CORES` and use
the single explicit grid instead. The choice is frozen before model construction.

The initial candidate requires padded local decode matrix height 32, uniform
per-device shapes and tile-aligned input/hidden/output widths divisible by core
count. The plan checks post-reduce-scatter widths and physical grid bounds.
Reference and fused gate/up MLPs use matching 1D multicast program configs.
The optimized variant stages its fused output interleaved for splitting, then
reshards both halves. Actual mesh collectives stage interleaved; no-op collectives
preserve shards. Module return remains interleaved MLP-role memory so existing
decoders and independently selected residual layouts compose correctly.

`AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES` (Python `mlp_l1_tensor_budget_bytes`)
sets a positive per-core live-tensor envelope limit, default262144. The planner
accounts for padded dtype tile sizes and overlapping conversions/intermediates.
It also requires estimated tensor peak plus a fixed 1 MiB workspace reserve to
fit runtime worker-L1 unreserved capacity. The reserve is a heuristic, not a
measured kernel-buffer requirement or allocator guarantee. External live buffers
and fragmentation remain outside this check; runtime failures are visible.

`module.local_layout_plan.as_dict()` exposes geometry and the stage byte envelope
for inspection/future candidate selection. This adds a supported manual search
candidate; the automatic cost model/ranking and weight/KV placement are unchanged.
Prefill retains its existing implementation.
[Hardware results](../../experiments/activation_residency/MLP_LOCAL_LAYOUT_RESULTS.md)
cover both backends, two grids, residual composition and BF16 checks:304 eager
steps and304exact trace replays. Changed compute has approximate agreement with
interleaved baselines; no speedup or general capacity guarantee is established.

## Scope

The selected memory applies to the decoder-stack residual stream, norm outputs,
attention projection outputs, MLP intermediates and associated collective
outputs during decode. Reference/optimized modules, replicated/fused/fractured
residual paths and Gemma's decoder are wired to the same policy.

Kernel-required attention staging remains in place, including L1/bfloat16 QKV
head preparation and the existing SDPA output configuration. Norm statistics,
weights, KV cache, prefill, embedding and the final norm/LM head are not new
residency choices. The decoder stream exits to DRAM before the established final
norm/LM-head handoff. Distribution across chips remains separate. Local residual core layouts are
selectable as described above. Attention residency selects interleaved memory;
MLP additionally supports the explicit width-sharded execution described above.

The default setting is still DRAM. Enforcing it at previously bypassed boundaries
can change historical behavior/timing, especially on a single chip or a fractured
stack. This change does not validate new prefetcher/Galaxy/backend combinations.
L1 feasibility depends on actual tensor lifetimes and kernel working buffers;
CPU tests cannot establish that a workload fits or is faster.

## Hardware evidence

[Independent role selection passed all eight policies](../../experiments/activation_residency/GRANULAR_RESULTS.md)
on both module implementations, with longer single-role-L1 checks: 24 configurations,
352 eager steps and 352 trace replays. Mixed policies matched all-DRAM exactly.


[Sixteen synthetic component cases passed on real hardware](../../experiments/activation_residency/RESULTS.md),
including actual DRAM/L1 output checks and 24 fixed-input trace replays. This
covers local normalization, reference/optimized MLP and residual additions on
one chip. [Further synthetic attention and production decoder-block checks](../../experiments/activation_residency/DECODER_RESULTS.md)
passed 10 configurations, 104 eager positions and 104 changing-input trace replays,
including a KV page boundary. These cover BF16/HF-style rotary decode on one chip.
[The normal rotary/performance profile also passed](../../experiments/activation_residency/DEFAULT_PROFILE_RESULTS.md):
144 further eager positions and 144 changing-input trace replays, with identical
DRAM/L1 outputs. This uses native Meta/fused-QK rotary and BFP4/BFP8 settings.
These initial checks are correctness checks, not performance measurements.
Subsequent Qwen full-model and synthetic-shape studies are linked in the
[consolidated summary](experiment-summary.md); multi-chip validation remains pending.

## CPU checks

From the repository root, without torch, pytest or the compiled runtime:

```bash
python -m unittest discover \
  -s models/tt_transformers/tt/auto_shard/tests/residency -p 'test_*.py' -v
```

The tests use a recording runtime and production forward methods. Host demo and
factory functions are loaded unchanged from their AST to avoid importing device
fixtures. These checks establish policy propagation, dispatch and requested
memory configurations. They do not prove numerical correctness or kernel
compatibility. See the verification record for outstanding hardware acceptance.

## Shared decoder placement hardware checkpoint

[Measured results and intentional expanded-study park](../../experiments/placement_throughput/BLOCK_PLACEMENT_HARDWARE_RESULTS.md)
include validated interleaved profiles for both Qwen checkpoints and compact raw
archives. [The next capability plan](attention-core-layout-plan.md) prioritizes
attention layout support and cross-family validation over further Qwen tuning.
