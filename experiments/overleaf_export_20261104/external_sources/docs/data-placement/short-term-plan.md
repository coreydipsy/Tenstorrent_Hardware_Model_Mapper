# Short-term plan: manual activation residency

Status: implemented, CPU-checked and validated on synthetic single-chip decoder
workloads in BF16/HF and normal rotary/performance profiles. Broader hardware
coverage remains pending. See the
[verification record](verification.md) for reviews and evidence.

## Goal

Let a caller choose DRAM or L1 interleaved residency for selectable decode
activations in the existing auto-shard transformer path. Make that choice
consistent and observable before teaching the cost model to select it.

This extends the current path; it does not create a second copy of the model.
The cost models, mesh selection, tensor mesh sharding, precision and fusion
settings are outside this change.

## What exists

[act_layout.py](../../models/tt_transformers/tt/auto_shard/act_layout.py) already
reads `AUTO_SHARD_ACT_MEM=dram|l1`. Attention, MLP and the decoder use its result
for many output allocations. The helper reads the environment during execution
and only recognizes the enum form of decode. Norms and residual additions leave
some output memory choices implicit. Collectives return their input unchanged on
absent or size-one axes. The initial gather is skipped for a fractured stack.
Gemma overrides decoder execution and omits several memory arguments.

As a result, the current switch does not enforce a complete stream contract.
In particular, inherited input preparation can leave a stock L1-sharded input at
the stack boundary even when the switch requests DRAM.

## Residency contract

| Selection | Decoder-stack decode activations | Prefill |
|---|---|---|
| `dram` (default) | DRAM interleaved at controlled boundaries | Existing behavior |
| `l1` | L1 interleaved at controlled boundaries | Existing behavior |

Controlled boundaries include stack input, normalization outputs, attention
projection outputs, MLP intermediates, module collectives and residual additions.
This is not an assertion that every temporary tensor uses the selected memory.
Attention head creation, RoPE/SDPA staging, distributed norm statistics and the
final norm/LM-head handoff retain kernel-compatible layouts. Weights, KV cache,
embedding and logits are not new residency choices in this milestone.

Enforcing the DRAM boundary can change historical behavior where the old switch
was bypassed. Preserve the default setting and document this correction; do not
claim byte-for-byte reproduction of historical timings.

## Implementation

1. Introduce a small immutable policy in `act_layout.py`. Accept an explicit
   `dram|l1` value or policy object, then the existing environment variable, then
   DRAM. Reject invalid values. Normalize enum/string execution modes.
2. Resolve once in the demo's host preparation, before devices open. Propagate
   the same policy through generator/model construction to every DP replica.
   Direct model construction resolves once before layers are built. Standalone
   attention/MLP construction also resolves once. Execution does not reread env.
3. Enforce decode stream residency at model/module boundaries independently of
   gathers or partitions. Preserve dtype and mesh distribution. Do not globally
   change no-op collective semantics. Audit tensor ownership so conversions do
   not free aliases or accumulate temporary allocations during repeated decode.
4. Make norm and residual-add outputs explicit where needed. Apply the policy
   consistently to replicated, fused-residual and stack-fractured paths, reference
   and optimized attention/MLP, and Gemma's overridden decoder. Keep small norm
   statistics and mandatory attention staging outside the stream contract.
5. Preserve prefill operation configurations. Keep the final norm/LM-head handoff
   at its established layout. Do not promise support for prefetcher, Galaxy or
   other paths outside the existing auto-shard entry point's scope.
6. Log the resolved selection once per model and document usage, scope and
   limitations. No automatic residency fallback or new capacity predictor.

Primary files are `act_layout.py`, `model_auto_shard.py`, both decoder modules,
`rmsnorm_auto_shard.py`, reference/optimized attention and MLP, the auto-shard demo
and the optional arguments on `common.create_tt_model`. Shared APIs must retain
compatible defaults for callers outside auto-shard.

## Verification and completion

CPU tests cover parsing/defaults, explicit-input precedence, enum/string modes,
freezing across environment changes, propagation to replicas, and real execution
wiring with a fake runtime. Exercise single-chip/no-op collective boundaries and
all three decoder residual paths. Check Gemma and optimized modules as well.
These tests establish control flow and requested configs, not kernel legality.

On configured accelerator hardware, run both policies on the same supported
workload and fixed mesh with the same precision/sampling settings. Check actual
memory configs at controlled boundaries, numerical agreement with the baseline,
and trace capture/replay. Include single-chip and multi-chip cases plus a prefill
regression. An L1 allocation failure must be visible, without silent DRAM fallback.
Record hardware/runtime/model identifiers and commands.

Host implementation is complete when CPU checks pass and the code review finds
no remaining policy bypasses in the declared scope. Hardware acceptance remains
pending until the checks above run. Do not describe unmeasured L1 performance or
hardware correctness as verified.

## Review gate

Two independent verification agents review this plan and the
[long-term plan](long-term-plan.md) against the repository before implementation.
Resolve blocking findings in the plans first. Their agreement authorizes starting
the implementation under the user's instruction, not a claim of hardware proof.
Review outcomes and validation evidence belong in [verification.md](verification.md).
