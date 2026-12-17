# Plan: independent activation residency by tensor role

Status: implemented and validated locally, based on `db301f58f9`.
Independent source-based review found no blocking issue. No performance measurements or
cost-model changes are part of this milestone.

## Goal and scope

Extend the existing shared decode activation policy into independent controls for
three roles:

| Role | What it controls |
|---|---|
| `residual` | Decoder-stack input/output, residual operands at joins, residual-add outputs and residual partitions |
| `attention` | Input to attention (including its preceding norm), selectable QKV/output projection intermediates, and attention-internal collectives |
| `mlp` | Input to MLP (including its preceding norm), gate/up/product/down intermediates, and MLP-internal collectives |

Each role supports DRAM interleaved or L1 interleaved, giving eight combinations.
These are tensor categories, not activation functions. Required attention
head/rotary/SDPA staging, weights, KV cache, norm statistics, prefill and the final
norm/LM-head handoff keep their existing configurations. Chip distribution and
core-sharded layouts are not additional choices here.

This reuses the current attention/MLP/decoder implementations. It does not add a
new backend or change the mathematical computation. Mixed policies introduce
explicit memory transfers; no speedup is assumed.

## Public interface and compatibility

Keep `AUTO_SHARD_ACT_MEM=dram|l1` as the shared fallback and retain its DRAM default.
Add optional role overrides:

```bash
# MLP-only L1; attention and the residual stream stay DRAM.
AUTO_SHARD_ACT_MEM=dram AUTO_SHARD_MLP_MEM=l1

# Independent explicit choices.
AUTO_SHARD_RESIDUAL_MEM=dram AUTO_SHARD_ATTENTION_MEM=l1 AUTO_SHARD_MLP_MEM=dram
```

Python construction continues to accept `auto_shard_residency="dram"` or `"l1"`.
Extend the immutable policy to support:

```python
ActivationResidency(residual="dram", attention="dram", mlp="l1")
```

Also accept a mapping on the existing argument, for example
`auto_shard_residency={"residual": "dram", "attention": "dram", "mlp": "l1"}`.
Only `memory`, `residual`, `attention`, and `mlp` are valid mapping keys.

Resolution order:

1. An explicit policy, string or mapping wins over all environment settings.
2. With no explicit input, role environment overrides win over the legacy shared setting.
3. Missing role values fall back to the shared setting, then DRAM.

For an explicit mapping, omitted roles inherit its `memory` field (default DRAM),
not environment values. Invalid values, roles or unknown keys fail during host
preparation before a device is opened. The resolved immutable policy is shared
by replicas and fixed before layer construction and trace capture.

Preserve the existing `ActivationResidency("dram")` positional form and `memory`
fallback field. New optional role fields resolve to concrete values during
construction. Helpers gain a role argument defaulting to `residual`; uniform
callers keep identical behavior. Compatibility query `l1_activations()` means all
three effective roles are L1. Logs show all effective roles for a mixed policy.

## Boundary contract

A module produces its output in its own role's memory. The decoder owns the
handoff back to the residual stream:

```text
residual memory
  -> attention_norm writes attention memory
  -> partition / attention compute in attention memory where selectable
  -> attention output converted to residual memory
  -> residual add writes residual memory
  -> ff_norm writes MLP memory
  -> partition / MLP compute in MLP memory
  -> MLP output converted to residual memory
  -> residual add writes residual memory
```

Decoder handoff gathers may write residual memory directly. Explicit enforcement
must still follow them because missing/size-one axes return the input unchanged.
Stack-fractured and within-block fused-residual paths skip those gathers and must
perform the same memory handoffs explicitly. Memory conversion preserves dtype,
shape and chip distribution; it must not gather tensors or free caller-owned
aliases. No-op conversion returns its input without allocating.

The norm feeding a module belongs to that consumer's role. Residual partitions
on fused paths still use residual memory. All additions receive operands in
residual memory and explicitly request residual output memory.

## Gemma's overridden forward path

Gemma needs explicit handling rather than relying on the parent forward:

- Attention input norm and input partition use attention memory.
- Attention output/gather remain in attention memory until its optional post-attention norm.
- That post-attention norm writes residual memory, followed by explicit join enforcement.
- The pre-MLP norm and MLP partition use MLP memory.
- MLP output/gather remain in MLP memory until its optional post-MLP norm.
- The post-MLP norm writes residual memory, followed by explicit join enforcement.
- Missing optional norms still get the same explicit residual join conversion.

This defines normalization ownership even when roles differ. Keep the existing
Gemma ordering and residual-distribution choices unchanged.

## Files to change

| File | Planned work |
|---|---|
| `act_layout.py` | Immutable role fields, strict resolution, mapping/env inputs, role-aware config/conversion helpers and useful policy description |
| `model_auto_shard.py` | Explicit residual role at stack entry and resolved-role logging; existing final handoff unchanged |
| Both attention modules | Use the attention role at input and selectable projection/collective outputs |
| Both MLP modules | Use the MLP role at input and intermediates/output |
| `decoder_auto_shard.py` | Separate norm/partition configs; enforce module-to-residual handoffs in replicated/fused/stack-fractured paths |
| `decoder_gemma_auto_shard.py` | Apply the Gemma contract above, including optional-norm fallbacks |
| Residency CPU tests | Parsing/compatibility, all role combinations, all decoder paths, Gemma and module ownership assertions |
| Synthetic decoder harness | Accept mixed policy, instrument consumer roles and residual joins, keep kernel-required staging separate |
| Documentation | Usage examples, detailed change guide, review and validation evidence |

The demo and `common.create_tt_model` already carry a policy object. Reuse their
current propagation instead of adding parallel arguments. RMSNorm already accepts
an output config; no new normalization implementation is necessary. No cost-model,
mesh-selection, weight-cache or generic collective semantics changes are planned.

## Validation and completion

1. CPU tests: preserve existing uniform cases; test all eight combinations,
   explicit-input precedence, per-role fallback, invalid inputs, frozen replicas,
   dtype/alias preservation and no-op transfers. Exercise all decoder residual
   paths and Gemma with/without its optional norms. Inspect each consumer's input,
   norm/linear output and both operands/output of every residual join.
2. Real hardware: on the same idle-guarded single chip, test all eight policies
   through the actual decoder using synthetic weights and the normal rotary/
   performance profile. Use four changing-input eager/trace steps per combination
   and both reference/optimized modules. Compare against CPU math and each
   implementation's all-DRAM baseline; inspect actual tensors by role.
3. Run the three nontrivial single-role-L1 policies through 36 changing steps to
   cross the KV page boundary. Both backends are desirable if the short matrix passes.
4. Preserve old evidence and its exact source snapshots. Record all attempts and
   failures, source/runtime identifiers, policy fields and thresholds. Keep CPU
   control-flow proof distinct from hardware proof. Do not silently fall back to
   DRAM when a requested L1 allocation fails.

Success means each role can be independently selected, module boundaries preserve
the role contract, uniform settings remain compatible, and targeted checks pass.
This opens capability without claiming multi-chip/Gemma hardware support, general
L1 capacity safety, performance improvements or automatic selection.

## Review record

Agent `verify_granular_plan` reviewed the plan against the actual source and
agreed with no blockers before implementation began. It confirmed normalization
output support, fixed policy propagation, explicit boundary requirements and
Gemma's separate ordering. Its cautions are reflected above: preserve aliases,
inspect intermediate tensors by role, retain optional-norm semantics and scope
hardware claims to tested configurations. Post-implementation review and test
results will be appended after completion.

## Completion record

The verification agent approved the implementation without blocking defects and
independently ran all 28 CPU tests successfully. It checked policy precedence,
consumer-owned norms, every residual path, Gemma's optional branches and prefill
compatibility. Hardware then passed all 24 planned configurations, including
matched long-run baselines for both backends: 352 eager steps and 352 trace
replays, identical to all-DRAM baselines. See the
[hardware report](../../experiments/activation_residency/GRANULAR_RESULTS.md).

Final independent evidence review also approved: all 15 source hashes and 24 raw
report hashes matched, the exact matrix and 4,048 role-memory observations were
verified, and every recorded launch succeeded.
