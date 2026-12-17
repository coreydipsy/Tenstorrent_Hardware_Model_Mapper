# Decode attention activation placement: capability plan

## Objective and scope

Make the reference Auto-Shard decoder's attention activation placement explicit,
executable, and independently testable. This is capability work, not a new
latency calibration or a claim that every attention temporary can remain in L1.
The KV cache, weights, and prefill are separate capabilities. Keep the existing
DRAM path and numerical gates intact.

The first deliverable is a batch-1, single-chip manual choice between the
existing DRAM path, the validated attention-L1 path that stages QKV through
DRAM, and a direct-L1 QKV path with its actual numerical status recorded. Expand
to multiple chips and the optimized backend only after their individual
contracts are checked.

## What exists and what failed

`act_layout.py` already provides attention DRAM/L1 residency and interleaved or
width-sharded local layout. `attention_auto_shard.py` applies that policy to the
decode projection input/output and stages tensors into head-creation kernels.
`attention_local_layout.py` plans a width-sharded QKV and Wo projection with a
core grid and a conservative L1 tensor envelope. The automatic block registry
uses the QKV-in-DRAM variant for L1 attention; two width-sharded attention
candidates require an experimental quality opt-in. The paged SDPA output is
currently requested in DRAM, and KV cache placement is fixed by the existing
kernel contract.

The original direct L1 QKV path was not strictly equivalent to the DRAM path on
Qwen2.5-1.5B. The first failed checked attention stage was paged SDPA
(PCC 0.93496, NRMSE 0.35664). BF16 L1 QKV and moving only the QKV output to
DRAM did not resolve it. Staging both QKV input and output through the baseline
DRAM/BF8 path passed that first-block diagnostic exactly. Separately, the
width-sharded Wo matmul had a smaller accumulation-order difference; output
block width 2 passed the unchanged full-decoder gates on the tested models.
These are different problems and must be investigated separately.

## Implementation sequence

1. **Record the actual tensor contract.** For DRAM, L1 interleaved, and L1
   width-sharded manual policies, trace each decode boundary: attention input,
   raw QKV projection, QKV reduce, BF16 head staging, head split, rotary, paged
   SDPA input/output, concat, Wo input/output, collective, and returned
   activation. Record dtype, local layout, memory location, mesh distribution,
   and any conversion. Distinguish intended DRAM staging from accidental
   fallback. Add assertions only at boundaries the selected policy controls.

2. **Isolate direct-L1 QKV divergence using the existing stage diagnostic.**
   Hold checkpoint, recorded tokens, precision, projection weights, mesh, and
   page table fixed. Compare raw QKV matmul output before any collective or
   cast, then each downstream stage. Test the existing DRAM path, L1 input and
   output, and the already-tested output-only DRAM control. Inspect the actual
   matmul program and dtype chosen by TTNN. Determine whether the difference is
   caused by input conversion, the matmul program/accumulation, output rounding,
   or a later operator. Do not infer a cause solely from the first stage that
   fails a threshold.

   First try a controlled same-program comparison before changing kernels:
   identify the DRAM baseline's actual decode QKV matmul program and compute
   kernel settings, then determine whether TTNN accepts an explicit equivalent
   program with L1 input and output. The current Auto-Shard DRAM call leaves
   `program_config` unspecified, so first check that an explicit DRAM control
   matches the original DRAM baseline; the older model's DRAM-sharded config is
   not automatically that baseline. Run DRAM and direct L1 with the same
   supported program, weights, dtype, input values, and output precision; vary
   only memory placement. Confirm the resulting tensor memory configs and
   compiled operation, because supplying the same Python settings does not by
   itself prove identical hardware execution. If compiled identity cannot be
   established, label the trial a matched explicit configuration rather than
   the same kernel. Compare raw QKV output before
   all-reduce or BF16 staging, then downstream stages. If TTNN rejects this
   combination, record the API/kernel constraint instead of introducing a new
   kernel. If it runs but differs, test the input conversion and output rounding
   separately. A matching first block is only a diagnostic result; full-decoder
   gates still govern strict admission.

3. **Make the smallest source change supported by that diagnosis.** If a
   supported program setting or conversion sequence preserves direct L1
   placement and passes the current gates, put it behind the existing attention
   policy, with geometry/capacity checks and no model-name special case. If the
   arithmetic is inherently different but functional, keep direct L1 as a
   separately named manual experimental option; do not silently identify it
   with the strictly admitted path or extend the current width-shard quality
   exception to it. A new kernel is a later option only if existing TTNN
   programs cannot provide the required behavior.

4. **Complete the remaining decode boundaries one at a time.** Check whether
   the existing paged SDPA and head/concat operators support L1 output for the
   tested geometry. If supported, expose an explicit output choice and validate
   the conversion and lifetime behavior. If the kernel requires DRAM, record
   that as a required staging boundary. Keep QKV, Wo, and SDPA choices
   distinguishable in logs so that requesting attention L1 does not imply that
   every stage or the KV cache is in L1.

5. **Validate each admitted capability.** Start with one Qwen2.5-1.5B chip:
   stage snapshots, full decoder across all layers and 128 recorded tokens,
   eager/trace agreement, KV-page checks, ordinary generation, and actual
   memory-config observations. Keep PCC >= 0.999 and NRMSE <= 0.05 as the
   strict admission gate. Use the existing TinyLlama, Qwen2.5-7B, Mistral-7B,
   and Qwen3-8B checkpoints to test different dimensions and attention shapes
   where supported. Record numerical failures and capacity rejections rather
   than broadening the supported scope by assumption.

6. **Expand execution coverage.** Recheck QKV bias and collectives on 1x4 and
   2x2 meshes, then batch size and optimized attention in separate increments.
   Each increment needs its own geometry, memory, numerical, and trace checks.
   Prefill and KV-cache residency remain separate work items because their
   tensor sizes and kernel contracts differ from decode activations.

## Acceptance criteria

- A manual policy either executes the requested supported placement and reports
  observed tensor configs, or fails with a specific unsupported/capacity reason.
- The direct-L1 QKV path has a documented stage-level numerical result; strict
  admission is claimed only if the unchanged full-decoder gates pass.
- Conversion and staging costs are visible in the execution trace. No path
  silently reranks or changes the requested policy.
- A supported width-sharded Wo path retains output block width 2 only where its
  geometry and hardware validation apply; it is not treated as a universal
  numerical rule.
- Existing DRAM and validated QKV-in-DRAM attention paths continue to pass
  regression tests. Automatic cost-model eligibility changes only after a
  distinct candidate is admitted and calibrated for its exact execution path.

## Progress (2026-11-25)

The matched explicit-program experiment is complete for Qwen2.5-1.5B on one
chip. Direct interleaved L1 QKV matched DRAM exactly in the first attention
block and in all 255 strict eager full-decoder snapshots over 128 recorded
decode tokens. The apparent DRAM eager/trace failure was caused by stale
diagnostic copies from the pre-capture compile run. After correcting that
instrumentation, both DRAM and direct L1 passed exact trace replay at all 255
checks. The program choice is now used by the manual direct-L1 path; automatic
eligibility has not changed. See
`experiments/placement_throughput/attention_fix_results/direct-l1-qkv-explicit-20261125.md`.
The path from this manual capability to automatic selection is specified in
`docs/data-placement/direct-l1-qkv-auto-selection-plan.md`.

## Evidence and files

- Runtime path: `models/tt_transformers/tt/auto_shard/attention_auto_shard.py`
  and `attention_local_layout.py`.
- Existing diagnostic: `experiments/placement_throughput/attention_stage_diagnostic.py`.
- Direct-L1 QKV failure: `experiments/placement_throughput/attention_fix_results/qwen25-15b-attention-fix.md`.
- Wo block-width result: `experiments/placement_throughput/attention_fix_results/qwen15-attention-shards/block2-validation/README.md` and
  `cross-model-block2/README.md`.
