# Completing automatic direct-L1 attention placement

## Current evidence and question

The direct-L1 QKV policy is implemented and strictly admitted for Qwen2.5-1.5B
on one chip and a 1×4 mesh. Its one-chip profile passed held-out validation.
The 1×4 frozen profile did not: at a 768-token prompt it selected direct L1,
while automatic execution had 6.86% median regret versus DRAM. No 1×4 profile
was promoted. Existing numerical thresholds and the 3% performance admission
gate remain unchanged.

The 1×4 failure needs diagnosis before fitting a different model. The frozen
profile predicts direct L1 at 17.167 ms. Five manual direct-L1 runs measured
17.187 ms median; five automatic runs selecting the same policy measured
18.039 ms median. Their recorded identity, layout, weights, token positions,
history feature, and 127-step timing window agree. Some automatic runs were
fast, while others had high per-step medians or long-tail steps. This is
consistent with run variability, but does not rule out an execution-path issue.

## Milestones

1. **Paired diagnostic on the existing 1×4 identity.** In a fresh diagnostic
   directory, run eight balanced repetitions at 768 tokens of DRAM, L1 with
   QKV in DRAM, direct L1, and automatic selection from the frozen provisional
   profile. Use the same checkpoint, prompt, forced token trajectory, host
   sampling, mesh, kernel configuration, and 127 timed steps. Alternate order
   to reduce drift bias. Preserve raw per-step times, the selected policy, and
   immutable run metadata. A known ETH topology-heartbeat failure may retry
   up to three times with every failed attempt archived; other failures stop.
   This is a diagnostic, not validation or a source of fit coefficients.
2. **Classify the 768-token issue.** Compare automatic versus manual direct-L1
   paired run times and per-step distributions. If there is a repeatable
   automatic-path penalty, trace the plan binding and execution path before
   fitting. If automatic and manual agree but DRAM wins, revise the local
   latency model using *new development* contexts and repetitions. If the
   differences are dominated by unstable runs, repeat the paired diagnostic
   in a clean window and record uncertainty. Do not refit to the old held-out
   rows or relax the existing gates.
3. **Fresh calibration and 1×4 validation.** After a justified code/model
   change, create a new study directory and source identity. Run
   probe → admit → collect → fit → validate → smoke. Freeze coefficients before
   new held-out contexts. Confirm the selected policy is the one executed.
   Keep DRAM eligible if no matching profile is available.
4. **Scale model size and family.** Start with the installed Qwen2.5-7B
   checkpoint on 1×4, since the current local selector supports that model.
   Then probe Qwen2.5-14B-Instruct for memory and kernel feasibility; its
   checkpoint is present, but the local selector's model allowlist must be
   extended only after admission and execution validation. Probe Qwen3-8B
   or Mistral-7B-Instruct-v0.3 as a different family after confirming their
   decoder and local-layout contracts. Each model needs its own exact profile,
   admission, frozen fit, held-out validation, and smoke. No 1.5B coefficient
   extrapolation is allowed.
5. **Joint mesh evaluation.** Calibrate 2×2 separately, then compare 1×4 and
   2×2 complete plans under matched workloads. Test that the joint selector
   uses each mesh's exact validated profile, with analytical DRAM fallback on
   uncalibrated meshes. This tests topology selection; TP/DP tradeoffs need a
   separately validated DP-capable execution path.

## Plan verification

The diagnostic does not alter `block_placement.py`, its worker, the local
candidate registry, numerical gates, or the frozen profile. Its measurements
are stored outside the calibration study so they cannot enter `fit()` or
`validate()` accidentally. The existing `run_child()` retains the hardware
lock, device-owner check, and exact result hashes. The installed UMD's 50 ms
heartbeat check is compiled in; bounded retries account for intermittent
failures without modifying the shared runtime. The larger-model order follows
the current `block_execution.py` Qwen2.5-1.5B/7B allowlist and the checkpoints
verified on this machine.

## Queued capability work (27 November 2026)

The detached `direct_l1_admission_queue.py` waits for the paired diagnostic
report and its exact source identity before using hardware. It then runs
serial probe and numerical admission for three fresh studies: Qwen2.5-1.5B on
2×2, Qwen2.5-7B on 1×4, and Qwen2.5-7B on 2×2. Each compares DRAM, L1 with
QKV in DRAM, and direct-L1 QKV. The queue waits for the existing hardware lock
and device owners, archives at most three known Ethernet-heartbeat retries,
and stops on other failures. It does not collect latency, fit coefficients,
validate held-out workloads, or promote a profile; those remain gated on the
paired diagnostic and full source-stable calibration.

The larger installed Qwen2.5-14B-Instruct, Qwen3-8B, and Mistral-7B-Instruct-v0.3
checkpoints have different model dimensions or decoder families. Their current
automatic local-placement eligibility is not established by the three queued
studies. Probe model construction and kernel/layout feasibility first, then
extend the explicit allowlist only after successful admission.

The first queued 2×2 Qwen2.5-1.5B probe passed, but its DRAM baseline failed
in fabric reduce-scatter routing before any L1 candidate ran. The queue stopped
and preserved the failure as documented in
[`results/direct-l1-qwen15-2x2-baseline-failure-20261127.md`](results/direct-l1-qwen15-2x2-baseline-failure-20261127.md).
The completed eight-pair 1×4 diagnostic is in
[`results/direct-l1-qwen15-1x4-paired-20261127.md`](results/direct-l1-qwen15-1x4-paired-20261127.md).
No further hardware job is running from this queue.

The Qwen2.5-7B 1×4 admission is being run separately after the 2×2 blocker;
it has its own log and stops on baseline/device failure. A prior Qwen2.5-14B
four-chip attempt recorded DRAM out-of-memory while loading the baseline
(`experiments/placement_throughput/attention_fix_results/larger-models/qwen25-14b/baseline-failure.json`),
so 14B should not be queued for another full study without a memory-feasibility
change. The installed checkpoint alone does not remove that blocker.

## Unattended follow-up (27 November 2026)

The serial `direct_l1_overnight.py` supervisor waits for the active Qwen2.5-7B
1×4 admission to exit. It requires a completed DRAM baseline, then repeats the
eight-pair Qwen2.5-1.5B 768-token diagnostic in a fresh directory to check
whether the automatic/manual timing gap recurs. If Qwen2.5-7B direct L1 passed
strict admission, it runs 1×4 development collection, freezes a fit, validates on the
held-out lengths, and runs a smoke test only if validation promotes the profile.
The source identity, timing boundaries, numerical thresholds, and 3% selection
gate remain unchanged. Known Ethernet-heartbeat failures may retry at most three
times with archived attempts; other failures stop. It does not retry the failed
2×2 DRAM baseline, attempt the previously out-of-memory 14B model, or admit a
different decoder family without its kernel/layout checks.

## Overnight outcome (28 November 2026)

The Qwen2.5-7B 1×4 DRAM baseline trace failed its strict logit gate at token
128, before any L1 candidate ran. Its PCC/NRMSE exactly match the earlier
wide-model baseline trace failure. The admission queue and dependent overnight
supervisor stopped. No paired repeat, development collection, fit, validation,
or smoke ran. The evidence is in
[`results/direct-l1-qwen7-1x4-baseline-trace-failure-20261127.md`](results/direct-l1-qwen7-1x4-baseline-trace-failure-20261127.md).
Next, isolate the existing Qwen7B eager-versus-trace baseline discrepancy
before trying to calibrate local placement on that model. Separately, the
Qwen1.5B automatic/manual timing gap still needs an execution-path diagnosis;
the stopped pipeline did not add evidence about it.

The root-cause diagnostic on 28 November isolated Qwen7B's trace mismatch to
the admission harness's per-shard KV-cache restoration. Whole-mesh restoration
recovered all 224 saved cache shards and made capture/replay/eager snapshots
bitwise equal in an isolated DRAM test. See
[`results/qwen7-trace-restoration-diagnostics-20261128.md`](results/qwen7-trace-restoration-diagnostics-20261128.md).
The measurement worker was updated and a fresh 1×4 Qwen7B probe/admission
started under the new source identity; old rejected runs are retained as
diagnostic evidence and are not reused for calibration.

The Qwen2.5-1.5B paired repeat uses the old frozen profile only as a
non-calibration diagnostic. Its fresh diagnostic manifest records the repaired
worker hash and both old and new measurement-source identities; the original
study and profile remain unchanged. The serial supervisor now waits for the
active heartbeat-retry admission process before starting that repeat. Hardware
jobs remain serial and the new Qwen7B study alone can supply Qwen7B calibration
data after admission.

## Fresh admission correction (28 November 2026)

The first fresh Qwen7B 1×4 admission still failed its DRAM trace at token 128
with the original PCC 0.195347 and NRMSE 1.127928. The worker's new branch had
used `target.shape[1]` to recognize sharded heads, but TTNN reported the local
cache shape, so the branch fell back to the old per-device restore. The isolated
diagnostic's unconditional whole-mesh copy had passed. The worker now chooses
whole-mesh restoration from the actual attention sharding plan when all devices
hold head shards, and records the chosen strategy and shapes. The rejected study
and stopped supervisor are retained; a fresh source-identity study is required.
The new `qwen7-1x4-sharding-restore-20261128` study passed the production DRAM
trace check at 128 tokens: all 675 compared logits/cache snapshots were exact,
including logits PCC 1.0 and NRMSE 0.0. Its run record confirms the local
cache shape `[64,1,64,128]`, four attention head shards, and `whole_mesh`
restoration. The remaining admission and calibration stages are still running.

The complete Qwen7B admission accepted DRAM and the safer L1 attention path at
both 128- and 2048-token prompts. Direct-L1 QKV failed its unchanged strict
eager numerical gate at `hidden/191/11/device0` (PCC 0.998658, NRMSE 0.052231;
required PCC >= 0.999 and NRMSE <= 0.05). It is excluded from Qwen7B
calibration. The Qwen1.5B paired timing repeat started after admission. Once
that finishes, the serial follow-up will collect, fit, and validate Qwen7B
latency using only the two admitted candidates; smoke runs only if validation
promotes a profile.

The frozen Qwen7B 1×4 study subsequently passed held-out validation and a
256-token ordinary-generation smoke for the two admitted candidates. Its
selected local policy matched the measured best at 256, 768, and 1536 tokens;
the 256- and 1536-token ranges remain inconclusive near ties. The Qwen1.5B
paired repeat did not reproduce a stable automatic-path slowdown. A fresh
Qwen7B 2×2 probe passed, but its first DRAM baseline trajectory reproduced
the earlier fabric forwarding-route failure, so topology comparison remains
blocked. Full results are in
[`results/qwen7-placement-validation-20261128.md`](results/qwen7-placement-validation-20261128.md).

The separate Qwen7B 1×4 width-sharded admission found that the registered
experimental candidates' 256 KiB attention tensor budget is too small for
Qwen7B's 268,544-byte per-core envelope. A manual 320 KiB budget ran and
replayed exactly at short and long prompts, but differed substantially from
DRAM under the strict numerical checks. It was not admitted to automatic
selection or calibrated. Details are in
[`results/qwen7-width-placement-diagnostics-20261128.md`](results/qwen7-width-placement-diagnostics-20261128.md).
