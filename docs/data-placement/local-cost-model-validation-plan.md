# Local placement cost-model validation and calibration plan

**Status:** the local-cost equation, guarded fit, four-cell attention
calibration, frozen prompt-length holdout, and one full-plan smoke are
complete. A follow-up role study has selector regret within the updated 5%
practical target on its four measured Qwen2.5/1x4 cells. Cross-model local
eligibility is still incomplete: some policies are absent from the model
allowlist without having been hardware-admitted, and the 2x2 Qwen2.5-7B
attention study contains a greater-than-5% ranking miss for direct-L1 QKV.

## Implementation and fresh pilot status (2026-11-30)

`local_analytical.py` now reports a signed latency breakdown for DRAM traffic,
local layout traffic, attention-L1 operator cost, direct-QKV operator cost,
and launch/synchronization cost. The uncalibrated values preserve the previous
190-GB/s byte estimate exactly; the new operator and launch terms default to
zero. The joint selector consumes only validated, exact-source profiles. The
fitting utility requires both prompt groups in at least four model/mesh cells
and always writes `validated: false`, so a calibration fit cannot become a
runtime profile without a separate held-out evaluation.

The fresh source-matched pilot ran five paired repetitions of DRAM,
attention-L1/QKV-staged-through-DRAM, and direct-L1-QKV on Qwen2.5-1.5B, 1x4,
256-token prompt, 128 generated iterations. All 15 runs completed; the
prediction dump confirmed the exact pinned complete plan for each run. These
timed runs did not install the per-layer observer (which would alter timing).
Measured median TPOT was 16.79 ms for
DRAM, 16.87 ms for staged L1, and 17.11 ms for direct-L1 QKV. The selector
still ranks direct-L1 QKV first: its predicted delta is -0.068 ms, while its
measured paired median delta is +0.31 ms (95% paired-bootstrap interval
-0.96 to +0.71 ms). Median selector regret is 1.91%, but the paired-bootstrap
95% interval is 1.42% to 7.60%; the candidate intervals overlap and the
measured winner is uncertain. This repeats the pilot's wrong-sign signal and
does not justify coefficient fitting from this cell.

Artifacts are in
`experiments/placement_throughput/generated/local-cost-model-v1-qwen15-1x4-pilot-20261130/`.
The study is not a validated profile and does not change automatic selection.

## 1. Goal and scope

Measure whether joint Auto-Shard's local-placement latency estimates correctly
rank supported candidates, and identify which cost terms need correction if
they do not. This is a performance-model study. It is separate from the
experimental quality decision for direct-L1 QKV and does not change numerical
admission thresholds.

The first study is deliberately fixed to four-chip, TP=4, DP=1 execution:

| Model | Mesh |
|---|---|
| Qwen2.5-1.5B | 1x4 |
| Qwen2.5-1.5B | 2x2 |
| Qwen2.5-7B | 1x4 |
| Qwen2.5-7B | 2x2 |

This compares local choices within a fixed model/mesh/weight-sharding context.
It does **not** establish TP-versus-DP accuracy or generalization to other
mesh sizes. Expand to DP and additional model families only after this fixed
scope has a repeatable protocol and interpretable results.

## 2. What the current predictor estimates

For each complete plan, the joint selector currently estimates:

```text
predicted plan time = existing analytical DRAM decoder cost
                    + local activation-traffic correction
```

The base estimate already prices model compute and cross-chip communication
for the selected mesh and attention/MLP weight placements. The local term must
therefore be a difference from that DRAM baseline; it must not add the whole
decoder compute or collective cost again.

In `local_analytical.py`, the current correction is a first-order byte model.
Let `A = 32 * dim * bytes_per_element` be the padded activation bytes per
layer and let `BW = 190 GB/s`. It approximates the role correction as:

```text
delta_roles = (boundary_transfers + layout_transfers - DRAM_transfers_saved)
              * A * layers * decode_steps / BW
```

The direct-L1-QKV candidate additionally subtracts the estimated DRAM traffic
for QKV input/output staging, using the padded hidden and QKV widths. The
candidate uses a different projection program. Its compute-time difference,
launch/synchronization effects, and any bandwidth departure from the fixed
190-GB/s assumption are not directly measured by this analytical term. The
pilot's wrong-sign direct-L1 delta shows that traffic alone is not an adequate
cost model for this candidate.

The refined local model should represent the change from the same DRAM plan as
four explicit pieces:

```text
T_complete(plan) = T_analytical_DRAM(mesh, TP/DP, weight placements, workload)
                 + ΔT_local(plan)

ΔT_local = ΔT_DRAM-transfers
          + ΔT_L1/NoC-transfers
          + ΔT_kernel-compute
          + ΔT_launch-and-sync
```

The terms are signed differences relative to DRAM. Moving an activation to L1
can reduce DRAM traffic while increasing local NoC traffic or selecting a
slower kernel. `ΔT_kernel-compute` means the measured/predicted time difference
of the affected operator implementation (for example, the direct-L1 QKV
projection kernel), not another copy of the model's total FLOPs. Keep
cross-chip communication in `T_analytical_DRAM`; do not price it again in the
local correction unless a local layout specifically adds a separately
identified on-chip transfer.

Use 190 GB/s as an initial DRAM prior, not a calibrated effective rate for
every transfer. Estimate effective rates and kernel terms from hardware
observations. End-to-end candidate deltas are the final check; they cannot by
themselves uniquely distinguish bandwidth from kernel time, so collect
separate diagnostic operator/transfer timings when attribution is needed.

An exact, source-matched validated local profile may provide measured local
latency corrections. A profile from an earlier source snapshot is exploratory
evidence only; do not use it as validated calibration for the current source.

## 3. Candidate set

Start by changing attention placement only, so observed latency differences
are attributable to the feature under study. Keep residual and MLP activation
placement in DRAM and hold attention/MLP weight placements fixed for every
candidate within a model/mesh/workload block:

1. `r_dram__a_dram__m_dram` — DRAM baseline.
2. `r_dram__a_l1__m_dram` — attention activation in L1, with QKV staged through
   DRAM.
3. `r_dram__a_l1_qkv_l1__m_dram` — attention activation and QKV projection
   input/output in L1.

The third candidate remains experimental and requires
`AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY=1`. That opt-in allows only the
designated candidate through its quality-tolerant admission path. Keep the
strict PCC/NRMSE checks and their recorded outcomes unchanged. Do not rerun the
quality study as part of this cost study.

Before collecting timings, confirm the exact local candidate policy and
weight placements are pinned and observed in the constructed model. If current
interfaces cannot force a candidate while preserving the same TP/weight plan,
add a narrow benchmark-only plan override or candidate filter. Do not silently
fall back to manual module settings that bypass the runtime validation of the
complete plan.

## 4. Matched hardware protocol

### Freeze each comparison block

Within a model, mesh, prompt, and repetition block, keep all of the following
identical:

- Checkpoint and model/runtime source identities.
- Physical device order, mesh topology, TP/DP and attention/MLP weight plans.
- Prompt token IDs, batch size, precision, program/trace configuration and
  page/KV settings.
- Requested output length and sampling path.
- The latency boundary and warmup policy.

Use batch 1, DP 1, 128 generated decode iterations, EOS stopping disabled,
reference backend, the validated trace mode, and the same sampling policy for
all performance candidates. **The current local-selector scope requires host
sampling**, so include that path in every matched performance run; its overhead
is shared by the candidates. Do not mix in device sampling or use the separate
teacher-forced NLL runs as latency data. Use a fixed prompt file and record its
SHA-256 plus tokenized prompt lengths. If selector support later expands to a
different sampling path, validate that path as a separate study scope.

Run every candidate in a fresh process. Keep caches separate by both model and
mesh shape. The runtime calls both a 1x4 and a 2x2 four-chip mesh `N150x4`, so
sharing a tensor cache between those shapes can load incompatible mesh-mapped
weights and crash before model execution. Use distinct `TT_CACHE_PATH`s such
as `.../Qwen2.5-1.5B/1x4` and `.../Qwen2.5-1.5B/2x2`.

Use `FABRIC_1D_RING` for 1x4 and `FABRIC_2D` for 2x2. Acquire the shared
hardware lock and verify no other process owns the devices before each run.
Run serially. Retry only identified transient Ethernet-heartbeat failures,
with a bounded retry count and a separate log per attempt. Stop if the DRAM
baseline fails, device health is questionable, or a failure/hang has no
identified cause. Do not interpret infrastructure failures as candidate
latency misses.

### Repetitions and workload split

Use a small pilot of three paired repetitions at one medium prompt length to
check run stability and the full protocol. If the paired spread is comparable
to candidate differences, expand to five or more paired repetitions. Randomize
candidate order inside each repetition block after confirming that the DRAM
baseline works; this reduces thermal/order bias. Save every raw timing.

For an initial calibration/validation split, use fixed prompt-length groups:

- Calibration set: prompt lengths 256 and 768.
- Held-out set: prompt length 1536, not used to choose coefficients or
  candidate filters.

All prompts still request the same 128 decode iterations. These lengths probe
whether context-dependent baseline costs distort the local ranking. The
held-out length is evaluated only after the predictor or any fitted correction
has been frozen. Later cross-model validation should also hold out a model or
model/mesh cell; the two Qwen families in this initial matrix are not enough to
claim broad family generalization.

## 5. Prediction capture and measurement boundary

Before each device is opened, save the complete candidate list and each
candidate's predicted components:

```text
mesh/TP/DP, attention weight placement, MLP weight placement,
local candidate, analytical DRAM baseline, local correction,
predicted complete-plan cost, selector rank, and rejection reason if any
```

Record the selected complete plan and verify at runtime that the observed
attention/MLP weight placements, attention residency, QKV input/output
memory, and per-layer QKV program match that plan. There must be no independent
post-open reranking.

Compare like with like. The cost-model objective is an end-to-end workload
cost, while the block profile reports steady-state decode TPOT excluding
decode iteration zero. Capture the exact same phases from the measured run as
the predictor's objective. If the implementation only exposes TPOT, derive a
predicted TPOT from the model using the same timed-step count and document the
conversion. Audit the current `decode_steps` versus timed-iteration convention
before fitting; do not hide an off-by-one or include prefill in one side only.

Also report the paired local delta relative to DRAM:

```text
measured_delta(candidate) = measured_time(candidate) - measured_time(DRAM)
predicted_delta(candidate) = predicted_time(candidate) - predicted_time(DRAM)
```

This isolates the local term from the existing TP/weight-placement baseline.
Report full-plan error too, because a correct local delta does not by itself
prove the overall analytical mesh/TP/DP estimate is accurate.

## 6. Metrics and decision rules

Report separate metrics for absolute prediction and choice quality:

- Per candidate: median measured latency, spread and confidence interval,
  predicted latency, absolute error, and signed error.
- Local correction: predicted and measured paired deltas in milliseconds and
  as a fraction of DRAM TPOT. Avoid percent error on deltas near zero.
- Across candidates: rank correlation and top-ranked candidate agreement.
- Selector regret:

  ```text
  regret = (measured_time(selector_choice) - measured_time(measured_best))
           / measured_time(measured_best)
  ```

Use paired bootstrap intervals over repetitions (and prompts where there are
multiple prompts). Mark a measured winner as uncertain when its interval
overlaps a competitor's interval. Reuse the project's established reporting
labels: `clear_pass`, `accepted_close` when regret is at most 3%, and
`clear_miss` only when the measured evidence clearly separates the selector
choice from the better candidate. Keep the 3% rule about near-tie acceptance;
it is not a claim that every absolute latency estimate is within 3%.

**Updated practical selection target (2026-12-01):** for local-placement
selection, a plan within **5% of the measured fastest plan** is acceptable.
Exact rank agreement and precise per-operator latency prediction are not goals
when they do not change that decision. Keep reporting paired intervals, but do
not launch repeated calibration or fit new coefficients merely to resolve
ordering inside the 5% band. A case whose uncertainty crosses 5% is reported as
borderline; it is not automatically a failure. The earlier 3% labels in
historical reports remain as originally computed.

Do not claim cost-model success from a single candidate running, identical
generated text, or the selector choosing the same candidate it was instructed
to run. The model must rank candidates before measurement, and regret must be
computed against separately measured alternatives.

## 7. Attribution and calibration

Keep the existing coefficients frozen while finishing the planned calibration
matrix. The one-cell pilot already shows a wrong-sign direct-QKV correction:
`-0.068 ms` predicted versus `+0.330 ms` measured. Its median selector regret
was `1.79%`, with paired-bootstrap 95% interval `0.78%–4.69%`; candidate
intervals overlapped and Spearman rank correlation was `-0.5`. Therefore the
pilot is `accepted_close` by the median-regret convention, but the winner is
uncertain and the prediction is not yet demonstrated to rank candidates
reliably. Do not fit a new term from this one cell alone.

For attribution, maintain two distinct run types:

1. **Primary performance runs:** uninstrumented matched full-decoder runs used
   for latency and regret. Keep the same trace and host-sampling scope as the
   current local selector.
2. **Diagnostic profiling runs:** separately capture per-layer/operator
   timings for QKV projection, attention, and layout conversions, plus tensor
   shapes, program configurations, and memory configs. If operator profiling
   cannot separate DRAM and L1/NoC transfers, add small matched transfer
   microbenchmarks for those bytes/layouts. Do not treat instrumented timings
   as the primary performance result.

For each candidate, calculate static feature counts from the selected plan and
observed runtime layouts: DRAM read/write bytes, L1/NoC movement, layout
conversion bytes, affected operator shapes, kernel/program identity, and
launches/synchronizations. Fit a small shared differential model to measured
candidate-minus-DRAM deltas, for example:

```text
ΔT_local = βD * DRAM_bytes + βN * local_NoC_bytes
          + βK * operator_shape/kernel_features
          + βS * added_launches_or_syncs
```

Use the diagnostic profiles to identify or constrain the terms. Do not force
`βD`/`βN` to make every L1 move faster; effective throughput and the kernel
term must be allowed to make the total delta positive. Keep the model shared
across Qwen2.5-1.5B and Qwen2.5-7B rather than adding a per-model exception
from a single pilot.

Inspect the pilot artifacts and confirm which prompt-length group and exact
source identity it used before assigning it to the calibration split. Ensure
both planned calibration prompt groups are covered for all four model/mesh
cells; reuse pilot points only when their prompt, source, and run identity
match, and run any missing cell/prompt points. Keep these data separate from
the 1536-token held-out group.

After the full matrix, evaluate the existing byte model without refitting. If
it ranks candidates well and has acceptable selector regret, preserve it and
report its limits. If it fails, inspect the paired local deltas and diagnostic
profiles to locate the source:

1. **DRAM versus attention-L1/QKV-in-DRAM error:** inspect activation boundary
   and staging traffic assumptions.
2. **QKV-in-DRAM versus direct-L1-QKV error:** the direct projection program's
   compute and synchronization cost is likely missing; profile that path
   separately before inventing a generic coefficient.
3. **Only one mesh fails:** check mesh-specific kernel/layout conversion and
   cache/runtime identity. Do not reuse a 1x4 coefficient on 2x2 without
   held-out evidence.
4. **Absolute costs fail but paired deltas work:** investigate the existing
   cross-chip analytical baseline separately; do not distort the local
   correction to compensate for a shared baseline error.

If a correction is warranted, keep it small and interpretable. Prefer shared
physical terms (bytes moved, boundary count, QKV projection shape, core-grid
conversion) over a per-model lookup table. Fit only on calibration workloads;
keep the held-out prompts untouched. Use leave-one-model/mesh-cell-out checks
where feasible and report that four cells provide limited generalization
evidence. If the direct-QKV kernel contributes a stable cost not inferable from
bytes, model that as an explicit kernel-specific term or source-matched
calibration feature, not as a hidden fudge factor.

Freeze the fitted coefficients and source hash before scoring held-out data.
Do not refit on held-out failures. A failed held-out result should trigger a
new calibration version and a new held-out split.

## 8. Incremental execution milestones

1. **Host preflight:** test candidate enumeration, predictor output, fixed
   plan pinning, source hashes, workload identity, mesh-specific caches,
   metrics, and archive generation without touching hardware.
2. **Complete calibration matrix:** retain the completed five-pair
   Qwen2.5-1.5B / 1x4 pilot, confirm its workload/source assignment, then
   ensure DRAM and both attention-L1 candidates have matched results at prompt
   lengths 256 and 768 in every model/mesh cell. Run any missing points using
   the same paired repetitions and observer checks.
3. **Attribute costs:** use separate diagnostic profiling to estimate effective
   DRAM and L1/NoC transfer terms and per-kernel compute/launch changes. Keep
   coefficients frozen until the calibration matrix and attribution data are
   complete.
4. **Fit if warranted:** fit the shared differential model only if the data
   shows repeatable systematic error. Add host tests for every new term.
5. **Held-out evaluation:** freeze the model and source hash, then run the
   untouched 1536-token prompt group. Compute intervals, ranking, and regret;
   never refit on this group.
6. **Broaden:** add other available model families and later DP>1 or other
   mesh sizes as separate validation strata. Do not infer those results from
   this four-chip TP=4 study.

## 9. Deliverables and handoff checklist

Place a fresh study under
`experiments/placement_throughput/generated/local-cost-accuracy-<source-id>/`.
The controller should be serial, resume-safe, and write a status file after
each stage. Keep these artifacts:

- Frozen plan, source hashes, checkpoint identifiers and cache paths.
- Prompt JSON/token hashes, workload description, prediction dump and candidate
  eligibility/rejection reasons.
- One raw log and structured result per candidate/repetition, including retry
  logs and hardware-health checks.
- Joined prediction/measurement table, confidence intervals, rank/regret
  report, and a short findings document.
- Compact result archive excluding model weights, tensor caches and unrelated
  runtime build products.

Before the next agent launches hardware, they should confirm that the working
tree/source identity has not changed since the plan, confirm no other job owns
the accelerator, run the host preflight tests, and check that the selected
manual/pinned candidate path preserves all existing feasibility and
experimental-quality guards.

## 10. Current evidence boundary

The original five-pair one-cell pilot found uncertain ranking and a wrong-sign
direct-QKV delta. The fresh matched matrix below exposed that failure across
models and meshes. The subsequent prompt-length holdout accepted the fitted
attention correction for the measured attention candidate set. The role
ablation below then found that residual/MLP interactions are still not
identified well enough for full-space ranking.

## 11. Fresh calibration matrix result (2026-11-30)

The serial matrix completed **120 successful hardware runs**: three candidates,
five paired repetitions, two prompt lengths (256 and 768), two Qwen model sizes,
and both 1x4 and 2x2 meshes. Each complete decode used the same workload setup
and timing boundary for all candidates. The compact per-cell raw results,
prediction dumps, logs, summaries, and calibration input are under
`experiments/placement_throughput/generated/local-cost-matrix-v1-qwen-20261130/`.

The current selector chose direct-L1 QKV in all eight cells. Measured median
TPOTs (ms) were:

| Model / mesh | Prompt | DRAM | Attention L1, QKV staged in DRAM | Direct-L1 QKV | Selector regret |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B / 1x4 | 256 | 17.01 | 16.87 | 17.19 | 1.90% |
| Qwen2.5-1.5B / 1x4 | 768 | 16.71 | 17.10 | 17.17 | 2.75% |
| Qwen2.5-1.5B / 2x2 | 256 | 17.74 | 17.87 | 18.23 | 2.76% |
| Qwen2.5-1.5B / 2x2 | 768 | 17.81 | 18.16 | 18.04 | 1.29% |
| Qwen2.5-7B / 1x4 | 256 | 24.52 | 24.31 | 26.15 | 7.57% |
| Qwen2.5-7B / 1x4 | 768 | 24.75 | 24.57 | 26.14 | 6.39% |
| Qwen2.5-7B / 2x2 | 256 | 34.98 | 34.39 | 37.99 | 10.47% |
| Qwen2.5-7B / 2x2 | 768 | 34.74 | 34.56 | 37.94 | 9.78% |

This is a clear selector miss for the 7B direct-QKV candidate: its measured
median was 6.4–10.5% slower than the best candidate in those cells. Candidate
intervals overlap in some 1.5B cells, so the small-model winner is less certain.
The staged-L1 QKV path is competitive and was the measured median winner in
most cells.

The first shared least-squares fit estimated:

- DRAM bytes/s: 190 GB/s (kept at the existing analytical prior)
- local bytes/s: 190 GB/s (unidentified; no core-sharded candidate was measured)
- attention-L1 residual: -5.47 microseconds per layer-step
- direct-QKV residual: 8.73e-14 seconds per FLOP
- fit RMSE: 0.437 ms per timed decode step

The negative attention residual is a warning that aggregate TPOT deltas do not
identify a standalone positive kernel cost. The positive direct-QKV term is
directionally sensible, but the matrix-only fit could not be treated as a
validated ranking model. At that stage it remained disabled pending the
untouched 1536-token holdout; the next section records that subsequent
evaluation. Do not refit against that holdout.

## 12. Frozen holdout and runtime profile check (2026-11-30)

The coefficients above were frozen, and the 1536-token workload was run in a
separate directory for all four model/mesh cells: three paired repetitions
for each candidate (36 hardware runs total). No holdout result was used to fit
or change a coefficient. The fitted model selected the measured median winner
in all four cells; Spearman rank correlation was 1.0 in each cell. Median
regret was zero in each cell, and every paired-bootstrap 95% regret upper
bound was below 1.8%. Since candidate timing intervals overlap, these are
classified as **accepted close**, not claims of a statistically unique
winner.

| Model / mesh | Frozen model choice | Measured median winner | Regret | Decision |
|---|---|---|---:|---|
| Qwen2.5-1.5B / 1x4 | Attention L1, staged QKV | Attention L1, staged QKV | 0% | accepted close |
| Qwen2.5-1.5B / 2x2 | Attention L1, staged QKV | Attention L1, staged QKV | 0% | accepted close |
| Qwen2.5-7B / 1x4 | DRAM | DRAM | 0% | accepted close |
| Qwen2.5-7B / 2x2 | DRAM | DRAM | 0% | accepted close |

This accepted-close profile is written to
`experiments/placement_throughput/generated/local-cost-holdout-v1-qwen-20261201/fitted-profile-validated.json`.
It is exact-source/runtime/model/mesh matched and remains opt-in through
`AUTO_SHARD_LOCAL_COST_PROFILE`. It was refreshed after adding that variable
to the selector's recognized settings; that allowlist change does not alter
kernel execution or the cost equations. A regression test covers the setting.

The real host selector loaded the profile and enumerated the local candidates
on all four model/mesh cells. Its complete top-ranked 1.5B/1x4 plan was then
executed on hardware with the profile active: residual, attention, and MLP all
in L1; QKV staging remained on the existing DRAM path. The pinned plan was
rank 1 and completed the 28-layer decode successfully at 18.32 ms TPOT. The
separate attention-L1/staged-QKV plan also completed as a smoke, at 17.01 ms.

The profile validates the local ranking behavior over the measured
DRAM/staged-L1/direct-L1 attention choices. The general analytical byte model
and its provisional 190 GB/s local-transfer proxy still cover other legal
residency/layout combinations; those combinations were not measured in this
study. In particular, this study does not identify a core-sharded L1/NoC rate
or separate kernel time from launch/synchronization time. Do not describe the
profile as a universal latency predictor or as calibration for unmeasured
layouts. Results and prediction dumps are in the holdout directory above.

## 13. Full activation-role ablation (2026-11-30)

To check the complete selector choice, we compared five plans on Qwen2.5-1.5B,
1x4, with fixed attention/MLP weight placements, the same 1536-token prompt,
the validated local profile enabled, and five paired repetitions. This is a
follow-up diagnostic on a prompt already used as an attention holdout; it was
not used to refit or promote the profile. All 25 hardware runs passed.

| Local activation plan | Predicted TPOT (ms) | Measured median (ms) | Measured paired delta vs DRAM (ms) |
|---|---:|---:|---:|
| DRAM | 18.747 | 17.06 | 0.00 |
| Residual L1 only | 18.747 | 16.93 | -0.19 |
| Attention L1 only, QKV staged in DRAM | 18.660 | 17.30 | +0.24 |
| MLP L1 only | 18.747 | 16.86 | -0.20 |
| Residual + attention + MLP L1 | 18.573 | 16.73 | -0.25 |

The selector chose the measured median winner, all-L1, with zero median regret;
its paired-bootstrap regret upper bound was 0.12%. The all-L1 paired delta was
consistently favorable in these five runs. However, the predictor tied DRAM,
residual-only, and MLP-only because its current byte accounting cancels those
role changes. The attention-only estimate also had the wrong sign in this
block (-0.086 ms predicted, +0.24 ms measured), although its paired interval
crossed zero. The predicted rank correlation across the five candidates was
0.0, reflecting the ties and incorrect ordering. A correct top choice here is
not enough to validate the full ranking.

The preceding one-off all-L1 smoke measured 18.32 ms; the paired study's
16.73 ms median shows why one run is not a suitable ranking result. The
repeated block is at
`experiments/placement_throughput/generated/local-cost-role-ablation-qwen15-1x4-v1-20261130/`.
It did not change the frozen profile.

## 14. Role-calibration follow-up (superseded)

This section's original suggestion to repeat the whole-decoder role ablation
was superseded by the completed study in Section 15. Use the revised next step
recorded there; do not launch another copy of the same matrix.

## 15. Residual/MLP role calibration result (2026-12-01)

A follow-up serial study completed 80 matched hardware runs on Qwen2.5-1.5B
and Qwen2.5-7B, both on 1x4, at prompt lengths 256 and 768. It compared DRAM,
residual-only L1, MLP-only L1, and residual+MLP L1, with attention fixed to
DRAM. Each candidate had five paired repetitions. All runs passed. Attention
and MLP weight placements, runtime path, and timing boundary were held fixed
within each comparison block.

| Model / prompt | DRAM | Residual L1 | MLP L1 | Residual + MLP L1 |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B / 256 | 16.60 | 16.50 | 16.58 | 16.50 |
| Qwen2.5-1.5B / 768 | 16.92 | 16.46 | 16.58 | 16.54 |
| Qwen2.5-7B / 256 | 25.37 | 24.83 | 24.03 | 24.22 |
| Qwen2.5-7B / 768 | 24.55 | 24.57 | 24.02 | 23.98 |

Values are median steady-state TPOT in ms. The candidate paired intervals
overlap in most cells, so small differences should not be read as a reliable
winner. The existing selector's choice had at most 0.79% median regret in each
cell under the recorded summaries, but rank correlation varied from -0.4 to
0.4; this is not evidence that the full ranking is accurate.

A three-term least-squares diagnostic fit used activation-byte volume as the
feature for residual L1, MLP L1, and their interaction. It has 12 median-delta
observations, rank 3, and 0.337 ms/decode-step RMSE. The fitted coefficients
are explicitly **unvalidated** and were not enabled in runtime. This fit is a
compact description of these whole-decoder observations; it does not isolate
operator, transfer, layout-conversion, or launch time, and should not be
treated as a physical per-byte latency constant.

The compact machine-readable results and source/workload manifest are in
`experiments/placement_throughput/local_cost_profiles/qwen-v1/residual-mlp-role-calibration-v2/`.
Raw per-run logs, prompt copies, and prediction dumps remain in the ignored
local generated directory. The study controller is
`experiments/placement_throughput/run_local_cost_role_matrix.py`.

Re-evaluating the recorded selector choices under the updated 5% target gives
median regret of 0%, 0.49%, 0.79%, and 0% for the four cells in the table
above. Thus all four measured selector choices are within the practical
tolerance. The 95% regret upper bound is below 5% in three cells; for
Qwen2.5-1.5B / 256 tokens it is 5.59%, just across the boundary. The observed
median regret is still zero there, so this is a borderline uncertainty result,
not evidence of a clear selector miss.

The paired residual-only median deltas versus DRAM were -0.12%, -3.31%,
-0.95%, and -0.08% of baseline TPOT across the same four cells. All are within
the practical band, so residual-specific latency calibration is not justified
for this measured scope. MLP-only L1 was 6.03% faster by paired median on
Qwen2.5-7B / 256 tokens, but the selector chose residual+MLP L1, whose median
regret against MLP-only was only 0.79%. The existing [MLP stage profiling
study](../../experiments/placement_throughput/MLP_STAGE_PROFILING_RESULTS.md)
already shows that MLP kernel geometry and trace packaging can materially
change local execution time; it does not cover this exact 1x4 Qwen7 shape.

No additional hardware run or coefficient fit is needed to satisfy the 5%
selection target for these four cells. Keep the frozen predictor unchanged.
For a new model/mesh scope, run a small paired selection check and measure
individual operators only if the selected plan is more than 5% slower than the
measured best or the result is borderline enough to alter the selection.

### Revised next step

Do not refit or repeat these four cells. The next performance-model check
should target a model/mesh scope not covered here. Reuse the same 5% regret
criterion; only instrument a particular operator if a selected plan clearly
misses that target or a measured component effect could change the choice.

## 16. Cross-model and 2x2 eligibility audit (2026-12-03)

The existing local-cost attention matrix already contains five-repetition,
matched DRAM, staged-L1-QKV, and direct-L1-QKV results for Qwen2.5-1.5B and
Qwen2.5-7B on both 1x4 and 2x2, at prompt lengths 256 and 768. These are
four-chip TP=4/DP=1 comparisons; they do not represent a TP-versus-DP study.
For 2x2, Qwen2.5-1.5B direct-L1 selection had 2.76% and 1.29% median regret
at 256 and 768 tokens, respectively. Qwen2.5-7B direct-L1 selection had
10.47% and 9.78% median regret. The latter is a cost-ranking miss beyond the
updated 5% target, not an execution or L1-capacity failure. The original
calibration summaries are in
`experiments/placement_throughput/local_cost_profiles/qwen-v1/calibration-summaries.json`.

The automatic candidate allowlist in
`models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py` is
narrower than the shared candidate registry. Today it exposes broad
interleaved residency choices for Qwen2.5-1.5B; a smaller set, including one
registered MLP-sharded program, for Qwen2.5-7B; and only attention-L1 and
attention-Wo width-sharded policies for Qwen3-8B and Mistral-7B. Qwen2.5-14B
and TinyLlama have no automatic local candidates in this allowlist. These are
automatic-admission gaps. Their absence alone does not establish that the
kernel cannot run or that the tensors cannot fit. Geometry, kernel support,
L1 envelopes, and correctness must be evaluated separately before changing
the allowlist.

There is one measured, concrete capacity rejection for the current attention
program: the 2-core attention-Wo candidate on Qwen3-8B and Mistral-7B requires
an estimated 314,368 bytes per core against the configured 262,144-byte
candidate budget. The corresponding 4- and 8-core candidates were admitted
on 1x4 and passed their correctness and trace checks. Treat the 2-core
rejection as infeasible for this tile/program/budget combination; it does not
prove that every possible 2-core kernel configuration is impossible. Results
are under
`experiments/placement_throughput/generated/joint-family-attention-shards-20261129-v1/`.

The first Qwen3-8B 2x2 capability probe opened the four-chip `N150x4` mesh and
initialized fabric, then stopped at a study-harness guard that permits only
the two Qwen2.5 base checkpoints. It did not reach candidate admission, so it
proves neither that Qwen3 local residual/MLP placement works nor that it is
infeasible. The failed run is preserved at
`experiments/placement_throughput/generated/eligibility-qwen3-2x2-20261201/`.
No decoder candidate was tested and no production eligibility gate was
changed. This is a harness-scope limitation, not the previously observed
2x2 routing failure.

### Next validation sequence

1. Expose the worker's existing `manual_capability_study` escape through a
   narrow study option, keeping production candidate eligibility unchanged.
   Use a new study directory because changing the harness changes its source
   identity.
2. On 2x2, run a DRAM baseline and focused residual-L1 and MLP-L1 admission
   for Qwen3-8B. Stop if the baseline fails. Keep the existing PCC, NRMSE,
   eager/trace, and per-layer layout gates unchanged.
3. Repeat the same focused admission for Mistral-7B on 2x2, then test the
   missing Qwen2.5 role combinations on 2x2. This distinguishes model-family
   restrictions from mesh/core-geometry restrictions without launching the
   full placement Cartesian product.
4. Only add an omitted policy to `supported_names` after its exact model,
   weight placement, and execution scope passes admission. Record genuine
   capacity, kernel, or numerical failures with the measured reason rather
   than treating every absent candidate as unsupported.
5. Address the separate Qwen2.5-7B/2x2 direct-L1-QKV ranking miss. Attribute
   its predicted-versus-measured sign error to the direct-QKV execution term;
   keep the candidate's existing experimental quality opt-in and numerical
   gates unchanged. Recheck selection regret only after freezing a justified
   source change.
6. Then validate an additional model family and mesh with the same small
   candidate set. Defer Qwen2.5-14B full-decoder runs until a host-side
   memory/resource estimate clears the previously observed OOM risk.

For each new scope, first classify every candidate as **admitted**,
**infeasible with a recorded reason**, **not yet tested**, or **blocked by a
baseline/infrastructure failure**. A candidate is not reliably supported
just because the runtime can be forced to construct it; it must pass the
unchanged correctness and trace checks. Likewise, an untested candidate must
not be reported as a hardware limitation.
