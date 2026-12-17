# Checkpoint — 2026-12-08 03:34 CET

## Active five-model S queue — 2026-12-08 07:04 CET

- The updated frozen-prediction join produced 82 missing, structurally feasible current-S candidate/model rows across the five single-chip models. The rows have at least one S role; no D/I-only candidate is being repeated.
- Started a single serial queue in persistent tmux session `unified27-five-model-current-s-20261208`. Runner PID at launch: `2158882` (tmux parent shell PID `2158880`). Queue state: `experiments/placement_throughput/results/unified-27way-current-s-five-model-20261208/queue-state.json`; log: `experiments/placement_throughput/results/unified-27way-current-s-five-model-20261208/queue.log`.
- Resume/check command: `tmux attach -t unified27-five-model-current-s-20261208`; inspect status with `ps -eo pid,ppid,stat,etime,cmd | rg 'run_unified_27way_missing.py'` and `tail -40 experiments/placement_throughput/results/unified-27way-current-s-five-model-20261208/queue.log`. To reattach, do not launch a duplicate. The runner is serial, idempotent, reuses exact passed records, and retries transient infrastructure errors up to five times.
- The machine had no `block_placement`/model worker and no user of `/tmp/tt-metal-hardware-experiments.lock` or `/dev/tenstorrent/*` immediately before launch. The prior 522 GB free-space reading is recorded in the session log.
- The queue is still running; no full 27-way claim is made. Once it completes, rerun the evaluator from the immutable prediction manifest and publish coverage/metrics before starting the separate joint-replay audit.

## Corrected six-model joint replay outputs — 2026-12-08 07:15 CET

- Added measured-space counts and the numerical-validation scope to `evaluate_unified_dis_replay.py`, then successfully regenerated `results/unified-dis-evaluation-corrected-20261208.{json,md}` from frozen `unified-dis-predictions-20261208.json`. The original Dec 8 report remains untouched. `multimesh_joint_coverage` now records measured and predicted plan counts, meshes/weight cells, measured local policies, whether the predicted top is measured, and that numerical status is not joined at per-plan granularity for these timing archives.
- Audit result: 1,872 analytic complete plans versus 113 measured complete D/I plans across 15 cells; all six models have eight D/I local policies represented where measured, with no shape-sharded S timing in this multimesh archive. The corrected unified model’s average regret is 3.123% versus this measured subset; it averages 8.08% lower latency than original AutoShard and 5.60% lower latency than sequential. Per-model regret exceeds 5% for Qwen2.5-1.5B (9.46%) and Llama-3.2-1B (7.98%). Only Llama 3.1-8B changes the cross-chip selection versus sequential (1x1 -> 1x4, 42.05 -> 27.93 ms); five selections are identical. These are performance-only D/I subset results, not numerical admission or an exhaustive global oracle.
- The five-model current-S queue remains active in `unified27-five-model-current-s-20261208`, PID `2158882`; at 07:15 it remained on Llama 3.1-8B, `r_auto__a_auto__m_dram`, P=128 timing repetition 0. Queue state reported 1/82 candidate rows complete and zero failures. Continue the same worker without duplicating it.

## 2026-12-08 07:20 CET checkpoint

- The five-model serial current-S worker remains alive in tmux, PID `2158882`; queue status is `running`, 2/82 candidate/model rows complete, 0 failures. It is currently on Llama 3.1-8B `r_auto__a_auto__m_l1`, P=2048 timing repetition 0. The independent evaluator exited successfully before this checkpoint; no hardware worker was launched by the replay.
- The corrected joint replay outputs and the updated measured-space coverage report are pushed as `d2e94bdccc4a0cf4719064cc6a8850f762a51b74` to both remotes. Corrected joint regret remains 3.123% on the measured D/I subset, with two model regrets >5%; the subset has zero multi-mesh S timing and per-plan numerical admission is unjoined.
- Provenance note: the Dec 8 frozen prediction manifests record base commit `1d3c8a8`, but their source hashes correspond to the corrected source tree committed at `9dae896`; all checked model-source hashes still match current production source. The frozen files are preserved unchanged.
- Historical Qwen2.5-1.5B grid studies remain useful diagnostics, but their runner/source hashes predate the current runtime observer and corrected model. Because fallback/program use was not fully observed, those measurements cannot close current exact S-grid validation. This is now stated in `final-evaluation.md`; after the 27-way queue, run a small current-observer grid comparison before claiming Task 1 complete.

## Existing-data joint local ranking — 2026-12-08 03:34 CET

Starting selector source head: `e1e41e36b03f04ab9b3c16cc40b80687608c5d27`.
Added a reproducible no-fit analysis for the existing Llama 3.1 8B and Llama
3.2 1B single-chip 27-way studies. It admits the eight D/I combinations and
four residual-S plus D/I attention/MLP plans only when the observed residual
grid matches the current selector and all execution, placement, eager/trace,
and strict numerical gates pass.

- Both models have 12 eligible candidate rows, with six timing repetitions per
  row. The current selector chooses 8x8 residual S, matching the measured
  placement in these studies.
- The analytical winner is DDD for both models; the measured winner is L1
  residual + DRAM attention + L1 MLP. Regret is 2.74% on Llama 3.1 8B and
  4.11% on Llama 3.2 1B. Eligible candidate spreads are only 2.79% and 4.38%.
- Rank quality is weak: Spearman 0.078 / 0.203 and top-3 overlap 0/3 / 1/3.
  The less-than-5% regret is therefore a near-tie result, not evidence that the
  model reliably ranks local placements. No model parameters were fitted.
- This comparison fixes a single-chip mesh and weight placement. It does not
  establish joint mesh/TP/DP ranking, and excludes all attention-S/MLP-S rows
  because they lack strict numerical eligibility.
- Reproducer:
  `experiments/placement_throughput/evaluate_s_joint_local_existing.py`.
  Machine-readable data:
  `docs/data-placement/results/s-joint-local-1x1-measured-comparison-20261208.json`.

The focused S/joint test suite remains at **100 passed, 45 subtests passed**.
No accelerator work was launched. The report, reproducer, and updated
documentation were committed as `e2c429f0787a3b6dd43a3a077d294f1da986734b`.
Both remotes were fetched before push, and `ls-remote` verified that
`origin/data-placement` and `personal/data-placement` both pointed to that
commit afterward. Continue with transferable, independently sourced hardware
parameters rather than calibrating to decoder timings.

Pre-existing unrelated experimental files remain unstaged. The previous
checkpoint's remote refs were both `e1e41e36b03f04ab9b3c16cc40b80687608c5d27`.

## Previous S analytical selector checkpoint — 2026-12-08 03:24 CET

## S analytical selector continuation — 2026-12-08 03:24 CET

Starting source head: `27b92929c66d59103d3dfe06689b50849217aaec` on
`data-placement`. This checkpoint follows the instruction to stop historical
regression investigation and finish the S analytical selector/integration.

- Confirmed the source already contains shape-driven residual, MLP, and
  attention grid/program selection using the shared analytical S roofline and
  communication model. `joint_selection.rank_complete_plans` resolves local
  dimensions after weight partitioning, includes D/I/S candidates, applies the
  signed S-vs-interleaved correction to the original analytical cross-chip
  cost, and carries the resolved policy into runtime validation.
- Recomputed the Qwen2.5-1.5B 1x1 host ranking: 27 local plans are retained.
  This is structural cost ranking, not numerical admission. The available
  strict-gate hardware comparison remains residual-only: four S grids, five
  repeats each, selected-vs-fastest regret 0.353%, Spearman 0.949. Llama
  3.2-1B residual is a second exact-plan comparison with 0% regret over three
  eligible grids. MLP and attention S have no strict-eligible Qwen timing rows
  and remain excluded from eligible ranking metrics.
- Fixed a stale unit assertion that omitted the local-L1 transfer term from
  the signed D/I correction. No cost coefficients, thresholds, or production
  model behavior changed.
- Focused validation: **100 passed, 45 subtests passed** across S cost,
  residual/MLP/attention planners, local analytical costing, and joint selection.
  `py_compile` and `git diff --check` also pass.
- Refreshed `results/s-analytical-selector-evaluation-20261208.json` from its
  reproducible evaluator after the checkpoint; only the provenance head
  changed. The evaluator's predictions and measurements were not refit.
- No hardware experiment is running. The shared hardware lock had no process
  owner when checked; no new run or device reset was started.

Remaining work for this focused milestone: increase strict-eligible S
measurement coverage beyond residual; MLP/attention numerical discrepancies
are explicitly not performance-eligible. Do not fit the analytical model to
the existing decoder timings. Existing S results and evaluator artifacts are
preserved under `docs/data-placement/results/` and
`experiments/placement_throughput/block_hardware_results/`.

The working tree also contains pre-existing experiment artifacts and five
modified fabric-preflight JSON files unrelated to this checkpoint. They were
left unstaged and untouched.

The initial 03:24 documentation/test checkpoint `1d30626faf404b0123a9e2fb501c627a009ea038`
and refreshed-evaluator checkpoint `e1e41e36b03f04ab9b3c16cc40b80687608c5d27`
were pushed to both remotes; remote refs matched at the time.

The preceding 03:16 checkpoint was written against
`c01c91b2f6b8cce74efe2669c46ac4b78fc0cc9d`; the continuation above starts
from its subsequent synchronized head. The active task is the analytical S width-shard selector
and its integration with D/I and joint ranking; historical regression work is
paused.

## Previous checkpoint details — 2026-12-08 03:16 CET

## Completed this checkpoint

- Finished the source-matched Qwen2.5-1.5B N150 residual grid study. The frozen
  analytical choice 6×8, prior largest grid 8×6, two additional feasible
  grids, DRAM, and L1-interleaved placement all have five timed repetitions
  under the same batch-1 128+128 traced workload and recorded token trajectory.
- All four S grids passed the unchanged strict DRAM-relative gate. L1
  interleaved and width-sharded residual layouts were observed; S was observed
  on all 28 layers, with exact eager/trace replay. DRAM-relative gate pass is
  not an independent reference-quality claim.
- Predicted grid tie: 6×8 and 8×6; deterministic choice 6×8. Measured winner:
  8×6. The chosen plan's regret is **0.353%**, Spearman is **0.949** across
  four strict-gate-eligible grids, and the measured winner is within the
  predicted top-cost tie. S candidate median spread is **5.83%**.
- Selected 6×8 median was 16.939 ms; 8×6 16.880 ms; DRAM 17.077 ms; L1
  interleaved 16.920 ms. Selected S is 0.353% slower than the previous largest
  grid, 0.807% faster than DRAM, and 0.112% slower than L1 interleaved. The
  cost model was not fit or changed. Role-level analytical cost ranks are not
  absolute full-decoder TPOT predictions.
- Created the compact per-candidate results JSON and a 355 KiB raw archive
  containing the manifest, probe, full correctness/timing report, prompt, and
  recorded trajectory. The archive excludes tensors, caches, and weights.
  The first probe attempt used the `N150` converted-tensor-cache subdirectory
  rather than the checkpoint root; it stopped before device use. A fresh
  study with `/home/corey/models/Qwen2.5-1.5B` passed.
- Updated the reproducible no-fit evaluator and S cost-model report. The
  evaluator now reports the exact Qwen selected-grid regret, tie-aware top1,
  baseline deltas, and variability. `py_compile` and `git diff --check` pass.
  The production code did not change after its 96-test/45-subtest pass.

## Outstanding

- Only residual S has this new exact selected-grid result. Qwen MLP and
  attention S remain excluded from eligible ranking because all sampled grids
  fail the unchanged strict gate. No full model run with the joint AUTO
  selector executing a selected complete S/D/I plan was performed.
- The standalone local-L1 bandwidth microbenchmark still has no usable rate;
  its control-plane/runtime-output failures are documented in the prior
  checkpoint. Keep the hardware-derived ceiling proxy and coefficients fixed.
- A separate model's numerically gate-eligible S measurement and measured
  execution of a complete joint-selected plan remain useful next validation
  steps. Do not tune against Qwen's measured winner.

## Running state and sync

- The study worker finished; no additional experiment was launched. Recheck
  process ownership and the hardware lock before the next device run.
- The measurement/evaluation checkpoint is committed as
  `f23575f7eaf8fcd4eb290fda8086d73d42ac3192`. Both
  `origin/data-placement` and `personal/data-placement` were fetched before
  push and verified at that commit afterward.
- Future pushes still require fetching both remotes first. Never stage the
  pre-existing fabric-preflight edits or unrelated artifacts.

# Checkpoint — 2026-12-08 03:10 CET

Source checkpoint for the hardware batch: `c01c91b2f6b8cce74efe2669c46ac4b78fc0cc9d`
on `data-placement`. Current objective: finish and validate the shape-driven,
analytical S selector and its D/I + joint cost integration. Historical commit
regression work remains paused.

## Qwen2.5-1.5B selected-grid validation

- The selected 6×8 residual grid was previously an unmeasured tie with 8×6.
  A fresh source-matched N150 study has now measured the analytical selection,
  previous largest-grid selection, two other feasible grids, DRAM, and L1
  interleaved references. Workload: batch 1, 128-token prompt, 128 traced
  decode steps, recorded common trajectory, five timing repetitions per
  candidate. The analytical prediction file was frozen before this run.
- All four S grids passed the unchanged strict DRAM-relative numerical gate;
  that is comparator-gate eligibility, not independent proof that DRAM is
  numerically correct. L1 interleaved and every S core layout were observed
  at runtime. The requested width-sharded layouts were observed for all 28
  layers; eager and trace outputs matched exactly.
- Selection: predicted 6×8 (analytic cost ties with 8×6); measured fastest
  was 8×6. The selected 6×8 regret is **0.353%**, within the 5% target. The
  four-grid Spearman coefficient is **0.949**. Since the model ties 6×8 and
  8×6 and deterministically breaks the tie toward 6×8, the measured winner is
  in the predicted top tie. S-grid median spread is **5.83%**.
- Median TPOT: selected 6×8 **16.939 ms**, largest/fastest 8×6 **16.880 ms**,
  DRAM **17.077 ms**, L1 interleaved **16.920 ms**. Thus selected S is 0.353%
  slower than largest/fastest, 0.807% faster than DRAM, and 0.112% slower than
  L1 interleaved. The measured candidate gap is small relative to selected
  6×8's observed 0.565 ms min-to-max range; interpret 6×8/8×6 as a near-tie.
- No coefficient or model assumption was changed from these results. The
  role-level analytical values are used to rank grids; this does not establish
  absolute full-decoder TPOT prediction accuracy.
- Compact reproducible data:
  `results/qwen15-1x1-residual-analytical-grid-measurements-20261208.json`.
  Full 22 MB correctness/timing report and per-run logs are preserved locally
  under `experiments/placement_throughput/block_hardware_results/qwen15-1x1-s-analytical-grid-20261208-v2/`;
  do not commit tensor snapshots or caches. The failed first probe with the
  converted-weight subdirectory is preserved in a separate v1 directory and
  was not reused; the correct model checkpoint root is
  `/home/corey/models/Qwen2.5-1.5B`.
- The normal stock preflight passed with the N150 descriptor; Python mesh probe
  and decoder study passed. Lock and device-owner checks were clean before the
  run. No other user process was terminated and no board reset was performed.

## Current gaps and next actions

1. The exact S selected residual mapping now has measured within-5% regret on
   Qwen2.5-1.5B. Llama 3.2-1B residual also matches its measured winner. These
   are the only numerically gate-eligible S ranking datasets currently
   documented.
2. Qwen MLP and attention S samples execute and are eager/trace consistent,
   but all fail the unchanged strict numerical gate; exclude them from eligible
   performance rankings. No independent-reference quality validation was
   completed in this S-selector task.
3. No full model run with the joint AUTO selector choosing the complete S/D/I
   plan was performed. Joint host-side resolution/ranking remains covered by
   tests, but do not claim a measured end-to-end joint-selection win.
4. An independent stock local-L1 bandwidth microbenchmark was attempted but
   failed in its control-plane/runtime-output setup and produced no rate. Keep
   the existing hardware-derived 32 GB/s/core ceiling proxy unchanged.
5. Before another hardware run, preserve this measurement and fetch both
   remotes. Reasonable next S-only hardware coverage is a second numerically
   eligible residual workload/model, then an MLP/attention candidate only if it
   passes the existing gate. Do not tune against the Qwen winner.

## Validation and synchronization

- The no-fit evaluator was rerun and updated to use this exact selected-grid
  study. Focused host tests on the production S selection and joint ranking
  passed: 96 tests, 45 subtests. The eval-script source change still needs
  `py_compile`/`git diff --check` before checkpointing.
- The previous implementation/checkpoint commit was pushed to both remotes as
  `c01c91b2f6b8cce74efe2669c46ac4b78fc0cc9d`. This latest measurement and
  evaluation-doc update is not yet committed; fetch origin and personal before
  the next push and verify both branch heads afterward.
- Existing unrelated modified fabric-preflight JSONs and experiment artifacts
  remain unstaged. Do not include them.

# Checkpoint — 2026-12-08 02:56 CET

Source commit before this checkpoint: `9459b1eab234b20e94c14939d750ca3933278708`
on `data-placement`. Current goal remains finishing the analytical S
width-sharded selector and its D/I + joint-cost integration. No historical
commit regression investigation was performed.

## Current validation

- Re-ran `evaluate_s_selector_existing.py` from source commit
  `9459b1eab234b20e94c14939d750ca3933278708`. The existing eligible evidence
  is unchanged: exact selected-grid match on Llama 3.2-1B residual (0% regret,
  Spearman 1.0); Qwen2.5-1.5B residual has 0% regret within its sampled subset,
  but the globally selected 6x8 grid has not been measured. Qwen MLP and
  attention S remain execution-pass diagnostics that fail strict numerical
  admission and are excluded from eligible ranking.
- Re-ran focused host validation:
  `96 passed, 45 subtests passed in 29.81s` across width-shard cost, MLP and
  attention layout selection, and joint selection.
- Hardware was checked under `/tmp/tt-metal-hardware-experiments.lock`; it was
  acquired nonblocking and `fuser` found no processes on `/dev/tenstorrent/0`
  or `/dev/tenstorrent/1`. `tt-smi -s` reported four N300 ASIC records with
  nonzero heartbeat, `FAULTS=0`, and `ETH_LIVE_STATUS=0x3c3cc3c3`. This is a
  telemetry observation, not proof of four-chip routing health.
- The minimal Python N150 runtime probe succeeded: `open_mesh_device(1x1,
  physical_device_ids=[0])`, a tiny add, and device close all passed. Evidence:
  `results/s-selector-single-chip-runtime-probe-20261208-v2.json`.
- The standalone local-L1 read microbenchmark did not produce a bandwidth
  measurement. With the default mesh descriptor, stock Metalium failed while
  mapping its one-chip mesh. With the installed `n150_mesh_graph_descriptor`,
  the stock topology preflight exited 0, but the microbenchmark could not
  complete its own device mapping: first it lacked write access to generated
  mapping files under `/home/abhi/tt-metal`; after using a temporary writable
  runtime-output root, it reported physical chip 0 absent from its control
  plane mapping. Raw attempts are retained in:
  `results/local-l1-service-microbenchmark-20261208.log`,
  `results/local-l1-service-microbenchmark-20261208-n150.log`, and
  `results/local-l1-service-microbenchmark-20261208-n150-writable-root.log`.
  No device reset or changes to the shared runtime were made.
- No decoder workload or additional width-shard grid timing was launched.
  The failed standalone microbenchmark is an infrastructure/setup failure,
  not a placement failure. The 32 GB/s/core L1 ceiling proxy and all analytical
  coefficients remain unchanged; no decoder timings or candidate winners were
  used to tune them.

## Remaining S evidence gaps

1. Measure the exact Qwen2.5-1.5B residual selector choice (6x8), or state
   selection regret as unknown; the prior measured subset alone cannot prove
   regret for the global winner.
2. MLP and attention S have no numerically eligible grid-ranking evidence for
   the sampled Qwen1.5B workload. Keep them out of eligible-plan comparisons
   until a candidate independently passes the unchanged strict gate.
3. The single-chip Python smoke demonstrates runtime availability, but does
   not validate the standalone local-L1 service-rate benchmark. The analytical
   S model remains an explainable, source-based ranking hypothesis rather
   than an established <=5% selector across roles/models.

## Resume

- The implementation and no-fit comparison remain at commit
  `9459b1eab234b20e94c14939d750ca3933278708` on both remotes before this
  checkpoint. Fetch both remotes before pushing the new checkpoint.
- Reuse the current single-chip Python runtime path and retain the hardware
  lock. Do not retry the standalone microbenchmark unchanged. If retrying it,
  first resolve its control-plane/runtime-output setup without modifying the
  shared `/home/abhi/tt-metal` tree.
- Next model-performance action: run a source-matched, strict-gated 6x8 Qwen
  residual S candidate against the existing 8x6/DRAM/L1 records only if the
  normal runner preflight and study-identity checks pass. Preserve the current
  predictions before measuring and do not refit.

# Checkpoint — 2026-12-08 01:46 CET

# Checkpoint — 2026-12-08 02:45 CET

Source branch: `data-placement`; implementation base was
`d924d9e6e09795f25e2297fce0afa6ce07e03cae`; validated checkpoint is
`8b36b35a6c21a7f7510135b0f1590ecf5bc9b5c6`. Current objective: finish the
analytical S grid/program selector, connect its cost to D/I and joint plan
ranking, and evaluate against existing measurements without fitting. Historical
regression investigation and harness adaptation are paused as requested.

## Implementation

- MLP and attention selectors now score all feasible existing grid/program
  plans with the shared hardware/traffic roofline instead of reducing to the
  former maximum-grid/envelope representative. Existing TTNN kernels and
  program configurations remain in use. Repeated shape-driven selections are
  memoized; this reduced the focused host suite from about 118 seconds to about
  30 seconds in the same environment.
- Attention cost distinguishes the existing Wo-only S path (QKV remains
  DRAM) from the explicit QKV-S option, so QKV operation and traffic are not
  charged a second time for Wo-only candidates.
- The joint selector resolves each automatic S role from the cross-chip
  weight partition's local shapes before ranking. It pins the chosen grids and
  program tuple into the complete plan, and exposes the correction terms on
  that plan. Construction revalidates the resolved plan without reranking.
- D/I corrections use role-specific per-chip activation widths, charge local
  L1 accesses separately from avoided DRAM traffic, and scale QKV staging by
  its local partition. S layout/NoC costs are accounted for by the width-shard
  estimator to avoid charging those conversions twice.
- Numerical eligibility is kept separate from execution and timing. Existing
  strict-failing Qwen MLP and attention measurements are retained in the
  evaluation data but excluded from eligible ranking statistics.

## Evaluation and validation

- Added reproducible analysis script
  `experiments/placement_throughput/evaluate_s_selector_existing.py` and
  compact evidence under `docs/data-placement/results/`. No coefficients were
  fit to measured decoder times or winners.
- Qwen2.5-1.5B residual: analytical selector picks 6x8, cost-tied with 8x6.
  The measured subset's analytical winner is 8x6, which is also fastest
  (0% subset regret; Spearman 1.0); the globally selected 6x8 orientation was
  not measured, so exact selected-plan regret remains unknown.
- Qwen2.5-1.5B MLP and attention: all four sampled grid runs per role executed
  and were eager/trace consistent, but every run failed the unchanged strict
  numerical gate. They are diagnostic only; there are no eligible performance
  rankings. The cost-selected attention output-block width was not among the
  measured programs.
- Llama 3.2-1B residual: selected 8x8, matching the fastest of three measured
  strict-pass grids (0% regret; Spearman 1.0). Median 12.771 ms versus DRAM
  13.296 ms and L1-interleaved 12.699 ms. Candidate median spread is 2.59%.
- Focused host tests: 96 passed, 45 subtests passed. Python compilation and
  `git diff --check` passed. No hardware run was launched in this checkpoint.
- Detailed assumptions, equations, limits and interpretation:
  `docs/data-placement/s-width-analytical-cost-model.md`.

## Current limitations and next steps

1. The eligible hardware evidence currently supports residual-only S on two
   single-chip models. Qwen MLP/attention strict numerical failures remain
   excluded from optimization accuracy claims; do not loosen gates.
2. The current model uses a documented L1 service-rate ceiling/proxy, logical
   XY route approximation, no residual SFPU service rate, and deterministic
   tie-breaking when output-subblock candidates have identical modeled
   compute/traffic. These are explicit model limits, not fitted corrections.
3. Before an S hardware performance claim for MLP/attention, numerical
   eligibility must be established separately and the exact selected program
   must be measured. No additional study is running.
4. Both remotes were fetched before push, advanced without force, and verified
   at `8b36b35a6c21a7f7510135b0f1590ecf5bc9b5c6`.

Working tree contains unrelated prior experiment artifacts and fabric
preflight changes; do not stage them.

## Synchronization checkpoint

Commit `8b36b35a6c21a7f7510135b0f1590ecf5bc9b5c6` is pushed to both
`origin/data-placement` and `personal/data-placement`. Remote heads were
verified equal. No device job is active from this checkpoint.

Source branch: `data-placement`; current source commit `e9ff4c7f7a` (the
production implementation under comparison is unchanged from `9891d75087`).
Goal remains the analytical S width-sharded core selector; joint placement
optimization and D/I work remain paused.

## Qwen2.5-7B S regression isolation

- Preserved the known passing guard: original source
  `7f80a774eb7079deaecb43e75bb7e3bffdc19cfa` first, then current source
  `e9ff4c7f7a4de3870b4ff4e359e98b444154ed64`; same 8x1 grid,
  `in0_block_w=2`, `out_subblock_w=2`, weights, inputs and gates. It passes
  9/9 on both. All per-sample S output hashes and the DRAM baseline hashes are
  identical old-to-current.
- Ran a small factorial comparison with the same nine Qwen2.5-7B captured
  activations, N150 1x1, BF16 input, BFLOAT4_B gate/up weights, BFLOAT8_B down
  weights, and unchanged PCC/NRMSE/CPU-delta gates. On original and current:
  8x1 block1/subblock1 = 4/9; 8x1 block1/subblock2 = 4/9; 4x4
  block1/subblock1 = 4/9; 8x1 block2/subblock2 = 9/9. Old/current S outputs
  are bit-identical for each exact candidate; all trace replays are exact.
- Holding block1 fixed, changing 8x1 to 4x4 changed per-core output tiles
  (74 to 37 gate/up; 14 to 7 down), but all nine float32 output hashes stayed
  identical. Holding 8x1 and subblock2 fixed, changing `in0_block_w` 1 to 2
  changed outputs and admission 4/9 to 9/9. This attributes the observed
  discrepancy to contraction block/program choice in this workload, not to
  storage grid geometry or a source regression. It is consistent with
  different K-tile grouping/accumulation; DRAM remains only the comparator in
  the legacy gates.
- TTNN rejects block2 at 4x4 for shape-derived reasons: input shard width is
  224 elements / 7 tiles (not divisible by block2), and output block width is
  37 tiles (not divisible by subblock2). An 8x1/block1 attempt with a 256 KiB
  budget stopped at our software envelope check (322048 bytes/core); rerun
  with the historical 512 KiB budget passed. Do not confuse these setup/kernel
  constraints with placement regressions.
- The MLP S path sets `compute_with_storage_grid_size` to the storage grid, so
  those grid choices are coupled. The block/subblock values are separate
  arithmetic-program settings. The analytical selector's 4x4/block1 candidate
  remains unadmitted under the unchanged gates. Do not silently switch it to
  block2 to get a pass; that changes the compute program and block2 is illegal
  on the 4x4 local shape.
- Machine summary:
  `results/s-width-shard-qwen7b-grid-program-isolation-20261208.json`.
  Detailed report:
  `s-width-sharding-regression.md`. Harness:
  `experiments/placement_throughput/mlp_fixed_grid_program_replay.py`. Raw
  source-specific JSONs/logs:
  `experiments/placement_throughput/results/mlp-grid-program-isolation-20261208/`.
- Runtime: `/home/abhi/tt-metal` commit
  `38cbce4d3b7f3808940100bf47e7360c35adcfda`, firmware bundle 19.5.0, KMD
  2.4.1. Only single-chip N150 was opened. There are no active experiment
  processes now. No production implementation or numerical threshold changed.

## Next actions

1. Keep the original-first 8x1/block2 regression in the workflow before each
   selector change.
2. Maintain separate fields for storage grid, compute grid, and matmul program
   parameters in candidate and result records; do not let storage ranking
   silently alter compute arithmetic.
3. Continue frozen-model validation against measured eligible grids, beginning
   with the existing Qwen2.5-1.5B 1x1 pilot, then test other single-chip shapes.
   Keep strict numerical eligibility separate from execution and timing.
4. If the analytical winner is not numerically eligible, report it as such;
   do not tune model coefficients against measured winners or relax gates.

Both remote branches were fetched before this work and pointed to the same
checkpoint. This section records the source identities under test; the commit
and final remote-head equality are reported in the session checkpoint.

---

# Checkpoint — 2026-12-08 01:32 CET

Source branch: `data-placement`; checkpoint base commit `9891d75087823086d29ba24e20be3c0deef94cc2`.
Current goal: finish the analytical, shape-general S width-sharded core
selector. Joint placement ranking and other research tracks remain paused.

## Regression follow-up

- The historical known-passing Qwen2.5-7B MLP S regression was run original
  first, then current: commit `7f80a774eb7079deaecb43e75bb7e3bffdc19cfa`
  and current checkpoint `9891d75087823086d29ba24e20be3c0deef94cc2`. The
  pinned 8x1 grid with block/subblock 2 passed 9/9 samples on both, with PCC
  1.0, NRMSE 0, and exact eager/trace replay.
- The selector-predicted Qwen2.5-7B candidate (1x1 N150, input/output width
  3584, intermediate width 18944, padded height 32, L1 S grid 4x4, 262144-byte
  tensor budget, block/subblock 1, BF16 input, BFLOAT4_B gate/up weights and
  BFLOAT8_B down weights) was replayed on both same commits with the same nine
  activations, harness SHA256
  `8a71310a89c7e2a8bcdaf8df694ec705aec0f066f69bd7fc52b2384e22b82128`, and
  runtime commit `38cbce4d3b7f3808940100bf47e7360c35adcfda`.
- The 4x4/block-1 S candidate passed 4/9 and failed the unchanged strict
  numerical gate on the same five samples on both versions. All nine eager
  and trace results were exact. DRAM passed 9/9. This candidate is not a
  source regression and is not numerically eligible yet. The known-good
  8x1/block-2 result shows Qwen7B S is not universally failing; current
  evidence does not isolate grid selection from arithmetic-program changes.
- Storage grid and compute grid are coupled in this MLP S path through
  `compute_with_storage_grid_size`, while block/subblock settings remain
  separate. Next isolate those dimensions by holding program settings fixed
  while varying only grid, then holding grid fixed while varying block
  settings. Preserve the thresholds and do not admit the failing candidate.
- Full metrics and exact source/config identities are in
  `s-width-sharding-regression.md`, compact JSON
  `results/s-selector-qwen7b-4x4-admission-20261208.json`, and raw run records
  under `experiments/placement_throughput/results/mlp-auto-selected-qwen7b-4x4-block1-20261208*`.
- No experiment is running from this follow-up. No production execution code,
  selector, or numerical threshold was changed.

## Next actions

1. Perform the controlled grid-versus-program isolation on the same captured
   Qwen7B inputs, with the original/current known-good 8x1/block-2 regression
   kept as the guard.
2. Keep storage placement and compute program as separately reported fields;
   change only one at a time in each comparison.
3. If both source versions fail for a candidate, investigate its shape/program
   limitation; only call it a regression if original passes and current fails.
4. Preserve the analytical model independently of measured outcomes, then
   continue held-out single-chip validation on other shapes.

Synchronization before this evidence update: origin and personal
`data-placement` both pointed to `9891d75087823086d29ba24e20be3c0deef94cc2`.
Both remotes were fetched before preparing this checkpoint and had no incoming
changes.

---

# Current checkpoint — S width-sharded core selection

Timestamp: 2026-12-08 01:15 CET
Branch/source checkpoint before this work: `82527b4901` (`data-placement`).
Current objective: improve the analytical selector for L1 width-sharded execution (S) only. Joint multi-mesh search and D/I/S placement ranking are paused.

## Regression guard and numerical comparison (2026-12-08 01:15 CET)

- Reproduced the historical Qwen2.5-7B S MLP config on the original source
  commit `7f80a774eb7079deaecb43e75bb7e3bffdc19cfa`, then on current base
  `82527b4901a7941dd7cb96c96ab8d99a5c391339` plus its dirty working tree. Same
  nine saved DRAM activations, N150 1x1, 8x1 L1 width-shard grid, 512 KiB
  budget, gate/down block 2, output subblock 2, and unchanged PCC/NRMSE/CPU
  gates. Both source versions accepted 9/9; PCC=1.0, NRMSE=0, eager/trace exact.
  See `s-width-sharding-regression.md` and its JSON/results.
- Replayed one identical Qwen2.5-1.5B layer-0 MLP input with original and
  current sources, pinned to the current selector's 2x4 grid and block tuple
  (1,1,1). Actual TTNN program configs and both DRAM/S output hashes match
  bit-for-bit across source versions. Each S result vs DRAM is PCC 0.9995151,
  NRMSE 0.0312519 (passes the component gate). The current full decoder still
  fails at logits/128 (PCC 0.9989246), with later hidden discrepancies at
  layer 9/position 191 and layer 4/position 255. This strongly suggests
  shape-sensitive error accumulation rather than a source regression, but an
  old-source Qwen1.5B full-decoder replay remains outstanding.
- Current first-block Qwen1.5B attention Wo S diagnostic has exact QKV/SDPA
  outputs; divergence begins at Wo (PCC 0.99999684, NRMSE 0.00259292) and stays
  unchanged through all-reduce. FP32-reference Wo NRMSE is 0.01155199 for DRAM
  and 0.01153613 for S. The historical passing candidate was Wo-only S with
  QKV/KV in DRAM, 2x1 grid and output block 2; this is distinct from direct-L1
  QKV and from the combined auto placement study.
- Important selector caveat: host evaluation currently selects Qwen7B 4x4 with
  blocks (1,1,1), while the known passing manual Qwen7B candidate is 8x1 with
  blocks (2,2,2). That auto-selected complete execution has not passed the
  numerical gate. Keep storage-grid ranking separate from matmul-program
  admission; do not claim selector numerical eligibility from the manual
  regression pass.
- Hardware is now accessible through the shared read-only flock helper. Before
  these runs there were no device users/workers; the shared lock was acquired.
  No reset was performed. No experiment remains active.
- Reproduction artifact: `experiments/placement_throughput/mlp_fixed_input_replay.py`.
  Historical and current raw JSONs are under
  `experiments/placement_throughput/results/mlp-regression-*20261208/`.

Next: preserve this exact S regression during further changes; run the
current auto-selected Qwen7B program through the same fixture before treating
it as eligible; if Qwen1.5 end-to-end attribution is needed, run the same
recorded 128-token trajectory on the original commit. Do not alter matmul
blocks to compensate for storage-grid selection without separate admission.

Everything below the archival separator is preserved historical context. Any old “running” labels there describe their timestamped checkpoint and are not live process status.

## State now

- Finished the initial Qwen2.5-1.5B, 1×1 S core-grid pilot. Compact evidence is in `results/qwen15-1x1-width-sharded-core-study-20261207.md` and `.json`; full snapshots and logs remain local in `experiments/placement_throughput/block_hardware_results/qwen15-1x1-width-grid-20261207/` (about 840 MB; do not stage the run directory).
- TTNN source inspection confirms the S projection path uses a row-major rectangular `MatmulMultiCoreReuseMultiCast1DProgramConfig`: `mcast_in0=True`, `per_core_M=1`, and N work is assigned by the row-major output block index. The selected rectangle controls both activation storage and the explicit compute program.
- Qwen timings: residual analytical 1×1 is 2.44% slower than largest/fastest sampled 8×6; MLP analytical 2×4 is 0.35% slower than largest 8×1 and 0.54% slower than fastest sampled 4×2; attention analytical 4×4 is 0.88% slower than largest/fastest sampled 8×2. Thus the pilot does not show improvement over largest-grid selection. Residual candidate median spread is only 2.44%, below its observed 1×1 run range (about 7.46%); treat residual as an effective tie.
- MLP and attention S execution passes eager/trace self-consistency, but all four sampled grids in each role have identical DRAM-comparator metrics and fail the unchanged strict gate. MLP first failure: `logits/128`, PCC 0.998925, NRMSE 0.038991. Attention first failure: `cache/128/5/v`, PCC 0.998442, NRMSE 0.055805. This implicates role-path arithmetic/precision rather than a grid-specific effect, but DRAM is only a comparator and independent reference work remains.
- Added small runtime telemetry to report requested 1D program configuration, explicit-versus-fallback counts, and whether the actual compute grid is known. A TTNN-default fallback is deliberately reported with unknown actual compute grid; output storage layout alone is not treated as proof of compute mapping. The old Qwen run did not capture this, so its program-mapping result remains provisional.
- Before adding the NoC-curve regression, the focused host suite passed 35 tests and 77 parameterized cases; Python compilation passed for the edited modules and scripts.
- After the first pilot, corrected the NoC cost curve using only the installed estimator's two source points (64 B/450 cycles and 4096 B/616 cycles). The affine decomposition avoids counting the short-message startup twice. This is a hardware-estimator derivation; no decoder/grid timing or measured ranking informed it.
- Froze the resulting Qwen shape-only predictions for the next source-matched run in `results/qwen15-1x1-width-core-predictions-v3-20261208.json`. The model picks residual 6×8 (tied with 8×6), MLP 2×4, and attention 4×4. Its predicted cost advantage over largest is 0.00%, 0.32%, and 3.26%; these are model deltas, not measured speedups. The earlier pilot results were already known, so v3 is not a blind holdout. They were not inputs to the NoC-source correction or calculations. Prediction v2 is retained to audit the change.
- The updated model now explicitly labels NoC and L1 assumptions. Residual compute remains omitted because no matching SFPU service-rate source was found. The L1 service parameter remains a ceiling proxy and needs either an applicable documented rate or a direct independent L1 microbenchmark before absolute latency claims.
- Shape-only costs for Qwen2.5-7B, Llama 3.1 8B, Llama 3.2 1B and Phi-3.5-mini are recorded in `results/width-shard-shape-generalization-predictions-20261208.json`. Their previous 27-way measurements are already known; this artifact is geometry/model-shape coverage, not held-out performance validation.
- TT-Metal has a built local-L1 read microbenchmark at `/home/abhi/tt-metal/build/test/tt_metal/perf_microbenchmark/old/noc/test_noc_read_local_l1`; its source reads each core's own L1 buffer through a dataflow NOC read. It can provide an independent hardware-property check after the shared lock becomes writable. The source's printed aggregate bandwidth counts only one core's bytes, so that aggregation must be corrected or interpreted before using its rate.
- Focused host tests pass: 36 tests, 77 parameterized cases. Compilation and `git diff --check` pass.
- The shared lock `/tmp/tt-metal-hardware-experiments.lock` is owned by `abhi`; the helper successfully acquires it read-only with `flock`. The older ACL-based access note above is superseded by the verified lock acquisition recorded in this checkpoint.

## Cost-model evidence and limits

The model is an analytical lower-bound style estimate, not decoder-latency fitting. Its parameters must be derived from documented hardware/kernel behavior or independent hardware-property measurements; decoder latency, candidate-grid timing, ranking correlation, and measured winners are never calibration targets. Current terms include padded matrix work, active output-core count, DRAM weight bytes, L1 traffic, routed multicast link-bytes, layout redistribution traffic, and a route bottleneck. The HiFi2 throughput and NoC inputs are sourced from TT hardware reports/runtime data. The 32 GB/s/core L1 value is only a provisional ceiling proxy derived from TTNN's bisection estimate, not an observed per-core service rate. Logical x-then-y routing, equal link rates, and overlap/bottleneck behavior are documented approximations. Conversion launch overhead and SFPU throughput are omitted because no applicable source-backed constants are available. These limitations mean the selector's present rankings are hypotheses, not a validated accuracy claim. No candidate decoder timings, ranks or winners have been used to fit parameters. The original prediction table is frozen in the compact JSON report.

**Methodology lock:** derive first; record source and assumptions; freeze a prediction artifact; only then measure. If the measured ranking disagrees, inspect the TTNN program and traffic behavior and identify the missing mechanism. Do not adjust coefficients to improve regret or rank correlation. A standalone microbenchmark may establish a specific missing hardware rate (for example L1 service bandwidth), but it must measure that property directly and must not use decoder or candidate-grid latency.

## Current source changes

Owned changes for this S-only checkpoint: `width_shard_cost.py`, residual/MLP/attention selector files, their residency tests, `block_placement_python.py` mapping observer, `width_shard_core_study.py`, and the two compact report files. Do not stage unrelated historical experiment artifacts or the pre-existing workshop PDF.

## Next actions (ordered)

1. With the shared lock available, run the independent local-L1 read microbenchmark, correcting its aggregate byte count and preserving the unmodified raw output.
2. Run a source-matched small Qwen 1×1 replay for selected/largest/alternative grids and verify explicit program use or fallback per role; record requested/actual grids and active workers.
3. Use an independent higher-precision teacher-forced reference to attribute MLP/attention discrepancies. Do not relax numerical gates.
4. The shape-only predictions for Qwen2.5-7B, Llama 3.1 8B, Llama 3.2 1B and Phi-3.5-mini are frozen in `results/width-shard-shape-generalization-predictions-20261208.json`; after methodology freeze, validate one or more on hardware without changing shared parameters from their decoder timings.
5. Update this checkpoint and push validated commits to both remotes after fetching/reconciling.

## Running jobs and recovery

No hardware worker from this S study is running. Existing large model/mesh experiment directories are preserved and are out of scope for this task. Resume with the small Qwen 1×1 study only after the shared hardware lock is readable and acquired. Do not reset the device or bypass the lock.

---

# Data-placement research checkpoint

Last checkpoint: 2026-12-07 22:02 CET
Source commit: `96cd765211` (`data-placement`)

## Immediate milestone

Fully enable and accurately rank DRAM-interleaved, L1-interleaved, and
shape-driven L1 core-sharded placement independently for residual, attention,
and MLP (the 27-way product space), subject to real geometry, capacity, kernel,
and numerical constraints. Preserve experimental QKV alternatives separately.
Defer detailed grid/block tuning and broader workload expansion until this
placement milestone is complete.

## Overall goal

Complete general-purpose, hardware-aware Auto-Shard data placement across the
paper models and feasible meshes. The optimizer must enumerate legal DRAM/L1
residency and core-sharded layouts, execute the selected complete plan, measure
and validate it, and rank eligible plans without model-specific hardcoding.

## Completed evidence

- Qwen2.5-1.5B joint capability smokes now pass on 1x2, 1x4, and 2x2,
  including matching explicit all-L1-interleaved runs. These are short
  execution/trace checks, not ranking measurements; the machine-readable
  matrix is `results/qwen15-multichip-joint-smokes-20261207.json`.
- The unrestricted AUTO smoke also passes without `FORCE_MESH`: the selector
  freezes a complete plan before device construction and the runtime executes
  that plan on the selected submesh. Evidence is in
  `results/qwen15-unrestricted-auto-joint-20261207.md`.
- A source-matched Qwen2.5-1.5B 1x4 27-way admission is currently running
  under the shared lock in
  `block_hardware_results/qwen15-1x4-joint-20261207-v1/` (PID 1761213,
  supervisor PID 1761210). It must finish before the 2x2 admission starts;
  no competing hardware job should be launched. Seven candidates have
  completed execution, residency, eager, and trace checks so far; the eighth
  candidate is in its 128-token eager pass. No failure has been recorded.
- The relevant host regression suite passes **100 tests** after the runtime
  and 2-D KV-restore fixes. The earlier failed test path was a nonexistent
  test-file path, not a software regression.

- Joint mesh/TP-DP/local-plan selection, profile matching, plan pinning, and
  shape-driven candidate enumeration are implemented.
- Repeated measured ranking studies are archived for the paper-model cells
  already completed; the compact archives exclude weights and tensor caches.
- Relevant host regression suite: **90 passed** (joint selection, gating,
  profile identity, retries, plan pinning, and fabric preflight).
- Ranking summaries now additionally report baseline-relative improvement,
  predicted/measured rankings, Spearman correlation, top-1/top-3 accuracy,
  repetition variability, and candidate spread. The current analytical
  predictions remain unchanged and are retained as the comparison baseline.
- Separate eight-way and measured 27-way selector-regret/baseline-speedup
  heatmaps are generated under `docs/data-placement/figures/`; the plotting
  script accepts `--study-key measured_studies` for the 27-way table.
- `block_execution.program_candidates()` exposes all shape-valid MLP and
  attention grid/block tuples for future measurement without changing default
  selection.
- The immediate milestone supersedes program/grid optimization: expose the
  three placement categories for each role first, while retaining the current
  deterministic shape-driven grid policy.
- The joint registry now exposes all 27 independent combinations of
  `dram`/interleaved, `l1`/interleaved, and `auto`/L1 core-sharded roles;
  the all-DRAM tuple remains represented by the analytical baseline plan.
- The analytical selector now retains all seven non-baseline interleaved
  tuples alongside the 19 shape-driven tuples; the separately gated direct-L1
  QKV alternative remains distinct.
- Qwen2.5-1.5B host ranking now has an explicit regression for complete
  weight-pair coverage: 1, 4, 18, and 2 legal attention/MLP pairs on 1x1,
  1x2, 2x2, and 1x4 respectively, with every pair retaining local placement
  candidates.
- A focused host regression run after the profile-free joint-candidate fix
  passed **89 tests**. In joint mode, ordinary DRAM/L1 interleaved and
  shape-driven local candidates are structural candidates even when the
  exact weight-sharding pair has no historical admission profile. Direct-L1
  QKV quality opt-in and all structural rejection checks remain enforced.
- The expanded joint-selection, program-candidate, ranking-metric, and fabric
  preflight suite now passes **76 tests**, including the complete Qwen
  weight-pair coverage checks.
- The experiment harness now separates writable `TT_METAL_HOME` (the mapper
  checkout) from source-matched `TT_METAL_RUNTIME_ROOT` (the installed
  Metalium tree), preventing generated mapping artifacts and JIT include paths
  from being redirected through a mixed temporary overlay. The queue and block
  study environment tests pass **34 tests**.
- After a passing fabric preflight, Qwen2.5-1.5B unrestricted joint AUTO also
  passed on 1x4: it selected the `(1,4)` mesh, the legal attention/MLP pair
  `(None,1)/(1,None)`, and the DRAM analytical local fallback before model
  construction. The traced 16-token smoke reached 56.06 tok/s. This is
  capability evidence, not a ranking measurement; the report is
  `results/qwen15-1x4-joint-smoke-20261207.md`.
- The first Qwen2.5-1.5B 2x2 joint smoke reached model construction and
  prefill, then hit an existing `-Werror` unused-`beta_args` warning in the
  gamma-only layernorm reader. This is a general kernel-build issue; the
  smallest source fix marks that optional accessor `[[maybe_unused]]`. The
  failure is recorded in `results/qwen15-2x2-joint-smoke-20261207.md` and is
  not classified as a placement or fabric exclusion.
- After that fix, the same Qwen2.5-1.5B 2x2 joint AUTO smoke passed through
  traced decode: the selector pinned `(2,2)`, the legal `(0,None)/(0,None)`
  weight pair, and the DRAM analytical fallback before construction. It
  reached 53.01 tok/s over 16 tokens. Evidence is in
  `results/qwen15-2x2-joint-smoke-20261207-v2.md`; this is capability evidence,
  not a ranking measurement.
- Fabric recovery diagnostics are committed in `7570cc27c8`. After the approved
  warm reset attempt, stock topology discovery, system health, and a fresh
  preflight passed. The stock fabric smoke binary still has an internal
  `FABRIC_2D` to `FABRIC_1D` configuration conflict.
- Qwen2.5-7B 1x1 now has a complete measured 27-way cell: 186/186 timing
  runs passed (31 execution-pass candidates, prompt lengths 128 and 2048,
  three repetitions each). The primary 27-way subset excludes four retained
  experimental attention alternatives.
- Llama3.2-1B 1x1 now has a complete measured 27-way cell: 186/186 timing
  runs passed. The analytical winner matched the measured winner with 0.00%
  regret, 3.94% improvement over all-DRAM, and Spearman correlation 0.530.
  Its compact report is `docs/data-placement/results/llama32-1x1-27way-20261207.md`.
- Phi-3.5-mini 1x1 now has a complete measured 27-way cell: 180/180
  executed candidates passed timing (the separate width-sharded alternative
  was excluded at admission by its measured L1 envelope). The selector regret
  is 0.44%, improvement over all-DRAM is 2.80%, and Spearman correlation is
  0.576. Its report is `docs/data-placement/results/phi35-1x1-27way-20261207.md`.
- Qwen2.5-1.5B 1x1 now has a complete measured 27-way cell: 186/186
  timing runs passed. The measured winner is `r_auto__a_dram__m_l1`, with
  0.48% selector regret, 3.06% improvement over all-DRAM, and Spearman
  correlation 0.579. Its report is
  `docs/data-placement/results/qwen15-1x1-27way-20261207.md`.
- Llama3.1-8B 1x1 now has a complete measured 27-way cell: 186/186 timing
  runs passed across the 31-candidate execution sweep, with three repetitions
  at prompt lengths 128 and 2048. The primary 27-way selector matched the
  measured winner (`r_l1__a_dram__m_l1`) with 0.00% regret, 2.66% improvement
  over all-DRAM, and Spearman correlation 0.545. Its compact report is
  `docs/data-placement/results/llama31-1x1-27way-20261207.md`.
- The eight-way matrix now also includes exact matched subsets derived from
  the completed Llama3.1-8B and Qwen2.5-7B 1x1 27-way runs (48 timing records
  per subset); no extra hardware executions were launched.
- After a passing standalone topology preflight, a fresh Gemma 3 27B 1x4
  probe still failed when the stock runtime opened the mesh with
  `Expected 6 eth links from physical chip 1 to physical chip 2`. The fresh
  retry is preserved under
  `block_hardware_results/gemma3-1x4-27way-20261207-v3/`; this remains a
  control-plane/fabric blocker, not a placement result.
- Qwen2.5-1.5B 1x1 received a paired teacher-forced quality check on 100
  fixed targets. DRAM and L1-interleaved both measured NLL 0.19373579;
  shape-driven width-sharded L1 measured 0.19662025 (1.49% relative NLL
  difference, 0.29% perplexity difference). An independent FP32 reference and
  all three passed TTNN runs are recorded in
  `docs/data-placement/results/qwen15-1x1-teacher-forced-quality-20261207.*`.
- Qwen2.5-7B 1x1 received the same paired check. DRAM NLL was 0.30073397,
  L1-interleaved NLL 0.32015872 (+6.46%), and shape-driven width-sharded L1
  NLL 0.30777702 (+2.34%); all three runs passed. Results are in
  `docs/data-placement/results/qwen7-1x1-teacher-forced-quality-20261207.*`.
- Aggregate metrics for the ten eight-way and five 27-way completed cells are
  in `docs/data-placement/results/selection-regret-aggregate-20261207.*`.
  The 27-way selector averages 0.30% regret, 3.17% speedup over DRAM, and
  100% top-3 accuracy; blocked multi-chip cells are intentionally excluded.
- A targeted inspection of the installed Metalium sources found no supported
  Python/environment override for the failing fabric mode. `FabricConfig` is
  selected through the internal C++ `MetalEnvDescriptor`; a custom mesh graph
  cannot synthesize missing physical links. This is documented in
  `results/fabric-health-investigation-20261206.md`; no mapper workaround was
  introduced.
- Approved warm reset checkpoint: `tt-smi --reset 0 1` returned 0 and the
  post-reset telemetry, physical-discovery, system-health, and intermesh probes
  passed. The stock full-mesh test is skipped for N300_2x2. A minimal
  `ttnn.open_mesh_device(1x4)` still fails before model construction with a
  mesh-graph mapping error (`target node 0 ... not mapped`), recorded in
  `results/fabric-reset-20261207.md`; multi-chip model studies remain paused
  until the descriptor/mapping is repaired.

## Latest experiment (complete)

Gemma 3 27B, 1x4, paper-matched weights, all eight residency candidates,
three repetitions, prompt length 128, max sequence length 1024, 200 decode
steps:

- Command: `experiments/placement_throughput/run_residency_repetitions.py`
- Output: `experiments/placement_throughput/results/gemma3-1x4-residency-repeats-20261207-v4`
- Runner PID: `1270949` (exited successfully)
- Final ledger: 25 records, 24 passed, 1 preserved ARC-startup failure; the
  failed candidate passed on retry after recovery.
- Summary: `experiments/placement_throughput/results/gemma3-1x4-residency-repeats-20261207-v4/summary.json`
- Compact report: `docs/data-placement/results/gemma3-1x4-residency-repeats-20261207.md`
- Post-run preflight passed, but the shared lock is owned by `abhi` and cannot
  currently be acquired by `corey`; no concurrent process was present.

## Latest blocked capability probe

The first 27-way Qwen2.5-1.5B 1x4 probe reached fabric preflight but failed
before model construction while opening the four-chip mesh: the runtime
expected six Ethernet links from physical chip 1 to chip 2. This is recorded as
an infrastructure/topology block, not a placement failure. The compact result
and exact worker state are in
`experiments/placement_throughput/block_hardware_results/qwen15-1x4-27way-20261207/`;
the 1x4 cell will be revisited after fabric recovery.

## Qwen joint-search checkpoint (partial)

After the warm reset and descriptor fix, a Qwen2.5-1.5B 1x4 baseline-only
study passed record/eager/trace at prompt lengths 128 and 2048. A fresh full
27-way admission then completed five basic candidates (17 eager/trace records)
before the recurring e4-0 Ethernet heartbeat failure stopped the worker. The
partial evidence is preserved in
`results/qwen15-1x4-27way-fabric-block-20261207.md`; it is not promoted to a
timing or selection cell. Host-side joint-plan tests now retain all 26
non-baseline local tuples for Qwen2.5-1.5B on 1x2, 2x2, and 1x4 meshes.

## Latest capability admission (complete)

Qwen2.5-1.5B on N150 (1x1) completed the full three-way role sweep:
31 candidates executed, matched placement, and passed eager/trace checks;
15 passed the unchanged strict numerical gate and 16 are execution passes with
DRAM-relative discrepancies pending independent-reference validation. The
large admission tensor artifact remains local; compact evidence and the report
are committed under `block_hardware_results/qwen15-1x1-27way-20261207/` and
`docs/data-placement/results/qwen15-1x1-27way-20261207.md`.
The detailed admission JSON is preserved as the compressed
`admission.json.gz` archive.

Phi-3.5-mini on N150 (1x1) completed the same 27-way role sweep. All 27 basic
tuples executed with matching placement and eager/trace consistency. Fourteen
of 30 total attempted candidates passed the unchanged strict gate; sixteen
execution passes have DRAM-relative numerical discrepancies pending
independent-reference validation. The only rejection was the separately
retained `r_dram__a_wo_w4__m_dram` alternative, whose attention envelope was
373248 bytes/core against the existing 262144-byte budget. Compact evidence
and the compressed admission archive are under
`block_hardware_results/phi35-1x1-27way-20261207/` and
`docs/data-placement/results/phi35-1x1-27way-20261207.md`.

## Latest capability admission (complete)

The Llama 3.1 8B admission is now complete. All 31 candidates (27 basic plus
four retained alternatives) executed successfully with matching placement and
eager/trace consistency. Fifteen passed the strict gate and sixteen are
execution passes with DRAM-relative numerical discrepancies pending
independent-reference validation. Compact evidence and the compressed archive
are under `block_hardware_results/llama31-1x1-27way-20261207/` and
`docs/data-placement/results/llama31-1x1-27way-20261207.md`.

Qwen2.5-7B on N150 (1x1) completed the full 27-way role sweep plus four
retained alternatives. All 31 candidates executed with matching placement and
eager/trace consistency; 15 passed the strict gate and 16 are execution passes
with DRAM-relative numerical discrepancies pending independent-reference
validation. Compact evidence and the compressed archive are under
`block_hardware_results/qwen7-1x1-27way-20261207/` and
`docs/data-placement/results/qwen7-1x1-27way-20261207.md`.
Its matched performance collection is complete: all 186 timing runs passed.
The detailed 27-way timing report is
`docs/data-placement/results/qwen7-1x1-27way-20261207.md`; the compact
machine-readable row is in `docs/data-placement/results/twenty-seven-way-selection.json`.

Gemma 3 27B 1x4 probing was attempted with both the corrected `N300x1x4`
alias and the earlier `N150x4` alias (which maps to 2x2). Both failed before
model construction with the stock fabric error `Expected 6 eth links from
physical chip 1 to physical chip 2`; these are recorded as infrastructure
blocks, not placement failures.
The compact diagnosis is in
`docs/data-placement/results/gemma3-27b-27way-fabric-block-20261207.md`.

Llama 3.2 1B on N150 (1x1) independently reproduced the same coverage:
31/31 candidates executed with matching placement and eager/trace consistency;
15 strict passes and 16 numerical-discrepancy execution passes, with no
geometry, capacity, kernel, or runtime rejection. Its compact report and
compressed admission archive are under
`block_hardware_results/llama32-1x1-27way-20261207/`.

## Known blockers and failures

- The ARC startup timeout was an infrastructure failure, not a placement
  result; the original log and retry are preserved in the active output.
- The fabric smoke test failure is caused by the stock test switching fabric
  configuration in one process. It is not evidence that a placement is
  unsupported.
- Full capability coverage, independent numerical references, direct-L1 QKV
  validation, and measured grid/program-level ranking remain incomplete.
- After the approved reset, Qwen2.5-1.5B ordinary 1x4 inference passed its
  complete DRAM baseline checks. The expanded 27-way admission reached five
  candidates before repeating the e4-0 heartbeat failure; the partial results
  are preserved in `results/qwen15-1x4-27way-fabric-block-20261207.md` and are
  not treated as placement exclusions.
- A minimal 1x2 mesh open/close passed, but the first ordinary Qwen2.5-1.5B
  1x2 decode hit the recurring e1-6 heartbeat failure before model
  construction. The optional 1x2 cell is therefore temporarily blocked, with
  evidence in `results/qwen15-1x2-baseline-fabric-block-20261207.md`.
- The frozen analytical baseline was audited without changing coefficients:
  fixed activation byte estimates, a DRAM-rate local proxy, zero geometry/
  kernel terms, and one-core treatment of unresolved auto grids explain its
  near-identical single-chip rankings and missing width-sharded MLP penalty.
  Findings and the required held-out measurements are in
  `results/cost-model-sensitivity-audit-20261207.md`.

## Priority after the active run

1. Keep Gemma paused and complete the Qwen2.5-1.5B joint pipeline. Baseline
   and unrestricted AUTO capability smokes now pass on 1x2, 1x4, and 2x2;
   next run the 27-way admissions/timing on 1x4 and 2x2 (and optional 1x2)
   when the fabric remains stable, then compare joint/sequential/oracle
   rankings.
   The host selector now treats ordinary DRAM/L1 interleaved and shape-driven
   candidates as profile-free structural plans for any legal weight-sharding
   pair; measured profiles still refine ranking, and direct-L1-QKV remains
   separately quality-gated.
2. Complete measured 27-way timing for additional representative cells after
   capability coverage, reusing the preserved eight-way measurements as baseline,
   and feasible meshes, reusing matching evidence and recording exact
   exclusions; continue with single-chip cells while the Qwen 1x4 fabric cell
   is blocked.
3. Investigate the 16 Qwen core-sharded numerical discrepancies against an
   independent reference; do not treat DRAM as ground truth.
4. Expand independent numerical validation and quality metrics; do not treat
   DRAM as ground truth.
5. After capability coverage, measure the 27-way rankings and update the
   analytical local cost model using held-out cells.

## Resume commands

Use the same Gemma command and output directory above. The runner skips passed
run IDs and retries the failed one; do not create a new output directory unless
the source identity changes. Run `fabric_health.run_preflight` under the shared
lock before a new multi-chip study.

## Synchronization

- `origin`: `https://github.com/abhip02/tt-metal-mapper.git`
- `personal`: `https://github.com/coreydipsy/tt-metal-mapper.git`
- At this checkpoint, both `origin/data-placement` and personal
  `data-placement` will be synchronized to the checkpoint commit.
- No force-pushes or history rewrites are permitted. Fetch both remotes before
  each checkpoint push, reconcile divergence safely, and verify both branches
  resolve to the same commit afterward.

## Qwen2.5-1.5B 1x2 joint-selection checkpoint

The ordinary Qwen2.5-1.5B 1x2 DRAM baseline succeeded after disabling joint
selection and shape-driven candidates, confirming that the two-device model
path is executable. The first joint AUTO attempt reached the selected complete
plan (`(1,2)`, DP=1, local `r_l1__a_dram__m_l1`) but stopped before execution
because validation incorrectly required a historical numerical-admission
profile for that weight pair. The profile-free structural admission fix is
covered by the focused host suite and is recorded in
`results/qwen15-1x2-joint-checkpoint-20261207.md`. A fresh joint hardware
retry is deferred until the runtime can write its fabric mapping files; the
installed `/home/abhi/tt-metal` tree is not writable by `corey`.

Two bounded retries were attempted after the profile-free fix. A manually
pinned `MESH_DEVICE=N150x4` invocation was rejected before opening devices,
because joint AUTO selection requires `MESH_DEVICE=AUTO`. The corrected AUTO
retry reached firmware compilation but stopped in a temporary writable
runtime overlay. Its JIT command mixed mapper sources with an overlay pointing
at `/home/abhi/tt-metal`, and failed to resolve
`ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp` from `tilize.cpp`; the
`-ftt-nttp` text in the command is secondary. This is a source/include-tree
identity issue, not a mapper or placement result. Future retries need one
source-matched runtime root plus a writable cache/output directory.

Host-side joint enumeration is now recorded in
`results/qwen15-joint-plan-census-20261207.json`: with DP=1, the ranker keeps
27 local tuples for each legal cross-chip pair, yielding 27 plans on 1x1,
108 on 1x2, 45 on 1x4, and 486 on 2x2. These counts are not hardware timing
claims; they establish the complete candidate space needed for the eventual
restricted comparison.

## Qwen2.5-1.5B multi-chip smoke matrix (completed)

The unrestricted joint AUTO smoke passed on 1x2, 1x4, and 2x2. Matching
explicit all-L1-interleaved runs also passed on all three meshes:

| mesh | joint AUTO | explicit all-L1 |
| --- | ---: | ---: |
| 1x2 | 60.21 tok/s | 59.42 tok/s |
| 1x4 | 58.96 tok/s | 58.45 tok/s |
| 2x2 | 50.47 tok/s | 55.33 tok/s |

Each is a 16-token capability smoke, not a repeated ranking measurement. The
joint selector selected DRAM on all three meshes, while the explicit L1 runs
logged `decode activation residency=l1` and completed trace replay. Evidence
and machine-readable rows are in
`results/qwen15-multichip-joint-smokes-20261207.{md,json}`.

An unrestricted AUTO run (no `FORCE_MESH`) also passed. The selector chose
the complete 1x1/DP=1 DRAM plan, the runtime opened the four-chip mesh and
used the selected 1x1 submesh without reranking, and trace replay completed
at 55.34 tok/s. This plan-freezing evidence is documented in
`results/qwen15-unrestricted-auto-joint-20261207.md`; it is not a ranking
claim.

## Qwen2.5-1.5B 1x2 joint smoke (completed)

After fixing the writable runtime overlay to expose the installed 7.59 SFPI
compiler and runtime `ttnn` tree, the unrestricted joint AUTO smoke passed on
the 1x2 submesh. It selected `(1,2)`, DP=1, the analytical DRAM fallback,
opened the four-chip mesh, captured the trace, and completed 16 decode tokens
at 60.21 tok/s. A matched explicit all-L1-interleaved run also passed and
logged `decode activation residency=l1` at 59.42 tok/s. These are capability
smokes, not repeated ranking measurements. Evidence is in
`results/qwen15-1x2-joint-smoke-20261207.md`.

The stock fabric preflight immediately before the 1x4 smoke passed; its
machine-readable result is
`results/preflight-qwen-joint-postfix-20261207.json`.

# Checkpoint — 2026-12-08 03:43 CET

## Analytical S model and joint D/I/S validation

Source head: `6d4c63faa4f68fee99b7f19d3d1de33649cee7a5` on
`data-placement`. Continued the requested analytical optimizer work and did
not perform historical commit or harness regression investigation.

- Confirmed the existing implementation ranks feasible S residual, MLP and
  attention grids/program tuples from tensor shapes, hardware rate assumptions,
  compute/DRAM/L1 traffic, logical multicast and layout redistribution. Joint
  selection resolves shape-driven plans after each cross-chip weight partition
  and adds the signed S-vs-interleaved correction once to the existing
  analytical cross-chip baseline. D and I continue to use TTNN's normal compute
  mapping. No measured decoder timings were fitted.
- Re-ran the source-derived no-fit S grid evaluator and the fixed-mesh D/I plus
  residual-S joint evaluator. Results were unchanged apart from provenance
  source-head refresh. Qwen2.5-1.5B residual S selected-grid regret is 0.35%
  across four strict-eligible grids (Spearman 0.949); Llama 3.2-1B residual S
  selected-grid regret is 0% across three eligible grids. Qwen MLP-S and
  attention-S execution samples remain numerical-gate failures and are excluded
  from eligible ranking. The Llama 3.1/3.2 fixed-mesh local D/I comparison
  includes residual-S plus D/I roles; predicted DDD vs measured L1-residual,
  DRAM-attention, L1-MLP gives 2.74% / 4.11% regret, with weak Spearman
  0.078 / 0.203 and eligible spread 2.79% / 4.38%. These small regrets are
  near-tie results, not evidence of useful placement ranking accuracy.
- Focused host suite: **109 passed, 77 subtests passed** across width-shard
  costing, local analytical estimates, joint selection, and residual/MLP/
  attention planning/runtime layout.
- A separate TTNN-add traffic probe failed before allocations/timing while
  opening a logical 1x1 mesh: fabric topology discovery could not map the
  logical node onto the detected physical topology. No rate was collected and
  no model parameter changed. Compact failure record:
  `docs/data-placement/results/l1-elementwise-service-probe-20261208.json`;
  the full raw local artifact is under
  `experiments/placement_throughput/results/`. This is infrastructure state,
  not placement evidence. The documented 32 GB/s/core L1 ceiling remains an
  analytical proxy, not a measured service rate.
- The analytical S selector and D/I/S joint integration are implemented and
  host-tested. Hardware validation is incomplete for S MLP/attention under the
  unchanged numerical gate, so no complete numerically eligible D/I/S decoder
  winner is claimed. Residual S grid regret is within 5% on the two available
  model comparisons. Further validation must prioritize correcting/independently
  resolving MLP/attention numerical admission before those rows can count in
  eligible performance ranking.

No hardware experiment remains active. No device reset was attempted. The two
no-fit evaluators were rerun against already completed measurements; no
latencies or coefficients were changed.

## Synchronization and next steps

- Fetch both remotes before commit/push; preserve pre-existing unrelated
  fabric-preflight edits and large experiment artifacts.
- Commit this checkpoint, the updated model-status documentation, and the
  compact failed-probe record (plus its small reproducer if useful).
- Push only after verifying both `data-placement` remotes can be advanced
  without force-pushing or overwriting teammate work; verify their heads match.
- Next technical priority: supportable independent numerical analysis for the
  S MLP/attention discrepancies, followed by eligible end-to-end joint-plan
  measurement. The current hardware topology probe issue also needs a healthy
  logical-mesh open before attempting any new service-rate measurement.

# Checkpoint — 2026-12-08 03:49 CET

## Five-model existing-data ranking audit

Extended the existing no-fit fixed-mesh evaluator to all five paper models,
reusing the saved 1×1 27-way studies. The previous checkpoint's evaluator only
reported the Llama pair; the expanded run exposed that the other old
`r_auto` measurements do not all validate the current selected S grid.

- Llama 3.1 8B and Llama 3.2 1B each contribute 12 exact eligible plans (8
  D/I plus 4 residual-S/D/I combinations). The observed residual S grids match
  the current shape-driven choice.
- Qwen2.5-1.5B, Qwen2.5-7B and Phi-3.5-mini each contribute the 8 eligible D/I
  plans. Their four old residual-S/D/I measurements used grids 8×6, 8×7, and
  8×6, respectively, versus the current selector's different grid, so those
  runs are preserved and explicitly excluded from exact-current-S ranking.
  Qwen2.5-1.5B still has a separate five-repeat measurement of its current 6×8
  residual-S choice.
- For all five D/I comparisons, the analytical model selects DDD. Regret is
  2.66%, 3.94%, 2.59%, 3.40%, and 2.80% respectively, but each eligible-set
  spread is also below 5% (2.79%, 4.38%, 3.58%, 3.52%, 3.06%). Spearman is
  weak: 0.078, 0.203, 0.401, -0.200, 0.050. This is near-tie evidence, not
  reliable ranking evidence or an S-grid performance claim for the three
  mismatched studies.
- Updated reproducible evaluator:
  `experiments/placement_throughput/evaluate_s_joint_local_existing.py`.
  Machine-readable data:
  `docs/data-placement/results/s-joint-local-1x1-measured-comparison-20261208.json`.
  The artifact retains per-candidate results and mismatch/gate exclusions and
  now records the evaluator's own source hash in addition to production model
  source hashes.
- Updated `docs/data-placement/s-width-analytical-cost-model.md`. No cost
  coefficients were fit or changed. The strict gates remain unchanged.

The focused selector/joint host suite remains **109 passed, 77 subtests
passed** from the immediately preceding checkpoint. The expanded evaluator
completed successfully on the saved studies. Next, preserve this broader
five-model evidence and continue extending exact-current-S measured validation
where feasible; keep numerical failures excluded from eligible comparisons.

# Checkpoint — 2026-12-08 04:00 CET

## Verify observed TTNN S compute programs

Inspected the installed TTNN 1D matmul factory and audited all 38 saved
Qwen2.5-1.5B S diagnostic run outputs. This confirms whether the analyzed
compute mapping corresponds to the explicit runtime program, and separates
that fact from numerical eligibility.

- The installed TTNN factory (`matmul_multicore_reuse_mcast_1d_program_factory.cpp`,
  runtime commit `38cbce4d3b7f3808940100bf47e7360c35adcfda`) distributes output
  work row-major inside the configured compute rectangle, takes sharded input
  sender count from the input shard grid, and requires `M <= per_core_M` when
  `mcast_in0` is enabled. The analytical model's logical rectangle and shard
  ownership therefore match the execution mechanism at a high level; its XY
  route union remains an approximation of the hardware multicast network.
- In all recorded MLP S runs, requested storage grid equaled the actual explicit
  compute grid for gate/up and down matmuls. All selected cores were active and
  fallback count was zero. The current selected Qwen MLP plan (2×4, block tuple
  1/1/1) appears exactly in the trace program observations.
- Attention S output projection also used the requested 4×4 compute grid with
  16 active cores and no fallback. However, the saved runs used `in0_block_w=1`
  while the current analytical attention plan chooses output block width 3.
  Its grid was exercised, but its selected program tuple was not. QKV stayed on
  the existing DRAM path in this test.
- These MLP and attention diagnostic candidates still fail the strict
  numerical gate: MLP first fails at logits/128 (PCC 0.998925, NRMSE 0.038991);
  attention first fails at cache/128/5/v (PCC 0.998442, NRMSE 0.055805). Their
  timings remain excluded from eligible-plan rankings.
- Added the read-only reproducer
  `experiments/placement_throughput/summarize_s_program_observations.py` and
  compact result `docs/data-placement/results/s-program-observation-audit-20261208.json`.
  It does not initialize TTNN or access hardware and records the model, runtime,
  source hashes, actual programs, fallback counts, selected-tuple match, and
  separate numerical admission status.

No decoder timings or measured rankings were used to modify the analytical
model. Next: continue exact-current-grid validation for additional models when
the single-chip topology can be opened; for attention, measure the selected
block tuple before using its timing as current-plan evidence. Do not treat
execution or eager/trace success alone as numerical eligibility.

# Checkpoint — 2026-12-08 04:14 CET

## S cost model and joint D/I/S evaluation

Resumed from source commit `fe7466e8b275dd7662b1febb4f5c72182d312914` on
`data-placement`. Both `origin/data-placement` and `personal/data-placement`
were fetched and matched this commit before work began. No teammate changes
were present on either branch.

- Re-ran the no-fit single-chip S selector evaluator and fixed-mesh joint
  evaluator against existing results. The production coefficients and
  predictions were not changed. The selector result remains residual-only for
  Qwen2.5-1.5B (0.353% regret among four strict-eligible exact-plan grids) and
  Llama 3.2-1B (0% regret among three eligible grids).
- The five-model fixed-mesh D/I plus residual-S comparison contains 12 exact
  eligible plans each for Llama 3.1 8B and Llama 3.2 1B, and eight D/I plans
  each for Qwen2.5-1.5B, Qwen2.5-7B and Phi-3.5-mini. Regret is 2.66–4.11%,
  but each measured spread is also below 5% and rank correlation is weak
  (−0.20 to 0.40); this is near-tie evidence, not proof of useful fine ranking.
  Older S-grid mismatches and strict numerical failures remain excluded.
- Ran a fresh current-source Qwen2.5-1.5B 1×1 attention-S admission for
  `r_dram__a_auto__m_dram`, the exact selected 4×4 Wo program. Probe, eager,
  trace, placement checks and trace replay passed. Actual program: 4×4 grid,
  16 active cores, `in0_block_w=3`, `per_core_M=1`, `per_core_N=3`, no fallback;
  all 28 layers observed the requested attention S path. QKV stayed on DRAM.
  The path returned L1 interleaved after its sharded projection boundary.
- This candidate failed the unchanged strict DRAM-relative numerical gate:
  129/255 comparisons failed; min PCC 0.9845855, max NRMSE 0.1764264, worst
  comparison `cache/255/15/v`. Record it as an execution/layout pass with a
  numerical discrepancy, not as ground-truth evidence about DRAM. It has no
  eligible timing and is excluded from selection-regret/rank statistics.
- Added compact reproducible summary
  `docs/data-placement/results/s-selected-attention-admission-20261208.json`
  and reducer
  `experiments/placement_throughput/summarize_s_attention_admission.py`.
  Raw admission and tensor captures remain local and uncommitted; model weights
  and converted weights were not added. The D/I and S result artifacts were
  regenerated without fitting or changing gates.
- Focused host verification: **100 passed, 45 subtests passed** across the S
  grid/program, local analytical and joint-selection suites. The compact
  summary reducer completed successfully.

No hardware process remains active. The shared hardware lock was acquired and
released by the study runner; no reset was attempted. Known numerical
discrepancies are recorded separately from execution and layout success.

## Remaining work, highest priority first

1. Keep the existing analytical S parameters frozen; use eligible exact-plan
   measurements only for comparison, never fit to decoder latency.
2. Resolve or independently qualify numerical quality for current MLP-S and
   attention-S candidates before including their performance in eligible-plan
   rankings. Strict thresholds remain unchanged.
3. Current complete measured ranking evidence is not sufficient to claim the
   joint optimizer ranks D/I/S plans accurately: only residual-S has eligible
   comparisons, and fixed-mesh D/I regret is within a near-tie spread.
4. Preserve current-source evaluation identities when adding exact selected
   plan runs. Do not mix older grids/program tuples into current selection
   statistics.

## Resume and synchronization

- Checkpoint commit `0b76bd8bbf5c912482820f0cd3a6fc198d0d8775` was pushed to
  both repositories. Verified `origin/data-placement` and
  `personal/data-placement` point to that same commit after the pushes.

- Re-run the compact admission reducer with the current raw study if needed:
  `python experiments/placement_throughput/summarize_s_attention_admission.py experiments/placement_throughput/block_hardware_results/qwen15-1x1-s-attention-current-program-20261208/admission.json --output docs/data-placement/results/s-selected-attention-admission-20261208.json`.
- Existing no-fit evaluators:
  `python experiments/placement_throughput/evaluate_s_selector_existing.py`
  and `python experiments/placement_throughput/evaluate_s_joint_local_existing.py`.
- Re-run the focused host suite with the installed environment and
  `PYTHONPATH=/home/corey/tt-metal-mapper:/home/abhi/tt-metal`.
- Fetch both remotes before commit/push; stage only the intended model-status
  docs, compact result artifacts, and reducer. Preserve all untracked large
  study artifacts and unrelated fabric-preflight edits.


# Checkpoint — 2026-12-08 04:24 CET

Revalidated the analytical S selector and its D/I joint integration at commit
`fb06512a2fc00b2ebc9f8c60c757498669f5a3ae` without changing production
coefficients or fitting against measured decoder results.

- Focused host suites passed again: **100 passed, 45 subtests passed**.
- Re-ran `evaluate_s_selector_existing.py` and
  `evaluate_s_joint_local_existing.py`. Both completed; their only result-file
differences were refreshed `source_head` provenance fields. Predictions and
  measured comparisons did not change.
- Existing documented evidence remains: residual-S regret 0.353% on Qwen2.5-
  1.5B and 0% on Llama 3.2-1B among exact-plan strict-eligible grids. The
  five-model fixed-mesh D/I plus residual-S comparisons have <5% regret but
  also <5% measured candidate spread and weak rank correlation; interpret as
  near-tie evidence, not proof of strong ranking.
- Qwen2.5-1.5B attention-S fresh admission still passes eager/trace, placement,
  and exact replay but fails the unchanged DRAM-relative strict comparator. It
  remains an execution/layout pass, numerical discrepancy, and excluded from
  eligible performance ranking. MLP-S and attention-S numerical issues remain
  documented separately; no gate or eligibility threshold was relaxed.
- TTNN source inspection confirms the S path pins its existing 1D multicast
  matmul program. Output subblock candidates remain enumerated; available
  source establishes register-capacity constraints but no defensible latency
  coefficient, so equal analytical costs use deterministic tie-breaking.

No experiment is running. Five pre-existing modified fabric-preflight files
were left untouched. The refreshed result files are
`docs/data-placement/results/s-analytical-selector-evaluation-20261208.json`
and `docs/data-placement/results/s-joint-local-1x1-measured-comparison-20261208.json`.


# Checkpoint — 2026-12-08 Unified Analytical D/I/S Cost Model Integration

Integrated the operation-level intra-chip D/I cost model from `local-cost-model`
into `data-placement`, bridged to the preserved S core/program selector
(`width_shard_cost.py`, `select_residual_core_grid`, `select_attention_plan`,
`select_mlp_plan`) through `ResolvedModuleMapping` / `ResolvedExecutionMapping`
without modifying S kernels or relaxing numerical admission gates.

- **Root cause of previous `DDD` bias**: `data-placement`'s legacy `estimate_cost_terms`
  used `local_bytes_per_second == dram_bytes_per_second == 190 GB/s` while charging
  `2 * role_bytes` in L1 against `-2 * role_bytes` saved from DRAM (`0.0 ms` exact
  cancellation), leaving non-negative boundary crossings, QKV double-counted DRAM
  staging, and positive S deltas so `DDD` (`0.000 ms`) won on every model.
- **Unfitted hardware-grounded parameters (`AUTO_SHARD_LOCAL_COST_MODEL=unified`, default)**:
  `BW_DRAM_act = 190 GB/s` (`tech_reports/LLMs/llms.md` §4.6.1), `BW_L1_NOC = 512 GB/s`
  (`ttnn/core/operation.cpp` WH bisection `sqrt(64) * 32 B/cycle * 2 @ 1 GHz`), and
  `tau_disp = 3.0 us` (midpoint of `[0, 6] us` traced op-to-op gap in `llms.md` §4.5.5),
  with zero fitting to decoder timings. `calibrated_di` (`122.4 GB/s`, `1000 GB/s`,
  `2.62 us`) and `legacy` remain preserved via `AUTO_SHARD_LOCAL_COST_MODEL`.
- **Unresolved-S guard & conversion ownership**: `width_shard_cost` owns S core
  scaling, multicast NoC, and S layout-exchange bytes (`conversion_bytes=0.0`, retaining
  `required_layout_conversions` dispatches so bytes are never double-counted);
  unresolved S mappings fail loudly by default (`allow_unresolved_s=False`) and receive
  a positive floor in `rank_complete_plans`.
- **Two-stage blind replay & multi-mesh evaluation (`evaluate_unified_dis_replay.py`)**:
  - Fixed-mesh D/I (15 studies): `legacy` `0/15` exact winners, `+0.113` Spearman,
    `2.74%` regret vs **Unified unfitted** `6/15` exact winners (`15/15` within noise),
    `+0.663` Spearman, `0.32%` regret (`0.20%` held-out complete), `+2.35%` speedup vs `DDD`
    (`Calibrated D/I`: `7/15`, `+0.737` Spearman, `0.28%` regret).
  - Strict-eligible `1x1` D/I + Residual-S (5 paper models): `legacy` `3.18%` regret ->
    **Unified unfitted** `0.33%` regret (`+0.649` Spearman, `+2.76%` speedup vs `DDD`).
  - Complete multi-mesh joint selection (6 models): mean global regret vs Measured Oracle
    drops from `14.57%` (`Original AutoShard`) and `11.57%` (`Sequential`) and `5.79%`
    (`Joint Legacy`) to **`3.12%` (`Joint Unified unfitted`)**, matching `Calibrated D/I`
    (`+8.08%` mean speedup over `Original AutoShard`, including shifting `Llama-3.1-8B`
    from `1x1` to `1x4` `IDI` with `0.29%` regret vs Oracle).
  - Reproducible artifacts: `experiments/placement_throughput/evaluate_unified_dis_replay.py`,
    `docs/data-placement/results/unified-dis-predictions-20261208.json`,
    `docs/data-placement/results/unified-dis-evaluation-20261208.{json,md}`.


# Checkpoint — 2026-12-08 06:40 CET — Antigravity work recovery

Recovered the local worktree on `data-placement` without resetting, stashing,
cleaning, or overwriting its existing changes. Fetched both remotes first;
`origin/data-placement` and `personal/data-placement` still pointed to
`1d3c8a8de73c48a875421c26e98af1da4a6525d6`, equal to local `HEAD` before this
checkpoint.

## Recovered implementation and verification

- Recovered the sequential per-operation D/I/S analytical integration in
  `local_analytical.py` and `width_shard_cost.py`, plus shape/program selection
  updates and tests in the attention and MLP planners. The fixes cover the
  padded residual row (`rows=32`, `mt=1`), fractured residual width, MLP
  row-reduction factor, direct-QKV double counting on S, and sequential grid
  and matmul-program choice. No decoder timings were used to fit the model.
- Both frozen manifests identify the exact working source files by SHA256 and
  all listed source hashes match the recovered files. Manifest hashes:
  - `unified-27way-single-chip-predictions-20261208.json`:
    `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`.
    It explicitly records a retrospective freeze: the prior hardware archives
    predate this freeze, so this is not prospective held-out evaluation.
  - Corrected D/I/S blind manifest `unified-dis-predictions-20261208.json`:
    `238183d9ae4f10472249a98bdd7ea88ed22c3ac028aef2b3fc1db062bcc78813`.
    Its embedded `local_analytical.py`, `width_shard_cost.py`, and
    `joint_selection.py` hashes match the working tree.
  - The requested `unified-dis-predictions-20261207.json` did not exist in any
    local worktree. The exact previously committed manifest blob was preserved
    separately as `unified-dis-predictions-baseline-8b768d09.json` before the
    corrected Dec 8 manifest is checkpointed; no frozen data was discarded.
- Re-ran the host AutoShard suite with the installed Metalium Python:
  `pytest -q models/tt_transformers/tt/auto_shard/tests` -> **214 passed,
  176 subtests passed, 3 warnings** (31.15 s). This is the verified count for
  this invocation; the previous report of 358 tests was not reproduced as a
  pytest item count.
- `evaluate_unified_27way.py` and `run_unified_27way_missing.py` compile. The
  queue runner was corrected so `--plan-only` cannot replace the resumable
  queue state and a queue with partial candidates is reported as partial.
- Preserved the full three-candidate Qwen current-S summary as a lossless gzip
  archive (`qwen15-current-s-summary-20261208.json.gz`, 1.0 MiB); the original
  104 MiB JSON and all per-run logs/results remain untouched locally.

## Hardware and Qwen run recovery

- PID `2100486` is absent. No `run_unified_27way_missing.py`, decoder,
  `block_placement.py`, or pytest worker remains. `fuser` found no users of
  visible Tenstorrent device nodes or the shared experiment lock. I did not
  launch a new workload during recovery.
- Qwen2.5-1.5B 1x1 current-S has exact eager/trace admission for all three
  candidates and all 28 layers observed. `r_auto__a_auto__m_auto` and
  `r_auto__a_auto__m_dram` have 3/3 timing repeats at prompts 128 and 2048.
  `r_auto__a_auto__m_l1` has 3/3 at prompt 128, but only 1/3 at prompt 2048;
  run IDs `6d2d453f76f969b380569e05` and
  `a6ab3fe094505caa6b66b5e9` are stale `running` records with no process.
  Its candidate status is therefore partial. The preserved queue's former
  top-level `complete` label was incorrect and is now amended to
  `interrupted`, with the exact original queue JSON archived compressed.
- The 25.6 ms value is confirmed as the median (25.621 ms) for the all-S
  `r_auto__a_auto__m_auto` candidate at prompt 128, from samples 25.442,
  25.621, and 25.959 ms. The claimed 33.9 ms old-mapping comparison has not
  yet been matched to the same workload and timer identity; do not state that
  as a validated paired improvement until its source run is identified.
- Numerical metrics remain separate. The 27-way evaluator does not use a
  DRAM-relative numerical miss as a timing eligibility gate; it requires
  successful execution, requested mapping/program agreement, and three
  matching timing samples. The single-chip evaluation is still partial until
  current exact S measurements cover the mismatched historical candidates.

## Next actions

1. Commit and push only the recovered model/tests/evaluation code, frozen
   manifests, this progress entry, the prior-manifest backup, and the compact
   Qwen current-S artifact. Leave unrelated fabric-preflight edits, model
   caches, workshop PDF, and other experiment directories untouched.
2. Resume the two unfinished Qwen MLP-L1 P=2048 repetitions via the existing
   queue runner; verify full-source identity and exact requested programs,
   then rerun the evaluation join and confirm it consumes these samples without
   requiring DRAM numerical admission.
3. Enumerate the remaining model/policy cells from the frozen source hashes,
   reuse only exact workload/grid/program/runtime matches, and run missing
   current mappings serially. Produce the complete five-model report and only
   then proceed to the six-model joint study.

# Checkpoint — 2026-12-08 06:50 CET — resumable queue fix

After the `9dae89612a` checkpoint was pushed, I started the Qwen2.5-1.5B
recovery in dedicated tmux session `unified27-qwen15-resume-20261208`. It exited
before any timing repetition because the runner tried to rebuild an already
completed admission spec after its temporary tensor comparison file had been
removed. It reran/reused the DDD eager references, then failed at the missing
`r_auto__a_auto__m_l1-128-eager.pt`; no duplicate timing run was launched.
The failure is retained in
`.../qwen15-1x1-27way-current-s-20261208/recovery-resume.log`.

Fixed the runner to reuse saved successful eager/trace and exact-mapping
admission records when disposable tensors have been removed. Also added
`--queue-state` so the limited Qwen recovery and full five-model missing-cell
queue use independent resumable state files. The first runner fix at
`9dae89612a` also prevents `--plan-only` from writing over a queue and reports
partial queues accurately.

The recovery command to resume the two missing timings is:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/placement_throughput/run_unified_27way_missing.py \
  --models Qwen2.5-1.5B --limit-candidates 3
```

The original full missing plan is **85 candidate/model rows** after exact reuse:
Llama-3.1-8B 15, Llama-3.2-1B 15, Phi-3.5-mini-instruct 19,
Qwen2.5-1.5B 17, Qwen2.5-7B 19. This requires a separate queue state, e.g.
`docs/data-placement/results/unified-27way-current-s-queue-20261208-full.json`,
via `--queue-state`. The Qwen current-S overlay in the evaluator is verified:
P=128 has 11 eligible rows (8 exact historical D/I plus 3 source-matched
current S rows); P=2048 has 10 (8 D/I plus 2 current S rows). The third S row
is not eligible there yet because its current P=2048 cohort has only 1/3 timing
repetitions and its historical grid differs. All five model cells remain
incomplete (0/10 complete 27-policy cells).
# Checkpoint — 2026-12-08 07:00 CET — Qwen current-S queue and partial 27-way join

Resumed the interrupted AutoShard evaluation from local `HEAD` `d1b770964b5e8651d79ef9b4a9127dafea9f75c3`. The latest scope is the unified analytical D/I/S optimizer.

- Rechecked `origin/data-placement` and `personal/data-placement`; both still point to `d1b770964b5e8651d79ef9b4a9127dafea9f75c3`.
- The resumed serial Qwen2.5-1.5B queue (`run_unified_27way_missing.py --models Qwen2.5-1.5B --limit-candidates 3`) is terminal: queue state reports `complete`, 6 completed cells, 0 failed cells; its tmux session and PIDs are gone. Two formerly stale timing run IDs for `r_auto__a_auto__m_l1`, P=2048, passed. Current-S summary raw SHA256 is `b94a5edb82231eff8018e9aa1e4e35f3e92e582e8eaeaefda1984f040647dcec`; compact archive SHA256 is `04614b4f892e6a256b76ee8cc601af2eabd0243b1b80cbdb590a9f349862de66`.
- Re-ran the frozen-prediction join with `/home/abhi/miniforge3/envs/metalium/bin/python experiments/placement_throughput/evaluate_unified_27way.py --evaluate`. The canonical evaluation JSON is `results/unified-27way-single-chip-evaluation-20261208.json`, SHA256 `9fd447eeda3be0d86e99b0334f2bbd8a65253dc3da6cfe2c0da6513e75ecf8df`. Coverage is 8–13/27 per model/workload; 0/10 cells are complete. Partial-subset mean regret is 0.564%, mean Spearman 0.730; these are not final full-space metrics. Performance admission does not require DRAM-relative strict numerical pass, and numerical status is recorded separately.
- The updated report table is in `docs/data-placement/final-evaluation.md`. It includes per-model/workload coverage, predicted/measured winner, regret, DDD speedup, and Spearman. The full JSON preserves all policy predictions and individual row evidence.
- Qwen current-S all-S medians are 25.621 ms (P=128) and 26.355 ms (P=2048), three repetitions each; eager/trace and exact mapping passed, while strict numerical admission remains false. The historical 33.9 ms value is not a matched same-policy comparison and is not reported as an improvement.

Next: fetch both remotes before a checkpoint push; create an independent full five-model queue state; run remaining exact current-S admissions/timing serially in tmux, reusing exact completed records. Then regenerate the single-chip join/figures from the frozen predictions. Re-audit the current joint replay manifest before producing final six-model comparison. Do not start overlapping hardware runs.

## Joint replay audit — 2026-12-08 07:10 CET

- Replayed the preserved `unified-dis-predictions-20261208.json` into separate corrected outputs, leaving the previously committed evaluation intact. The frozen model's source hashes match current `local_analytical.py`, `width_shard_cost.py`, and `joint_selection.py`; no prediction values or cost parameters changed.
- Added reproducible measured-space coverage to `evaluate_unified_dis_replay.py`. The corrected output reports 1,872 predicted complete plans and 113 archived measured plans across six models; the measurements contain only eight D/I local policies, no multi-mesh S timing. Oracle/regret are explicitly labeled as measured-subset results.
- Unified joint mean regret is 3.123% versus this measured D/I subset; mean speedup is 8.08% over original AutoShard and 5.60% faster than sequential on a per-model relative basis. Joint changes the mesh/weight plan for Llama 3.1-8B only (sequential 1x1 42.05 ms; joint 1x4 27.93 ms); the other five selections are unchanged. This is evidence for the restricted evaluated set, not full D/I/S joint coverage.
- Reproducible command: `/home/abhi/miniforge3/envs/metalium/bin/python experiments/placement_throughput/evaluate_unified_dis_replay.py --stage evaluate --predictions docs/data-placement/results/unified-dis-predictions-20261208.json --eval-json docs/data-placement/results/unified-dis-evaluation-corrected-20261208.json --eval-md docs/data-placement/results/unified-dis-evaluation-corrected-20261208.md`.
- Five-model current-S queue remains live in tmux `unified27-five-model-current-s-20261208`, PID `2158882`; at this checkpoint Llama 3.1-8B candidate `r_auto__a_auto__m_dram` was in eager admission P=128. Queue state shows 1 of 82 candidate rows complete, 0 failures. Continue monitoring this same worker; do not start a duplicate.

## Presentation artifact and queue checkpoint — 2026-12-08 07:25 CET

- Resumed from commit `9432976e82762483af6f09015dbe8059a2aea895`; fetched `data-placement` from both remotes and confirmed both remote heads match the local commit. The tree still contains unrelated untracked hardware archives, the workshop PDF, and five modified historical preflight files; none were staged.
- Added `experiments/placement_throughput/plot_unified_joint_evaluation.py` and generated `figures/unified-joint-di-subset-20261208.{pdf,png}` from the corrected replay JSON. Referenced the figure in `final-evaluation.md`. The graphic compares original, sequential, joint, and best-measured D/I-subset TPOT reductions and labels selected mesh/local policies. It explicitly states that no multi-mesh S timing is present and the oracle is limited to 113/1,872 plans.
- The active serial five-model current-S queue remains in tmux `unified27-five-model-current-s-20261208` (parent PID 2158880, Python PID 2158882). State: running, 3/82 candidate rows complete, zero failed rows; currently on Llama-3.1-8B `r_auto__a_dram__m_auto`, P=2048 timing. Do not start a competing accelerator run. State file and log remain under `experiments/placement_throughput/results/unified-27way-current-s-five-model-20261208/`.
- The corrected joint replay counts are 1,872 predicted complete plans and 113 measured D/I plans across six models (per-model measured coverage: Qwen2.5-1.5B 27, Qwen2.5-7B 24, Llama3.2-1B 16, Phi-3.5-mini 16, Llama3.1-8B 14, Gemma3-27B 16). No D/I/S joint-optimality claim is supported yet; multi-mesh S timings are absent.
- Figure generation succeeded with the Metalium environment. Next: commit only the plot script, the two generated figure files, this progress entry, and the final-evaluation figure reference; then continue the existing queue and rerun the 27-way evaluator when it completes.

## Per-model joint table checkpoint — 2026-12-08 07:26 CET

- Added the six-model per-model measured TPOT table to `final-evaluation.md`, alongside the aggregate results and figure. It records DDD, sequential, unified joint, and the measured D/I subset oracle with each joint regret; Qwen2.5-1.5B (9.46%) and Llama-3.2-1B (7.98%) remain explicit misses of the 5% per-model target.
- Queue advanced to 4/82 candidate rows complete, 0 failures. It is still the same serial worker/PID in tmux; current row is Llama-3.1-8B `r_auto__a_l1__m_auto`, eager P=128. No other hardware run has been launched.
- `git diff --check` passes for the report/progress edits. Next step remains the same: keep the current worker running and merge its exact-mapping/timing records into the frozen 27-way evaluation after completion.

## 27-way figure tooling checkpoint — 2026-12-08 07:31 CET

- Added `experiments/placement_throughput/plot_unified_27way.py`, a reproducible two-panel heatmap generator for frozen prediction and measured latency deltas across the 27 D/I/S policies and five models at P=128 and P=2048. It displays only `performance_eligible` timing cells; numerical strict admission remains a separate JSON field and is not used to filter performance rows.
- Exercised the generator against the current partial evaluation, writing only to `/tmp/unified-27way-preview.{pdf,png}`. The preview contained 106 measured cells of 270 policy/workload rows, illustrating why it is not report-final yet. The canonical output path will be generated after the live queue is complete and the evaluation join is refreshed.
- Current S queue is still live and serial in tmux; state advanced to 5/82 candidate rows complete with zero failures. Current Llama-3.1-8B row `r_auto__a_l1__m_auto`, P=2048, is on the third timing repetition. No duplicate or concurrent device run was started.
- Next: retain the active run, then regenerate the canonical evaluation and figure from its terminal state; annotate completion/coverage and keep failed numerical admission separate from execution/performance eligibility.

## Resumable finalization checkpoint — 2026-12-08 07:42 CET

- Revalidated the active worker by tmux session and PID. Queue state is `running`, 6/82 candidate rows complete, no failures; Llama-3.1-8B is processing `r_dram__a_auto__m_auto`, and the next `r_dram__a_auto__m_dram` candidate is in eager/trace/timing admission. The worker remains serial and unchanged.
- Added `finalize_unified_27way_queue.py`, a host-only watcher keyed to this queue state and runner PID. Once that exact worker exits, it runs the frozen-prediction evaluator, writes a machine-readable adjacent Markdown summary, and generates the report heatmap. If the worker exits early, it snapshots the stable partial records rather than silently restarting hardware work.
- Checked the finalizer with `py_compile` and verified its process matcher recognizes PID 2158882 and the exact queue-state path. It does not open devices, alter predictions, or modify numerical gates.
- Started it in persistent tmux session `unified27-finalizer-20261208`; its log is `experiments/placement_throughput/results/unified-27way-current-s-five-model-20261208/finalizer.log`. The watcher confirmed the main queue is still running. At 07:43 CET the study reached 7/82 candidate rows with zero failures.
- Next: allow the existing S queue to complete; inspect and commit/push the generated evaluation JSON, summary, and heatmaps after the finalizer exits.

## Finalizer hardening checkpoint — 2026-12-08 07:44 CET

- Hardened the queued finalizer against empty measured subsets so it can still emit a valid partial evaluation/summary rather than failing on an absent top-3 prediction. `py_compile` and whitespace checks pass.
- Re-polled the exact queue worker and both tmux sessions. The hardware queue remains active at 7/82 rows, zero failures, currently processing Llama-3.1-8B `r_dram__a_auto__m_l1` eager/trace at P=2048. This is normal serial progress; the finalizer remains waiting and no duplicate experiment was started.
- Next action remains collecting all planned rows, then checking the terminal evaluator output and updating the report from measured artifacts.

## Final summary metrics checkpoint — 2026-12-08 07:47 CET

- Expanded the unattended Markdown summary to include predicted and measured winner TPOT, selection regret, Spearman, top-1/top-3 agreement, DDD reduction, always-IDI/always-III and random regret, measured spread, winner timing CV, and separate strict numerical status. Verified rendering against the existing partial JSON at `/tmp/unified-27way-summary-preview.md`; no partial preview was written as the final artifact.
- Restarted only the host-side finalizer so it loads the updated formatter. Verified the new Python process is alive and waiting on the same queue PID/state. The accelerator worker PID 2158882 is unchanged; current queue row is Llama-3.1-8B `r_dram__a_auto__m_l1`, P=2048, timing repetition 1, with 7/82 rows complete and zero failures.
- The generated final summary and heatmaps will be produced after the worker stops; performance eligibility continues to ignore numerical strict admission, while the strict result remains reported separately.

## Joint S overlay checkpoint — 2026-12-08 08:04 CET

- Audited the source-matched Qwen current-S rows. Both P=128 and P=2048 are performance-eligible with exact requested mappings/programs and three repeats each; strict DRAM-relative numerical admission remains recorded separately. The earlier mismatch was Llama-3.1 historical data, correctly excluded until its current-S rows finish.
- Added an optional current-S augmentation to `evaluate_unified_dis_replay.py`. It verifies the frozen 27-way manifest hash and common `local_analytical.py`, `joint_selection.py`, and `width_shard_cost.py` hashes; accepts only exact-map/source-matched S rows with at least three timing runs for each prompt; and overlays them only onto the 1x1/no-weight-split complete plan. D/I archive data are untouched. It records sample variability and numerical status separately.
- Tested the augmented replay against the existing Qwen S results, writing only to `/tmp`. Qwen coverage increased from 27 to 32 measured plans (five S policies, each combining the three P=128 and three P=2048 samples, matching the six-run D/I summary protocol). The measured oracle remained the 1x2 IDI plan at 15.54 ms; the unified selector remained 1x1 III at 17.01 ms (9.46% regret). This adds evidence without changing model coefficients or fabricating a joint win.
- Extended the unattended finalizer to produce a separate augmented six-model joint replay and figure, preserving the existing D/I-only evaluation as baseline. The augmented plot labels its scope as D/I across archived meshes plus current S only at 1x1.
- The single-chip hardware queue remains active at 10/82 rows, zero failures; current row is Llama-3.1-8B `r_dram__a_l1__m_auto`, P=2048, third timing repetition. No second hardware run was launched. Next: compile and validate the augmented replay/figure changes, restart only the waiting host-side finalizer so it loads them, then checkpoint and push.

## S-overlay workload audit and resumed finalizer — 2026-12-08 08:05 CET

- Verified raw Qwen2.5-1.5B 1x1 D/I run records: every policy has three timing repetitions at prompt length 128 and three at 2048 (186 runs total: 31 policies × 2 prompts × 3). The current-S overlay requires the corresponding exact source, run identity, exact mapping, and at least three eligible timings at each same prompt before pooling those six samples. Thus the S-vs-D/I 1x1 comparison follows the existing six-sample aggregation protocol over the same two prompt groups; no 2048-only or 128-only timings are mixed into a six-run candidate alone.
- Re-ran the joint evaluator to `/tmp` using the current single-chip evaluation. It accepted five exact, source-matched Qwen2.5-1.5B S policies, increasing that model's measured complete-plan subset from 27 to 32. Other models remain at their archived D/I counts until the active current-S queue supplies matching rows. The aggregate joint result is unchanged because only the Qwen 1x1 plan set is augmented; no cost coefficients or frozen predictions changed.
- Restarted only the stale host-side finalizer after preserving its old log as `finalizer-pre-restart.log`. The hardware queue process remains PID 2158882 and was not interrupted. At this checkpoint it is running at 10/82 rows with zero failures, on Llama-3.1-8B `r_l1__a_auto__m_auto`, P=2048, timing repetition 0. The restarted finalizer watches the same PID and queue-state path.
- `py_compile` passed for the augmented joint evaluator, finalizer, and plotter. The replay preview and its machine-readable output were written to `/tmp`, not canonical report paths. Frozen prediction manifests remain unchanged.
- Remotes were fetched before checkpointing; `origin/data-placement` and `personal/data-placement` both pointed to `32080546cc09dd10f3e87a85399d1344e4291694` before this change. Next: checkpoint/push only the evaluator, finalizer, plotter and progress files; let the active serial hardware queue continue; review finalizer outputs after it exits.

## Qwen current-S joint subset result — 2026-12-08 08:10 CET

- Preserved the first augmented joint replay as a preview dataset, Markdown report, and PDF/PNG figure. These artifacts are explicitly scoped as D/I across archived mesh plans plus five exact-mapping current S plans for Qwen2.5-1.5B on 1x1; they are not presented as multi-mesh S coverage.
- Qwen measured subset now has 32 complete plans (27 archived D/I plus 5 S). The measured oracle remains 1x2 with IDI weight placement and local `r_l1__a_dram__m_l1` at 15.54 ms. Original AutoShard DDD is 17.345 ms (11.62% regret); sequential and unified joint choose 1x1 III at 17.01 ms (9.46% regret, 1.93% faster than DDD). Adding the S subset does not change those choices.
- The five added S medians over the matched six-run/two-prompt aggregation range from 17.142 ms (`r_auto__a_auto__m_l1`) to 26.306 ms (`r_auto__a_dram__m_auto`). `r_auto__a_auto__m_auto` (SSS) is 26.074 ms. Four policies have strict numerical admission false at both prompts; `r_auto__a_dram__m_dram` is strict-pass at both. All remain represented in performance-only coverage because exact mapping and timing checks pass.
- Preview artifacts: `results/unified-dis-evaluation-s1x1-augmented-preview-20261208.{json,md}` and `figures/unified-joint-di-plus-current-s1x1-preview-20261208.{pdf,png}`. The complete current-S queue remains active at 11/82 rows, zero failures; Llama-3.1-8B `r_l1__a_auto__m_dram`, P=128, timing repetition 2 was current at this checkpoint. The finalizer remains active and will regenerate non-preview outputs after the worker exits.

## Frozen joint-model S follow-up audit — 2026-12-08 08:18 CET

- Audited the frozen unified ranking to prepare the next joint-validation stage. None of the six models has an S policy as its predicted top complete plan. The best-ranked S plan is rank 4 for Qwen2.5-1.5B, rank 15 for Qwen2.5-7B, rank 4 for Llama-3.2-1B, rank 9 for Phi-3.5-mini, rank 11 for Llama-3.1-8B, and rank 8 for Gemma-3-27B. This makes the current S timing queue important for testing whether S should remain below the winning D/I candidates.
- The first S-ranked complete plan is 1x1/no-weight-split for Qwen2.5-1.5B (`r_l1__a_auto__m_l1`) and Llama-3.2-1B (`r_l1__a_l1__m_auto`), so current 1x1 mapping repair/measurement can cover those. It is 1x4 for Qwen2.5-7B (`[1,None]` attention, `[1,None]` MLP, `r_auto__a_dram__m_l1`), Phi-3.5-mini (`[1,None]` attention, `[1,None]` MLP, `r_l1__a_auto__m_l1`), and Gemma-3-27B (`[1,None]` attention, `[1,None]` MLP, `r_l1__a_dram__m_auto`). Their corresponding D/I study cells exist. Llama-3.1-8B's first S plan is 1x4 with `[None,1]` attention and `[1,None]` MLP (`r_l1__a_auto__m_l1`); no exact archived D/I study cell matches that weight-axis pair.
- This audit reads only the frozen prediction artifact and existing study-cell index; it changes no model coefficients and launches no hardware. The current serial single-chip S queue is still live at 12/82 rows with zero failures, processing Llama-3.1-8B `r_l1__a_auto__m_l1` at prompt 128, repetition 2. After the queue/finalizer complete, use this ranking to prioritize missing cross-mesh S measurement and distinguish matched from unmatched weight-partition comparisons.

## Multi-mesh workload-identity audit — 2026-12-08 08:28 CET

- Audited a real archived Qwen2.5-1.5B 1x4 residency-repeat log: it records prompt length 128 and 200 requested decode steps; the model log shows `max_seq_len(1024)`. The repeat manifest does not save the prompt path/hash, so identical token content across the historical multi-mesh cells cannot be independently established. The final report now labels those comparisons as matched on recorded workload dimensions/configuration rather than exact paired prompt contents.
- Hardened `run_residency_repetitions.py` for future joint S follow-ups: manifests now identify prompt SHA256, sequence/decode lengths, batch/stop behavior, page parameters, model/mesh/weight/local choices, and hashes for the runner, benchmark, model entry point, joint selector, mapping/layout and execution sources. The runner refuses to merge/resume results with absent or mismatched workload/source identity, while allowing a matching manifest with a missing results file to resume safely.
- Static compile passed for the runner and all 11 fingerprinted execution-source paths exist. No residency-repeat or joint hardware runner was active; no hardware experiment was launched or interrupted.
- The five-model current-S queue remains active at 14/82 candidate rows, zero failures, now on Llama-3.1-8B `r_l1__a_l1__m_auto`, prompt 2048 eager. The existing finalizer is still watching PID 2158882. Next: allow this queue and its finalizer to finish, then use exact workload hashes for any new paired multi-mesh S/D/I repetitions; the legacy aggregate's input-content identity remains unverified.

## Live five-model matrix snapshot — 2026-12-08 08:35 CET

- Saved a machine-readable and Markdown snapshot of the current single-chip evaluator output at `results/unified-27way-evaluation-partial-20261208-0831.{json,md}`. It uses the unchanged frozen predictions (SHA256 `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`) and does not change model parameters.
- At this snapshot, performance-eligible counts were Qwen2.5-1.5B 13/27, Llama-3.2-1B 12/27, Phi-3.5-mini 8/27, Llama-3.1-8B 12/27, and Qwen2.5-7B 8/27 at each of P=128 and P=2048. No model/prompt cell yet had all 27 policies measured (0/10 complete cells). The interim mean regret 0.56% and Spearman 0.730 are incomplete-subset diagnostics only and must not be reported as final.
- S rows currently performance-eligible in the snapshot: five for Qwen2.5-1.5B, four each for Llama-3.2-1B and Llama-3.1-8B, none yet for Phi-3.5-mini or Qwen2.5-7B. Numerical status and per-source hash matches remain present in the JSON; they are not collapsed into the performance gate.
- The active serial queue advanced to 15/82 rows with zero failures and is now on Llama-3.2-1B `r_auto__a_auto__m_auto`, P=128 eager. The finalizer remains attached to the same worker. After it exits, regenerate the canonical matrix and compare the completed outputs against this checkpoint rather than treating this snapshot as final.

## Five-model matrix live checkpoint — 2026-12-08 08:53 CET

- Re-read the active research brief and verified the frozen single-chip prediction SHA256 remains `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`; the queue state records the same hash.
- Ran the queue's host-only `--plan-only` enumeration for all five models. It confirms 82 missing or exact-mapping-incompatible model/policy rows: Qwen2.5-1.5B 14, Qwen2.5-7B 19, Llama-3.1-8B 15, Llama-3.2-1B 15, and Phi-3.5-mini-instruct 19. This dry-run did not touch hardware or modify the resumable queue. The other 53/135 model-policy entries are available for reuse only through the evaluator's exact-configuration checks.
- Revalidated the persistent serial hardware worker PID `2158882` and host-only finalizer PID `2199146` in tmux. Queue state is `running`, 19/82 rows complete, zero failures; it has moved on to Llama-3.2-1B `r_auto__a_l1__m_auto`, P=128 eager. No duplicate or additional device experiment was launched.
- Current queue state/logs are under `experiments/placement_throughput/results/unified-27way-current-s-five-model-20261208/`; current per-model summaries are under `experiments/placement_throughput/block_hardware_results/*current-s-20261208/`. These in-progress raw records are intentionally not staged while the worker is updating them.
- Both remotes were fetched and checked before this checkpoint; origin and personal `data-placement` heads both remain at `6b3810cfd136547fbb13d4c2a6ecf4e216684d62`. Frozen predictions and cost-model source files are unchanged.
- Next: keep the existing queue/finalizer alive; after terminal state inspect the generated full five-model JSON/Markdown/heatmaps and augmented joint replay, verify exact coverage and failure/numerical separation, then update the final report and push only stable, compact artifacts to both remotes.

## Finalizer I/O reduction — 2026-12-08 09:06 CET

- The live queue checkpoint is a large JSON document because it preserves per-layer admission metrics. The prior finalizer reparsed that document every 30 seconds while the worker was writing it; observed finalizer usage reached about 16% CPU and 1 GB RSS.
- Updated `finalize_unified_27way_queue.py` to monitor only the exact worker PID while it is alive, then read the terminal queue state twice to confirm stability before finalization. Python compilation and `git diff --check` passed.
- Preserved the previous watcher log as `finalizer-before-lowio.log`, stopped only its host-side watcher process, and relaunched the watcher in tmux session `unified27-finalizer-lowio-20261208` with a 60-second polling interval. The new watcher remained at ~0% CPU and 14 MB RSS after 80 seconds; no accelerator worker was stopped or restarted.
- Hardware queue PID `2158882` remains active, at 21/82 candidate rows with zero failures during the first verification, then continued through Llama-3.2-1B timing runs. Exact prediction hash remains unchanged. Available filesystem space remains about 519 GB.
- Next: let the serial queue continue. After it exits, verify finalizer output and coverage before updating the single-chip and joint reports; checkpoint and push those stable artifacts to both repositories.

## Five-model matrix live checkpoint — 2026-12-08 09:22 CET

- Rechecked the active queue and the child decoder process. Queue state is `running`, 24/82 model-policy rows complete, and zero failures. All 15 queued Llama-3.1-8B rows are complete; the runner is continuing the Llama-3.2-1B rows (`r_dram__a_l1__m_auto`, prompt 2048 repetition 1 at the latest snapshot). The decoder child remains part of the same serial worker PID `2158882`.
- The optimized host finalizer (PID `2241802`, tmux `unified27-finalizer-lowio-20261208`) is still attached to that worker and sleeps without rereading the large state while the experiment runs.
- Exact frozen prediction SHA256 remains `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`. No model costs or numerical thresholds changed. Disk check showed about 519 GB available.
- Both project remotes were fetched before this checkpoint. Continue the existing serial queue; after it terminates, inspect all generated artifacts, update the final evaluation report and joint replay, and push only stable result artifacts.

## Five-model matrix live checkpoint — 2026-12-08 09:37 CET

- The five-model current-S queue remains healthy in tmux, with hardware runner PID `2158882`: 27/82 queued model-policy rows complete, zero failures. Llama-3.1-8B's 15 planned rows are complete; the runner is on Llama-3.2-1B `r_l1__a_auto__m_l1`, after eager/trace checks and during timing for P=128 and P=2048.
- The low-I/O host finalizer remains active and waits on the exact runner PID without parsing the live large state. It will regenerate the canonical five-model evaluation, heatmaps, and separately augmented six-model joint replay after the queue exits.
- Frozen prediction SHA remains `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`. No model parameters or admission gates changed. Disk remains at about 519 GB free.
- Both remotes were fetched; the last synchronized commit is `ed2be67c85543ae62e528a1c530a597192145bba`. Continue serial collection, then validate full matrix coverage, per-model ranking metrics, numerical-status separation, and joint replay scope before the next checkpoint push.

## First complete 27-way model result — 2026-12-08 09:49 CET

- Ran a host-only interim join to `/tmp/unified-27way-live-check-20261208.json` while the hardware worker remained active. Llama-3.1-8B is the first model with all 27 policies performance-eligible at both prompt lengths (2/10 full model/prompt cells); other model subsets remain partial. The live queue was still running at 29/82 missing cases, zero failures, with Llama-3.2-1B in progress.
- Preserved the partial evaluation at `results/unified-27way-evaluation-partial-20261208-0947.{json,md}`. The JSON is a direct snapshot of the frozen-manifest evaluator; JSON SHA256 `7f215107892447000659d7cb09bb4a6d05c8e4706e1967b50f67fc751ae2772a`; Markdown SHA256 `64e912919f11c2c312c171bcef1d2d0743797b46c6f04179627ecfd30a791314`. Frozen prediction SHA remains `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`.
- For Llama-3.1-8B P=128: predicted III at 55.409 ms; measured `r_l1__a_l1__m_auto` at 41.205 ms; selector regret 0.439%, Spearman 0.767, DDD reduction 2.725%, measured spread 4.164%. The measured performance winner does not pass the strict DRAM-relative numerical gate (`execution_pass_numerical_discrepancy`).
- For Llama-3.1-8B P=2048: predicted III at 56.746 ms; measured `r_l1__a_dram__m_l1` at 42.684 ms; selector regret 0.345%, Spearman 0.728, DDD reduction 2.761%, measured spread 3.408%. The measured winner passes the strict gate. Performance-only inclusion and numerical admission remain distinct.
- These are retrospective measurements under the frozen analytical model, not held-out predictions. Incomplete-subset aggregate regret/Spearman in the partial table must not be presented as final. Reproduction command: `python experiments/placement_throughput/evaluate_unified_27way.py --evaluate --output /tmp/unified-27way-live-check-20261208.json`.
- The low-I/O finalizer remains active and the hardware queue was not disturbed. Next: finish all remaining 53 rows, regenerate the canonical all-model matrix/figures and augmented joint comparison, then replace partial-only claims with the final coverage-aware analysis.

## Second complete 27-way model result — 2026-12-08 09:53 CET

- After Llama-3.2-1B finished its 15 queued candidates, reran the host-only frozen-prediction join to `/tmp/unified-27way-live-check-20261208-1052.json`. The updated partial snapshot is `results/unified-27way-evaluation-partial-20261208-0952.{json,md}` (JSON SHA256 `bce37b665708776f738b89770a1ce82d878d05a00749cd44354a6b760450e259`; Markdown SHA256 `8b16c58bc3fdc219ab58165ad99b251d3a500bc8d1fa0a6198acf93c08b87fda`). It records 4/10 model/prompt cells fully performance-eligible: Llama-3.1-8B and Llama-3.2-1B at both prompts.
- Llama-3.2-1B P=128: predicted and measured winner III, 0% selection regret, but Spearman is only 0.289; measured improvement over DDD is 4.58% and candidate spread 7.26%.
- Llama-3.2-1B P=2048: predicted III; measured winner `r_l1__a_dram__m_l1`, 1.394% regret, Spearman 0.272; DDD improvement 2.45%, candidate spread 6.27%. All 27 policies at both prompt lengths passed the separate strict numerical gate.
- The model's absolute predictions are poor despite low selection regret: predicted winners are about 30.96/31.30 ms while measured winners are 12.30/12.83 ms (about 2.4–2.5× high). Preserve this error as a result; do not fit decoder timings into the analytical model.
- The serial queue remains active at 30/82, zero failures, and has started Phi-3.5-mini-instruct. Host-only evaluation did not use the accelerator. Continue the queue and finalizer, then rerun the canonical evaluation once all five models complete.

## Live queue checkpoint — 2026-12-08 10:08 CET

- Verified the exact serial worker PID `2158882` and low-I/O host finalizer remain active. Queue state is `running`, 32/82 model-policy rows complete, zero failures. Llama-3.1-8B and Llama-3.2-1B are complete (15 rows each); Phi-3.5-mini-instruct has two completed rows and is running `r_auto__a_auto__m_l1` eager/trace/timing checks.
- The already-pushed partial evaluation checkpoint includes the two completed models with all 27 policies at P=128 and P=2048. Its full snapshot and model-specific numerical distinctions are recorded above; other models are not yet complete.
- Both remotes were fetched before this checkpoint; latest shared commit was `36a31d8c70af3b112b04a1a6dffc4032bc967bcc`. Frozen predictions and analytical source hashes are unchanged; no cost fitting or numerical-threshold changes occurred. Disk has about 518 GB free.
- Next: keep the current serial queue running, then verify the terminal status and finalizer outputs; rerun the frozen evaluator and six-model joint replay, update summary figures/report, and push the completed artifact set.

## Phi stop-boundary checkpoint — 2026-12-08 10:25 CET

- Source branch is `data-placement` at `916d51dc47` before this checkpoint. The frozen single-chip prediction manifest remains `docs/data-placement/results/unified-27way-single-chip-predictions-20261208.json` (previously recorded SHA256 `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`). No analytical coefficients, prediction manifests, or numerical gates were changed.
- The serial worker PID `2158882` and host-only finalizer PID `2241802` are still running. At the latest lightweight queue-state read, 34/82 candidate rows were complete with no failures. The active row was Phi-3.5-mini-instruct `r_auto__a_dram__m_dram`, P=2048 eager/trace checks; the append-only run log then showed the trace pass and start of timing. Hardware work remains serial.
- The user's current instruction is to pause after the Phi model finishes. A host watcher runs in tmux `pause-after-phi` (`/tmp/pause_unified_after_phi.py`), waiting for the Phi summary to contain all 19 planned candidate rows and for the queue state to reach a model boundary (`current_candidate: null`) before sending SIGINT to the runner. This avoids interrupting a candidate and prevents subsequent Qwen queue entries from starting. The normal host-only finalizer is waiting on the runner and will regenerate evaluation artifacts from the resulting stable snapshot.
- This is an intentional partial stop, not completion of the five-model/six-model evaluation. Once Phi finalization is complete, preserve and publish the resulting partial artifacts, then leave the broader research goal paused for the user to direct resumption. Remaining Qwen single-chip rows and the six-model joint study are still outstanding.

## Live Phi queue checkpoint — 2026-12-08 10:40 CET

- The serial worker PID `2158882` is still running under tmux `unified27-five-model-current-s-20261208`; host finalizer PID `2241802` remains idle and attached. The queue is still before the user's requested stop-after-Phi boundary.
- Latest queue checkpoint: 35/82 completed rows, zero failures, including the two complete Llama models (15 rows each) and five complete Phi rows. Phi candidate `r_auto__a_dram__m_l1` has passed its current P=128 and P=2048 execution/timing work; the state writer is still finalizing that candidate, so it has not yet been counted complete. The last direct queue-state snapshot reports this candidate at P=2048 timing repetition 2.
- The pause watcher remains active in tmux `pause-after-phi`, requiring all 19 Phi rows in the completed model summary and a `current_candidate: null` queue boundary before signaling the worker. Qwen's 14 + 19 candidate rows remain out of scope until the user resumes after Phi.
- The updated frozen prediction manifest SHA256 still matches `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`. No model fitting, eligibility changes, or correctness-threshold changes were made. Disk availability was last verified at 518 GB free.
- Current shared branch checkpoint before this note: `2a2510de9e`; next action is to keep the serial queue and boundary watcher running, then inspect the finalizer's partial results and pause as requested.

## Live Phi queue checkpoint — 2026-12-08 10:58 CET

- The serial worker PID `2158882` and host-only finalizer PID `2241802` remain active. Queue state is `running`, 38/82 rows complete, zero failures: 30 Llama rows and 8 Phi rows. The current Phi row is `r_auto__a_l1__m_l1`; P=128 eager/trace and P=2048 eager have passed, with P=2048 trace in progress at the latest snapshot.
- Phi has 19 planned missing S candidates total. The tmux watcher `pause-after-phi` remains armed to wait for the full Phi summary and model boundary; Qwen candidates will not begin after this stop.
- Both the single-chip frozen prediction SHA256 (`7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`) and model/correctness gates remain unchanged. Disk availability remains about 517 GB. No code or cost-model changes were made.
- Previous shared checkpoint: `424c3bb817`. Next: let the serial Phi sweep continue, then validate the stable partial result artifacts and honor the pause before Qwen.

## Live Phi queue checkpoint — 2026-12-08 11:14 CET

- Hardware worker PID `2158882` and host-only finalizer PID `2241802` are still active. The queue is serial, `running`, and has 40/82 rows complete with zero failures: 30 Llama rows and 10 Phi rows. Phi candidate `r_dram__a_auto__m_dram` has passed P=128 eager/trace and P=2048 eager; P=2048 trace is active at the latest snapshot.
- The user-requested stop boundary is still in effect. The watcher in tmux `pause-after-phi` awaits all 19 Phi rows and the model-boundary checkpoint before stopping the worker; no Qwen candidates will be started after Phi.
- The analytical prediction artifact is unchanged (SHA256 `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`), as are admission thresholds and cost parameters. Disk has 517 GB available.
- Previous shared checkpoint: `0b82ef4cc3`. After the Phi boundary, inspect finalizer outputs, record the partial coverage, push those artifacts, then pause for user direction. The Qwen 14+19 candidate rows and full six-model joint study remain unfinished.

## Overnight direction checkpoint — 2026-12-08 11:52 CET

- Re-read the current overnight brief. The active experiment is now the controlled cross-chip/intra-chip study, led by Llama 3.1 8B at 1x4; exhaustive single-chip 27-way work is paused.
- The previous five-model current-S queue has no live worker, child, or finalizer process. Its hardware queue stopped at the safe candidate boundary after 43/82 rows (Llama 3.1 8B: 15; Llama 3.2 1B: 15; Phi-3.5-mini: 13). The host finalizer completed and regenerated partial evaluation tables and figures. The six remaining Phi rows and 14 Qwen2.5-1.5B plus 19 Qwen2.5-7B rows are deliberately not being resumed under the new scope. Preserve the 1.4 GB queue JSON unchanged; it still says `running` because SIGINT arrived during the atomic state write. `experiments/placement_throughput/results/unified-27way-current-s-five-model-20261208/pause-record.json` records the authoritative terminal boundary and finalizer output.
- Fetched both `origin/data-placement` and `personal/data-placement`; both still match local HEAD `e957422e12`. No accelerator users/processes were visible and the shared lock file had no holder at the check. Llama 3.1 8B checkpoint exists at `/home/corey/models/Llama-3.1-8B-Instruct/config.json`.
- Reviewed audit commit `9e95a2cc90`'s 31-line residual-S local L1 accounting correction. Its change separates local residual-add accesses from interleaved norm copies and avoids charging residual traffic again as DRAM reads/writes. Applied only `local_analytical.py` from that commit (not its regenerated prediction manifests), and added a regression check for the exact Qwen-shaped local accounting path.
- Verification: `pytest models/tt_transformers/tt/auto_shard/tests/test_local_analytical.py -q` passed 11 tests; full `pytest models/tt_transformers/tt/auto_shard/tests -q` passed 215 tests and 176 subtests (3 warnings). The only extra output was existing TTNN nanobind leak notices on interpreter shutdown.
- Previous frozen prediction SHA `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1` remains historical. This source correction changes the analytical identity, so new Llama predictions must be regenerated and frozen before any timing run. The old 28.48 ms/token observation is IDD and must not be relabeled as DDD. Existing 1x4 repeat manifests omit prompt/generation length metadata; do not reuse their times unless the exact workload is verified from logs.
- Next: commit and push only the residual-S model/test and pause/evaluation artifacts; regenerate frozen predictions for the six Llama 1x4 plans (attention weights `(1,None)`, MLP `(1,None)` or `(None,1)`, local `DDD`/`IDI`/`IDS`); then verify health and execute the prioritized serial hardware comparisons. Keep numerical status separate from execution and timing.

## Targeted Llama weight-placement study setup — 2026-12-08 12:18 CET

- Current shared code checkpoint before this update: `a03d5c19dd930c4f2d47a684be417b3a053d3dfb`. The unmodified five-model 27-way queue remains intentionally paused at 43/82 rows; no Qwen exhaustive candidates have been restarted.
- Checked no active decoder, queue, or finalizer process. Acquired `/tmp/tt-metal-hardware-experiments.lock`; `fuser` reported no active owners of visible Tenstorrent nodes. Stock `test_physical_discovery --gtest_filter=PhysicalDiscovery.PrintHostTopology` passed in 0.49 seconds. The host exposes two N300 device nodes; the runtime discovered chip IDs 0–3. This establishes topology discovery only; a 1×4 model open/run is still required.
- Added optional S-program observations to `joint_plan_benchmark.py`. When `JOINT_BENCHMARK_PROGRAM_OBSERVATIONS` is set, the runner records actual requested/compute grid, TTNN program configuration, explicit-versus-fallback counts, and layer/module observations. Disabled by default; it does not change the selector or arithmetic path.
- Added `run_weight_placement_interaction_queue.py`, a deterministic 18-job queue: the first six measurements follow the specified priority order, followed by two counterbalanced paired rounds. Each job uses the existing locked runner, 4 bounded heartbeat retries, isolated logs, atomic checkpoints, resume support, and automatic progression to the next case after failures. It records performance evidence separately from numerical admission and checks the selected complete plan against the requested axes/policy; IDS runs additionally require observed MLP program grids to match the frozen grid with zero fallback.
- The 128-token prompt file from the earlier Llama study was verified using the local tokenizer: 128 tokens without special-token insertion (129 including the BOS token). Prompt SHA256 `0c9e76faf63a4d80fea3a73062617c69c36ab0905dadcef0b666de59065e34da`.
- Re-froze predictions after the runner instrumentation was added and before any model timing run. Prediction manifest: `docs/data-placement/results/llama31-1x4-weight-placement-interaction-predictions-20261208.json`, SHA256 `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`; analytical source commit `a03d5c19dd930c4f2d47a684be417b3a053d3dfb`; source-set SHA256 `792b8aa605ba3940dcea469dd2857b1e3eb9613cc77893a9a972100b44aa1d93`. All listed source hashes match the current files.
- Frozen predictions retain the crossover: `(1,None)` predicts IDI 27.394 ms/token and IDS 28.695; `(None,1)` predicts IDI 29.256 and IDS 28.870, so IDS is predicted 0.387 ms/token faster than IDI only for model-axis MLP sharding. Prediction includes all six DDD/IDI/IDS cases; per-case architecture table is in `results/llama31-1x4-weight-placement-interaction-20261208.md` and full details in the JSON.
- Existing Llama 1×4 repeats are not compatible: their decode length was 200 and/or their MLP placement was not the tested alternate. They are not reused. The old 28.48 ms/token observation remains IDD, not DDD.
- Next: push this checkpoint to both remotes; launch the resumable 1×4 queue in tmux, verify the first pinned model-axis IDI run opens and completes, inspect actual execution-plan/policy output and initial timing, and let the queue continue through the six initial comparisons. Numerical status remains pending and distinct from performance status; no DDD-relative strict admission is claimed by a timing pass.

## Queue cache reuse checkpoint — 2026-12-08 12:21 CET

- Before launching, adjusted `run_residency_repetitions.py` to accept a cache namespace. The interaction queue now shares loaded tensor-cache artifacts across DDD/IDI/IDS under the same MLP weight partition while keeping `(1,None)` and `(None,1)` partitions isolated. This does not change model arithmetic, the selector, or the frozen predictions; compiled program cache remains shared as before.
- The updated deterministic plan-only check still yields 18 jobs, with `rep01-model_axis-IDI` first, and validates the frozen prediction SHA256 `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`. Both queue and repeat-runner Python files compile; `git diff --check` passes.
- Next: fetch both remotes, commit/push this cache-path change, then start the tmux queue and verify the first exact-plan measurement before leaving the serial runner to proceed.

## First targeted hardware run started — 2026-12-08 12:22 CET

- Both repositories were fetched before the latest push; `coreydipsy/data-placement` and `abhip02/data-placement` now both point to `bc93c5c4fa125ae392b0c37bcf92a22c621640f5`.
- Started detached tmux session `llama31-weight-placement-20261208` (pane PID 2368870) running `experiments/placement_throughput/run_weight_placement_interaction_queue.py`. Queue log: `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/queue.log`; state: `queue-state.json`.
- First job is `rep01-model_axis-IDI`: Llama 3.1 8B, 1×4, batch 1, DP 1, prompt 128, generation 128, attention weights `(1,None)`, MLP weights `(None,1)`, local `r_l1__a_dram__m_l1`. Inner locked runner PID 2368968; model benchmark child PID 2368971. Per-run log and target/prediction artifacts are under `runs/rep01-model_axis-IDI/attempt-01/`.
- At this checkpoint, the hardware test is alive; no candidate result has completed yet. The initial queue is serial and will continue through all six cases even if one fails. Repetitions two and three are counterbalanced; timing outcomes do not overwrite or refit the frozen predictions.
- Current queue identity after the cache update: `fd31096d99fcf4d3c89efdb55181f0848ebbce2dedb0c42a185ca10ba8959c05`; it was verified before launch. The earlier pre-cache planning identity was `71a408d8de7b10008b18a6f965cdcf8cfb47a002f9870d631c6974bf5f69d281`. Frozen prediction SHA256: `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`.
- Numerical status remains pending separately. The performance harness does not produce PCC/NRMSE, and no numerical pass is inferred from this run.
- Resume command: `tmux attach -t llama31-weight-placement-20261208`; inspect with `tail -f experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/queue.log` and the queue state JSON. Do not start another hardware job while this serial queue is active.

## Llama 1×4 interaction result checkpoint — 2026-12-08 12:32 CET

- The targeted 18-job queue finished: six fixed weight-split/policy cases, each measured three times. All 18 passed execution and timing. Exact pinned plans were recorded; every IDS run observed the requested MLP grid and explicit TTNN program with zero fallback. Raw state and per-run artifacts are under `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/`.
- Frozen predictions remain unchanged (manifest SHA256 `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`). Results: model-axis MLP `(None,1)` gives medians DDD 36.31 ms, IDI 35.26 ms, IDS 34.69 ms. IDS is 1.62% faster than IDI by medians (paired-round deltas −1.04, −0.02, −0.59 ms), versus a frozen predicted 0.387 ms/token advantage. The gain is small relative to variability; gather more paired IDI/IDS repeats before making a strong reliability claim.
- Intermediate-axis MLP `(1,None)` gives medians DDD 29.05 ms, IDI 28.09 ms, IDS 29.78 ms. IDS is 6.02% slower than IDI; frozen model predicted a 4.75% slowdown. The ranges do not overlap and all three rounds have the same ordering. This supports the predicted crossover direction: MLP weight partition changes the preferred local placement.
- S grid/program observation: model-axis uses `[4,8]`/32 active cores; intermediate-axis uses `[4,4]`/16. All requested MLP stages use explicit configurations and report zero fallback. Actual program parameters and stage details are in the queue state's `observed_S_programs` records.
- The measured prediction comparisons remain performance-only. No PCC/NRMSE metrics were collected; every case remains `separate-validation-pending`. Numerical eligibility is not inferred.
- Precision limitation: the frozen architectural weight-traffic estimate assumes BF8_B, but runtime logs show BFLOAT4_B gate/up W1/W3 weights and BFLOAT8_B down W2/attention. Preserve the frozen predictions; report this assumption mismatch, and base future interpretation on observed weight precision.
- Updated report: `docs/data-placement/results/llama31-1x4-weight-placement-interaction-20261208.md`. Compact machine-readable outputs: `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/{summary.json,summary.md,queue-manifest.json,queue-state.json}`. The queue is terminal and its tmux process has exited; no hardware experiment is currently running from this queue.
- Next: (1) checkpoint/push these completed artifacts to both remotes; (2) run two additional counterbalanced model-axis IDI/IDS pairs using the same frozen plans and workload, without changing predictions; (3) then freeze one Qwen2.5-7B S-favorable prediction context before its targeted hardware test. Keep strict numerical validation separate and do not resume the old 27-way queue.

## Model-axis paired-repeat checkpoint — 2026-12-08 12:44 CET

- The initial 18-job queue is complete, and a separate resumable follow-up queue completed four more runs (two counterbalanced model-axis IDI/IDS pairs). Both queues use the same frozen prediction manifest SHA256 `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`; no predictions or cost coefficients changed.
- Combined model-axis MLP `(None,1)` medians: DDD 36.31 ms (n=3), IDI 35.26 ms (n=5), IDS 34.63 ms (n=5). Five paired IDS−IDI differences are `[-1.04, -0.02, -0.59, -1.83, -0.18]` ms; mean −0.732 ms, median −0.590 ms. Thus every paired round favors IDS, but one is almost tied; the marginal median gap is only 0.63 ms/token (1.79%) and the IDI run range is 1.69 ms. Report as a modest, consistent directional result, not a production guarantee.
- Intermediate-axis MLP `(1,None)` remains DDD 29.05 ms, IDI 28.09 ms, IDS 29.78 ms (n=3 each). Paired IDS−IDI differences are `[+1.74, +2.60, +1.63]` ms. IDS is 6.02% slower by medians and the timing ranges do not overlap. The predicted S/I crossover is observed under both weight splits.
- Every run passed, pinned the exact requested plan, and observed all S MLP stages on the frozen grid/program with zero fallback. Actual grids: `[4,8]`/32 cores for model-axis MLP sharding, `[4,4]`/16 for intermediate-axis. Strict numerical metrics remain uncollected; all results remain performance-only and not numerical admissions.
- The runtime uses BFLOAT4_B for gate/up W1/W3 and BFLOAT8_B for down W2/attention. The frozen traffic explanation assumes BF8_B everywhere, so retain that as an explicit model assumption and do not retrofit predictions.
- Hardware preflight was run under the shared read-FD lock after confirming no worker/device owner: `tt-smi -ls` listed both N300 cards; stock `test_physical_discovery --gtest_filter=PhysicalDiscovery.PrintHostTopology` passed and discovered chip IDs 0–3. Existing unknown-motherboard warnings persist, without topology failure. The `/tmp/tt-metal-hardware-experiments.lock` is owned by `abhi` and mode 664; `corey` can acquire it through the repository's `idle_lock()` (which opens read-only), while shell `flock` default write-open fails. No permission change was made.
- New reproducible artifacts: `experiments/placement_throughput/run_weight_placement_interaction_followup.py`, `summarize_weight_placement_interaction.py`, supplemental per-run records under `experiments/placement_throughput/results/llama31-1x4-weight-placement-modelaxis-followup-20261208/`, and merged measurements in `llama31-1x4-weight-placement-interaction-20261208/combined-summary.{json,md}`. The main Markdown report now includes five paired model-axis repetitions.
- The old `unified-dis-predictions-20261208.json` is not suitable as a source-matched frozen prediction for a new hardware cell: its recorded `local_analytical.py` SHA is `808418...`, while the current source hash is `62127a...`. Do not base a new Qwen/alternative measurement solely on that older prediction. Regenerate and freeze the exact secondary-model predictions against current sources before any run.
- Current branch before this checkpoint commit: `7ec37af63a`; both remotes were at that commit before these edits. Active objective remains: choose a current-source, analytically S-favorable Qwen2.5-7B or alternative context, freeze its predictions before measurement, then run the minimal targeted comparison; keep numerical correctness separate and preserve the old stopped 27-way queue.

## Overnight secondary-context checkpoint — 2026-12-08 13:06 CET

- Resumed from commit `9e4e321215c14aaaa366ac08fe0b16a54b55f6b2`; fetched both `origin/data-placement` and `personal/data-placement`, and both refs still equal local HEAD. The broad pre-existing dirty/untracked tree remains untouched; future commits will stage only the new study files and this checkpoint.
- Confirmed the previous 27-way hardware worker is stopped at its intentional boundary; no placement, decoder, or joint benchmark worker is active. The shared hardware lock is idle and usable via the repository's `idle_lock()` helper.
- Reused the current unified model for a host-only S screen. On Qwen2.5-7B 1x4, across the four tested attention/MLP weight-axis pairs, the best S plan remains about 44.5 ms slower over 127 timed steps than the best D/I plan. It is not a compelling S-favorable hardware case, so no Qwen timing run was launched. Llama 3.2 1B has one predicted attention-S lead of only 1.400 ms across 127 steps (0.01094 ms/token, about 0.08%); that is too small to distinguish reliably from timing noise.
- Selected a narrower Llama 3.1 8B follow-up to test whether P0's MLP-S crossover persists when attention weight sharding also changes: 1x4, batch/DP 1, prompt 128, generation 128, max sequence 1024, attention weights `(None,1)`, MLP weights `(None,1)`, candidates DDD/IDI/IDS. Frozen predictions are in `docs/data-placement/results/llama31-1x4-modelaxis-attention-followup-predictions-20261208.json`, SHA256 `75a130ecb83ef2f3726a5291bb0da6f9892a987e109ef5ad32a592dec0a9d0f4`, source commit `9e4e321...`, source-set SHA `8d0e6fc6bc5795f2022e6aae654d1e3b2d82d10333ef4209a568415f2736368a`. Predictions: DDD 29.7134, IDI 29.5914, IDS 29.2048 ms/token; IDS is predicted 0.38664 ms/token faster than IDI. MLP S mapping is fixed to 4x8, 32 active cores, gate block 1, down block 7.
- Prepared `experiments/placement_throughput/run_llama31_attention_partition_followup.py`: 9 deterministic jobs in three counterbalanced rounds, complete selected-plan checks, actual MLP grid/program/active-core/fallback observations across all 32 layers, shared hardware locking and bounded heartbeat retries through the existing runner, resumable per-job results, and numerical status kept separate. `--plan-only` passed and its manifest is saved beside the preflight logs.
- Hardware preflight at 13:03 CET passed under the shared lock: `/usr/local/bin/tt-smi -ls` and stock `test_physical_discovery --gtest_filter=PhysicalDiscovery.PrintHostTopology` both returned 0. Raw output is under `experiments/placement_throughput/results/llama31-1x4-modelaxis-attention-followup-20261208/preflight/`.
- Numerical admission has not been measured for the new exact weight-split combination; performance pass will not imply numerical validation. No experiment was active at this checkpoint.
- Next: make a narrow checkpoint commit containing only the frozen prediction, queue, preflight, report, and this note; push safely to both remotes. Then launch the nine-job queue in tmux, verify its first run reaches the exact pinned plan and MLP observation checks, and let it progress serially. Update the report and checkpoint after completion or a meaningful blocker.

## Follow-up queue active — 2026-12-08 13:07 CET

- The frozen-plan checkpoint was committed as `21a6b3b8bd` and pushed to both remotes; `git ls-remote` verified both `data-placement` refs at `21a6b3b8bdaa770d22e1912b1a756525d63d1537`.
- Started the secondary Llama 3.1 attention-partition follow-up in persistent tmux session `llama31-modelaxis-attention-followup-20261208`. Queue process PID `2380561`; first inner residency runner PID `2380659`; current model benchmark PID `2380662`. Queue identity `f70c5572a574e03cdc41c2daf7d81d49b68c5f55f75ce75c1ecf2ac8940641bd`.
- The first job is `rep01-IDI` with attention and MLP weights both `(None,1)`, local `r_l1__a_dram__m_l1`. It is currently using both N300 device nodes; `fuser` shows only the expected benchmark PID. The shared lock is held by the runner. No duplicate or competing experiment was started.
- Live queue log: `experiments/placement_throughput/results/llama31-1x4-modelaxis-attention-followup-20261208/queue.log`; state: `.../queue-state.json`; current attempt log: `.../runs/rep01-IDI/attempt-01/queue-runner.log`. Resume/inspect with `tmux attach -t llama31-modelaxis-attention-followup-20261208` or `tail -f experiments/placement_throughput/results/llama31-1x4-modelaxis-attention-followup-20261208/queue.log`.
- Once this first run completes, inspect the pinned-plan prediction artifact and ensure subsequent jobs proceed only after the outer state records completion. Queue source and predictions are frozen; numerical correctness remains unmeasured and separate.

## First follow-up job and resume-checkpoint fix — 2026-12-08 13:12 CET

- The first IDI run completed successfully at 34.48 ms/token. Its captured selected plan matched the exact 1x4 mesh, attention/MLP `(None,1)` weight placements, and `r_l1__a_dram__m_l1` local policy. Raw result, target, ranked-plan record, and logs are under `.../llama31-1x4-modelaxis-attention-followup-20261208/runs/rep01-IDI/attempt-01/`.
- The first outer queue process then exposed a checker bug: IDI has `expected_execution_mapping: null`, but the S-only checker read `.get("mlp")` before checking policy. No hardware failure occurred; the inner run returned exit 0 and its completed artifact was preserved. Fixed the checker guard and resumed the same queue identity. The repeat runner recognized the completed run and reused its saved result; it did not repeat the hardware timing.
- The queue is now running `rep01-IDS`. Queue process PID `2383647`, inner runner PID `2383747`, benchmark PID `2383751`. `fuser` shows only PID `2383751` on both Tenstorrent nodes. Current state: 1/9 jobs completed, zero experiment failures.
- The queue source hash changed only for the host-side checker fix. The restart guard permits that exact script-hash difference only after confirming the entire frozen experiment manifest is otherwise identical; it preserves the original queue identity and records the recovery runner hash in state. Predictions and measurement configs are unchanged.
- New checkpoint commit is pending; next: checkpoint/push the small queue fix and this status note, then let IDS complete and verify all-layer grid/program observations before proceeding to DDD.

## Targeted attention-partition follow-up complete — 2026-12-08 13:23 CET

- Source head before this checkpoint: `38e738b296f768e1a4a69fe5e3229ddc8fb37c28` (`data-placement`); remote synchronization will be verified after committing the study artifacts below.
- The overnight exhaustive current-S queue remains intentionally stopped after 43/82 candidate rows. The pause record says the remaining rows are Phi 6, Qwen2.5-1.5B 14, and Qwen2.5-7B 19. The 33 Qwen rows are unfinished rows of that superseded exhaustive queue, not a requirement to repeat Qwen's archived 27-way results; do not resume that queue under the current targeted scope.
- The Llama 3.1 8B 1x4 attention-partition follow-up completed 9/9 jobs (DDD, IDI, IDS, three counterbalanced rounds), with zero failed jobs. Workload: batch=DP=1, prompt=128, requested generation=128, max sequence=1024, 127 timed decode steps. Attention and MLP weight axes were both `(None,1)`.
- Frozen predictions were not modified: manifest SHA256 `75a130ecb83ef2f3726a5291bb0da6f9892a987e109ef5ad32a592dec0a9d0f4`. Predicted DDD/IDI/IDS: 29.713/29.591/29.205 ms/token. Measured medians: 35.70/34.48/33.83 ms/token (n=3); median improvements over DDD were 3.42% for IDI and 5.24% for IDS. Paired IDS−IDI deltas were `[-0.72,+1.34,-0.92]` ms, so the apparent 0.65 ms median gap is smaller than IDS's 1.69 ms run range and paired directions vary. This does not establish a reliable S advantage for this attention split. Absolute latency was underpredicted by roughly 16–20%; no fitting or prediction changes were made.
- Exact IDS program observation passed on every layer in all three repetitions: MLP grid 4x8, 32 active cores, frozen gate/down block settings, and zero fallback. The queue's exact plan checks passed. Numerical metrics were not collected; this remains a performance-only comparison, not numerical admission.
- The report and machine-readable artifacts are in `docs/data-placement/results/llama31-1x4-modelaxis-attention-followup-20261208.md` and `experiments/placement_throughput/results/llama31-1x4-modelaxis-attention-followup-20261208/` (4.8 MB, including raw per-run records/logs, compact summary, frozen plan and pre/postflight logs). `experiments/placement_throughput/summarize_llama31_attention_partition.py` reproduces the compact aggregation/report append. Post-run `tt-smi -ls` and stock topology discovery both passed; no reset was needed.
- No accelerator worker remains active. Next: checkpoint/push these report and raw evidence files to both remotes; then use the frozen analytical audit to select one or two distinct, strongly S-favorable weight-partition contexts (without measuring the full Qwen queue). Freeze the exact predictions before each hardware run. Do not select the Llama 3.2 nominal 0.08% edge as a meaningful performance discriminator. Keep numerical checks separate and never tune the model against these decoder measurements.

## Secondary S-context decision and runner preparation — 2026-12-08 13:40 CET

- Starting head: `8c5b7265bb5ec00cabdd258ac2542b3671af44bb`; both remotes matched this head after the previous results push.
- Re-ran a host-only paired-plan screen with the current unfitted selector over the six known model shapes and four mesh shapes. It compared each feasible S placement with the corresponding I placement under the same cross-chip attention/MLP weight axes and unchanged other local roles; 2,600 exact S/I plan pairs were available. The only material predicted S advantage remains Llama 3.1 8B 1x4 with model-axis MLP weight sharding: about 49.49 ms over the 127-step window (0.390 ms/token). The next favorable prediction is Llama 3.2 1B 1x4 attention-S: 1.400 ms total (0.01094 ms/token, about 0.08%). Other pairs are ties or favor I. Gemma has no legal complete plan at 1x1 or 1x2. This was an analytical screen only; no hardware timing informed it and no cost parameters changed.
- Qwen2.5-7B remains unsuitable for a targeted S timing run: its prior current-source screen showed its best S plan about 44.5 ms slower over the same timed window than the best D/I plan. The next alternate is therefore the small, downloaded Llama 3.2 1B near-tie. The existing frozen manifest `results/llama32-1x4-attention-s-predictions-20261208.json` has SHA256 `2d5bd4dabe5543675907bd95137d096691b29c109cfbdf7af41f41ddead841f3`; every analytical source hash matches the current source tree. It predicts DDD 13.6753, III 13.6617, and attention-S `r_l1__a_auto__m_l1` 13.6507 ms/token for attention/MLP weight axes `(None,1)`, `(None,1)`. The S mapping is storage/compute grid 4x4, active cores 16, QKV block 1, output block 4, output subblock 1. Prediction remains frozen; the expected S/I gap is too small to claim a useful win.
- Extended the generic residency measurement runner with optional counterbalanced cyclic candidate ordering, per-run width-shard program-observation files, and `--continue-on-failure`. Default ordering/failure behavior is unchanged. This allows the planned 3×3 DDD/III/S near-tie study to keep progressing after a candidate failure while preserving each run's exact mapping evidence and existing bounded heartbeat retries.
- Verified the runner with `py_compile`; the host-only capability plan for Llama 3.2 1x4 admitted exactly DRAM baseline plus `r_l1__a_auto__m_l1` under `--capability-study --include-shape-driven --admission-lengths 128`. No model run has started yet. Numerical admission will be recorded separately and DRAM remains only the existing comparator.
- Next: checkpoint/push the runner and this note, then run one prompt-128 capability admission (DRAM baseline plus the exact attention-S policy) and the frozen DDD/III/S 3-round counterbalanced performance queue on 1x4. Preserve any DRAM-relative discrepancy without treating it as proof of wrong execution. The original 27-way queue remains intentionally paused; its 33 unfinished Qwen rows are not resumed.

## Llama 3.2 targeted attention-S timing started — 2026-12-08 13:51 CET

- Confirmed the old exhaustive 27-way worker is absent; the only active `automapper` tmux pane is the Codex CLI. No device nodes had owners before the run. The shared `idle_lock()` health preflight passed both `/usr/local/bin/tt-smi -ls` and stock `PhysicalDiscovery.PrintHostTopology`; outputs are saved under `experiments/placement_throughput/results/llama32-1x4-attention-s-timing-20261208/preflight/`.
- Rechecked the frozen Llama 3.2 1x4 prediction source hashes: all 14 source files match exactly. Prediction manifest SHA256 remains `2d5bd4dabe5543675907bd95137d096691b29c109cfbdf7af41f41ddead841f3`; source-set SHA256 `67bddc754230b2871d0a30e126949c803133704b953c58ad7ce7be6845272ae2`. No analytical coefficients or mappings were changed after freezing.
- Started a separate, targeted 3-round counterbalanced DDD/III/attention-S timing study (not the paused exhaustive queue) in tmux session `llama32-1x4-attention-s-timing-20261208`. Queue PID 2392853; current model benchmark PID 2392857; the runner holds the shared hardware lock. The first job is rep01 DDD; device ownership is only PID 2392857 on `/dev/tenstorrent/0` and `/dev/tenstorrent/1`.
- Exact workload: Llama-3.2-1B, mesh 1x4, batch=DP=1, prompt=128, requested generation=128 (127 timed decode steps), max sequence=1024, both attention and MLP weight axes `(None,1)`. Planned order is DDD/III/S, III/S/DDD, S/DDD/III; nine runs total. Logs, results, targets, predictions and actual program observations are being written in `experiments/placement_throughput/results/llama32-1x4-attention-s-timing-20261208/`.
- Frozen predicted TPOTs: DDD 13.6753166, III 13.6616866, attention-S (`r_l1__a_auto__m_l1`) 13.6507472 ms/token. The predicted S-vs-III margin is only 0.0109394 ms/token (~0.08%); do not claim a meaningful win if repeated timing variation is larger. The prior P128 admission passed eager/trace and exact DRAM-snapshot comparison; independent-reference quality remains unestablished.
- Continue monitoring this same tmux job; do not start a duplicate. After completion, verify all selected plans and each S program observation, aggregate paired timing variability, record post-run hardware health, update the result report, then checkpoint and push to both remotes. The old 27-way queue stays paused.

## Targeted attention-S transfer check complete — 2026-12-08 14:04 CET

- The three-block Llama 3.2 1B 1x4 queue completed all 27 runs (9 each DDD, III, I-S-I) with zero run failures. Every selected prediction matched its target mesh, weight axes and local policy. All nine S runs observed the exact attention 4x4 grid with 16 active cores; there were 144 observation records and zero fallback. The three persistent tmux sessions exited; no placement worker or device owner remains.
- Across all nine repetitions, medians/ranges/standard deviations were DDD 14.01 ms/token (2.41 range, 0.76 SD), III 13.61 (0.34 range, 0.11 SD), and I-S-I 13.43 (2.51 range, 0.82 SD). Median S-minus-I was -0.18 ms/token, but paired delta median was -0.14 ms and SD 0.84 ms; paired signs were mixed (five negative, four positive). The frozen predicted advantage was only -0.01094 ms/token (~0.08%). The predicted ranking matches the measured medians (rho=1.0), but the S-vs-I difference is not distinguishable from measured variation. The median reductions vs DDD (III 2.86%, S 4.14%) are descriptive, not robust wins because DDD/S also had large outlier ranges.
- The P128 capability admission separately passed eager/trace and exact DRAM-snapshot comparison for this S candidate: PCC minimum 1.0, NRMSE maximum 0, with 579 eager and 387 trace samples. This is not independent-reference numerical quality. No DRAM-ground-truth claim is made.
- Final post-study `tt-smi -ls` and stock physical topology discovery passed under the shared lock. Preflight/postflight outputs are preserved under the first and last timing-block directories. No reset was performed.
- Added `experiments/placement_throughput/summarize_llama32_attention_s_timing.py`, which validates exact frozen prediction hashes, selected-plan identities and S mapping observations before writing JSON/CSV/Markdown summaries. `py_compile` and execution over all three completed blocks succeeded. No cost-model fit or source-model change was made.
- Consolidated the primary Llama 3.1 MLP weight-partition crossover, Llama 3.1 attention-partition follow-up, and Llama 3.2 transfer check in `docs/data-placement/results/overnight-weight-sharding-placement-case-studies-20261208.md`. The main architectural case remains Llama 3.1 8B: intermediate-axis MLP weights favor IDI (IDS measured 6.02% slower); model-axis weights favor IDS by 1.79% median, with five of five paired rounds favoring IDS. The detail tables, predicted collective/traffic explanation, precision-assumption caveat, numerical status and limitations are documented.
- Raw Llama 3.2 timing records and reports are under `experiments/placement_throughput/results/llama32-1x4-attention-s-timing-{20261208,repeat-20261208,repeat2-20261208}/`; the combined JSON/CSV/Markdown is in the `repeat2` directory. Frozen predictions remain unchanged at SHA256 `2d5bd4dabe5543675907bd95137d096691b29c109cfbdf7af41f41ddead841f3`. The old exhaustive queue remains paused; no Qwen reruns were launched.
- Next: fetch both remotes, commit only these targeted reports/runner summaries and compact run evidence (excluding saved tensor snapshots), push to both repositories, and verify identical branch heads. Then use the consolidated evidence as the current stopping point for this overnight hypothesis: the main Llama 3.1 crossover is supported directionally; Llama 3.2 transfer and the Llama 3.1 attention-partition follow-up are inconclusive. Further hardware work should target a new analytically distinct hypothesis rather than repeat these cases.
