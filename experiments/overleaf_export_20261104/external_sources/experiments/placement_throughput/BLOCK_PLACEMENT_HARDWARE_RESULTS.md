# Shared decoder placement: hardware study

Base checkout: `data-placement`, fetched at `01f9aff260`. The checkout was clean,
so it was fast-forwarded without a separate worktree. No applicable `AGENTS.md`
was found. Both the machine-agent prompt and hardware handoff were read before
chip execution. Historical MLP reports and profiles are unchanged.

## Current outcome

Both eight-policy interleaved studies completed
`plan -> probe -> admit -> collect -> fit -> validate -> smoke` successfully.
Expanded Qwen7B reached a frozen fit and preliminary held-out checkpoint, then
was parked at the user's request to prioritize attention capability work. Expanded
Qwen1.5B was not started. Neither expanded result is a promoted profile.

Each interleaved study admitted the four residual/MLP DRAM/L1 combinations with
attention in DRAM. All four attention-L1 combinations failed the unchanged
numerical gates and were excluded. The selector chose residual L1, attention
DRAM, MLP L1 on all held-out workloads in both models.

## Verified environment

- Host: `boromir.cps.tum.de`; account `corey`.
- Interpreter: `/home/abhi/miniforge3/envs/metalium/bin/python`, Python 3.11.15.
- Torch 2.11.0+cpu; Transformers 4.53.0; TTNN 0.1.dev27837; pytest 9.0.3.
- Runtime root: `/home/abhi/tt-metal`.
- Installed binary: `/home/abhi/tt-metal/ttnn/ttnn/_ttnn.so`, SHA-256
  `5342c4a4e608982ae201db6ad0f5002106d3af32f9dc52b7903f27327373bb8b`.
- Probe-confirmed execution: physical chip 0, Wormhole, mesh 1x1, worker grid 8x8,
  1,465,568 unreserved L1 bytes/core, reference backend, batch 1, `memory_first`,
  native fused-QK rotary, host sampling and tracing.
- Both checkpoints and tokenizer files are readable at
  `/home/corey/models/Qwen2.5-7B` and `/home/corey/models/Qwen2.5-1.5B`.
  The probe identities hash actual checkpoint contents; these hashes, precision
  and per-layer KV metadata are in each `probe.json`.
- Fixed allocation: max sequence 4096; 64 pages of 64 tokens. Timing excludes
  iteration zero and retains 127 unrounded end-to-end decode durations, including
  host sampling. Each process uses the saved token trajectory and seeded page table.

The actual device nodes and ownership were checked outside the sandbox. The
runner retains its shared `/tmp/tt-metal-hardware-experiments.lock` and idle
checks. No device reset or third-party job interruption was performed.

## Interleaved results

Each model has 48 development timing processes, 36 held-out manual processes,
9 held-out automatic processes and an ordinary-generation smoke test. There
were three fresh-process repetitions per timing configuration. No additional
noise-resolution repetitions were required. Each complete study records 118
passing processes and four numerical rejections, including probe, trajectory
and correctness runs in those counts.

All values below are median TPOT in milliseconds. “Best manual” is the lowest
median among numerically admitted policies. Automatic is measured in separate
processes; a slightly lower automatic median reflects sample variation rather
than negative theoretical selection regret.

| Model | Held-out prompt tokens | DRAM | Best manual | Automatic | Automatic gap vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 256 | 38.0200 | 37.1686 | 37.1681 | -0.0013% |
| Qwen2.5-7B | 768 | 38.6525 | 37.4470 | 37.2525 | -0.5194% |
| Qwen2.5-7B | 1536 | 39.0284 | 37.9171 | 38.0184 | 0.2671% |
| Qwen2.5-1.5B | 256 | 17.2281 | 16.5236 | 16.5352 | 0.0705% |
| Qwen2.5-1.5B | 768 | 17.2104 | 16.8222 | 16.7069 | -0.6854% |
| Qwen2.5-1.5B | 1536 | 17.4930 | 16.8789 | 16.8857 | 0.0408% |

Worst held-out candidate prediction error: **0.8010%** for 7B and **1.1659%** for
1.5B. The selected manual plan's regret was at most **0.1088%** for 7B and zero
for 1.5B. The gate uses separately measured automatic TPOT: its worst positive
median gap was **0.2671%** and **0.0705%**, respectively. Every conservative
observed-range upper bound remained below 3%; no case was inconclusive.

At 7B/1536, MLP-only L1 had the lowest manual median, while the selector chose
residual-plus-MLP L1. This near-tie mismatch is retained, not relabeled as exact
winner agreement. Both model profiles passed the measured-regret gate and their
normal-generation smoke tests. These are bounded placement/timing checks, not
language-quality evaluations or multi-chip support claims.

Raw repetitions, all admitted policies and development contexts are preserved in
`generated/block-hw-01f9-attempt4/*-summary.json` and the underlying run results.

## Numerical rejections

The interleaved role-memory plans with attention L1 failed at the first checked
layer-0 output at decode position 128:

| Model | PCC | NRMSE | Required gates |
| --- | ---: | ---: | --- |
| Qwen2.5-7B | 0.955693 | 0.302365 | PCC >= 0.999, NRMSE <= 0.05 |
| Qwen2.5-1.5B | 0.970889 | 0.239465 | Same |

For each model this excluded `r_dram__a_l1__m_dram`,
`r_dram__a_l1__m_l1`, `r_l1__a_l1__m_dram`, and `r_l1__a_l1__m_l1`.
The failure tensors and hashes are retained. Offline inspection of the first
7B failure also found hidden, logits and KV-snapshot differences. The kernel-level
cause has not been established or fixed. The successful calibrations rank only
the remaining eligible plans; they do not establish correctness of attention L1.

## Setup fixes and restart history

1. Attempt 1: standalone probe failed topology auto-discovery before model
   construction. The probe now imports the existing auto-shard topology setup,
   matching the production path's verified Boromir descriptor.
2. Attempt 2: the probe passed, but construction hit the physical-device identity
   guard because the demo fixture had not pinned the requested chip. The worker
   now explicitly pins mesh opening to device 0 and rejects conflicting requests.
   The constructed-model identity guard remains intact. A CPU regression test was added.
3. Attempt 3 completed admission, but revealed that rejected snapshot files were
   saved only after comparison passed. The worker now saves and hashes snapshots
   before coverage/numerical/trace comparison, and includes evidence paths in
   rejection results. Gates and timing operations were not changed.
4. Attempt 4 restarted the full study after those source changes. Only converted
   weights were reused. A user interruption during development collection stopped
   the driver after 30 passing timings; after the user requested continuation,
   unchanged-source resume verified those results and retried the interrupted run
   under the lock. The interruption and original journal are preserved.

The changes are in `block_placement_python.py` and `test_block_placement.py`.
Every affected study was restarted after source changes. Patches, source snapshots
and manifests identify the exact measured implementation. No coefficient was fitted
or refitted using held-out observations. No evaluation flag was edited to force
promotion. Existing runtime diagnostic-export permission warnings were nonfatal;
run-level failures are retained in their original logs.

## Verification and artifacts

The 72 residency/selector preflight tests passed. The study suite initially passed
9 tests, then 10 after the device-pinning regression test was added. Independent
saved-result audits for both interleaved studies passed. They recompute history
features, 127-step timing means, predictions, choices, manual/automatic gaps and
range gates directly, without importing the fitter or scorer; they also verify
source, freeze, result and retained snapshot hashes.

Study root:
`experiments/placement_throughput/generated/block-hw-01f9-attempt4/`.
The serial driver's exact stage commands and statuses are in `driver-state.json`;
worker commands are reproducible from each manifest/spec with the recorded runner.
Initial commands follow the handoff with the verified interpreter, runtime and
checkpoint paths above. Expanded `plan` and `probe` both receive `--include-shards`.

Completed compact archives currently available:

- `qwen7b-interleaved-results.tar.gz`
- `qwen15-interleaved-results.tar.gz`

Both exclude `tensor-cache/` and `correctness/`. Correctness snapshots remain in
each study's `correctness/` directory, including rejected plans. Earlier attempts
remain under `generated/block-hw-01f9-attempt1`, `attempt2` and `attempt3`; their
logs are preserved separately from the final-study evidence.

Publication helpers and independent audits are saved under the study root.
Expanded outcomes and final archive checks will be added when those stages finish
or hit the documented stop conditions.

## Expanded Qwen7B: frozen checkpoint, intentionally parked

Of 50 raw plans, **13 were admitted**, **20 were filtered** by the MLP geometry/
tensor envelope, and **17 were numerically rejected**. No allocation failure or
baseline failure occurred during this admission pass.

Every admitted plan uses DRAM attention. The eligible combinations are:

| Residual layout | Eligible MLP choices |
| --- | --- |
| DRAM interleaved | DRAM interleaved; L1 interleaved; eight-core/block-2 L1 |
| L1 interleaved | Same three choices |
| L1 width-sharded, 2 cores | DRAM interleaved; eight-core/block-2 L1 |
| L1 width-sharded, 4 cores | DRAM interleaved; eight-core/block-2 L1 |
| L1 width-sharded, 8 cores | DRAM interleaved; L1 interleaved; eight-core/block-2 L1 |

All 15 geometrically feasible attention-L1 plans failed numerical admission.
Two further failures combined two-/four-core residual sharding with L1-interleaved
MLP. The two-core failure had PCC 0.998755 and NRMSE 0.058976 at hidden/128/0.
Eight-core residual sharding with the same interleaved MLP passed both boundary
contexts. Eligibility therefore depends on the combined layout/program, rather
than only residency or individual-component feasibility.

All 156 development processes passed and the provisional fit is frozen. The
first held-out 256-token comparison completed for all 13 manual plans and one
automatic run. Automatic TPOT was 37.2631 ms versus a 37.1227 ms prediction and
a 37.1871 ms best manual measurement (0.2044% automatic gap). Worst candidate
prediction error on that single sample/context was 0.7122%. This is preliminary,
not the required three-repetition/three-context validation. No expanded validated
profile was created. A subsequent 768-token baseline sample is also retained;
one already-launched worker was allowed to finish before parking and its
unfinalized controller state is explicitly unused. The complete rejection reasons and retained
failure-tensor hashes are in `qwen7b-expanded/admission.json` and `runs/` under
the final study root.

## Follow-up priority agreed with the user

Finish and publish this study first. The next capability work should broaden
supported placement/layout choices across the decoder before treating more
pretrained-model runs as the main objective.

1. Investigate the recorded attention-L1 numerical failures without weakening
   admission gates. The current attention residency choices must become reliable
   in their claimed domains before broadening them.
2. Plan and validate configurable core-sharded attention stages and their norm,
   QKV, rotary, attention-output and residual boundaries. Attention already uses
   kernel-required local layouts internally; the missing capability is exposing
   supported choices through the auto-shard placement policy. Keep KV-cache kernel
   contracts separate rather than assuming that L1 activations imply L1 KV support.
3. Extend the candidate representation, feasibility checks, numerical admission
   and measured cost profiles to those supported combinations. Preserve current
   opt-in behavior and exact-domain guards.
4. After those capabilities work across residual, attention and MLP paths, test
   additional pretrained models with their actual weights, input trajectories and
   execution settings. Unknown models must not inherit Qwen calibration merely
   because a diagnostic formula can produce a number for their dimensions.

This is a follow-up direction, not a claim that attention core-layout policy or
additional-model validation was implemented in the present hardware study.
The user authorized committing and pushing the completed study artifacts and fixes.

## Publication checkpoint verification

At the user-requested checkpoint, **105 CPU tests passed** (72 residency/selector
checks and 33 study/experiment checks). Independent audits passed for both complete
interleaved studies and the parked expanded evidence, including **109 retained
snapshot hashes**. The expanded audit explicitly records `validation_complete=false`
and an unused interrupted controller state; it does not promote the provisional fit.

The follow-up implementation plan is [attention-core-layout-plan.md](../../docs/data-placement/attention-core-layout-plan.md).
Remaining expanded validation and the Qwen1.5B expanded study are deferred by user
priority, not silently presented as complete. Future source changes require new
studies or checkout of the measured publication version before resuming these data.

Published checkpoint: [archives, raw summaries, profiles and audits](block_hardware_results/01f9-checkpoint/README.md).
