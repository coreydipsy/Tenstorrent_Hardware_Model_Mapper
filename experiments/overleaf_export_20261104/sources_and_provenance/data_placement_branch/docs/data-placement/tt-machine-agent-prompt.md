# Prompt for Codex on the Tenstorrent machine

Copy the text below into Codex on the TT machine. This authorizes the hardware
study; the earlier preparation did not run any chip execution.

```text
Continue the shared decoder activation-placement study in:
https://github.com/abhip02/tt-metal-mapper
Branch: data-placement

Goal: collect real hardware evidence for automatic residual/attention/MLP
placement, fit frozen per-model profiles, and validate the selector against
measured eligible plans. The selector and runner are implemented and locally
checked, but no whole-block hardware profile has been collected yet.

Start by finding the existing checkout and reading its AGENTS.md instructions.
Inspect git status and origin before updating. Fetch origin/data-placement and
use its latest implementation. Preserve local changes; if the checkout is dirty
or on another task's branch, use a separate worktree instead of resetting or
discarding work. Confirm the checkout contains:
  docs/data-placement/block-selector-handoff.md
  models/tt_transformers/tt/auto_shard/cost_model/block_execution.py
  experiments/placement_throughput/block_placement.py

Read the hardware handoff in full. It specifies the commands, scope, numerical
gates, measured timing window, calibration split, failure handling, and artifacts.
Use the existing Metalium environment, compiled TTNN runtime, and local pretrained
checkpoints. Historical locations, to verify rather than assume:
  Python: /home/abhi/miniforge3/envs/metalium/bin/python
  Runtime: /home/abhi/tt-metal
  Checkpoints: /home/corey/models/Qwen2.5-7B
               /home/corey/models/Qwen2.5-1.5B

The target is one Wormhole chip, physical device 0, with the historical 8x8 grid.
Confirm the actual hardware/runtime with the probe. Use batch 1, reference backend,
memory_first cross-chip objective, native fused-QK rotary, host sampling, tracing,
max_seq_len=4096, and 64 pages of 64 tokens. Independent residual/attention/MLP memory
choices already execute through existing TTNN kernels.

Run the eight interleaved DRAM/L1 combinations first, separately for both Qwen
models, in fresh study directories. Use these stages in order:
  plan -> probe -> admit -> collect -> fit -> validate -> smoke

Use block_placement.py --help and the exact command templates in the handoff.
Probe requires --checkpoint, --python, and the installed --runtime-root when
needed. Subsequent stages use the saved manifest. Keep execution serial and retain
the runner's hardware lock/idle checks. Proceed without further confirmation when
the hardware is idle and the checks pass.

For each model, admission must verify real layouts, numerical agreement, complete
model construction, and trace capture/replay. Preserve failures and rejected plans.
Check every constructed-model identity against the probe; investigate mismatches
rather than weakening identity guards or accepting stale profiles.

Calibration targets full-model end-to-end decode TPOT, including host sampling,
not isolated-kernel time. The first of 128 decode iterations is excluded, leaving
127 timed steps. Keep the runner's exact prompt lengths, seeded page tables, recorded
token trajectories, and separate correctness/timing modes.

Use development prompt lengths 128/512/1024/2048 and held-out 256/768/1536. Fit only
development observations and freeze coefficients/eligibility before held-out runs.
Do not refit against held-out results and relabel them as fresh validation.
Promote a profile only through the existing measured-regret gate. Report failed
or inconclusive gates honestly; never edit evaluation.passed to force promotion.

After the interleaved studies pass, run expanded studies in NEW directories using
--include-shards on plan and the initial probe. Recheck current geometry/capacity
and admit only real executable, numerically valid combinations. Do not assume all
50 raw candidates fit. Keep original interleaved evidence and profiles separate.

If an API/setup incompatibility appears, record the original failure, make the
smallest justified fix, run the relevant quick local checks, and start a fresh
study directory if execution or measurement sources changed. Existing passing
runs can resume only with unchanged identities. Do not relax numerical gates or
silently substitute another policy. Stop for baseline failure, unexplained device
errors, hangs, or device-health problems and report the logs. Do not reset shared
devices or interrupt other users' jobs.

At completion return:
1. Actual environment/checkpoint identities and exact commands used.
2. Eligible/rejected policies and reasons for each model/study.
3. Per-context measured TPOT, selected policies, prediction error, regret, raw
   repetitions, and pass/fail/inconclusive gates.
4. Any fixes, source changes, unresolved blockers, and study directories.
5. A compact results archive containing manifests, prompts/trajectories, run specs,
   states, results, logs, admission, provisional profile, freeze, validation, and
   validated profile if one passed. Exclude tensor-cache/ and pretrained weights.
   Retain correctness snapshots separately for debugging and provide their paths.

Do not overwrite historical MLP calibration or experiment reports. Keep historical
and new results distinct. A passing run is not a language-quality claim, and this
single-chip study does not validate joint mesh/local-placement optimization.
```
