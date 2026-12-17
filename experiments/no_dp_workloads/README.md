# Auto-shard workload validation, DP disabled

`plan.py` prepares inputs and commands on the CPU. `run.py` executes the prepared
manifest on hardware, one fresh process at a time, and retains each result.

## Start with these workloads

| Case | Prompt tokens | Decode loop steps | Batch | Purpose |
|---|---:|---:|---:|---|
| short | 128 | 128 | 1 | Short-context reference |
| short_long_output | 128 | 512 | 1 | Increase generation at fixed prompt length |
| medium | 2,048 | 128 | 1 | Medium context |
| long | 8,192 | 128 | 1 | Long context at the same generation limit |
| very_long | 16,384 | 128 | 1 | Stress attention/KV cost growth |
| long_short_output | 16,384 | 32 | 1 | Emphasize prefill relative to generation |
| batch4 | 2,048 | 128 | 4 | Change batch size with one model replica |

For every model/case, run AUTO and forced `1x1`, `1x2`, `2x2`, and `1x4` meshes.
All five variants use the auto-shard stack; the forced runs still choose their
placements using the cost model. This measures mesh-selection quality among
those configurations. It does not establish optimality over every possible
attention/MLP placement or superiority over the stock implementation.

Start with Llama-3.1-8B and Qwen2.5-7B. Three fresh-process repetitions give
**210 planned invocations**. Use five repetitions for final results: 350 runs.
A first smoke pass is only Llama, short and long, one repetition: **10 runs**.
Then add Phi-3.5-mini as a model held out from the original decode calibration.

## Controls and inputs

- Set `AUTO_DP=0` and `--data_parallel 1`, including batch 4. Do not pass
  `--global_batch_size`.
- Use `--mode full` for all core cases: the demo's decode-only mode starts at
  position zero and would not test decoding against the supplied long context.
- Use performance precision, reference auto-shard modules
  (`AUTO_SHARD_OPTIMIZED=0`), trace enabled, fixed generation (`--stop_at_eos 0`),
  and host sampling across all meshes. Evaluate native sampling/fused modules in
  separate follow-up matrices with their own baselines.
- Fixtures are generated from deterministic English text using each model's
  cached tokenizer. Every prompt is decoded and re-encoded to verify exactly S
  tokens. `--instruct 0` selects raw/base tokenization. `max_seq_len` is the next
  power of two covering S + D, satisfying the demo's prefill-warmup constraint.
  Prompt length is independent of that cache limit; no clipping is needed.
  **Audit the prepared min/max token counts in each run; reject mismatches.**
- KV page allocation rounds capacity up to 64-token blocks for every sequence.
  Cache capacity therefore varies with the requested workload, rather than
  reserving 32K for short prompts. Record it alongside performance.
- Clear inherited `AUTO_SHARD_*`, `FORCE_*`, chunk overrides, descriptor paths,
  and pytest options before applying each manifest entry's environment.
  Preserve the activated runtime/build environment; prepend this worktree to
  `PYTHONPATH`. The manifest records environment overrides, never credentials.
- Use fresh processes and `repeat_batches=1`. The demo's final performance table
  currently summarizes only its first repeated batch. Rotate variant order
  between independent repetitions; do not run configurations concurrently.
- Keep full layer counts and freeze all cost-model constants before measuring.
  These runs validate the current model, including its uncalibrated context
  extension. Any later fitting needs a separate held-out evaluation set.

## What to record and compare

Record the selected mesh, attention/MLP placements, actual prompt lengths,
precision, cache capacity, prefill duration, decode duration and timed step count,
per-user TPOT, aggregate tokens/s, and every failure or skip. A rejected mesh is
not a successful timing run, and skipped pytest cases are not successes.

The printed TTFT is prefill duration divided by batch size; multiply it by the
batch to recover batch prefill time. The first decode iteration includes
compilation and is excluded from the printed steady-state average. With D decode
loop iterations, the current demo times **D - 1** decode iterations. A comparable
initial metric is therefore the timed-phase proxy:

`T_timed = batch * printed_TTFT + (D - 1) * printed_average_decode_time`.

Prefer raw profiler durations over rounded printed values when exporting data.
This proxy excludes setup/compilation and one decode iteration; label it as such,
rather than calling it full user-visible request latency. Paper-grade full-request
latency requires separate warmup followed by timing all requested decode steps.

For each model/workload, compare medians across fresh-process runs:

`mesh regret = median(T_auto) / min_feasible_forced_mesh median(T_mesh) - 1`.

Also report prefill and TPOT separately, individual repetition results and standard
deviation. A useful predeclared goal is regret within 10% on at least 90% of core
cases and within 20% on every case. These are proposed acceptance targets, not
observed results. Report all infeasible configurations and failures; if AUTO
fails while a forced mesh succeeds, count that as a selection failure.

The baseline uses the same batch and request count. Smaller meshes can leave
chips idle; this is a latency experiment with DP disabled, so include device count
when presenting results.

## Follow-up cases that diagnose failures

1. **Kernel boundaries:** 127/128/129, 1023/1024/1025, and 4095/4096/4097 prompt
   tokens at a fixed generation limit. These probe padding and chunk changes.
2. **Longer history:** 32K prompt + 128 decode steps, where supported, with cache
   budget covering both. Retain OOMs and unsupported kernel paths in the report.
3. **Variable-length batches:** compare mixed and uniform lengths at the same
   mean, with exact tokenizer-specific fixtures. This checks the nonlinear
   per-sequence cost and sequential/batched prefill assumptions.
4. **Sliding-window layers:** Gemma-3-4B prompts below and above its configured
   window, plus longer contexts. Check actual kernel support before interpreting
   these as an accuracy result; a mixed full/sliding stack still grows with context.
5. **Placement selection:** on representative short/long cases, measure all legal
   attention/MLP layout pairs for each mesh. The current demo has no supported
   placement-pinning CLI, so this needs a dedicated harness. It separates a bad
   mesh choice from a bad layout choice within that mesh.
6. **Implementation baseline:** compare AUTO against the stock model on a known
   supported mesh with identical precision, sampling and fabric. Use separate
   processes because the auto-shard demo rebinds shared model classes at import.

Use existing token-accuracy/reference checks as a correctness gate. Repetitive
synthetic performance prompts alone are not evidence of model quality.

## Prepare commands without running them

From the worktree in the activated CPU/Metalium Python environment:

```bash
python experiments/no_dp_workloads/plan.py --suite smoke --models llama --repeats 1 --prepare-prompts
python experiments/no_dp_workloads/plan.py --suite core --models llama qwen --repeats 3 --prepare-prompts
```

`--prepare-prompts` (also accepted as `--verify-tokenizers`) prepares exact-token
fixtures using locally cached tokenizers. It loads no weights or accelerator
runtime and does not download models. Without that flag, only a manifest is
generated and its commands require prompt preparation before use. The output
directory contains `manifest.json` and `prompts/<model>/<token-count>.json`. Manifest
entries have commands, environment overrides, environment settings to clear,
working directories and expected runtime checks. Runtime/build paths must still
be configured before any later hardware invocation.

## Run in the background

After preparing prompts, run the manifest from this worktree in tmux:

```bash
tmux new-session -d -s long-context-runs -c /tmp/tt-metal-long-context-runs \
  'bash -lc "/home/abhi/miniforge3/envs/metalium/bin/python experiments/no_dp_workloads/run.py --runtime-root /home/abhi/tt-metal > experiments/no_dp_workloads/generated/runner.log 2>&1; exec bash"'
tmux attach -t long-context-runs
```

The runtime root supplies the existing compiled Metalium installation; Python
model code comes from this isolated worktree. The runner clears inherited
experiment overrides, checks for other users of the device files, and enforces
DP=1. It uses offline cached weights/tokenizers. `--dry-run` validates the prepared
manifest without touching hardware.

Outputs live under `generated/`: `status.json`, `runner.log`, per-run `logs/`,
`results.jsonl`, and `results.csv`. Successful rows require one passing pytest
case, exact prepared token counts/decode steps, the expected forced mesh, and a
timing summary. Timing values are rounded demo output; `timed_phase_proxy_ms`
has the limitations described above. `execution.json` records the manifest hash,
base commit and runtime root; `source.patch` and `source-untracked.tar.gz` preserve
the uncommitted implementation at launch.

Every attempt clears the model's tensor cache under this experiment's
`generated/cache/` before loading any tensors. Hugging Face weights/tokenizers
and compiled kernel caches are preserved. This prevents embedding tensors cached
for `1x4` from being loaded on `2x2`, since both otherwise share the N150x4 cache.

Before each attempt a separate process performs UMD topology discovery, which
checks Ethernet core heartbeats. A failed preflight skips model initialization.
Heartbeat errors in the model log also invalidate a measurement. A failed
process or heartbeat check triggers an idle-device check and a reset of Boromir's
PCIe cards 0 and 1, using `tt-smi` with a Luwen fallback. Reset output is retained.
The runner refuses to reset busy devices and stops if recovery fails.

Each case has at most three attempts by default (`--max-attempts`); both pytest
and the external process timeout allow 30 minutes per attempt. Two consecutive
cases exhausting their retries stop the queue. Failed final attempts remain in
the results. A failed last attempt is reset before advancing to another case.

To recover the original interrupted suite in the existing tmux session, run:

```bash
python experiments/no_dp_workloads/run.py --runtime-root /home/abhi/tt-metal \
  --retry-failed --reset-before-run
```

`--retry-failed` retries failed IDs before unattempted runs and keeps successful
IDs. Original logs remain intact. `attempts.jsonl` preserves every attempt, and
`results.before-recovery-*` backs up canonical results before retries. The live
`results.jsonl`/CSV contain one final result per ID. Recovery policy and harness
snapshots are recorded separately; the original manifest, cost model and source
snapshots stay frozen for the queued comparison. Leave this worktree unchanged
while the queue is active.
