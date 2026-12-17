# Revised Qwen default-sampling validation

Uses the context-aware implementation on `/tmp/tt-metal-long-context-runs`
(`long-context-runs` branch). Existing results and active max-TP copies are preserved.
`FORCE_HOST_SAMPLING` is unset in ranking and execution.

Queue order:

1. Wait for the active max-TP suite. Preserve the existing Llama-1B queue's turn
   when it is ready; no hardware is held while its checkpoint access is pending.
2. **DP sweep:** global batches 1,2,4,8,16,32,64,128; every supported mesh/DP plan,
   three repeats each (42 configurations, **126 fresh runs**). Same short question
   prompts, performance precision, trace, 1,024 cache limit and 200 generation
   steps as the preceding default-policy DP sweep. Actual token lengths now feed
   selection. Alternatives force the full mesh/DP plan, retaining live placements.
3. Check complete successful coverage and AUTO no more than 1% below the fastest
   median decode throughput at every batch. A failure defers long context.
4. **Long context:** **105 fresh runs**, DP disabled. Seven unchanged cases:

| Case | Prompt tokens | Decode steps | Batch |
|---|---:|---:|---:|
| short | 128 | 128 | 1 |
| short_long_output | 128 | 512 | 1 |
| medium | 2,048 | 128 | 1 |
| long | 8,192 | 128 | 1 |
| very_long | 16,384 | 128 | 1 |
| long_short_output | 16,384 | 32 | 1 |
| batch4 | 2,048 | 128 | 4 |

Each long-context case runs AUTO and forced 1x1,1x2,2x2,1x4 three times.
Fixtures are byte-identical to the preceding host-forced Qwen suite. Its complete
manifest is cloned, with sampling override removed and fresh output/cache paths.
This validates mesh selection within the auto-shard implementation, with the
new ranking frozen. It does not compare against a separate stock implementation.

`generated/dp/host_audit.json` records actual CPU-only demo preparation for all
eight batches. `generated/source_hashes.json` and `sources.tar.gz` freeze sources,
commands and fixtures; hashes are checked before each run. Results are separate
under `generated/dp/` and `generated/long_context/`, each with canonical CSV/JSONL,
raw logs, append-only attempts and status. Failed attempts stay visible.

The shared hardware lock prevents concurrent experiments. Every attempt checks
device owners, clears only this suite's tensor cache, and checks Ethernet
heartbeats in a fresh process. Failures get at most three attempts with idle-guarded
resets (UMD, then Luwen fallback). Each attempt has a 30-minute timeout. Two
consecutive exhausted cases or unsuccessful recovery stop the queue.

From the main checkout using the Metalium Python environment:

```bash
python experiments/qwen_sampling_ranking_20261026/run.py --prepare
python experiments/qwen_sampling_ranking_20261026/run.py --freeze
python experiments/qwen_sampling_ranking_20261026/run.py --dry-run
python experiments/qwen_sampling_ranking_20261026/run.py --queue
```

Tmux session: `qwen-default-validation`. Overall status: `generated/status.json`.
The cost-model change and calibration limits are documented in
`models/tt_transformers/tt/auto_shard/cost_model/DP_RANKING.md` on the work branch.
