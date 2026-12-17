# Gemma-3-27B long-context and global-batch sweeps

Queue order: Qwen default sampling → Gemma memory-first → **Gemma long-context**
→ **Gemma global-batch / DP**. Each queue waits for its predecessor's terminal
completion state and then acquires `/tmp/tt-metal-hardware-experiments.lock`.
A halted predecessor does not release the next queue.

Both suites use `google/gemma-3-27b-it` and the existing frozen Gemma-dispatched
checkout `/tmp/tt-metal-gemma-memory-first`. They retain its performance precision,
62 layers, BF16 KV metadata, reference modules, trace, analytical objective,
forced host sampling and fixed output lengths. There are three fresh-process
repetitions per feasible configuration. No cost constants are changed.

## Long-context: 57 hardware invocations

Same seven workloads as the completed long-context suite: 128/2,048/8,192/16,384
prompt tokens, short/long generation variants, and batch 4. Each exact-token
fixture comes from the verified Gemma memory-first suite. DP is disabled.
Compare Auto-Shard with forced 1×1, 1×2, 2×2 and 1×4 meshes. The actual host
preparation path rejects 48 of the 105 proposed invocations before opening
devices: all 1×1/1×2 cases and the two 16K-prompt cases on 2×2.
`long_context/manifest.json` retains those excluded entries;
`long_context/host_audit.json` records the rejection reasons.

## Global-batch / DP: 33 hardware invocations

Requested global batches: 1, 2, 4, 8, 16, 32, 64, 128. Rank candidates using the
real Gemma host-prepared workload, including sliding-window layers and BF16 KV
metadata. Use exactly 128 raw prompt tokens, 200 decode steps and 1,024-token
KV capacity. Auto picks and all feasible alternatives receive three repetitions.
The reference wrapper pins only mesh/DP, preserving the placement optimizer.

**The current memory filter rejects every DP>1 candidate for Gemma-3-27B.**
The 11 feasible candidates are 1×4/DP1 and 2×2/DP1 for batches 1–16, plus
1×4/DP1 at batch 32. Batches 64 and 128 have no feasible candidate. This sweep
will measure the feasible global-batch plans and document the lack of feasible
replication; it cannot demonstrate DP scaling. `dp/host_audit.json` and the
preparation log retain the exclusions. These explicit raw prompts differ from
the older DP suite's default question prompts; compare timings within this suite.

## Execution and outputs

Both runners reuse the existing Gemma attempt tracker: independent tensor cache
per attempt, Ethernet heartbeat preflight, 30-minute timeout, up to three attempts,
and guarded idle-device recovery even after the final failed attempt. Setup or
recovery failures, or two consecutive exhausted runs, halt that queue.

Each suite contains `manifest.json`, `source_hashes.json`, `sources.tar.gz`,
`status.json`, `runner.log`, `logs/`, append-only `attempts.jsonl` and
`results.jsonl`, and canonical `results.csv`. Source hashes are checked before
launch and again after acquiring the hardware lock. Excluded configurations are
not successful measurements. Synthetic prompts do not establish output quality.

```bash
tmux attach -t gemma-long-context
tmux attach -t gemma-dp
/home/abhi/miniforge3/envs/metalium/bin/python experiments/gemma_followups_20261026/run.py long_context --dry-run
/home/abhi/miniforge3/envs/metalium/bin/python experiments/gemma_followups_20261026/run.py dp --dry-run
```
