# Serial core-sharded MLP studies, 29 November 2026

The Qwen2.5-7B 1×4 study has a validated four-way interleaved-placement
profile. Its held-out measured regret was 2.65%, 1.21%, and 1.46% at prompts
256, 768, and 1536. The selected layout was not always the measured fastest;
the existing 3% near-tie policy accepted all three. The full results and
compact archive are in
[`results/qwen7-1x4-mlp-l1-admission-20261128.md`](results/qwen7-1x4-mlp-l1-admission-20261128.md).

The next serial queue tests local **core-sharded MLP execution** on the same
working 1×4 mesh in two model sizes. Host feasibility checks against each
model's actual dimension, hidden width, worker grid, and L1 capacity selected
8 cores for Qwen2.5-7B and 4 cores for Qwen2.5-1.5B. The 2- and 4-core Qwen7
layouts and 2- and 8-core Qwen1.5B layouts fail the existing geometry or
capacity check, so they are not scheduled. Each model gets its own fresh
profile; no coefficients are transferred across model sizes.

| Serial order | Model | New MLP layout | Matched controls |
| ---: | --- | --- | --- |
| 1 | Qwen2.5-7B | width-sharded L1, 8 cores, with DRAM and L1 attention | DRAM baseline, interleaved MLP L1, interleaved attention L1 |
| 2 | Qwen2.5-1.5B | width-sharded L1, 4 cores, with DRAM and L1 attention | Same controls |

For each job the queue runs probe → admit → collect → fit → validate → smoke.
DRAM baseline failure stops the queue. If no core-sharded candidate passes
strict numerical admission, that model's calibration is skipped. Fitting uses
development runs only; held-out validation retains the frozen coefficients
and original 3% selection gate. Smoke requires a validated profile. The
hardware lock and bounded retries apply to known Ethernet heartbeat failures;
other device failures stop the queue. One job runs at a time.

The Qwen7B and Qwen1.5B 2×2 DRAM baselines have both failed fabric routing,
so 2×2 is not queued. Qwen2.5-14B previously ran out of DRAM during baseline
load; Qwen3 and Mistral still need decoder/layout admission before automatic
local placement. These are separate capability tasks, not inputs to this
latency calibration.

Queue script: `experiments/placement_throughput/core_mlp_cross_model_queue.py`.
Generated plan, status, and run artifacts live under
`experiments/placement_throughput/generated/core-mlp-cross-model-20261129/`.

## Geometry correction and fresh study

The first queue completed without admitting a core-sharded candidate. Both
Qwen7 and Qwen1.5 candidates stopped at MLP layout geometry checks before
numerical comparison. Its host filter had used the global hidden width,
although the selected 1×4 weight placement shards that width across four
chips. It also omitted the post-collective output-width constraint.

The corrected preflight checks the recorded MLP weight placement and actual
per-chip widths. Under the selected intermediate-axis split, Qwen7 uses a
4-core/block-2 layout; Qwen1.5 uses a 2-core/block-1 layout because its local
hidden width is 35 tiles per two-core shard. A fresh, source-identified queue
is in `experiments/placement_throughput/generated/core-mlp-cross-model-20261129-v2/`.
It retains the same strict admission, calibration, and held-out gates.

The fresh Qwen7 admission passed all five selected candidates, including both
4-core MLP layouts, at prompt lengths 128 and 2048 in eager and traced decode.
The DRAM-attention/4-core-MLP candidate matched the DRAM eager baseline exactly
at all 1,011 captured tensor comparisons per prompt; its trace checks passed
all 675 captured comparisons per prompt. A known Ethernet heartbeat failure on
the long-prompt trace was archived and passed on the bounded retry. Latency
collection is running; this admission result alone does not establish a speedup.
