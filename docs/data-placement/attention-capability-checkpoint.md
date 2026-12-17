# Attention capability implementation checkpoint

The next capability extends the auto-shard **decode path beyond MLP**. QKV and
the attention output projection now have an explicit width-sharded L1 execution
path. This is opt-in implementation work; accelerator acceptance and throughput
measurements are still pending while another user's queue holds the shared lock.
The work is isolated on `attention-decode-work`; merge into `data-placement`
remains pending accelerator acceptance. This preserves the validated branch's
source-bound profiles during the hardware blocker.

## What changed

`attention_local_layout.py` plans from actual local padded input/weight shapes,
Q/KV head counts, head width, dtype and requested grid. It checks tile/block
divisibility, physical grid bounds, a live-tensor budget and estimated workspace
headroom. Both projections run `ttnn.linear` with explicit
`MatmulMultiCoreReuseMultiCast1DProgramConfig` and width-sharded input/output.
Their outputs stage into the existing head/collective layout contracts. Bias is
preserved. Returning only a converted shard boundary is not counted as sharded
compute.

The first supported scope is **batch-1 single-chip reference decode**. Optimized fused
attention and multi-chip requests raise an explicit unsupported-scope error.
Prefill keeps its existing execution. No model-name branch, fitted coefficient,
or automatic search candidate was added. Default execution remains interleaved.

Manual selection before constructing a new model/trace:

```bash
export AUTO_SHARD_ATTENTION_MEM=l1
export AUTO_SHARD_ATTENTION_LAYOUT=width_sharded
export AUTO_SHARD_ATTENTION_CORE_GRID=8x1
```

The independent settings `AUTO_SHARD_ATTENTION_QKV_BLOCK_W`,
`AUTO_SHARD_ATTENTION_OUTPUT_BLOCK_W`, and
`AUTO_SHARD_ATTENTION_OUT_SUBBLOCK_W` default to one. The tensor budget
`AUTO_SHARD_ATTENTION_L1_TENSOR_BUDGET_BYTES` defaults to 262144 bytes/core.
The additional 1 MiB workspace reserve is a heuristic, not a measured circular
buffer bound. Runtime allocation is authoritative. Unsupported manual requests
must reject rather than silently execute another policy.

## Decode coverage and next increments

| Decode stage | Current capability |
| --- | --- |
| Residual stream/addition | Existing DRAM/L1 and width/height/block core layouts |
| Normalization buffers | Existing role-specific DRAM/L1; existing norm kernel contracts |
| MLP projections/product | Existing configurable width-sharded compute |
| Attention QKV and output projections | New explicit width-sharded compute; hardware acceptance pending |
| Head split, RoPE, head concatenation | Existing required local layouts, with checked staging boundaries |
| SDPA | Existing decode kernel and internal layouts/program; separately configurable stage policy remains future work |
| KV cache | Existing DRAM cache; L1 requires separate kernel-contract work |

After numerical acceptance of this increment, extend independent head/SDPA/norm
layout choices where their kernels support them, then optimized/collective paths.
An L1 KV switch cannot be advertised while the decode kernel requires DRAM.
Revisit calibration only after these execution candidates are numerically admitted.

## Additional model families

Downloaded complete checkpoints and local tokenizer files at pinned revisions:

- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, revision
  `fe8a4ea1ffedaf415f4da2f062534de366a451e6`:
  Llama-family GQA, head width 64, no QKV bias.
- `mistralai/Mistral-7B-Instruct-v0.3`, revision
  `c170c708c41dac9275d15a8fff4eca08d52bab71`:
  Mistral-family GQA, head width 128, no QKV bias.

Configs, tokenizers and safetensor headers were read successfully. Downloaded
weight hashes and geometry-only plan outcomes are recorded in
[models.json](../../experiments/placement_throughput/attention_capability_results/implementation-checkpoint/models.json).
These are setup checks, **not accelerator results**. Qwen real-model coverage
adds biased QKV projections; synthetic CPU geometry tests also cover MHA and
head width 256. Model names do not determine implementation eligibility.

## Validation procedure

The existing attention-stage diagnostic first compares the historical DRAM/L1
interleaved paths on recorded inputs without modifying their source version.
The earlier whole-model attention-L1 numerical rejection is still unresolved.
Do not infer that explicit projections have fixed it without measurements.

The new `decode_capability_study.py` performs a separate, manual-only study:

1. Probe the actual runtime, hardware, checkpoint and complete source identity.
2. Record an all-DRAM baseline's 128 decode tokens/page table for a 128-token prompt.
3. Admit each policy with full-model hidden/logit/KV snapshots, PCC >= .999 and
   NRMSE <= .05, followed by exact eager/trace comparison.
4. Run three round-robin timing repetitions only for admitted plans, preserving
   host sampling and excluding iteration zero (127 timed decode steps).
5. Run an ordinary baseline generation smoke and record manual results.

Predeclared policies are all-DRAM, attention L1 interleaved, attention width
shards on 2/4/8 cores, and a composition with residual/attention/MLP width shards.
Geometry/capacity and numerical rejections remain recorded. Baseline failures,
unexpected errors or hangs stop the study. There is **no fitting, held-out
promotion, or transfer of Qwen calibration to the other families**.

```bash
PYTHON=/home/abhi/miniforge3/envs/metalium/bin/python
$PYTHON experiments/placement_throughput/decode_capability_study.py prepare \
  --directory experiments/placement_throughput/generated/decode-capability-next/tinyllama \
  --checkpoint /home/corey/models/TinyLlama-1.1B-Chat-v1.0 \
  --runtime-root /home/abhi/tt-metal
$PYTHON experiments/placement_throughput/decode_capability_study.py run \
  --directory experiments/placement_throughput/generated/decode-capability-next/tinyllama
```

Then run Mistral in its own fresh directory, serially. Rerun Qwen in separate
fresh studies with this source version before considering its new plans admitted.
Keep converted weight caches outside published archives. Resume only with the
same frozen sources; edits require a fresh directory.

## Compatibility and verification

CPU checks cover policy precedence, explicit manual-selector bypass, actual
production attention dispatch for both projections, bias/no-bias, output staging,
borrowed tensor lifetime, different MHA/GQA geometries, head widths, grids, block
divisibility, FP32 subblock limits, capacity and unsupported backends/meshes.
They do not simulate kernels, numerical agreement, device memory or traces.

Changing execution sources deliberately invalidates historical calibration
fingerprints. The archived profiles remain valid evidence for their measured
source version. Their hashes/coefficients were not rewritten to make them appear
validated for this increment. Profile tests now verify both historical source
compatibility and current source-mismatch rejection.

The shared lock remains mandatory even when `fuser` reports no active device
owners: another controller may be doing host preparation under that lock. No
other user's process or device was interrupted or reset.

Current CPU verification: **117 tests passed** (77 residency/dispatch tests and
40 experiment/control tests). Logs are in the implementation checkpoint result
directory. A seven-check availability window over three minutes remained blocked;
no accelerator run was launched. Prepared study manifests use fresh directories
under `generated/decode-capability-03/` for TinyLlama, Mistral and both Qwen sizes.
Earlier `decode-capability-01/` preparation predates final source changes and
must not be resumed.

The historical source is preserved in a detached worktree at
`/home/corey/tt-metal-mapper-hardware-baseline`, commit `64958bcc93`. Run the
historical diagnostic there with absolute paths to the original study data and
a fresh output directory, and set
`TT_METAL_CACHE=/home/corey/.cache/tt-metal-residency`. Its runtime identity guard
must not be bypassed after the main checkout moves to the new implementation.

## Queued execution

At the user's request, `attention_hardware_queue.py` runs a separate controller
behind the existing shared hardware user. It waits for both the lock and device
idle check; it does not insert jobs into or modify the other user's controller.
The execution plan is frozen to the implementation commit, historical worktree,
runtime binary and prepared study sources.

The queue runs historical diagnostics for both Qwen sizes, synthetic attention
baselines and 4/8-core candidates with BF16/native-performance profiles and
65 positions, then full manual studies for TinyLlama, Mistral, Qwen1.5B and Qwen7B.
Only recognized candidate numerical rejections permit continuation. Baseline
failures, unexpected errors, source/runtime changes and timeouts stop execution.
Timeout/cancellation cleanup targets only the stage's own process group. No
other user's jobs or devices are reset or interrupted. Waiting/execution has a
24-hour overall limit checked between jobs and while waiting.

Five additional CPU queue-safety tests passed: archive exclusions, numerical
rejection classification, source-change stopping, process-group timeout cleanup
and preservation of prior queue evidence. The implementation tests remain the
117 checks recorded above.

The controller writes `state.json` and stage logs in its generated queue
directory. On completion or an execution failure it archives text evidence,
commits only its result directory, and pushes `attention-decode-work`. It does
not refit calibration, promote rejected candidates, or merge into `data-placement`.
Publication also stops if tracked source changes appeared, preserving local work.

Queue `attention-queue-20261103-01` was deliberately cancelled while still waiting,
with zero hardware stages, to fix reference admission ordering after JSON key
sorting. Its cancellation evidence was archived and pushed; it is not a device
or baseline failure. A fresh queue and fresh study manifests replace that source
version. The regression test now loads plans in sorted order before admission.
