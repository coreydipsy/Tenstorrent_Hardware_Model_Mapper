# Frozen v2 transfer to Qwen2.5-1.5B

The same v2 coefficients were tested on a second pretrained base model, without
refitting. The plan and gates are in
[second-model-validation-plan.md](../../docs/data-placement/second-model-validation-plan.md).
This model's geometry was already part of synthetic development: the new evidence
tests real weights, real inputs and full-model execution, rather than unseen shapes.

## Model and execution scope

- Public `Qwen/Qwen2.5-1.5B`, revision
  `8faed761d45a263340a0528343f099c05c9a4323` (about 3.10 GB downloaded).
- 28 layers, MLP dimensions 1536/8960, single Wormhole chip, batch 1,
  reference auto-shard decode, BF16 input and BF4/BF4/BF8 MLP weights.
- Same runtime binary and production execution source hashes as v2. The actual
  worker grid is 8x8. Defaults, kernels and the existing 7B profile are unchanged.
- Three natural contexts: science, programming and story. Each contains exactly
  128 prompt tokens, followed by 128 decode steps.

## Numerical and estimator checks

Capture layers 0, 13 and 27 at positions 128, 143 and 191 for each prompt: 27
real input/output pairs. Replay production candidate settings, first verifying
the DRAM baseline exactly matches captured output. Timed candidates must pass
PCC >= 0.999, baseline NRMSE <= 0.05, CPU-reference NRMSE increase <= 0.01 and
exact trace/eager equality. Each latency is a median of five trace timings,
each containing 50 executions.

| Candidate | Passed real cases | Decision |
| --- | ---: | --- |
| DRAM interleaved | 27/27 | Admit |
| L1 interleaved | 27/27 | Admit |
| L1 width sharded, 4x1, blocks/subblock 2 | 27/27 | Admit |
| L1 width sharded, 2x1 | 0/27 | Filtered by capacity envelope |
| L1 width sharded, 8x1 | 0/27 | Filtered by program divisibility |

No numerically rejected candidates were timed. Worst frozen prediction error was
**6.37%**, below the predeclared 20% gate. All **27/27** predicted winners matched
the measured winner, giving zero selection regret against admitted candidates.
The selected candidate was L1 interleaved. The 4-core configuration remains a
supported alternative but is slower on this model.

## Full-model integration

Twenty fresh runs compare DRAM, automatic selection, manual L1 and manual 4-core
sharding. Science has three repetitions per variant; the other prompts have one.
These short timings are preliminary, not a controlled performance claim.

| Prompt | DRAM tok/s | Automatic tok/s | Manual L1 tok/s | Manual 4-core tok/s |
| --- | ---: | ---: | ---: | ---: |
| Science (median of 3) | 58.33 | 59.51 | 59.94 | 34.09 |
| Programming (1 run) | 59.35 | 59.34 | 59.97 | 33.95 |
| Story (1 run) | 58.41 | 59.52 | 60.60 | 34.09 |

All 20 runs passed. Every automatic run logged L1 selection in all 28 layers.
Printed outputs matched the captured DRAM baseline in all tested configurations.
The separate audit passed; its complete numerical data and profile are preserved in
[qwen15_second_model_validation.json](qwen15_second_model_validation.json).

Manual MLP L1 also moves its preceding norm output into L1. The automatic selector
changes MLP internals while retaining the DRAM norm output, so their full-model
policies are not identical.

## Implementation and reproduction

`checkpoint_files.py` supports standard monolithic and indexed safetensors;
`run.py` uses it to check required weights. The capture launcher derives layer
indices from checkpoint metadata. The collector derives dimensions from the
loaded model and records its actual context, including worker grid.
`validate_second_model.py` enforces capture, numerical/prediction and integration
stages using frozen coefficients. `summarize_second_model.py` separately checks
hashes, timing arithmetic, domain isolation, selection logs and printed outputs.

From the repository root, using a local checkpoint with pinned
`download-provenance.json`:

```bash
python experiments/placement_throughput/validate_second_model.py capture \
  --checkpoint /home/corey/models/Qwen2.5-1.5B --directory /tmp/qwen15-fresh
python experiments/placement_throughput/validate_second_model.py evaluate \
  --checkpoint /home/corey/models/Qwen2.5-1.5B --directory /tmp/qwen15-fresh
python experiments/placement_throughput/validate_second_model.py integrate \
  --checkpoint /home/corey/models/Qwen2.5-1.5B --directory /tmp/qwen15-fresh
python experiments/placement_throughput/summarize_second_model.py \
  --directory /tmp/qwen15-fresh --output /tmp/qwen15-audit.json
```

Use the installed Metalium Python environment. Device work requires idle hardware;
the runner and collector keep the existing lock and idle checks.

The separate `mlp_execution_wormhole_v2_qwen15.json` profile admits only the three
validated candidates and is opt-in through `AUTO_SHARD_MLP_COST_MODEL`. Its exact
domain guards preserve fallback on other model/dtype/runtime/batch/mesh contexts.
It uses the original v2 coefficients, without modifying or replacing the 7B profile.

For this checkpoint and the recorded runtime, enable it with:

```bash
export AUTO_SHARD_MLP_COST_MODEL="$PWD/models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v2_qwen15.json"
```

Leave manual placement environment variables unset when using automatic selection;
explicit manual choices take precedence.

These checks do not establish all-layer numerical equivalence, token-ID equality,
language quality, or support for optimized/multi-chip/prefill paths. Wider model
and shape coverage remains future work.
