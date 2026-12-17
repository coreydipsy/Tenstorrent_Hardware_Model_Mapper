# Real-input MLP validation and initial calibration

Follow-up: [production cost-model implementation](MLP_COST_MODEL_RESULTS.md).

Three candidates passed the focused real-input corpus: DRAM interleaved, L1
interleaved and an experimental 8-core program with contraction/output subblocks
of size 2. The current 16-core program and the faster gate/up-block-7 variant did
not pass every numerical check. They should remain excluded from automatic
selection under these thresholds.

Production defaults and cost-model ranking are unchanged. We have begun the
calibration analysis offline, using only candidates that pass the entire corpus.

## Capture and validation

We ran the full 28-layer Qwen2.5-7B base model on real Wormhole hardware, using
the existing suite's exact 128-token prompt and 128 generated tokens. The capture
launcher disables decode tracing so its hooks observe actual execution. This
run is diagnostic; its reported throughput is not a benchmark result.

The hooks capture normalized inputs immediately before the reference MLP and
outputs immediately afterward at layers **0, 13 and 27**, decode positions
**128, 143 and 191**. There are nine input/output pairs. Replaying DRAM in the
isolated MLP reproduced every captured baseline output exactly, and uploading
the captured inputs reproduced their values exactly. This checks that the
replay uses the correct inputs, layer weights and precision.

The production inputs are **BF16**, gate/up weights **BF4**, and down weights
**BF8** under the existing performance profile. The earlier synthetic study used
BF8 inputs; its timing measurements should not be substituted for this dtype.
This corpus uses one repeated-sentence prompt, not a representative language
quality dataset.

Each candidate uses the same input and layer weights. Thresholds remain:

- PCC >= 0.999 versus the DRAM output.
- Normalized RMS error <= 0.05 versus the DRAM output.
- CPU-reference normalized RMS error increase <= 0.01 relative to DRAM.

The CPU reference evaluates the original checkpoint weights in FP32 using the
captured input. Baseline CPU-reference normalized RMS error ranges from about
0.053 to 0.277 with the existing low-precision performance profile. This is a
comparative candidate check, not an absolute end-to-end model-quality guarantee.

## Numerical results

| Candidate | Accepted cases | Worst PCC | Worst normalized RMS error | Largest CPU-error increase |
|---|---:|---:|---:|---:|
| DRAM interleaved | 9/9 | 1.000000 | 0 | 0 |
| L1 interleaved | 9/9 | 1.000000 | 0 | 0 |
| Current sharded 8x2, blocks 1/1 | 4/9 | 0.998821 | 0.059298 | 0.028895 |
| Sharded 8x2, gate/up block 7, down block 1 | 5/9 | 0.998929 | 0.049127 | 0.021909 |
| Sharded 8x1, blocks 2/2 and output subblock 2 | **9/9** | **1.000000** | **0** | **0** |

L1 interleaved and the 8-core/block-2 program matched the DRAM outputs exactly on
all nine inputs. The other two programs exceed at least one fixed threshold on
some inputs. No thresholds were relaxed. Their earlier successful synthetic
checks do not override these real-input rejections.

All **45 candidate/input combinations** also passed three exact trace/eager
comparisons each: **135 trace replay comparisons**, including the numerically
rejected candidates. Exact trace replay is separate from numerical acceptance
against a different execution program.

The 8-core program needs an explicit **512-KiB tensor budget**. Its production
planner reports a 322,048-byte/core live-tensor envelope; with the existing
1-MiB heuristic workspace reserve, it fits the observed 1,465,568-byte/core
unreserved capacity. This is the existing conservative guard, not an exact
allocator model. The complete model integration check below tests actual runtime
allocation for this workload.

## Timings and offline calibration

Accepted candidate/input pairs have five timing blocks of 50 warmed trace
replays. The pipeline includes the same DRAM input clone for every candidate.
Medians over the nine input cases:

| Candidate passing all cases | MLP time, ms |
|---|---:|
| DRAM interleaved | 0.8118 |
| L1 interleaved | **0.7884** |
| Sharded 8x1/block-2 | 1.5299 |

We fitted a small measured latency lookup using only layers 0 and 13. Layer 27
was held out of fitting. The lookup picked L1 interleaved, the measured winner,
at all three held-out decode positions. Its largest relative latency error was
about 0.042% within this same-geometry experiment.

This is an initial calibration exercise, not a general analytical cost model:
the fit and held-out cases share a prompt, geometry, device and precision.
It does not establish predictions for different shapes, batch sizes, optimized
backend execution, other devices or multi-chip communication. The model must
carry input dtype and the complete execution program in its candidate identity.

## Full-model integration

The explicit 8-core/block-2 candidate also completed three full-model traced
Qwen runs with the 512-KiB tensor budget, paired with three fresh DRAM baseline
runs. All six passed without allocation failures. Measured decode throughput:

| Candidate | Run 1 tok/s | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| DRAM interleaved | 26.02 | 26.13 | 26.11 | 26.11 |
| Experimental sharded 8x1/block-2 | 17.09 | 17.02 | 17.15 | 17.09 |

The sharded candidate is about 34.5% slower than DRAM in this full-model test.
Its printed generated continuation matched the paired DRAM continuation in all
three repetitions. This is text equality for one fixture, not a token-ID
comparison or an end-to-end quality benchmark. L1 interleaved remains the best
tested candidate in the earlier full-model comparison.

## What this means for auto-shard

The limited corpus supports starting cost-model work with the accepted candidate
set. Numerical acceptance must filter candidates before latency ranking.
In particular, a candidate cannot be identified by `L1 + width_sharded + 8x1`
alone: its contraction block, output subblock, precision and tensor budget are
part of the tested configuration. The existing production program uses block 1;
selecting that layout alone would not execute the validated block-2 program.

The next production change should represent and validate these program settings
explicitly, then add a scoped candidate scorer using versioned calibration data.
Retain the existing behavior outside the calibrated domain. L1 interleaved wins
this workload; there is no reason to favor sharding when its valid candidate is
slower. Additional prompts and end-to-end quality measurements remain separate
from this focused component validation.

## Files and reproduction

- [capture_mlp_python.py](capture_mlp_python.py): diagnostic pytest launcher that
  captures real hardware inputs and outputs from the selected layers/positions.
- [validate_real_mlp.py](validate_real_mlp.py): replay, numerical gates, capacity
  checks, exact trace checks and timing measurements.
- [summarize_real_mlp.py](summarize_real_mlp.py): audits the evidence and fits the
  offline timing lookup without using layer 27 measurements for fitting.
- [mlp_block2_python.py](mlp_block2_python.py): experiment-only full-model launcher
  for the explicit 8-core/block-2 configuration.
- [Canonical results](real-mlp-results.json): all 45 cases, capture provenance,
  timing samples, calibration split and source/log hashes.

The checkpoint remains pinned to revision
`d149729398750b98c0af14eb82c78cfe92750796`. Capture fixtures, full logs and earlier
attempts are retained under `generated/`, ignored by git. No hardware resets were
used. Known runtime diagnostic-file permission warnings remain nonfatal.

In the configured environment from `run.py`, capture with a fresh directory:

```bash
MLP_CAPTURE_DIR="$PWD/experiments/placement_throughput/generated/new-real-inputs" \
python -c 'from experiments.placement_throughput import run; run.VARIANTS={"dram":run.VARIANTS["dram"]}; run.main()' \
  --python "$PWD/experiments/placement_throughput/capture_mlp_python.py" \
  --checkpoint /home/corey/models/Qwen2.5-7B \
  --output-dir experiments/placement_throughput/generated/new-capture-run \
  --input-prompts experiments/placement_throughput/generated/qwen-fixtures/prompts/qwen/128.json \
  --instruct 0 --max-seq-len 256 --page-block-size 64 \
  --backend reference --expected-prompt-tokens 128 --repeats 1
```

Replay and summarize with fresh output paths:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/placement_throughput/validate_real_mlp.py \
  --checkpoint /home/corey/models/Qwen2.5-7B \
  --captures experiments/placement_throughput/generated/new-real-inputs \
  --output experiments/placement_throughput/generated/new-real-validation.json
python experiments/placement_throughput/summarize_real_mlp.py \
  --validation experiments/placement_throughput/generated/new-real-validation.json \
  --capture-run experiments/placement_throughput/generated/new-capture-run \
  --output experiments/placement_throughput/generated/new-real-summary.json
```

The complete full-model command/variant environment is recorded in the canonical
artifact. It uses `run.py` with `mlp_block2_python.py` as its Python launcher and
`AUTO_SHARD_MLP_CORE_GRID=8x1`, `AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES=524288` for
the sharded variant. The launcher supplies block/subblock size 2; these program
overrides are required to reproduce the validated candidate. Pass its output
directory to `summarize_real_mlp.py --full-model` to include its audited results.
