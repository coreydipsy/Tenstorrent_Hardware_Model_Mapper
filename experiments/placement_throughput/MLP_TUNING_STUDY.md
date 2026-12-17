# Qwen MLP placement and program tuning study

Follow-up: [real-input validation](REAL_MLP_VALIDATION.md) found that the gate/up
block-7 candidate passes only 5/9 captured-input cases. The 8-core/block-2
candidate passes all nine. These later checks govern candidate eligibility.

The study supports measuring and tuning execution candidates before updating the
cost model. The current core-sharded MLP spends more time in matmuls and the
activation/product than the tested interleaved path. One experimental program improves its
throughput substantially, but L1 interleaved remains faster. Production code,
defaults and the cost model are unchanged.

## Approach and verification

We checked the study design against the actual auto-shard execution path:

1. Use the production reference MLP, real Qwen2.5-7B layer-0 weights, the existing
   performance precision, one chip and a fixed chip-sharding policy. Change only
   local activation placement, grid or explicit matmul program settings.
2. Filter shapes and L1 capacity using the production planner. Qwen's widths
   3584 and 18944 have 112 and 592 tiles; their common tile divisor limits the
   current exact width-sharded layout to at most 16 cores. More cores require a
   different layout or padding strategy. An 8-core candidate exceeds the default
   tensor budget; a separately labeled 512-KiB experiment fits the runtime guard.
3. Gate every candidate using predeclared thresholds: PCC >= 0.999 and normalized
   RMS error <= 0.05 versus the DRAM baseline, and CPU-reference normalized RMS
   error increase <= 0.01. Reject failures without loosening thresholds.
4. Time the warmed whole MLP through trace replay. Measure individual operations
   in separate traces to locate the slowdown. Every accepted candidate must
   produce exactly the same output in eager execution and trace replay.
5. Repeat with three deterministic inputs, then confirm the promising candidate
   with full-model runs using the existing suite's prompt and decode settings.

This separates candidate feasibility, numerical acceptance and performance.
It fits auto-shard's eventual candidate selection: unsupported or numerically
rejected candidates cannot win on speed. It also prevents fitting a cost model
to an untuned implementation based on assumptions about where time is spent.

## Component results

Each accepted candidate has five timing blocks of 50 trace replays per input.
Input seeds are 2401, 2402 and 2403. Only the first logical row is populated;
the other 31 padded rows are zero. Input is seeded synthetic data at approximately
unit scale, not an activation captured from an actual decoder. Weights are real.
A common DRAM clone protects the persistent input and is included in every timing.

| Candidate | Seed-2401 median ms | Numerical acceptance across seeds |
|---|---:|---|
| DRAM interleaved | 0.8114 | 3/3 |
| L1 interleaved | 0.7899 | 3/3 |
| Current sharded 8x2, contraction blocks 1/1 | 1.5258 | 2/3 |
| Sharded 4x4, blocks 1/1 | 1.6655 | 2/3 |
| Sharded 8x2, gate/up block 7, down block 1 | **1.0786** | **3/3** |
| Sharded 8x2, gate/up block 1, down block 37 | rejected | 0/3 |
| Sharded 8x2, blocks 7/37 | rejected | 0/3 |
| Sharded 8x1, default tensor budget | filtered | L1 tensor-budget rejection |
| Sharded 8x1, 512-KiB tensor budget, blocks 1/1 | 3.0583 | 2/3 |
| Sharded 8x1, 512-KiB budget, blocks 2/2, output subblock 2 | 1.4902 | 3/3 |

The experimental 8x2 program changes only `in0_block_w` for gate/up from 1 to 7;
the down projection remains at 1. Larger blocks reduce the measured projection
time. They can also change accumulation rounding, so their speed alone is
insufficient to accept them.

The current 8x2 program failed PCC on seed 2402: 0.998882 versus the 0.999 gate.
Its normalized RMS error was 0.047329, inside that separate limit. The tuned
gate/up candidate passed all three gates on all three inputs; its worst PCC was
0.999039, worst normalized RMS error 0.046957 and largest CPU-error increase
0.006350. These are limited component checks, not a full-model accuracy study.
DRAM baseline CPU-reference normalized RMS error was approximately 0.14–0.15;
the comparative thresholds do not establish an absolute model-quality target.

The first expanded sweep stopped at the first numerical rejection. Its failed
attempt and source snapshot are retained locally, and its metrics are preserved
in the canonical artifact. The final harness records rejections and continues.
No numerical threshold was relaxed.

## What causes the slowdown

The isolated seed-2401 traces show these approximate operation times:

| Operation | L1 interleaved ms | Current sharded 8x2 ms |
|---|---:|---:|
| Gate projection | 0.21 | 0.46 |
| Up projection | 0.21 | 0.46 |
| Activation/product | 0.03 | 0.11 |
| Down projection | 0.38 | 0.55 |
| Entry + exit layout conversions | 0.01 | 0.017 |

Matmul and activation/product execution dominate this difference. Conversions
are present but are not the main measured cause for this single-chip workload.
These are isolated trace timings, including trace submission overhead; they are
not profiler cycle counts, and their sum need not equal the whole-pipeline time.
Cross-chip communication is absent here. This does not predict multi-chip CCL costs.

## Full-model confirmation

Complete 28-layer Qwen2.5-7B base model, N150, batch 1, exact existing-suite
128-token prompt, 128 generated tokens, reference backend, performance precision,
tracing and host sampling. Context 256, page size 64, EOS stopping disabled.
Three fresh processes per row; the second pass reverses order.

| Configuration | Run 1 tok/s | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| DRAM interleaved | 26.14 | 25.95 | 26.01 | 26.01 |
| L1 interleaved | 27.08 | 27.19 | 27.09 | **27.09** |
| Experimental sharded 8x2, gate/up block 7 | 21.04 | 20.89 | 21.11 | **21.04** |

All nine tests passed. This is about 29% more throughput than the earlier
[current-sharded result](QWEN_RESULTS.md) of 16.26 tok/s. That comparison spans
two measurement batches; the component study compares the programs within each
seed's sweep. The tuned configuration still trails the new L1 interleaved median
by about 22%, so it should not become the default for this workload.

The generated continuation was inspected. No full-model accuracy metric was run;
test success establishes integration and timing rather than model-quality parity.
The layer-0 component checks do not validate every layer's numerical behavior.

## Next implementation

Keep cost-model ranking unchanged. The next bounded implementation is an explicit
MLP program candidate description, with per-projection block settings, validation
and a safe existing default. Before promoting a tuned candidate, expand numerical
checks to captured activations and additional layers. Then measure additional
batch/context sizes and the optimized backend. The current evidence supports
candidate-specific timing and accuracy gates, not a general rule that L1 sharding
is faster. A later selector can filter, benchmark and cache valid candidates;
a calibrated cost model can narrow that search once measurements cover enough cases.

## Files and reproduction

- [tune_mlp.py](tune_mlp.py): bounded component candidate sweep, production capacity
  checks, fixed numerical gates, isolated-operation and whole-MLP trace timings.
- [mlp_program_python.py](mlp_program_python.py): experiment-only pytest launcher;
  scopes the program override to the reference Qwen core-sharded MLP. On-disk
  production code and ordinary executions retain their existing behavior.
- [mlp-study-results.json](mlp-study-results.json): three complete sweeps,
  rejected-candidate evidence, full-model samples, hashes and provenance.
- Local raw artifacts and earlier harness snapshots: `generated/` (ignored).

Run in the configured hardware environment described in `run.py`, with an idle
device. For each seed, use a new output file:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/placement_throughput/tune_mlp.py \
  --checkpoint /home/corey/models/Qwen2.5-7B \
  --output experiments/placement_throughput/generated/new-study-seed2401.json \
  --seed 2401
```

For the full-model comparison, use the existing runner with the study launcher:

```bash
python -c 'from experiments.placement_throughput import run; run.VARIANTS={"dram":run.VARIANTS["dram"],"l1_interleaved":run.VARIANTS["l1_interleaved"],"mlp_sharded_gateblock7":run.VARIANTS["mlp_sharded"]}; run.main()' \
  --python /home/corey/tt-metal-mapper/experiments/placement_throughput/mlp_program_python.py \
  --checkpoint /home/corey/models/Qwen2.5-7B \
  --output-dir experiments/placement_throughput/generated/new-tuned-confirmation \
  --input-prompts experiments/placement_throughput/generated/qwen-fixtures/prompts/qwen/128.json \
  --instruct 0 --max-seq-len 256 --page-block-size 64 \
  --backend reference --expected-prompt-tokens 128 --repeats 3
```
