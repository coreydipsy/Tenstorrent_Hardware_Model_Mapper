# DP experiments: fixed micro batch, fixed global batch, and automatic selection

For machine-readable experiment IDs, canonical CSV paths, column definitions,
and a combined export command, see [DP_RESULTS.md](DP_RESULTS.md).

This is the reference for the three experiment stages and the queued best-plan
validation. All use the auto-shard
transformer demo on Boromir's four Wormhole chips, with Llama-3.1-8B,
Qwen2.5-7B, and Phi-3.5-mini-instruct. Here TP denotes the devices allocated to
one model replica; the attention/MLP placement optimizer may replicate across
some of those devices rather than shard each operation across all of them.

**Global batch = micro batch × DP degree.** Micro batch is the number of
concurrent requests served by one replica. Aggregate decode throughput is
reported in tokens/second across all requests; per-user throughput divides
that number by global batch.

| Stage | Held constant | What is selected or forced | Status |
|---|---|---|---|
| 1. Original DP tests | Micro batch | Compare replica counts and mesh shapes | Historical measurements available |
| 2. Matched global batch | Total requests: 4 or 8 | Force each four-chip TP/DP plan and derive micro batch | Completed |
| 3. Automatic global-batch selection | Total requests: 1, 2, 4, 8, 16, 32, 64, 128 | Cost model selects mesh, DP degree, and micro batch | Predictions available; hardware sweep launched |
| 4. Measured best-plan reference | Same global batches and workloads as stage 3 | Measure every admitted alternative mesh/DP plan | Queued after stage 3 |

## 1. Original fixed-micro-batch tests

Source: [original results](../models/tt_transformers/tt/auto_shard/results.md),
including the Llama, Qwen, and Phi DP tables and their methodology.

The sweep used micro batches 1, 4, 8, 16, and 32 and compared:

- One single-chip replica (TP1/DP1), as a scaling baseline.
- Four single-chip replicas (TP1/DP4).
- Two two-chip replicas (TP2/DP2).
- One four-chip replica (TP4/DP1).

`MESH_DEVICE=AUTO AUTO_DP=1` credits the replicas with serving additional
requests at the same micro batch. `FORCE_MESH=1x1`, `1x2`, or `1x4` pins the
candidate mesh in that mode. `--batch_size` sets the per-replica micro batch.
The original single-copy baseline runs with `AUTO_DP` disabled.

The historical measured throughput order was DP4 > DP2 > TP4 at each micro
batch across these three models. However, those plans serve different global
batches: at micro batch 1 they serve 4, 2, and 1 request respectively. This
establishes throughput under different concurrency levels, not the best plan
for a fixed number of requests. The original optimizer's division of latency
by DP degree matches that fixed-micro-batch objective.

## 2. Completed matched-global-batch tests

Directory: [global_batch_20261022](global_batch_20261022/README.md).
Artifacts: [summary](global_batch_20261022/SUMMARY.md),
[per-run CSV](global_batch_20261022/results.csv),
[exact commands](global_batch_20261022/manifest.json),
[runner](global_batch_20261022/run.py).

| Global batch | TP4/DP1 micro batch | TP2/DP2 micro batch | TP1/DP4 micro batch |
|---|---:|---:|---:|
| 4 | 4 | 2 | 1 |
| 8 | 8 | 4 | 2 |

Every plan used all four chips. The mesh and micro batch were forced; auto-shard
still selected attention and MLP placements within each mesh. The matrix was
three models × two global batches × three plans × three repetitions (54 runs).
The summary records the number of successful repetitions used in each median.

Settings: full layer count, performance precision, forced host sampling, trace
enabled, max sequence length 1024, generation limit 200 with EOS stopping
disabled, and `input_data_questions_prefill_128.json` as the prompt source.
KV page capacity scales with micro batch. Weight caches are isolated by model,
mesh, and DP degree. Runs execute serially and plan order rotates between
repetitions. The demo excludes compilation from its average decode timing.

Median aggregate decode throughput:

| Model | Global batch | TP4/DP1 | TP2/DP2 | TP1/DP4 |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 4 | **132.00** | 113.33 | 82.24 |
| Llama-3.1-8B | 8 | **259.51** | 223.69 | 161.45 |
| Qwen2.5-7B | 4 | **151.82** | 123.53 | 78.66 |
| Qwen2.5-7B | 8 | **296.70** | 243.84 | 158.66 |
| Phi-3.5-mini | 4 | **188.20** | 160.60 | 136.79 |
| Phi-3.5-mini | 8 | **370.91** | 318.25 | 271.43 |

TP4/DP1 wins all six comparisons. This supports the reviewers' observation:
ranking at fixed micro batch is different from ranking at fixed global batch.
These results compare the three measured plans; they do not prove optimality
over every placement, topology, serving policy, or precision configuration.

## 3. Automatic selection with a pinned global batch

Implementation: `select_mesh_plan(..., global_batch_size=G)` and the demo option
`--global_batch_size G`. Example from the repository root, with the `metalium`
environment active and `HF_MODEL` set:

```bash
MESH_DEVICE=AUTO AUTO_DP=1 FORCE_HOST_SAMPLING=1 \
PYTHONPATH=/home/abhi/tt-metal/toy_problem \
python -m pytest models/tt_transformers/demo/simple_text_demo_auto_shard.py \
  -k 'performance and batch-1' --global_batch_size 64 \
  --max_seq_len 1024 --max_generated_tokens 200 --stop_at_eos 0 --enable_trace -s
```

Leave `FORCE_MESH` unset to compare all mesh shapes. Do not supply `--batch_size`
or `--data_parallel` with the new option: those are selected outputs. Choose one
demo case with `-k` so its sequence/decode sizing can be resolved before opening
devices. With `AUTO_DP` disabled, only DP1 candidates are considered.

For each executable mesh/DP combination, the optimizer:

1. Requires G to divide evenly across the replicas.
2. Computes micro batch = G / DP and requires a supported per-replica batch
   (1, 2, 4, 8, 16, or 32).
3. Costs compute and communication at that micro batch and checks KV/weight
   memory for each replica. The selected attention-plus-MLP pair is checked
   against the estimated DRAM budget as well.
4. Ranks estimated completion time for the common global workload, without
   dividing by DP degree.
5. Opens the appropriate parent mesh and applies both selected DP and micro
   batch to the demo. Default KV page capacity is resized for that micro batch.

Runs without `--global_batch_size` retain the fixed-micro-batch behavior.

The new sweep covers three models × eight global batches × three repetitions:
72 hardware runs. It measures the automatically selected plan for each batch,
without forcing a mesh. It uses the same sampling, prompt source, sequence
length, decode limit, trace, and precision settings as stage 2, and reuses the
corresponding isolated weight caches. The manifest records each exact command.

Artifacts: [predicted winners and comparison](global_batch_auto_20261023/PREDICTIONS.md),
[all predicted costs](global_batch_auto_20261023/predictions.csv),
[full plans and placements](global_batch_auto_20261023/rankings.json),
[runner](global_batch_auto_20261023/run.py),
[commands](global_batch_auto_20261023/manifest.json).
During the run, `global_batch_auto_20261023/status.json`, `runner.log`,
`measurements.csv`, and `MEASUREMENTS.md` provide live progress and measurements.
Raw logs and caches remain local.

Both current sweep runners use bounded hardware recovery: after a failed test,
check that both accelerator device files are idle, reset cards 0 and 1, and
retry the same repetition up to twice. Attempt and reset logs are retained.
A failed idle check/reset or three unsuccessful attempts halts the sweep.
This recovery policy does not modify the model or its selected plan.

Attach to the background run:

```bash
tmux attach -t global-batch-auto-20261023
```

### Initial predictions

All three models currently select the same plan at each global batch:

| Global batch | Selected plan | Micro batch |
|---|---|---:|
| 1, 2, 4, 8, 16, 32 | TP4/DP1 | Equal to global batch |
| 64 | TP2/DP2 | 32 |
| 128 | TP1/DP4 | 32 |

The picks match all six measured winners at global batches 4 and 8. At global
batch 128, DP4 is the only supported candidate on these four chips. That choice
is a feasibility consequence, not evidence of ranking accuracy.

Reindexing the historical stage-1 tables by global batch also supports the
predicted winners for all three models at batches 16, 32, and 64: TP4/DP1 wins
at 16 and 32, while TP2/DP2 beats TP1/DP4 at 64. For example, Llama at global
batch 32 gives 918.96 tok/s for TP4/DP1, 825.55 for TP2/DP2, and 613.68 for
TP1/DP4. These are comparisons across the original micro-batch rows, separate
from the three-repetition matched-global-batch measurements in stage 2.

### What remains to validate

The hardware sweep measures predicted winners. It does not exhaustively measure
every alternative at each larger global batch. Agreement with stage 2 applies
to batches 4 and 8 and the plans measured there; support at 16, 32, and 64 comes
from reindexing the historical measurements described above.

The model includes a prefill/decode workload proxy (824 prefill tokens and 200
decode steps for this configuration), while the reported hardware metric is
decode throughput. The fixed sampling term remains calibrated at batch 1, DP
contention is not modeled, and pre-open DRAM checks assume default dtypes.
The static link bandwidth table is keyed by per-replica shape, so it can differ
from the links available when that shape is carved from a DP parent. Rejecting
an over-budget chosen attention/MLP pair also does not search all alternative
joint placements. Predictions should therefore be described as the best
estimated supported configuration, with measured comparisons stated separately.

## 4. Queued best-plan reference

Recovery and resumed-schedule details: [DP_RECOVERY_20261024.md](DP_RECOVERY_20261024.md).
Qwen global batch 64 is explicitly deferred after repeated normal-run prefill
timeouts; the remaining auto configurations and reference alternatives proceed
with the missing coverage recorded.

Directory and instructions: [global_batch_reference_20261023](global_batch_reference_20261023/README.md).

To check whether the auto pick is the best measured candidate, this follow-up
adds **306 runs**: three repetitions for each of the 102 alternative model/global
batch/mesh/DP combinations. The 24 selected configurations reuse the stage-3
measurements, giving 126 candidates and a target of 378 samples in total.
This includes the 2x2 topology and plans using fewer chips. Candidate feasibility
is defined by the captured optimizer candidate set; it does not search every
possible per-layer placement or revisit candidates rejected by the memory model.

The queue waits for stage 3 to complete and exit before accessing devices.
`global_batch_reference_20261023/REFERENCE.md` will report the fastest observed
plan, the auto pick, both median decode throughputs, the percentage gap, and
measurement coverage for each model/global batch. This supplies the missing
comparison against alternative candidates at the larger global batches as well.

## 5. Qwen with the default sampling policy

[qwen_default_sampling_20261026](qwen_default_sampling_20261026/README.md) repeats
the matched-global-batch methodology for Qwen with `FORCE_HOST_SAMPLING` unset.
It re-ranks all 42 supported candidates under that policy, measures the eight
auto selections three times, then measures the 34 alternatives three times:
24 auto runs plus 102 reference runs. Runtime host fallback is still permitted.

Results are separate from the forced-host sweeps and must not be pooled. The
shared hardware lock, predecessor checks, five-minute timeout, forced-kill grace,
bounded reset retries and final cleanup protect other queues. After an exhausted
configuration and successful cleanup, its remaining repetitions are deferred;
independent configurations continue. Failed cleanup halts device access.
