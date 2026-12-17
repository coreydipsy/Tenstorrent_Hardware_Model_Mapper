# Qwen2.5-7B placement throughput comparison

Follow-up: [MLP profiling and program tuning study](MLP_TUNING_STUDY.md).

All 15 fresh-process runs passed on real Wormhole hardware using the complete
28-layer **Qwen/Qwen2.5-7B base model**. This is the public model listed in
`experiments/no_dp_workloads/plan.py`, downloaded at revision
`d149729398750b98c0af14eb82c78cfe92750796`.

## Results

Three repetitions per configuration; decode throughput in tokens/second.
The second pass reverses configuration order. The existing demo excludes
compilation and the first decode step. Batch 1 makes throughput equal to tok/s/user.

| Configuration | Run 1 | Run 2 | Run 3 | Median tok/s | Change vs DRAM |
|---|---:|---:|---:|---:|---:|
| DRAM interleaved | 26.08 | 26.00 | 26.05 | 26.05 | baseline |
| L1 interleaved: residual + attention + MLP | 26.63 | 26.89 | 26.95 | 26.89 | +3.22% |
| MLP-only L1 interleaved | 26.69 | 26.68 | 26.67 | 26.68 | +2.42% |
| MLP L1 width-sharded, 8x2 | 16.30 | 16.24 | 16.26 | 16.26 | -37.58% |
| MLP width-sharded 8x2 + residual width-sharded 8x1 | 16.29 | 16.18 | 16.18 | 16.18 | -37.89% |

L1 interleaved is the fastest tested placement. The tested core-sharded paths
are about 38% slower. Their explicit 1D matmul program and conversions differ
from the default path; this experiment does not isolate those costs. Profiling
and tuning that path is the next performance step before selecting it automatically.
These results describe one short batch-1 workload and the tested grids.

## Matching the existing comparison suite

We reuse the suite's `prepare_prompts` helper and `Case('short', 128, 128)`:
128 encoded tokens from its repeated engineer sentence, followed by exactly
128 generated tokens. Each log verifies the actual prompt length. Other settings:

- Reference auto-shard backend (`AUTO_SHARD_OPTIMIZED=0`), performance precision.
- Base-model mode (`--instruct 0`), full model, batch 1, one N150 chip.
- Context allocation 256, paged attention block size 64, four blocks.
- Tracing and host sampling enabled; EOS stopping disabled; DP disabled.
- Fixed `memory_first` chip-sharding policy; only activation placement varies.
- Source commit `744764d201`; production source unchanged throughout.
- Fresh process for each sample, shared converted-weight/JIT caches, hardware lock
  and idle check before each run. No resets or failed hardware attempts.

The existing suites also compare mesh selection and use historical backend/cost
model versions. This is a fixed-chip placement extension to their workload;
keep it separate from historical mesh-selection measurements. No published paper
table was independently reproduced.

The first process took 85 seconds including initial conversion/JIT; later
processes took 13–17 seconds. Those startup times are outside measured decode.
Generated output was inspected: it continues the repeated source sentence.
This is a throughput/integration check; no full-model accuracy metric was run.
The demo has no centralized performance target for this model/device setting,
so test success establishes execution rather than a performance threshold.

The runtime emits nonfatal diagnostic-file permission warnings, active-trace
allocation warnings and binding leak messages on exit. All tests complete.
Existing component numerical validation is documented separately under
`experiments/activation_residency/`.

## Artifacts and reproduction

- [Canonical timings and provenance](qwen-results.json): all samples, variability,
  checkpoint revision, prompt fixture, commands, source hashes and log hashes.
- [Runner](run.py): fixed placement variants and bounded serial execution.
- Local raw logs: `generated/qwen-reference-attempt1/` (ignored by git).

Checkpoint: [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B).
Downloaded approximately 15.24 GB to `/home/corey/models/Qwen2.5-7B`.
The runtime binary identity is recorded in the canonical artifact.

Regenerate the exact prompt using the existing suite helper, then rerun:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python - <<'PY'
from pathlib import Path
from transformers import AutoTokenizer
from experiments.no_dp_workloads.plan import Case, prepare_prompts
prepare_prompts(['qwen'], (Case('short', 128, 128),),
    Path('experiments/placement_throughput/generated/qwen-fixtures'),
    tokenizer_factory=lambda _: AutoTokenizer.from_pretrained(
        '/home/corey/models/Qwen2.5-7B', local_files_only=True))
PY
python experiments/placement_throughput/run.py \
  --checkpoint /home/corey/models/Qwen2.5-7B \
  --output-dir experiments/placement_throughput/generated/qwen-reference-new \
  --input-prompts experiments/placement_throughput/generated/qwen-fixtures/prompts/qwen/128.json \
  --instruct 0 --max-seq-len 256 --page-block-size 64 \
  --backend reference --expected-prompt-tokens 128 --repeats 3
```
