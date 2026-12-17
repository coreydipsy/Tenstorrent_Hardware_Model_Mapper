# Core-sharded decode MLP validation

Passed **12 configurations, 304 eager steps and 304 changing-input trace
replays** on a real single Wormhole chip using synthetic weights. Reference and
optimized auto-shard MLPs execute their projections and activation/product on
explicit L1 width shards. Every replay matches its corresponding eager output
exactly. Changed compute results are numerically close to interleaved baselines;
they are not bit-identical.

## Matrix

| Profile | Configurations per backend | Steps each | Total eager / trace |
|---|---|---:|---:|
| Native performance, Meta/fused-QK rotary | L1 interleaved MLP baseline; width-sharded 8x1; width-sharded 8x1 with residual width-sharded 4x1; width-sharded 8x2 | 36 | 288 / 288 |
| BF16/HIFI4, HF rotary | L1 interleaved MLP baseline; width-sharded 8x1 | 4 | 16 / 16 |

Both reference and optimized modules run every listed configuration. Performance
runs cross the KV-cache page boundary at position 32. Baselines have the same
backend, profile, deterministic weights, seeds, sequence history and CPU reference
vectors. Independent output/KV CPU PCC must exceed 0.99; future KV positions must
remain zero. The standalone decoder, dimensions 2048/8192, one request, cache
capacity 256 and runtime setup match the preceding reports.

Attention stays DRAM interleaved. Residual stays DRAM except the explicitly
composed residual case. The MLP returns L1 interleaved at its established decoder
boundary. Actual internal projection/product outputs are width-sharded; actual
module inputs/returns and norm outputs retain their interleaved role contracts.
The report contains 3,496 eager operation observations, compressed by identical
config/count, including actual shard specs and input memory.

Typical per-core shards on 8x1: input32x256; gate/up/product32x1024;
fused gate/up32x2048; down output32x256. On 8x2, widths halve. All are row-major.
The optimized module explicitly unshards for fused half-slicing and reshards the
halves. This boundary is recorded in source and included in the tensor envelope.

## Numerical checks and results

This feature changes the matmul program and its accumulation order. The first
36-step reference run passed CPU/KV checks and all 36 exact trace replays, but
failed the inherited memory-only elementwise baseline comparison: 31/2048 elements
on its first comparison, max difference 0.140625. That attempt and its exact
harness snapshot are preserved. It is not reported as a passing full case.

Before fresh runs, the verification agent reviewed a separate compute numerical
contract. Explicit `--baseline-comparison compute` requires:

- baseline PCC>=0.999;
- NRMSE<=0.05, defined as RMS(candidate-baseline)/RMS(baseline);
- candidate CPU NRMSE minus baseline CPU NRMSE<=0.01;
- exact equality of both runs' independent CPU reference vectors, plus matched
  backend/component/profile and step count.

The default memory-only comparator retains its original `rtol=0.05, atol=0.03`.
Both BF16 comparisons use that stricter elementwise check. All raw differences
and CPU errors are recorded, not reduced to a pass flag.

| Metric | Observed |
|---|---:|
| Minimum output CPU PCC, all cases | 0.996143401 |
| Minimum KV CPU PCC, all cases | 0.999903440 |
| Minimum performance-profile baseline PCC | 0.999814212 |
| Maximum performance-profile baseline NRMSE | 0.019329436 (1.933%) |
| Maximum performance CPU-NRMSE increase over baseline | 0.001142383 |
| Maximum performance-profile baseline absolute difference | 0.15625 |
| Minimum BF16 baseline PCC | 0.999998152 |
| Maximum BF16 baseline NRMSE | 0.001871972 |
| Trace/eager equality | Exact on 304/304 replays |

## Capacity guard

The pure planner records a conservative per-core live-tensor envelope, with
padded dtype tile bytes and stages for conversions, projections, product, down
projection, fused splitting and collective staging. Default tensor budget 262144
bytes/core. The runtime also checks tensor peak plus a fixed 1 MiB workspace
reserve against worker-L1 unreserved capacity. The reserve is a heuristic, not a
measured kernel-buffer size. It does not prove feasibility under arbitrary other
live buffers, allocation fragmentation or different kernels.

Native-performance envelopes: reference 8x1 = 139264 bytes/core,
optimized 8x1 = 208896; 8x2 halves those values. BF16 reference 8x1 = 262144.
BF16 optimized 8x1 = 393216, so its first run correctly failed the default tensor
budget before MLP allocations/compute. A fresh attempt explicitly requested
budget 524288 and passed, including the unchanged strict numerical comparison.
No placement fallback or device reset was used.

Source review also found an input-lifetime undercount. Before final runs, owned
interleaved inputs were released after conversion and sharded inputs after their
last projection, before reductions/splitting. CPU tests check those lifetimes
and a large-input/narrow-hidden geometry. Borrowed converted inputs remain alive.

## Provenance, reproduction and limits

[Canonical JSON](mlp-local-layout-results.json) retains every main per-step
metric, counted shard observation, plan breakdown, source hashes on base
`09316fb96e`, exact harness hashes and original report paths/hashes. Raw JSON,
logs and output/CPU-reference tensors remain in ignored `generated/`.

All attempts are preserved: the 12 main successes, two earlier successful probes/
baselines, the original strict-baseline failure, and the BF16 default-budget
rejection. Earlier successful steps and failed-case partial successes are excluded
from the 304/304 totals. Initial/final launch records are retained separately;
the explicit BF16 budget retry has its own JSON/log. Frozen preceding harnesses
are `snapshots/synthetic_decoder_local_layout.py` and
`snapshots/synthetic_decoder_mlp_initial.py`.

On the configured idle runtime, a new attempt can use:

```bash
python experiments/activation_residency/synthetic_decoder.py \
  --component decoder --implementation reference --profile default_performance \
  --memory dram --mlp-memory l1 --mlp-layout width_sharded --mlp-core-grid 8x1 \
  --steps 36 --output /tmp/mlp-sharded-new-attempt.json
```

First produce an interleaved baseline with the same backend/profile/steps; pass
its `.pt` file with `--baseline` and select `--baseline-comparison compute` for
performance-profile compute changes. Choose a fresh output path each time.
Shared hardware-lock and idle-device checks are unchanged.

CPU suite: 41 passing tests. Hardware evidence is a single-chip standard decoder
with synthetic weights. Multi-chip CCL staging has CPU control-flow coverage;
it has not been hardware-validated here. Gemma/full-model generation, prefill
core-layout selection, general capacity safety and speedups remain unestablished.
No C++ kernels, stock execution, weight/KV placement or automatic ranking changed.
This milestone exposes a legal, inspectable manual candidate for future placement
search; it does not enable automatic selection of that candidate.

Installed runtime binary: `/home/abhi/tt-metal/ttnn/ttnn/_ttnn.so`, SHA256
`5342c4a4e608982ae201db6ad0f5002106d3af32f9dc52b7903f27327373bb8b`.
Runtime checkout HEAD observed after validation:
`c9f91351c8136c20cc652d2763ddee45759fcf15`; that checkout identity does not prove
the exact source used to compile the installed binary. The binary hash and
runtime metadata are also recorded in the canonical JSON.
