# Auto-shard data-placement experiments

This report consolidates the activation-placement implementation, hardware
validation, throughput comparisons, cost-model revisions and profiling studies
on the `data-placement` branch. It includes unsuccessful hypotheses and separates
production-supported behavior from experimental estimators.

## Main findings

- Manual DRAM/L1 placement and supported core-sharded layouts work in the tested
  decode paths. This expands auto-shard's local execution choices; it does not
  replace its existing distribution of work across chips.
- L1 interleaved was the fastest tested full-model placement for Qwen2.5-7B and
  Qwen2.5-1.5B. Explicit core-sharded MLP programs were slower on those workloads.
  A small synthetic geometry did favor sharding, so this is not a universal rule.
- The opt-in local MLP scorer can rank eligible candidates for two exact validated
  Qwen domains. V1, v2 and v3 are successive fitted estimator revisions, not
  different kernels. Defaults and the original cross-chip estimator are preserved.
- Geometry and trace packaging both affect component timing. Weight bytes alone
  miss effective parallelism, activation work and replay-boundary effects.
- The latest context-specific geometry estimator passed its fresh evaluation:
  worst errors were **11.14%** for single-MLP traces and **7.33%** for ten-MLP
  traces. It remains an experiment-only estimator. Actual decoder-trace
  calibration is the next step before considering production integration.

## What placement means here

An activation is an intermediate tensor, such as a residual hidden state or an
MLP projection output. It is broader than the SiLU activation function.

**Residency** chooses DRAM or on-core L1 storage. **Local layout** chooses
interleaved storage or explicit tensor shards assigned to a core grid. Interleaved
storage distributes data across memory banks; it does not mean every compute
core owns an explicit tensor shard. **Cross-chip sharding** is a separate choice
already made by auto-shard.

The implementation changes Python TTNN memory configurations, program
configurations, conversions, feasibility checks and candidate scoring. It uses
existing device kernels. It does not add L1 KV-cache support or configurable
weight residency; weights and KV caches remain in their existing placement.

Manual policies now cover shared activation residency, independent residual /
attention / MLP roles, supported residual core layouts, and width-sharded MLP
execution with explicit grids and program blocks. The L1 planner checks a live
tensor envelope and a fixed workspace reserve. This is a useful early rejection
rule, not a guarantee against allocation failure with other live tensors or
fragmentation. See the [interface and scope](README.md) and
[per-file implementation guide](file-change-guide.md).

## Hardware, data and measurement method

The performance studies use one Wormhole chip (`N150` mesh), an 8x8 worker grid,
batch 1, reference auto-shard decode and the recorded installed runtime. The
reported unreserved worker L1 capacity is 1,465,568 bytes/core. The machine has
additional chips, but these results are not multi-chip measurements.

Full-model runs use public **Qwen2.5-7B base** and **Qwen2.5-1.5B base** checkpoints:

| Checkpoint | Pinned revision | MLP input / hidden width | Layers |
| --- | --- | --- | ---: |
| Qwen/Qwen2.5-7B | `d149729398750b98c0af14eb82c78cfe92750796` | 3584 / 18944 | 28 |
| Qwen/Qwen2.5-1.5B | `8faed761d45a263340a0528343f099c05c9a4323` | 1536 / 8960 | 28 |

The 7B workload reuses the repository's existing comparison-suite prompt helper:
128 prompt tokens and 128 generated tokens, context allocation 256, page size 64,
tracing and host sampling, fixed chip policy, EOS stopping disabled. Later runs
also use science, programming and story prompts of the same lengths. This adds
placement comparisons to an existing workload; it does not reproduce a published
paper's complete results table.

Calibration and later component studies use BF16 inputs, BF4 gate/up weights, BF8 down weights and
the existing performance compute configuration. Shape studies use deterministic
synthetic weights; model names attached to shapes do not imply that those models
were downloaded or evaluated for language quality. Real-weight and captured-input
studies are identified separately below.

Normal component timing uses five blocks of 50 warmed trace replays, excluding
compilation, downloads and warmup. A common input clone is included. Numerical
gates are PCC >= 0.999, baseline normalized RMS error <= 0.05, CPU-reference
normalized RMS error increase <= 0.01, and exact active-output eager/trace
agreement. A candidate must pass the required seeds/sessions before entering
ranking. Geometry, program or capacity failures are reported as **filtered**;
executed numerical failures are reported as **rejected**.

## 1. Establish functional placement support

The initial tests deliberately used synthetic data before requiring checkpoints.
They exercised real TTNN hardware, rather than only mocked allocation requests.

| Validation stage | Recorded coverage | What it established |
| --- | --- | --- |
| Basic residency | 16 component cases; 24 fixed-input trace replays | Requested DRAM/L1 output residency for norm, reference/optimized MLP and residual additions |
| Attention and decoder | 10 configurations; 104 eager positions and 104 changing-input replays | Decode composition, including a KV page boundary |
| Default performance profile | 144 additional eager positions and 144 replays | Native rotary and low-precision performance settings |
| Independent roles | 24 configurations; 352 eager steps and 352 replays | All eight DRAM/L1 role combinations on both implementations |
| Core-sharded residual | 216 decoder steps/replays plus 18 standalone addition steps/replays | Actual sharded additions and interleaved boundary staging |
| Core-sharded MLP | 304 eager steps and 304 exact replays | Both backends, two grids, residual-layout composition and BF16 checks |

Residual core-layout tests separately cover width, height and block layouts where
the padded geometry permits them. These counts belong to their individual
studies; they are not a count of independent model-quality evaluations.

Evidence: [basic residency](../../experiments/activation_residency/RESULTS.md),
[decoder](../../experiments/activation_residency/DECODER_RESULTS.md),
[default profile](../../experiments/activation_residency/DEFAULT_PROFILE_RESULTS.md),
[independent roles](../../experiments/activation_residency/GRANULAR_RESULTS.md),
[residual layouts](../../experiments/activation_residency/LOCAL_LAYOUT_RESULTS.md),
[MLP layouts](../../experiments/activation_residency/MLP_LOCAL_LAYOUT_RESULTS.md).

## 2. Compare full-model placement throughput

The first controlled Qwen7B comparison ran three fresh processes for each
configuration, reversing configuration order in the second pass. All 15 passed.

| Placement | Median decode tokens/s | Relative to DRAM |
| --- | ---: | ---: |
| DRAM interleaved | 26.05 | baseline |
| L1 interleaved for residual + attention + MLP | **26.89** | +3.22% |
| MLP-role L1 interleaved | 26.68 | +2.42% |
| MLP L1 width-sharded, 8x2 cores | 16.26 | -37.58% |
| Same MLP plus residual width-sharded, 8x1 | 16.18 | -37.89% |

This established that exposing more configurations does not make those
configurations faster. The explicit sharded program changes execution as well
as storage. These short measurements support this workload, not a general
performance rule. [Full report and canonical samples](../../experiments/placement_throughput/QWEN_RESULTS.md).

## 3. Tune programs, then test real activations

The early program sweep used actual Qwen7B layer-0 weights and three synthetic
input seeds with BF8 inputs. Captured model inputs were subsequently found to be
BF16; later calibration uses that production dtype. Early timings must not be
substituted for the later BF16 measurements. Isolated operation traces showed that the sharded slowdown was mainly in
matmuls and activation/product execution, rather than layout conversions alone.
Those isolated traces include submission effects and do not sum to a definitive
whole-MLP cost decomposition.

A 16-core gate/up block-7 program improved full-model throughput to 21.04 tokens/s
in a later three-repeat comparison, versus 27.09 for L1 interleaved and 26.01
for DRAM. However, subsequent captured-input validation admitted only **5/9**
cases for that tuned program. The original 16-core/block-1 program passed only
**4/9**. Neither is in the curated automatic candidate registry.

The 8-core/block-2 program passed all nine captures. Validation was expanded to
27 inputs spanning layers 0, 13 and 27, positions 128, 143 and 191, and three
natural-language prompts. DRAM, L1 interleaved and the 8-core/block-2 candidate
passed; DRAM exactly reproduced captured MLP outputs. Functional demo success
alone had not exposed the rejected candidates' numerical differences.

Evidence: [tuning](../../experiments/placement_throughput/MLP_TUNING_STUDY.md),
[real captures](../../experiments/placement_throughput/REAL_MLP_VALIDATION.md),
[extended validation](../../experiments/placement_throughput/EXTENDED_MLP_VALIDATION.md).

## 4. Build and refine the local MLP cost model

The scorer ranks complete local execution candidates after chip placement. The
registry contains DRAM interleaved, L1 interleaved and 2/4/8-core row-sharded L1
programs with block/subblock 2. Feasibility and real-model numerical eligibility
restrict which candidates can actually compete. Quantized weight-byte estimates
include BFP tile metadata.

Latency error below is `abs(predicted - measured) / measured`. Selection regret
is `(measured latency of predicted choice / measured fastest latency) - 1`.
Strict winner agreement is reported separately because near ties can change
the winner without a meaningful latency penalty.

| Revision / study | Formula or change | Fresh result | Interpretation |
| --- | --- | --- | --- |
| V1 | Separate affine weight-MB formulas for DRAM/L1; weight-MB/core for sharding | Original two reserved shapes: worst error 13.12%, both winners correct | Small initial calibration passed |
| V1 extension | Frozen coefficients, three additional probes | Worst error 21.15%; strict-winner gate also failed on a near tie | Initial generalization claim was insufficient |
| V2 | Separate 2/4/8-core intercepts, shared sharded slope | Six fresh shapes: worst 14.73%, 6/6 winners, zero regret; v1 on the same data: 20.38% | Better absolute prediction, same winning choices |
| V2 additional validation | Eight further unseen pairs, no refit | Worst 19.9269%, 8/8 winners, zero pooled regret | Passed 20% gate narrowly; smallest shape exposed a weakness |
| V3 bounded refinement | Per-grid total-latency floors plus affine estimates; bounded geometry range | Seven fresh in-range pairs: worst 12.12%, mean 3.73%, 5/7 strict winners, worst regret 0.240% | Better latency accuracy, two near-tie winner mismatches |

V1 development used four synthetic model geometries, with Qwen3B and Llama8B
geometries reserved for evaluation. V2 correctly moved all previously observed
geometries into development; old reserved shapes were not counted as fresh again.
V2 development leave-one-geometry-out error still reached 21.48%.

The eight-pair v2 study recorded 58 passed and 22 filtered input/candidate cases.
Its smallest shape, 512/2048, favored 8-core L1, while the other seven favored L1
interleaved. Its worst error was only 0.0731 percentage points below the limit.
The next study investigated this weak margin rather than declaring universal
accuracy.

The initial unrestricted v3 hypotheses **failed**: worst development error was
about 73.5%, and worst regret 2.31%, above the 1% gate. A separately frozen
amendment restricted input widths to 512–4096 and hidden widths to 2048–18944.
These are necessary bounds, not proof of accuracy throughout the rectangle.
The bounded fit used 29 development pairs. One of eight reserved pairs was out
of bounds and remains diagnostic; only seven count toward the amended gate.

On those same seven fresh pairs, v2 had 16.22% worst / 5.36% mean error, while
v3 had 12.12% / 3.73%. V2 matched 7/7 strict winners; v3 matched 5/7 with at most
0.240% pooled regret. Better absolute prediction did not improve winner count.
The v3 collection retained 532 passed, 108 filtered and ten narrow-L1 numerical
failures across 650 cases. All ten failures remain excluded and visible.

Evidence: [v1](../../experiments/placement_throughput/MLP_COST_MODEL_RESULTS.md),
[v2](../../experiments/placement_throughput/MLP_COST_MODEL_V2_RESULTS.md),
[eight unseen shapes](../../experiments/placement_throughput/UNSEEN_SHAPES_RESULTS.md),
[v3 refinement and failed hypotheses](../../experiments/placement_throughput/MLP_ACCURACY_REFINEMENT_RESULTS.md).

## 5. Verify real-model transfer and runtime integration

V2 was tested without refitting on Qwen1.5B. Its shape had appeared in synthetic
development, so this is pretrained-weight/input transfer, not unseen geometry.
All 27 real captures passed for DRAM, L1 and 4-core/block-2; the 2-core and 8-core
options were filtered by capacity or program divisibility. Worst prediction
error was 6.37%, with 27/27 strict winners and zero regret.

| Matched full-model comparison | DRAM tokens/s | Automatic tokens/s | Other result |
| --- | ---: | ---: | --- |
| Qwen7B v2 science, median of 3 | 26.09 | 26.52 | V1 also 26.52; both selected L1 in every layer |
| Qwen1.5B science, median of 3 | 58.33 | 59.51 | Manual L1 59.94; manual 4-core 34.09 |
| Qwen1.5B programming, one run | 59.35 | 59.34 | Preliminary timing only |
| Qwen1.5B story, one run | 58.41 | 59.52 | Preliminary timing only |

All nine Qwen7B v2 integration runs and all 20 Qwen1.5B transfer runs passed.
Automatic selection chose L1 in all 28 layers. Manual MLP-role L1 also moves the
preceding norm output; automatic MLP selection retains the calibrated DRAM norm
boundary. These are different policies, so their timing difference cannot be
ascribed to the act of automatic selection.

V3 reused the existing real-input numerical evidence because execution sources
and programs were unchanged. Its worst Qwen7B prediction error slightly worsened
from 6.97% to 7.17%; Qwen1.5B improved from 6.37% to 4.90%. Both retained zero
selection regret. Four fresh full-model DRAM/automatic checks passed across the
two models and selected L1 throughout. One run per configuration is a functional
integration check, not a controlled performance improvement claim.

Printed generated output matched the corresponding DRAM baselines in these
integration studies. This is not token-ID equality, all-layer equivalence,
perplexity or a language-quality benchmark.

Evidence: [Qwen1.5B transfer](../../experiments/placement_throughput/SECOND_MODEL_RESULTS.md),
[v2 integration](../../experiments/placement_throughput/MLP_COST_MODEL_V2_RESULTS.md),
[v3 integration](../../experiments/placement_throughput/MLP_ACCURACY_REFINEMENT_RESULTS.md).

## 6. Profile the remaining geometry and replay errors

Repeated independent sessions measured the weak 512/2048 8-core case at
0.181530, 0.179305 and 0.180056 ms: a 1.24% range. That variation was much smaller
than the roughly 20% v2 error. A noise-only explanation was insufficient.

Native device profiling then identified geometry-dependent work. Three shapes
with exactly 1,146,880 quantized weight bytes used different down-projection core
counts and had different isolated kernel durations:

| Input / hidden | Observed down-projection cores | Isolated down kernel |
| --- | ---: | ---: |
| 128 / 4096 | 4 | 38.6 microseconds |
| 256 / 2048 | 8 | 20.6 microseconds |
| 1024 / 512 | 32 | 9.6 microseconds |

For 512/2048 eight-core sharding, complete native 50-replay bursts showed about
64.4 microseconds of marked kernel-interval union per MLP, but a burst span of
177.3 microseconds per MLP. There were 24 gaps longer than 100 microseconds among
49 replay boundaries. The fast 512/1024 neighbor had none. This locates gaps
between marked MLP kernels; it does not prove device-wide idleness or identify
host, firmware, prefetch or queue backpressure as the cause.

An equal-work intervention compared 50 one-MLP trace launches with five ten-MLP
launches, keeping 50 total MLP calls per block:

| Shape / candidate | Single-MLP traces, microseconds/MLP | Ten-MLP traces, microseconds/MLP |
| --- | ---: | ---: |
| 512/2048 DRAM | 180.2 | 76.4 |
| 512/2048 eight-core L1 | 179.7 | 82.7 |
| 512/1024 DRAM | 55.0 | 60.7 |
| 512/1024 eight-core L1 | 50.3 | 61.2 |

Packing helped the weak case but hurt the fast neighbor. This is an attribution
experiment, not a universal optimization or a full-model throughput result.
Instrumented times were not used as replacement calibration targets. Native
counter analysis verifies complete replay/program coverage, converts cycles
consistently and uses interval unions to avoid double-counting overlapping work.

The ten-session dataset contains 144 cases: 128 passed, 12 filtered and four
numerical rejections of the same out-of-domain narrow L1 case across sessions.
[Detailed report, figure and compressed raw counters](../../experiments/placement_throughput/MLP_STAGE_PROFILING_RESULTS.md).

## 7. Fit context-specific geometry estimators

The latest study froze two execution contexts in advance: `single_trace_50`
(50 single-MLP launches) and `packed10_trace_50` (five ten-MLP launches). Both
perform 50 MLPs per timing block. Each has five blocks, two input seeds and two
independent sessions, with reversed measurement order.

Twelve previously observed pairs supplied context-matched development data.
Eight fresh pairs were checked against all 47 previously observed pairs:
640/3840, 896/5120, 1280/6400, 1792/10240, 2304/9216, 2560/16384,
3328/11264 and 4096/17408. Coefficients were frozen before fresh collection.

The byte baseline uses affine weight MB and grid-specific sharded overheads.
The geometry alternative uses separate gate/up and down weight terms divided by
capped tile-count parallelism proxies, plus activation tiles; sharding adds hidden
tiles/core. Both use relative-residual nonnegative least squares. These are
empirical features, not measured bandwidths or a physical cost decomposition.

| Context / estimator | Worst error | Mean error | Strict winners | Worst pooled regret |
| --- | ---: | ---: | ---: | ---: |
| Single / byte baseline | 12.78% | 4.33% | 7/8 | 0.256% |
| Single / geometry | **11.14%** | **3.99%** | 7/8 | 0.256% |
| Packed ten / byte baseline | 15.35% | 5.93% | 8/8 | 0% |
| Packed ten / geometry | **7.33%** | **2.99%** | 8/8 | 0% |

Both geometry contexts passed the predeclared <=15% worst-error, nonregression
against their matched byte baseline, and <=1% per-pair regret gates. Worst
individual session/seed regret was 0.402% for single traces and zero for packed.
All packed winners were L1 interleaved. Of 800 cases, 560 passed and 240 were
filtered; none was numerically rejected.

The single-trace development cross-validation was less favorable: geometry had
21.32% worst leave-one-geometry-out error versus 13.28% for the byte baseline.
Packed geometry improved that diagnostic from 30.10% to 9.77%. Fresh results
support the declared gates, not uniform improvement across all shapes.

As a separate diagnostic, applying frozen v3 outside its calibrated context to
packed traces gave 80.72% worst error, versus 13.25% on single traces. The packed
case is unsupported transfer, not a production regression. The primary formula
comparison is the context-matched table above.

The experimental profile has schema `mlp_context_experiment_v1`; the production
loader deliberately rejects it. There is **no production v4 profile**. A packed
trace repeats one weight set, unlike a decoder with attention, norms, residuals,
different layer weights and other live allocations.

Evidence: [context report and reproduction](../../experiments/placement_throughput/MLP_CONTEXT_CALIBRATION_RESULTS.md),
[complete results](../../experiments/placement_throughput/mlp-context-calibration-results.json),
[independent audit](../../experiments/placement_throughput/mlp-context-calibration-audit.json).

## Current support and remaining work

Production local scoring is opt-in through `AUTO_SHARD_MLP_COST_MODEL`. Shipped
v1/v2/v3 profiles preserve legacy formulas and defaults. Model-specific profiles
admit only numerically validated candidates. Manual settings take precedence.
Automatic eligibility checks include exact model/domain, runtime/source identity,
candidate registry, dtypes, kernel settings, worker grid, single-chip batch-1
reference decode and the calibrated DRAM-interleaved input boundary. Unsupported
domains retain existing behavior; invalid profiles fail clearly.

This does not provide automatic placement for every activation role, optimized
MLP, prefill, multi-chip execution, weights or KV cache. CPU tests do not establish
hardware capacity, and component numerical agreement does not establish language
quality. Do not combine overlapping historical datasets into a single count of
independent evaluations.

The next useful study is to measure actual pretrained decoder traces, declare the
prediction boundary and accounting of launch overhead, freeze coefficients, then
evaluate separate decoder workloads. Compare component estimates with observed
layer/decoder time before promoting another profile. Broader model, precision,
batch and mesh support each need their own feasibility and numerical evidence.

## Published artifacts and verification

The branch includes phase reports, plans, runners, fitted profiles, canonical
JSON measurements and audits. The latest profiling publication includes the
standalone PNG and a deterministic gzip archive of all ten raw counter collections.
The context publication embeds raw development/fresh collections and frozen
provenance in its results JSON. Checkpoints, converted weights, caches and ignored
scratch/log directories remain external; canonical evidence identifies their
sources. Historical reports' statements about not committing describe their
execution-time status, not the publication status of this branch.

Before this publication, **82 CPU tests passed** (59 residency/production-scorer
tests and 23 experiment/analysis tests). The accuracy audit, raw profiling
reconstruction and independent context audit were rerun successfully. This
verification recomputed saved evidence; it did not recollect hardware timings.

From the repository root, using the configured Metalium Python and unused output
paths, reproduce the publication checks:

```bash
python -m unittest discover -s models/tt_transformers/tt/auto_shard/tests/residency -p 'test_*.py'
python -m unittest experiments.placement_throughput.test_mlp_accuracy \
  experiments.placement_throughput.test_unseen_shapes \
  experiments.placement_throughput.test_checkpoint_files \
  experiments.placement_throughput.test_mlp_stage_analysis \
  experiments.placement_throughput.test_mlp_contexts
python experiments/placement_throughput/audit_mlp_accuracy.py --output /tmp/new-accuracy-audit.json
python experiments/placement_throughput/summarize_mlp_stages.py \
  --raw experiments/placement_throughput/mlp-stage-profile-raw.json.gz \
  --output /tmp/new-stage-audit.json
python experiments/placement_throughput/verify_mlp_contexts.py \
  --results experiments/placement_throughput/mlp-context-calibration-results.json \
  --output /tmp/new-context-audit.json
```

Per-phase reports link their canonical data and fresh hardware collection commands.
Collectors retain the shared hardware lock and idle-device checks. Timing
reproduction depends on the recorded runtime and execution sources; changing
those identities requires new evidence rather than relabeling old measurements.
