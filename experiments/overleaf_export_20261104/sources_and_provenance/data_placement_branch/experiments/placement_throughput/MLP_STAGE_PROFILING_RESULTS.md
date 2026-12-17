# MLP geometry and trace-replay attribution

The bounded estimator refinement was committed locally as **7ab5b05670**.
This follow-up diagnoses the remaining error; it makes no production or profile
changes and does not fit a new estimator.

Native device counters identify two separate effects: matrix geometry changes
the effective kernel parallelism and activation work, while repeated trace
launches can introduce large periodic gaps between marked MLP kernels. A fixed
weight-size formula cannot describe both effects across execution contexts.

![Geometry and trace packaging measurements](mlp-stage-profile-results.png)

## Controlled collection

The [plan](../../docs/data-placement/mlp-stage-profiling-plan.md) specifies six
geometries, all five production candidates, one input seed and unchanged numerical
gates. Two unprofiled controls and two native-profiler sessions use forward and
reverse shape/non-baseline order. DRAM remains first for the numerical reference.
All runs use the same Wormhole binary, 8x8 worker grid, 1,465,568 unreserved L1
bytes/core, batch 1, BF16 inputs and BF4/BF4/BF8 synthetic weights.

The installed runtime's native profiler worked. Profiler-enabled kernels use a
separate cache and output directory. Weight upload/warmup markers are drained
before stage attribution. Counter results retain their analysis labels, start/end
cycles and nanosecond durations; Python call times are recorded separately.

The later complete-burst and packed-trace interventions were declared in plan
addenda after the first controls. Each was repeated in both orders. The final
audited dataset covers ten sessions and 144 candidate cases: **128 passed**,
12 were filtered and four failed the unchanged numerical gate. The four failures
are the same 128/4096 L1 candidate in the four main sessions, already excluded
from the estimator's supported domains. No failed candidate enters a speed
comparison. All accepted trace and isolated-stage active-token outputs exactly
matched their eager reference.

## 1. Equal weight size does not imply equal device work

These three shapes contain exactly 1,146,880 quantized MLP weight bytes, yet
their DRAM down-projection uses different parallelism:

| Input / hidden | Down-projection cores | Median isolated down kernel |
| --- | ---: | ---: |
| 128 / 4096 | 4 | 38.6 us |
| 256 / 2048 | 8 | 20.6 us |
| 1024 / 512 | 32 | 9.6 us |

The shape and core-count changes are observed directly in per-operation counters.
The output width controls how much work the automatically selected program can
spread over cores; total weight bytes alone lose that information. This localizes
an important geometry effect to the down projection, rather than only inferring
it from end-to-end timings. It does not establish that core count is the sole
cause of every timing difference.

The sharded activation/product also matters. At input width 512 with eight cores,
doubling hidden width from 1024 to 2048 increases its isolated native duration
from about 7.7 to 14.6 us. The two layout conversions together are around 1–2 us
in these cases. Conversion cost alone does not explain the much larger gap.
These are instrumented isolated operations, not a decomposition whose sum can
replace an intact trace measurement.

## 2. Burst length changes the measured weak-case latency

Unprofiled medians from the two sessions, in microseconds per MLP:

| Shape, eight-core sharded L1 | One trace replay | Burst of 50 | Burst of 200 |
| --- | ---: | ---: | ---: |
| 512 / 2048 | about 90.5 | 179.7 | about 143.1 |
| 512 / 1024 | about 68.0 | 50.3 | about 50.0 |

The weak case's large burst sensitivity repeats with reversed order. It cannot
be interpreted as one universal intrinsic MLP latency determined by weight size.
The timing method and replay context are part of what is measured.

## 3. Complete burst counters locate periodic inter-replay gaps

Two native-counter burst sessions cover the weak case and fast neighbor in DRAM
and eight-core sharding. Every measured burst contains all 50 replay IDs and all
five DRAM or seven sharded device programs per replay. Missing/duplicate records
would fail the analysis. Six burst samples per candidate were checked.

For eight-core sharding:

| Native measurement | 512 / 2048 | 512 / 1024 |
| --- | ---: | ---: |
| Mean union of marked kernel intervals per MLP | 64.4 us | 40.6 us |
| First-to-last kernel span of burst, divided by 50 | 177.3 us | 57.0 us |
| Gaps longer than 100 us in each 50-replay burst | 24 of 49 | 0 of 49 |

The weak case alternates short gaps near 6.5 us with gaps around 200–215 us.
The fast neighbor has short gaps throughout. The same pattern appears in DRAM.
These gaps are visible in device timestamps, not just Python timers.

The gap is outside the marked MLP kernel intervals. It does **not** prove the
entire device is idle, nor distinguish host enqueue stalls, firmware waits,
prefetching or command-queue backpressure. Dispatch-level instrumentation would
be needed to identify that exact mechanism. Profiling also adds overhead, so
instrumented absolute times are not used as replacement calibration data.

## 4. Equal-work trace packaging materially changes latency

The intervention captures ten unchanged production MLP calls per trace. Every
call clones the same persistent input source, uses the same precision/policy,
and consumes/releases its own prepared input/output. The last active-token
output must exactly match eager execution. Trace packaging and allocation reuse
change; no kernel implementation changes.

The primary comparison holds total work fixed: 50 single-MLP trace replays versus
five ten-MLP replays. Each measured block therefore performs 50 MLPs, using the
same warmup and synchronization boundaries. Actual trace enqueue counts are
recorded and checked. Both forward and reverse measurements show:

| Shape / placement | 50 single-MLP traces, per MLP | 5 ten-MLP traces, per MLP |
| --- | ---: | ---: |
| 512 / 2048, DRAM | 180.2 us | 76.4 us |
| 512 / 2048, eight-core L1 | 179.7 us | 82.7 us |
| 512 / 1024, DRAM | 55.0 us | 60.7 us |
| 512 / 1024, eight-core L1 | 50.3 us | 61.2 us |

The matching 200-MLP comparison is also recorded. Packing improves the weak case
but slightly worsens the fast neighbor. It is a diagnostic intervention, not a
general production optimization or a full-model throughput result. Early
same-replay-count packing pilots have unequal total work and are not the primary
comparison above; the corrected equal-work evidence is explicitly identified.

## Implications for the mapper

The v3 floors capture the earlier component benchmark protocol within its stated
bounds; they are not physical constants for a grid. A next model study should:

1. Declare the execution context it predicts: standalone replay throughput,
   packed execution, or production decoder trace. Collect calibration timings
   matching that context and keep the contexts separate.
2. Test per-projection geometry/effective core count and hidden tiles per core
   as features, rather than fitting only total weight MB/core.
3. Treat launch/replay-boundary overhead separately from device-kernel work when
   composing operation costs into a decoder estimate.
4. Freeze the resulting formula and test on fresh shapes and real decoder runs
   before replacing any profile. Do not fit directly to instrumented timings.

No v4 formula or broader domain is promoted by this diagnostic. Existing v1/v2/v3
profiles remain unchanged; their passing real-model selection checks are preserved.

## Evidence and verification

- [mlp-stage-profile-results.json](mlp-stage-profile-results.json): audited controls,
  stage summaries, native timelines, per-replay gaps and equal-work comparisons.
- [mlp-stage-profile-raw.json.gz](mlp-stage-profile-raw.json.gz): deterministic gzip
  containing all ten raw collections and original collection/profile hashes.
- `profile_mlp_stages.py`: production MLP controls and native stage/trace reads.
- `profile_mlp_burst.py`: complete 50-replay native diagnostic.
- `profile_mlp_packed.py` and `profile_mlp_matched.py`: ten-MLP traces and explicitly
  matched total work. The controller overrides only the timing-loop iteration
  count; per-block denominators and actual enqueue counts are audited.
- `summarize_mlp_stages.py`: source/precision/numerical/coverage checks, interval
  union, cycle conversion and gap calculations. Four analysis tests passed,
  including overlapping kernels, missing/duplicate events and invalid clocks.
- `plot_mlp_stages.py`: standalone figure generated from the audited JSON.

Recompute the summary from compressed evidence with the installed Metalium Python:

```bash
python experiments/placement_throughput/summarize_mlp_stages.py \
  --raw experiments/placement_throughput/mlp-stage-profile-raw.json.gz \
  --output /tmp/mlp-stage-recomputed.json
python -m unittest experiments.placement_throughput.test_mlp_stage_analysis
```

This is a single-runtime, single-device, synthetic-weight diagnostic with one
input seed. It is not a new language-quality or throughput benchmark. Raw log
directories and initial probes are local under `generated/stage-*` and
`/tmp/tt-stage-*.log`. All device work retained the shared lock and ownership
checks, with no resets. The diagnostic scripts, compressed raw collections,
audited results and figure are published with the
[consolidated experiment summary](../../docs/data-placement/experiment-summary.md).
