# Analytical width-sharded (S) selector

Checkpoint: 2026-12-08. This implements the S grid/program selector and connects
its signed local cost to the existing joint inter-chip optimizer. No new TTNN
kernel was added; the existing width-sharded MLP, attention and residual
execution paths are used.

## Selection and cost model

Feasibility remains separate from ranking. Residual, MLP and attention first
enumerate shape-, tile-, workspace-, capacity- and program-compatible choices.
MLP and attention then score every feasible existing grid/program tuple. The
rank uses actual local tensor dimensions after the selected attention and MLP
weight partitions. The complete plan stores the resolved grids and matmul
parameters before device creation, and execution revalidates that pinned plan
without choosing another one.

The role-level S estimate is a roofline and traffic model:

```text
T_S = max(F / (N_active * P_matmul),
          B_DRAM / BW_DRAM,
          B_local_L1 / (N_active * BW_L1/core),
          B_bottleneck_link / BW_NoC)
      + T_layout_redistribution
```

It derives active cores and per-core tile work from the candidate grid, DRAM
weight traffic from local projection shapes, multicast traffic by routing each
input shard to its consumers, and layout redistribution traffic across the
storage grid. Shared multicast prefixes are counted once. Logical XY routing
and route union approximate the TTNN multicast path; this is not a cycle-level
router simulation. MLP contraction block widths affect multicast startup
counts. Attention distinguishes the S Wo-only path from the experimental path
that also shards QKV, so QKV is not charged twice when it remains DRAM-resident.
Legal output subblocks are preserved in plans; where the roofline terms are
identical, deterministic tie-breaking applies rather than an invented
subblock-speed coefficient.

The joint selector starts with the existing analytical TP/DP/mesh cost and
adds a signed local delta. D/I activation bytes are computed from each role's
post-partition local width; DRAM savings and local-L1 accesses are separate
terms. For S, the selected-grid estimate is compared with an optimistic
full-worker-grid roofline reference, so baseline matrix work and the original
cross-chip collectives are not added a second time. The complete plan exposes
the correction breakdown, including DRAM bytes, interleaved-L1 bytes, and
selected/reference/delta S costs.

## Parameter provenance and limits

- 2 TFLOP/s per Wormhole matrix core: installed TT hardware GEMM peak report.
- 190 GB/s DRAM: installed Metalium LLM hardware report.
- 32 GB/s per core L1: architecture bisection contribution at the 1 GHz
  reference clock. This is a ceiling proxy, not the measured service rate of
  these kernels.
- NoC multicast startup and payload rate: the installed estimator's 64-byte
  and 4096-byte points (450 and 616 cycles), decomposed into an affine startup
  and payload term.
- Logical XY paths, overlap as a bottleneck maximum, and omission of conversion
  launch cost are documented analytical approximations.
- DRAM is the local-rate proxy for interleaved L1 activation accesses until an
  independent service-rate microbenchmark is added. No decoder or candidate
  timing has been used to fit a parameter.
- Residual compute service time is omitted because a matching SFPU service
  rate was not found. The residual score is therefore a movement lower bound.
- MLP and attention program subblocks with identical modeled work/traffic tie
  analytically; the selector uses deterministic legal-plan ordering. This does
  not claim their kernel throughput is identical.

These estimates are ranking hypotheses, not a guarantee of absolute latency
accuracy. Selection and numerical admission remain distinct: strict-failing
measurements are preserved as diagnostic evidence but excluded from eligible
ranking statistics.

The S cost path is also consumed by the joint D/I/S ranker. For each cross-chip
candidate, joint selection derives local padded shapes from its attention and
MLP weight partitions, resolves feasible activation grids and program tuples
for S roles, then adds the signed S-versus-interleaved local correction once
to the existing analytical cross-chip baseline. D and I remain on TTNN's
default compute mapping. No decoder-latency or candidate-ranking coefficients
were fitted.

## Existing measurement comparison (no fitting)

The reproducible analysis is
[`evaluate_s_selector_existing.py`](../../experiments/placement_throughput/evaluate_s_selector_existing.py)
and its compact output is
[`s-analytical-selector-evaluation-20261208.json`](results/s-analytical-selector-evaluation-20261208.json).
The exact selected-grid follow-up is summarized in
[`qwen15-1x1-residual-analytical-grid-measurements-20261208.json`](results/qwen15-1x1-residual-analytical-grid-measurements-20261208.json);
the compact raw archive is
[`qwen15-1x1-residual-analytical-grid-raw-20261208.tar.gz`](results/qwen15-1x1-residual-analytical-grid-raw-20261208.tar.gz)
(manifest, probe, full correctness/timing report, prompt, and token trajectory;
no tensor dumps or converted weights). It compares current source-derived
costs against completed runs; these data were known, so this is not a blind
holdout. They were not used to change coefficients.

| Model / role | Current analytical choice | Strict-eligible comparison | Result |
|---|---|---:|---|
| Qwen2.5-1.5B residual | 6×8; cost ties with 8×6 | 4 grids, 5 reps each | Exact selected grid measured; fastest is 8×6. Regret is 0.35%, Spearman 0.949, within the 5% target. The selected median is 0.35% slower than the previous largest-grid heuristic, 0.81% faster than DRAM, and 0.11% slower than L1 interleaved. |
| Qwen2.5-1.5B MLP | 2×4, block tuple 1/1/1 | 0 | All four sampled grids executed and eager/trace matched, but all failed the unchanged strict numerical gate. Excluded from eligible performance comparison. |
| Qwen2.5-1.5B attention | 4×4, QKV/output blocks 1/3 | 0 | Current selected tuple was run on the full decoder. Execution, requested placement, and eager/trace consistency passed across 28 layers, but the unchanged strict DRAM-relative numerical gate failed. Excluded from eligible performance comparison. |
| Llama 3.2-1B residual | 8×8 | 3 sampled grids | Selected and measured winner coincide: 0% regret, Spearman 1.0. S median is 12.771 ms versus 13.296 ms for DRAM (3.95% lower); L1-interleaved is 12.699 ms. Candidate median spread is 2.59%. |

The Qwen residual follow-up used the same batch-1, 128-prompt/128-decode
workload and recorded token trajectory across four sampled grids, with five
repetitions per candidate. All four passed the unchanged strict DRAM-relative
gate; this is comparator-gate eligibility, not proof that DRAM is ground truth
or an independent high-precision quality validation. The requested width-
sharded L1 memory config was observed across all 28 layers, and eager/trace
outputs matched exactly. The S-grid median spread is 5.83%; the selected
6×8's own min-to-max range is larger than its 0.35% median gap from 8×6, so the
two orientations should be treated as a near-tie. The model also does not beat
the previous largest-grid heuristic in this case. Llama's three-way residual
study independently selected its measured winner. Qwen MLP and attention
remain excluded because the current selected MLP tuple and sampled attention
tuples fail the unchanged strict numerical gate.

The exact current attention selection was then admitted from a fresh study
directory against the current source snapshot. It used the shape-selected 4×4
Wo projection program (`in0_block_w=3`, `per_core_M=1`, `per_core_N=3`, 16
active compute cores) with no fallback on all 28 layers. The final attention
activation was L1 interleaved after the sharded projection boundary; QKV stayed
on its existing DRAM path. Eager and trace both executed and trace replay was
bit-exact, but 129 of 255 numerical checks failed the existing comparator gate
(minimum PCC 0.98459, maximum NRMSE 0.17643; worst key `cache/255/15/v`). This
is recorded as an execution/layout pass with a strict numerical discrepancy,
not as evidence that DRAM is ground truth or that the alternate kernel is
incorrect. There is no eligible latency measurement for this plan. The compact
record is [`s-selected-attention-admission-20261208.json`](results/s-selected-attention-admission-20261208.json);
the summarizer is
[`summarize_s_attention_admission.py`](../../experiments/placement_throughput/summarize_s_attention_admission.py).

The predicted numbers are role-level analytical costs used to rank grids; the
measured values are end-to-end decoder TPOT. Ranking correlation and regret are
reported, but absolute TPOT prediction accuracy is not claimed. The prediction
file was frozen before the five-repetition follow-up; no coefficients were fit
or adjusted from these measurements.

## TTNN compute-mapping audit

[`summarize_s_program_observations.py`](../../experiments/placement_throughput/summarize_s_program_observations.py)
reads the saved Qwen2.5-1.5B S diagnostic runs and records the explicit
`MatmulMultiCoreReuseMultiCast1DProgramConfig` actually observed, including
fallback counts. The machine-readable summary is
[`s-program-observation-audit-20261208.json`](results/s-program-observation-audit-20261208.json).
Across 38 saved run artifacts, MLP gate/up and down stages used the requested
compute grid for all four storage grids (1×8, 2×4, 4×2, 8×1); all 8 cores were
active and there were no TTNN program fallbacks. The selected 2×4, 1/1/1 MLP
program tuple was observed exactly. Attention output projection used the
requested 4×4 compute grid with all 16 cores active and no fallback. The
current selected 4×4, output-block-3 tuple was subsequently run in a fresh
Qwen2.5-1.5B 1×1 eager/trace admission, with no fallback. The attention QKV
projection is not part of this S path; it remains on its existing DRAM path.

This verifies the storage/compute-grid coupling for the recorded MLP and
attention runs, but it does not make their timings numerically eligible. The
same diagnostic candidates fail the strict gate: MLP fails at logits/128
(PCC 0.998925, NRMSE 0.038991), and attention fails at cache/128/5/v (PCC
0.998442, NRMSE 0.055805). Their timing data stay excluded from eligible-plan
ranking. TTNN's installed 1D matmul factory also confirms that it distributes
output work row-major within the configured rectangle, derives sharded input
sender cores from the input shard grid, and requires the broadcast M dimension
to fit in one `per_core_M` block. Our current route-union model approximates
the physical multicast links; it does not simulate TTNN's exact NOC tree.

## Host validation

Focused host suite (current rerun):

```text
109 passed, 77 subtests passed
```

It covers analytical grid/program selection, profile-free complete joint plan
ranking, exact frozen mappings, candidate feasibility, D/I/S cost breakdowns,
and runtime mapping policies. `py_compile` and `git diff --check` pass. The
five-repetition Qwen residual follow-up is documented above; it did not alter
the analytical model.

An independent TTNN-add traffic probe was attempted on 2026-12-08 to check
whether the assumed L1 service ceiling could be replaced by an operation-level
hardware observation. It failed while opening a 1×1 logical mesh: the fabric
topology mapper could not map the logical node onto the discovered physical
topology. It collected no allocations or timings. This is an infrastructure
failure, not evidence about any placement. The failed result is preserved in
[`l1-elementwise-service-probe-20261208.json`](results/l1-elementwise-service-probe-20261208.json);
the 32 GB/s/core documented ceiling remains unchanged, and the failed probe
was not used to adjust the analytical model.

## Current validation boundary

The analytical selector and its D/I/S joint integration are implemented and
host-tested. The current hardware evidence validates selected-grid regret for
residual S only: Qwen2.5-1.5B is 0.35% and Llama 3.2-1B is 0% on their measured
strict-eligible candidate subsets. Qwen's sampled S MLP and attention paths
execute and replay consistently, but all samples fail the unchanged strict
numerical gate; their timings are diagnostic and excluded from eligible-plan
ranking. The Llama fixed-mesh joint comparison covers D/I and residual-S plans,
not a numerically eligible complete MLP-S/attention-S plan. Therefore, a full
end-to-end joint D/I/S performance-selection claim is not yet supported by the
available eligible measurements.

## Eligibility boundary

The host joint enumerator retains shape-feasible S plans so local geometry and
cost can be inspected without model-specific latency profiles. This is not a
numerical admission claim. Performance-ranking statistics above include only
exact grid/program matches that passed the unchanged strict gate. In the
available Qwen 1.5B sample, MLP and attention S have zero strict-eligible
measurements, so their timing rows are diagnostics and are excluded from
selection regret and rank-correlation calculations. The current hardware
evidence supports analytical ranking for residual S; it does not yet support a
quality-qualified full joint S/D/I performance winner when MLP or attention S
is part of that plan.

## Fixed-mesh joint local ranking check

[`evaluate_s_joint_local_existing.py`](../../experiments/placement_throughput/evaluate_s_joint_local_existing.py)
reuses the existing 1x1 27-way decoder runs for all five Auto-Shard paper
models. It compares the eight D/I role combinations and includes the four
residual-S plus D/I attention/MLP combinations only when their observed S grid
matches the current analytical selector. Llama 3.1 8B and Llama 3.2 1B had
matching grids. The Dec. 7 Qwen2.5-1.5B, Qwen2.5-7B, and Phi-3.5-mini runs used
different residual grids (8×6, 8×7, and 8×6); those runs remain preserved but
are explicitly excluded from current-selector ranking. The separate Qwen2.5-
1.5B five-repeat study measures its current 6×8 selection directly. S
attention and S MLP plans remain excluded when they fail the strict numerical
gate.

| Model | Eligible plans | Predicted winner | Measured winner | Regret | Spearman | Top-3 overlap | Eligible spread |
|---|---:|---|---|---:|---:|---:|---:|
| Llama 3.1 8B | 12 | DDD | L1 residual + DRAM attention + L1 MLP | 2.74% | 0.078 | 0/3 | 2.79% |
| Llama 3.2 1B | 12 | DDD | L1 residual + DRAM attention + L1 MLP | 4.11% | 0.203 | 1/3 | 4.38% |
| Qwen2.5-1.5B | 8 | DDD | L1 residual + DRAM attention + L1 MLP | 2.66% | 0.401 | 1/3 | 3.58% |
| Qwen2.5-7B | 8 | DDD | L1 residual + L1 attention + L1 MLP | 3.52% | -0.200 | 0/3 | 3.52% |
| Phi-3.5-mini | 8 | DDD | L1 residual + L1 attention + L1 MLP | 2.88% | 0.050 | 1/3 | 3.06% |

All five regrets are below 5%, but all eligible sets vary by less than 5% and
the frozen model predicts DDD for every model. Oracle improvement over DRAM is
2.66%, 3.94%, 2.59%, 3.40%, and 2.80%, respectively. The low/negative rank
correlations show that these are near-tie results, not evidence that the
analytical model reliably ranks D/I placements. The predictions are signed
local corrections (the common fixed-mesh analytical baseline is omitted); no
coefficients were fitted. This is ex-post evidence, not held-out validation or
a cross-mesh TP/DP comparison. Full per-candidate latencies, timing variation,
gates, predictions, and explicit S-grid mismatch exclusions are in
[`s-joint-local-1x1-measured-comparison-20261208.json`](results/s-joint-local-1x1-measured-comparison-20261208.json).
