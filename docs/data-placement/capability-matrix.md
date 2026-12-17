# Auto-Shard data-placement capability matrix

This is the running hardware checklist for the data-placement capability. The
first priority is the five models evaluated by the Auto-Shard paper. Other
checkpoints already obtained for this project follow them.

The first sweep records **execution**, **observed activation placement**,
**eager-versus-trace behavior**, and **DRAM-relative PCC/NRMSE** separately.
The original DRAM-relative thresholds remain PCC >= 0.999 and NRMSE <= 0.05;
their pass/fail fields are retained even when a capability sweep records a
candidate with a discrepancy. DRAM is a comparison point, not numerical ground
truth. A numerical discrepancy is not labeled an execution failure. No latency
model is fitted in this compatibility sweep.

For tractable first-pass coverage, new 1x1 and 1x4 cells used one fixed
128-token prompt in eager and trace modes. Completed 2x2 cells retain their
original two-context admission at prompt lengths 128 and 2048. Results should
therefore be read as compatibility coverage at these test contexts, not as
proof for every sequence length or generation workload.

## Paper-model matrix status

The first sweep is complete for the four paper models with both a complete
checkpoint and a supported decoder entry. All registered candidates were
attempted or assigned an explicit software/runtime rejection reason for each
tested mesh. Gemma 3 27B has a complete 1x4 sweep and a paper-matched 2x2
residency capability matrix (all eight interleaved DRAM/L1 role combinations
executed across 62 layers and 200 traced decode steps). Its earlier 1x1 and
unmatched 2x2 probes remain recorded as capacity/configuration failures; they
are not evidence against the matched paper 2x2 configuration. The checkout
contains a Gemma-specific Auto-Shard decoder/dispatch integration.

| Paper model | 1x1 | 1x4 | 2x2 | Status |
|---|---|---|---|---|
| Llama 3.1 8B | Complete | Complete | Complete | First sweep complete |
| Llama 3.2 1B | Complete | Complete | Complete | First sweep complete |
| Qwen2.5 7B | Complete | Complete | Complete | First sweep complete |
| Phi-3.5-mini-instruct | Complete | Complete | Complete | First sweep complete |
| Gemma 3 27B | Baseline capacity failure | Complete | Eight-role capability pass; repeated ranking complete | Matched paper 2x2 residency matrix passes; earlier unmatched baseline OOM remains documented |

The remaining project checkpoints are out of this prioritized paper-model
sweep and are listed separately in the model checklist below.

## Sweep harness changes

Two narrow harness changes were needed to make the matrix results interpretable:

| File | Change | Reason |
|---|---|---|
| `experiments/placement_throughput/block_placement_python.py` | Classify the deterministic TTNN static circular-buffer/L1 overlap as a candidate-level rejection so the sweep can continue. | This is a repeatable program/layout incompatibility; it must not abort the remaining candidate matrix or be reported as a device-health fault. |
| `experiments/placement_throughput/block_placement_python.py` | Use whole-mesh KV restore only when attention heads are sharded over more than one device. | Fixed the single-chip DRAM baseline trace setup, which had incorrectly selected the multi-device restoration path. |
| `experiments/placement_throughput/test_block_placement.py` | Added unit tests for the rejection classification and single-chip versus multi-device restore predicate. | Prevent regressions in these two harness boundaries. |

The first Llama 3.1 8B 2x2 and 1x1 attempts are preserved in their original
directories but excluded from the complete cells; each was restarted fresh
after a harness-source change, as required by the study protocol. Host-side
verification after these changes: 25 tests passed. No placement candidate,
strict numerical threshold, or cost-model coefficient was changed during the
first sweep.

The profile-free analytical selector now exposes the strict-admission
intersection for the four completed paper models on the three tested meshes,
and requires the exact tested TP/DP weight-placement pair. Candidates with a
DRAM-relative numerical discrepancy remain recorded but are not automatically
selected; Qwen2.5-7B direct-L1 QKV remains available only with the explicit
quality-tolerance environment opt-in. The DRAM baseline fallback and manual
override paths remain unchanged.

## Complete single-chip residency sweeps

Focused capability sweeps on N150 now exercise all seven non-baseline DRAM/L1
role combinations for Qwen2.5-1.5B and Llama 3.2-1B at prompt lengths 128 and
2048. Every candidate in both cells executed, matched the requested activation
layouts, and replayed trace output exactly. Their DRAM-relative PCC/NRMSE
values are retained as numerical observations rather than used as execution
gates. See the compact reports:

- [`mixed-role-qwen15-n150-20261206.md`](results/mixed-role-qwen15-n150-20261206.md)
- [`mixed-role-llama32-n150-20261206.md`](results/mixed-role-llama32-n150-20261206.md)
- [`mixed-role-phi35-n150-20261206.md`](results/mixed-role-phi35-n150-20261206.md)
- [`mixed-role-llama31-n150-20261206.md`](results/mixed-role-llama31-n150-20261206.md)
- [`mixed-role-qwen7-n150-20261206.md`](results/mixed-role-qwen7-n150-20261206.md)

These are single-chip capability results; they do not establish support for
cross-chip meshes, prefill, larger batches, or DP. The 1x4 mixed-role retry is
separately recorded as a fabric-health failure and was not used to reject any
candidate.

## Model checklist

| Priority | Model | Local checkpoint | Matrix status |
|---|---|---|---|
| Paper | Llama-3.1-8B | Complete | 1x1, 1x4, and 2x2 first sweeps complete; summaries below. |
| Paper | Llama-3.2-1B | Complete | 1x1, 1x4, and 2x2 first sweeps complete; summaries below. |
| Paper | Qwen2.5-7B | Complete | 1x1, 1x4, and 2x2 first sweeps complete; summaries below. |
| Paper | Phi-3.5-mini-instruct | Complete | 1x1, 1x4, and 2x2 first sweeps complete; summaries below. |
| Paper | Gemma-3-27B | Complete (`/home/corey/models/gemma-3-27b-it`) | 1x4 complete; matched paper 2x2 eight-role capability matrix passes; 1x1/unmatched 2x2 baseline limitations remain documented. Gemma-specific dispatch exercised. |
| Project | Qwen2.5-1.5B | Complete | Older 2x2 study covered seven candidates; 1x4 study covered eight interleaved choices plus two attention width-sharded choices. Full local-layout sweep remains. |
| Project | Mistral-7B-Instruct-v0.3 | Complete | Older 2x2 study covered six candidates. Full local-layout sweep remains. |
| Project | Qwen3-8B | Complete | Older 2x2 study covered six candidates after the 2D KV restore fix. Full local-layout sweep remains. |
| Project | TinyLlama-1.1B-Chat-v1.0 | Complete | Older 2x2 study covered six candidates. Full local-layout sweep remains. |
| Project | Qwen2.5-14B-Instruct | Complete | DRAM baseline passed on 2x2. The seven L1 residency candidates were run once: six passed strict numerical and eager/trace checks; all-L1 executed and matched its requested layout, but trace replay differed from eager at prompt 2048. Details below. |

The older admissions remain useful execution evidence. They are not represented
as complete matrices because their candidate sets did not include every
registered local layout.

### Repeated Qwen2.5-7B 1x1 timing matrix

Four strict-admitted residency candidates were each measured three times
(12/12 execution and trace passes). `r_dram__a_dram__m_l1` was the measured
winner at 37.38 ms median. The profile-free selector ranked
`r_l1__a_dram__m_l1` first; its measured regret was 0.40%, within the current
five-percent target. This is a partial timing cell because the remaining
registered combinations are not yet strict-admitted for this exact identity;
they remain tracked as capability/numerical work rather than being classified
as execution failures. See
[`results/qwen7-1x1-residency-repeats-20261206.md`](results/qwen7-1x1-residency-repeats-20261206.md).

### Repeated Qwen2.5-7B 1x4 timing matrix

All eight strict-admitted residency candidates were each measured three times
(24/24 execution and trace passes) under the paper-matched 1x4 weight identity.
`r_l1__a_dram__m_l1` was both the profile-free selector's top choice and the
measured winner at 23.72 ms median, giving 0.00% regret. Every candidate was
within 3.84% of the winner. See
[`results/qwen7-1x4-residency-repeats-20261207.md`](results/qwen7-1x4-residency-repeats-20261207.md).

### Repeated Qwen2.5-7B 2x2 timing matrix

All eight strict-admitted residency candidates were each measured three times
(24/24 execution and trace passes) under the paper-matched 2x2 weight identity.
`r_l1__a_l1__m_l1` was the measured winner at 29.46 ms median. The
profile-free selector ranked `r_l1__a_dram__m_l1` first; its measured regret
was 3.02%, within the current five-percent target. See
[`results/qwen7-2x2-residency-repeats-20261207.md`](results/qwen7-2x2-residency-repeats-20261207.md).

### Repeated Llama 3.1 8B 1x4 timing matrix

The six currently strict-admitted residency candidates were each measured three
times (18/18 execution and trace passes) under the paper-matched 1x4 weight
identity. `r_l1__a_l1__m_l1` was the measured winner at 27.85 ms median. The
profile-free selector ranked `r_l1__a_dram__m_l1` first; its measured regret
was 0.29%, within the current five-percent target. Two historical basic
residency entries remain unadmitted by the current strict profile and are
tracked separately, rather than silently promoted. See
[`results/llama31-1x4-residency-repeats-20261207.md`](results/llama31-1x4-residency-repeats-20261207.md).

### Repeated Phi-3.5-mini 1x4 timing matrix

All eight strict-admitted residency candidates were each measured three times
(24/24 execution and trace passes) under the paper-matched 1x4 weight identity.
`r_l1__a_l1__m_l1` was the measured winner at 20.01 ms median. The
profile-free selector ranked `r_l1__a_dram__m_l1` first; its measured regret
was 0.75%, within the current five-percent target. See
[`results/phi35-1x4-residency-repeats-20261207.md`](results/phi35-1x4-residency-repeats-20261207.md).

### Repeated Llama 3.2 1B 1x4 timing matrix

All eight strict-admitted residency candidates were each measured three times
(24/24 execution and trace passes) under the paper-matched 1x4 weight identity.
`r_l1__a_l1__m_l1` was the measured winner at 11.72 ms median. The
profile-free selector ranked `r_l1__a_dram__m_l1` first; its measured regret
was 0.85%, within the current five-percent target. See
[`results/llama32-1x4-residency-repeats-20261207.md`](results/llama32-1x4-residency-repeats-20261207.md).

The profile-free joint path has since been exercised end to end on five
additional decoder families: [Qwen3-8B 2x2](results/joint-qwen3-2x2-smoke-20261206.md),
[Mistral-7B 2x2](results/joint-mistral-2x2-smoke-20261206.md), and
[Llama 3.2 1B 1x4](results/joint-llama32-1x4-smoke-20261206.md), and
[Phi-3.5-mini 1x4](results/joint-phi35-1x4-smoke-20261206.md), and
[Llama 3.1 8B 1x4](results/joint-llama31-1x4-smoke-20261206.md), and
[Gemma 3 27B 1x4](results/joint-gemma3-1x4-smoke-20261206.md). The first four
selected
`r_l1__a_dram__m_l1` automatically and observed the requested residual/MLP L1
placement on every decoder layer. These are execution-coverage results, not
latency-profile validation.

A Qwen2.5-7B 1x4 joint retry was stopped before model construction by the
shared `e1-6` Ethernet heartbeat failure; see
[`joint-qwen25-7b-1x4-hardware-health-20261206.md`](results/joint-qwen25-7b-1x4-hardware-health-20261206.md).
It remains unclassified rather than excluded.

A model-independent `ttnn.open_device(device_id=0)` probe also fails during
UMD topology discovery on the same `e1-6` heartbeat (`post code: 2040000`);
see [`hardware-health-probe-20261206.md`](results/hardware-health-probe-20261206.md).
No placement study is being retried while this precondition fails.

The next corrected 1x4 smoke reached mesh setup but failed on `e1-0` with the
same heartbeat post code. This is recorded as continued fabric instability,
not as a Qwen/Llama placement exclusion.

The corresponding host-side regression suite passes 97 tests and 77 planner
subtests; see
[`shape-driven-host-validation-20261206.md`](results/shape-driven-host-validation-20261206.md).
This verifies candidate enumeration, feasibility, ranking, and plan freezing,
but is not a substitute for the pending hardware admission cells.

Gemma's automatic 1x4 run selected the DRAM fallback because the profile-free
analytical correction did not predict an L1 win. A separate pinned joint run
([Gemma shape-driven L1](results/joint-gemma3-1x4-pinned-l1-20261206.md))
executed residual/MLP L1 with the shape-driven `(6,7)` MLP grid on all 62
layers, confirming that this is a ranking outcome rather than a capability
exclusion.

## Completed-cell count summary

Each complete cell enumerated 67 candidates, including the all-DRAM baseline.
“Run” means execution succeeded and observed activation placement matched;
strict is the unchanged DRAM-relative PCC/NRMSE gate. Runtime rejection and
software exclusion counts are shown separately. Numerical discrepancies and
trace discrepancies are additional dimensions and can overlap the execution
count.

| Model | Mesh | Run | Strict | Runtime reject | Software excluded | DRAM-relative discrepancy | Eager/trace discrepancy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 1x1 | 22 | 21 | 14 | 31 | 1 | 0 |
| Llama-3.1-8B | 1x4 | 40 | 33 | 26 | 1 | 7 | 0 |
| Llama-3.1-8B | 2x2 | 28 | 26 | 18 | 21 | 1 | 1 |
| Llama-3.2-1B | 1x1 | 47 | 43 | 0 | 20 | 4 | 0 |
| Llama-3.2-1B | 1x4 | 67 | 53 | 0 | 0 | 14 | 0 |
| Llama-3.2-1B | 2x2 | 67 | 53 | 0 | 0 | 14 | 0 |
| Qwen2.5-7B | 1x1 | 35 | 29 | 2 | 30 | 6 | 0 |
| Qwen2.5-7B | 1x4 | 53 | 41 | 4 | 10 | 12 | 0 |
| Qwen2.5-7B | 2x2 | 44 | 42 | 3 | 20 | 2 | 0 |
| Phi-3.5-mini-instruct | 1x1 | 43 | 42 | 3 | 21 | 1 | 0 |
| Phi-3.5-mini-instruct | 1x4 | 63 | 52 | 3 | 1 | 11 | 0 |
| Phi-3.5-mini-instruct | 2x2 | 64 | 52 | 2 | 1 | 11 | 1 |

The 1x1/1x4 entries used prompt length 128. The 2x2 entries used lengths 128
and 2048. Candidate identities, exact failure text, observed placement, and
per-length numerical metrics are retained in each linked `admission.json`.

## Model x mesh coverage

| Model | 1x1 | 1x4 | 2x2 |
|---|---|---|---|
| Llama-3.1-8B | **Complete** | **Complete** | **Complete** |
| Llama-3.2-1B | **Complete** | **Complete** | **Complete** |
| Qwen2.5-7B | **Complete** | **Complete** | **Complete** |
| Phi-3.5-mini-instruct | **Complete** | **Complete** | **Complete** |
| Gemma-3-27B | Infeasible | **Complete** | **Eight-role capability pass** (matched paper 2x2); earlier unmatched baseline limitation remains documented |

“Complete” means the current registry was enumerated and every candidate was
either executed or assigned a specific unsupported/rejection reason. Detailed
per-candidate evidence stays in the linked study's `admission.json` and logs.

Gemma 1x1 and 2x2 were attempted separately. The 1x1 DRAM baseline failed
before candidate admission because the model's MLP weights require 14.60 GiB
on a device with an 11.40 GiB usable DRAM budget. The earlier 2x2 attempt used
the less-sharded `(attention i1/mNone, MLP i1/mNone)` pair and
`max_seq_len=4096`, not the paper's `(attention i0/m1, MLP i1/m0)` pair at
1024. Its 61,415,424-byte allocation failure is therefore a configuration
mismatch, not proof that the paper 2x2 baseline is infeasible. The matched
reproduction is currently blocked before allocation by the recurring e1-6
Ethernet heartbeat; see
[`results/gemma3-paper-baseline-2x2-investigation-20261206.md`](results/gemma3-paper-baseline-2x2-investigation-20261206.md).

## Gemma-3-27B 1x4 first sweep

Study: `experiments/placement_throughput/generated/cap-matrix-gemma3-27b-1x4-20261204-v4`

The complete 67-candidate registry was enumerated serially at prompt lengths
128 and 2048. The all-DRAM baseline passed eager and trace execution at both
lengths. Twenty-eight candidates executed with matching observed placement;
21 were strictly admitted under the unchanged DRAM-relative PCC/NRMSE gate.
Seven executed candidates had a DRAM-relative numerical discrepancy, and no
eager/trace discrepancy was recorded. Eighteen candidates were rejected after
device execution, primarily by the deterministic TTNN circular-buffer/L1
overlap. Two width-sharded attention candidates were rejected before execution
because their estimated attention envelope was 413,696 bytes/core versus the
262,144-byte software budget. Twenty-one candidates were excluded by the
existing software feasibility registry (including unsupported larger MLP shard
geometries and direct-L1 QKV). These are recorded as unsupported or runtime
rejection, not numerical failures or device-health failures.

The authoritative per-candidate placement observations, strict metrics, and
exact rejection text are in the study `admission.json`; no Gemma candidate is
added to automatic selector eligibility from this 1x4 result alone.

## Llama-3.1-8B 1x4 first sweep

Study: [cap-matrix-llama31-8b-1x4-20261204](../../experiments/placement_throughput/generated/cap-matrix-llama31-8b-1x4-20261204)

The 1x4 study enumerated all 67 registered candidates at prompt length 128.
The DRAM baseline passed. Forty candidates executed and matched the requested
activation placement; 33 passed the original DRAM-relative strict numerical
thresholds, and seven executed with a numerical discrepancy. No eager/trace
discrepancies were recorded. Twenty-six candidates were rejected at runtime
and one was excluded by a software feasibility check.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 33 | Execution and observed placement passed; PCC/NRMSE passed. |
| Execution pass with DRAM-relative numerical discrepancy | 7 | Six `m_sharded_2_b1` combinations and `r_dram__a_l1_bf16__m_dram`. For the MLP-sharded group, worst PCC/NRMSE was 0.87353/0.50079; the BF16 attention candidate was 0.83122/0.58165. DRAM is only the comparator. |
| Execution pass with eager/trace discrepancy | 0 | All executed candidates with trace runs were consistent at this tested context. |
| Runtime program/layout rejection | 26 | Twenty-four residual width-2/width-4 candidates hit TTNN static circular-buffer overlap with L1 buffers. Two attention width-2 candidates exceeded the software attention envelope estimate: 314,368 bytes/core vs 262,144. |
| Static software feasibility exclusion | 1 | `r_dram__a_l1_qkv_l1__m_dram`; direct-L1 QKV exceeds the worker L1 envelope. This is a conservative software feasibility limit, not a measured physical-device failure. |

The circular-buffer errors are candidate-specific TTNN program/layout
incompatibilities. They do not indicate fabric or device-health failures. The
strict DRAM-relative thresholds were unchanged, and no candidate was modified
or excluded because of its numerical difference.

## Llama-3.2-1B 1x4 first sweep

Study: [cap-matrix-llama32-1b-1x4-20261204](../../experiments/placement_throughput/generated/cap-matrix-llama32-1b-1x4-20261204)

All 67 candidates executed with their requested activation placement observed.
Fifty-three passed the original DRAM-relative numerical thresholds, while 14
executed with a numerical discrepancy. Three of those use the already
designated experimental quality-tolerant policy; their strict failures remain
recorded. There were no runtime rejections, software feasibility exclusions,
or eager/trace discrepancies.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 53 | Execution and observed placement passed; PCC/NRMSE passed. |
| Execution pass with DRAM-relative numerical discrepancy | 14 | Ten `m_sharded_2_b1` combinations (worst PCC/NRMSE 0.98546/0.17063), plus BF16 attention (0.98974/0.14292), direct-L1 QKV (0.99005/0.14112), and both attention width-2 candidates (0.99253/0.12257). |
| Execution pass with eager/trace discrepancy | 0 | All executed candidates were consistent at this tested context. |
| Runtime layout rejection | 0 | None. |
| Static software feasibility exclusion | 0 | None. |

The DRAM-relative comparisons are retained as diagnostics, not used as proof
that DRAM is numerically correct. No thresholds were changed.

## Qwen2.5-7B 1x4 first sweep

Study: [cap-matrix-qwen25-7b-1x4-20261204](../../experiments/placement_throughput/generated/cap-matrix-qwen25-7b-1x4-20261204)

The study enumerated all 67 candidates. Fifty-three executed with requested
placement observed; 41 passed the strict DRAM-relative numerical thresholds,
and 12 executed with a numerical discrepancy. Four candidates were rejected
at runtime and ten were excluded by static software feasibility checks. No
eager/trace discrepancies were recorded.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 41 | Execution and observed placement passed; PCC/NRMSE passed. |
| Execution pass with DRAM-relative numerical discrepancy | 12 | Ten `m_sharded_2_b1` combinations (PCC/NRMSE 0.90652/0.43399), BF16 attention (0.21245/1.55714), and direct-L1 QKV (0.94840/0.31906). The one pre-approved quality-tolerant candidate retains its strict failure in the record. |
| Execution pass with eager/trace discrepancy | 0 | All executed candidates were consistent at this tested context. |
| Runtime layout rejection | 4 | Two attention width-2 candidates exceeded the software attention envelope; `a_wo_w4` violated a kernel block-divisibility constraint; `a_wo_w8` violated a local projection/core-grid tiling constraint. These are candidate/runtime compatibility findings, not device-health failures. |
| Static software feasibility exclusion | 10 | All `m_sharded_8_b2` combinations were rejected because the post-reduce-scatter MLP width cannot use the requested core grid. This is a conservative software/layout check and is distinct from measured hardware incapability. |

All strict thresholds were preserved. The DRAM-relative discrepancies are
reported as comparison data rather than evidence that DRAM is numerically
correct.

## Phi-3.5-mini-instruct 1x1 first sweep

Study: [cap-matrix-phi35-1x1-20261204](../../experiments/placement_throughput/generated/cap-matrix-phi35-1x1-20261204)

The study enumerated all 67 candidates. Forty-three executed with requested
placement observed; 42 passed the original DRAM-relative strict numerical
thresholds, and one executed with a numerical discrepancy. Three width-2
attention/output-projection candidates were rejected by the software local
attention envelope check, and 21 MLP/direct-QKV candidates were excluded by
software geometry or tensor-envelope checks. There were no eager/trace
discrepancies.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 42 | Execution and observed placement passed; PCC/NRMSE passed. |
| Execution pass with DRAM-relative numerical discrepancy | 1 | `r_dram__a_l1_bf16__m_dram`, PCC 0.99318 / NRMSE 0.11689. This is a comparator difference, not by itself proof of incorrect computation. |
| Execution pass with eager/trace discrepancy | 0 | No discrepancy at this tested context. |
| Runtime layout rejection | 3 | Two attention width-2 candidates and `a_wo_w4` exceeded the software attention envelope estimate. |
| Static software feasibility exclusion | 21 | Twenty MLP variants failed the current geometry/tensor-envelope checks; direct-L1 QKV failed the worker L1 envelope check. These exclusions reflect current software feasibility policy, not hardware execution failures. |

## Phi-3.5-mini-instruct 1x4 first sweep

Study: [cap-matrix-phi35-1x4-20261204](../../experiments/placement_throughput/generated/cap-matrix-phi35-1x4-20261204)

Sixty-three candidates executed with their requested activation placement
observed. Fifty-two passed strict DRAM-relative numerical thresholds, and 11
executed with a numerical discrepancy. Three candidates were rejected at
runtime and one was excluded by the current software feasibility check. There
were no eager/trace discrepancies.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 52 | Execution and observed placement passed; PCC/NRMSE passed. |
| Execution pass with DRAM-relative numerical discrepancy | 11 | Ten `m_sharded_2_b1` combinations (PCC/NRMSE 0.99289/0.11930) and BF16 attention (0.99154/0.13038). |
| Execution pass with eager/trace discrepancy | 0 | No discrepancy at this tested context. |
| Runtime layout rejection | 3 | Two attention width-2 candidates exceeded the software attention envelope; `a_wo_w8` failed an attention contraction block-divisibility constraint. |
| Static software feasibility exclusion | 1 | Direct-L1 QKV exceeded the worker L1 envelope. |

These are exploratory capability results at prompt 128. DRAM-relative numerical
differences are recorded without treating DRAM as ground truth; thresholds
remain unchanged.

## Phi-3.5-mini-instruct 2x2 first sweep

Study: [cap-matrix-phi35-2x2-20261204](../../experiments/placement_throughput/generated/cap-matrix-phi35-2x2-20261204)

The probe and DRAM baseline passed. The study enumerated 67 candidate entries:
64 executed with the requested activation placement observed, 52 passed the
original DRAM-relative strict numerical thresholds, 11 executed but showed a
DRAM-relative numerical discrepancy, one executed candidate had an eager/trace
consistency discrepancy, two width-sharded attention candidates were rejected
by the local attention envelope check, and one direct-L1 QKV candidate was
excluded by the static worker-L1 envelope check. The strict thresholds were
unchanged. These are separate categories: numerical discrepancies do not
convert execution passes into execution failures.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 52 | Execution succeeded, observed placement matched, and PCC/NRMSE passed at both prompt lengths. |
| Execution pass with DRAM-relative numerical discrepancy | 11 | Ten `m_sharded_2_b1` combinations and `r_dram__a_l1_bf16__m_dram`; numerical thresholds remain recorded in the archive. |
| Execution pass with trace discrepancy | 1 | `r_w8__a_l1__m_l1`; 46 snapshot tensors differed between eager and trace at the checked 2048-token context. |
| Runtime layout rejection | 2 | `r_dram__a_l1w2__m_dram` and `r_dram__a_l1w2__m_l1`; local attention envelope estimate is 373,248 bytes/core against the configured 262,144-byte budget. This is a conservative software feasibility rejection, not evidence of a physical-device fault. |
| Static unsupported | 1 | `r_dram__a_l1_qkv_l1__m_dram`; the direct-L1-QKV worker envelope precheck exceeds the configured L1 budget. This is a software eligibility limitation, not measured hardware failure. |

For `m_sharded_2_b1`, the worst DRAM-relative values were PCC 0.99392 / NRMSE
0.11014 at prompt 128, and PCC 0.96920 / NRMSE 0.24721 at prompt 2048. The BF16
attention candidate had PCC 0.99447 / NRMSE 0.10515 at 128 and PCC 0.95886 /
NRMSE 0.28622 at 2048. These comparisons identify differences from DRAM; they do
not establish that DRAM is the correct numerical answer. No candidate was
changed or threshold relaxed during this sweep.

## Llama-3.1-8B 2x2 first sweep

Study: [cap-matrix-llama31-8b-2x2-20261204-v2](../../experiments/placement_throughput/generated/cap-matrix-llama31-8b-2x2-20261204-v2)

This source-identity-consistent sweep enumerated 67 entries. The DRAM baseline
passed. Twenty-eight candidates executed and matched their requested activation
placement; 26 passed the original numerical thresholds. One additional
candidate executed with a DRAM-relative numerical discrepancy, and one
executed with an eager/trace discrepancy. Eighteen candidates were rejected at
runtime and 21 were excluded by the current software feasibility checks.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 26 | Execution and observed placement passed; PCC/NRMSE passed. |
| Execution pass with DRAM-relative numerical discrepancy | 1 | `r_dram__a_l1_bf16__m_dram`; PCC 0.89150 / NRMSE 0.46724 at 128 and PCC 0.78257 / NRMSE 0.63611 at 2048 in eager mode. DRAM remains only the comparator. |
| Execution pass with eager/trace discrepancy | 1 | `r_dram__a_dram__m_l1`; three logits snapshots differed at prompt 2048. Its DRAM-relative strict metrics passed. |
| Runtime program/layout rejection | 18 | Sixteen residual width-2/width-4 candidates hit a TTNN RMSNorm/LayerNorm static circular-buffer overlap with L1 buffers. Two attention width-2 candidates exceeded the configured local envelope budget: 366,592 bytes/core versus 262,144. |
| Static software feasibility exclusion | 21 | Twenty MLP-shard candidates exceeded the local tensor-plus-workspace L1 estimate; direct-L1 QKV exceeded the worker L1 envelope. These are current conservative implementation checks, not measured physical hardware failures. |

The LayerNorm buffer overlap is a runtime program/configuration incompatibility,
not a device-health or fabric-routing failure. It was captured as a candidate
rejection and the sweep continued. A preceding partial directory,
[cap-matrix-llama31-8b-2x2-20261204](../../experiments/placement_throughput/generated/cap-matrix-llama31-8b-2x2-20261204),
stopped at this error because the worker classified it as unexpected. Its
results are preserved but excluded from the complete matrix; the `-v2` sweep
was restarted after adding narrow handling for this known candidate-specific
program clash.

## Llama-3.1-8B 1x1 first sweep

Study: [cap-matrix-llama31-8b-1x1-20261204-v2](../../experiments/placement_throughput/generated/cap-matrix-llama31-8b-1x1-20261204-v2)

At one chip, 22 candidates executed and matched placement: 21 passed strict
numerical thresholds and one (`r_dram__a_l1_bf16__m_dram`) executed with a
DRAM-relative numerical discrepancy (PCC 0.88084, NRMSE 0.48826). Fourteen
candidate executions were rejected: twelve residual width-2/width-4 layouts
hit the same TTNN LayerNorm circular-buffer overlap observed on 2x2, and two
attention width-2 candidates exceeded the local envelope estimate (497,664
bytes/core vs 262,144). Thirty-one entries were excluded by software
feasibility checks. There were no eager/trace discrepancies. The earlier
[1x1 attempt](../../experiments/placement_throughput/generated/cap-matrix-llama31-8b-1x1-20261204)
is retained as an aborted harness-baseline attempt; its trace helper incorrectly
selected multi-device KV restore on a single device. The complete result is the
`-v2` directory after a narrow helper fix.

## Llama-3.2-1B 1x1 first sweep

Study: [cap-matrix-llama32-1b-1x1-20261204](../../experiments/placement_throughput/generated/cap-matrix-llama32-1b-1x1-20261204)

At one chip, 47 candidates executed and matched placement: 43 passed strict
numerical thresholds, one additional candidate (`r_dram__a_l1_bf16__m_dram`)
executed with a strict discrepancy (PCC 0.99484, NRMSE 0.10162), and three
pre-designated experimental candidates executed with their strict numerical
failures preserved. Twenty MLP-shard entries were excluded by the current
software geometry/tensor-envelope checks. There were no runtime rejections or
eager/trace discrepancies.

## Qwen2.5-7B 1x1 first sweep

Study: [cap-matrix-qwen25-7b-1x1-20261204](../../experiments/placement_throughput/generated/cap-matrix-qwen25-7b-1x1-20261204)

At one chip, 35 candidates executed and matched placement: 29 passed strict
numerical thresholds, five more ran with strict numerical discrepancies, and
the direct-L1-QKV candidate ran under the existing experimental policy while
retaining its strict-gate failure. Two width-2 attention candidates were
rejected by the 386,048-byte/core local envelope check against 262,144 bytes.
Thirty MLP-shard entries were excluded by the software geometry/tensor
feasibility checks. There were no eager/trace discrepancies.

## Llama-3.2-1B 2x2 first sweep

Study: [cap-matrix-llama32-1b-2x2-20261204](../../experiments/placement_throughput/generated/cap-matrix-llama32-1b-2x2-20261204)

All 67 candidates executed with the requested activation placement observed;
there were no runtime rejections, software feasibility exclusions, or
eager/trace discrepancies. Fifty-three candidates passed the unchanged strict
DRAM-relative thresholds. Eleven other candidates ran but missed those strict
thresholds. Three additional executed candidates were the pre-designated
experimental QKV/width-sharded attention paths; their strict PCC/NRMSE failures
remain recorded, while the study's existing explicit experimental policy is
reported separately. No global numerical threshold was relaxed.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 53 | Execution, requested placement, trace, and strict numerical gates passed. |
| Execution pass with strict numerical discrepancy | 11 | Ten `m_sharded_2_b1` combinations and `r_dram__a_l1_bf16__m_dram`. |
| Execution pass, experimental quality policy | 3 | `r_dram__a_l1_qkv_l1__m_dram`, `r_dram__a_l1w2__m_dram`, and `r_dram__a_l1w2__m_l1`. All remain strict-gate failures in the raw results. |
| Execution/placement/trace failures | 0 | All candidate placements were observed; no eager/trace mismatches. |

For `m_sharded_2_b1`, worst eager PCC/NRMSE were 0.99275/0.12033 at prompt
128 and 0.98964/0.14385 at prompt 2048. The BF16 attention path measured
0.99360/0.11332 at 128 and 0.98850/0.15153 at 2048. The explicitly
experimental direct-QKV and width-2 attention candidates had 0.99371/0.11210
and 0.99421/0.10755 at 128, respectively; at 2048 these were 0.98879/0.14972
and 0.99094/0.13447. DRAM is only the comparator, not a correctness oracle.

## Qwen2.5-7B 2x2 first sweep

Study: [cap-matrix-qwen25-7b-2x2-20261204](../../experiments/placement_throughput/generated/cap-matrix-qwen25-7b-2x2-20261204)

The DRAM baseline passed. Of 67 registry entries, 44 executed with requested
placement observed; 42 passed the unchanged strict numerical thresholds, one
executed with a strict numerical discrepancy, and one executed under the
existing experimental QKV policy while retaining its strict-gate failure. No
eager/trace discrepancies were observed. Three candidates failed runtime
layout constraints, while 20 were excluded by the local MLP L1 feasibility
estimate.

| Result category | Candidates | Detail |
|---|---:|---|
| Strict numerical pass | 42 | Execution, requested placement, trace, and strict numerical gates passed. |
| Execution pass with strict numerical discrepancy | 1 | `r_dram__a_l1_bf16__m_dram`; PCC 0.29424 / NRMSE 1.27010 at prompt 128, PCC 0.75397 / NRMSE 0.69723 at 2048. |
| Execution pass under existing experimental policy | 1 | `r_dram__a_l1_qkv_l1__m_dram`; strict numerical gate still failed (PCC 0.96092 / NRMSE 0.27869 at 128; PCC 0.97979 / NRMSE 0.20104 at 2048). |
| Runtime layout rejection | 3 | Both `a_l1w2` entries exceeded the configured attention envelope (307,712 bytes/core vs 262,144); `r_dram__a_wo_w8__m_dram` failed the attention-kernel requirement that the contraction block divide each input shard in tiles. |
| Static software feasibility exclusion | 20 | All `m_sharded_2_b1`/`m_sharded_2_b2` combinations exceeded the software-estimated MLP tensor/workspace budget: 696,320 bytes/core vs 524,288. This check is conservative software feasibility, not evidence that the hardware itself ran out of L1. |
| Eager/trace discrepancy | 0 | All executed candidates matched their eager/trace checks. |

The BF16 PCC miss and direct-QKV strict-gate failures are retained as measured
DRAM-relative discrepancies only. They do not prove DRAM is the numerically
correct reference; independent reference and quality assessment remains
deferred until the first compatibility sweep is complete.

## Candidate checklist

Residency codes are ordered **residual / attention / MLP**. `D` means DRAM and
`L` means L1. The eight interleaved residency combinations are:

| Candidate | Configuration | Coverage |
|---|---|---|
| `r_dram__a_dram__m_dram` | D / D / D | Baseline |
| `r_dram__a_dram__m_l1` | D / D / L | Interleaved residency |
| `r_dram__a_l1__m_dram` | D / L / D | Interleaved residency |
| `r_dram__a_l1__m_l1` | D / L / L | Interleaved residency |
| `r_l1__a_dram__m_dram` | L / D / D | Interleaved residency |
| `r_l1__a_dram__m_l1` | L / D / L | Interleaved residency |
| `r_l1__a_l1__m_dram` | L / L / D | Interleaved residency |
| `r_l1__a_l1__m_l1` | L / L / L | Interleaved residency |

Additional registered layouts and attention paths are:

| Family | Candidate pattern | Decision represented |
|---|---|---|
| Residual core layout | `r_w2`, `r_w4`, `r_w8` | Residual tensor in L1 distributed over 2, 4, or 8 cores |
| MLP core layout | `m_sharded_2_b2`, `m_sharded_4_b2`, `m_sharded_8_b2`, `m_sharded_2_b1` | L1 MLP activation and selected core-sharded MLP program/block shape |
| Attention output layout | `a_wo_w4`, `a_wo_w8` | Width-sharded attention output projection variants |
| Attention width-2 | `a_l1w2` | Experimental width-sharded attention activation; MLP may be DRAM or L1 |
| QKV staging | `a_l1_qkv_dram` | Attention activation in L1 with QKV staged through DRAM |
| Direct-L1 QKV | `a_l1_qkv_l1` | QKV projection input/output path kept in L1 where supported |
| Attention precision/path | `a_l1_bf16` | Existing BF16 attention candidate |

These are not a free Cartesian product. Candidate enumeration and per-model,
per-mesh identity checks determine which combinations can be attempted. The
current raw registry exposes 65 standard entries and 67 when experimental
attention candidates are included.

## Qwen2.5-14B 2x2 first pass

Study: [eligibility-qwen14-2x2-interleaved-20261204](../../experiments/placement_throughput/generated/eligibility-qwen14-2x2-interleaved-20261204)

The study measured the DRAM baseline and each of the seven standard L1
combinations at prompt lengths 128 and 2048, with eager and traced execution.
All eight candidates executed and reported activation-layout observations.

| Candidate | Execution | DRAM-relative strict gate | Eager/trace | Notes |
|---|---|---|---|---|
| D / D / D | Pass | Pass | Pass | Baseline |
| D / D / L | Pass | Pass | Pass | |
| D / L / D | Pass | Pass | Pass | |
| D / L / L | Pass | Pass | Pass | |
| L / D / D | Pass | Pass | Pass | |
| L / D / L | Pass | Pass | Pass | |
| L / L / D | Pass | Pass | Pass | |
| L / L / L | Pass | Pass at both lengths | **Discrepancy at 2048** | Trace logits differed from the candidate's eager logits; 69 snapshot tensors were non-exact. The reported admission rejection was a trace/eager mismatch, not a DRAM-relative PCC/NRMSE failure. |

The harness used for this run combined the trace check with the admission result.
The raw eager/trace snapshots were compared offline to separate the checks. The
matrix-format harness now records numerical and trace discrepancies without
classifying them as execution failures. This Qwen2.5-14B run predates that
reporting change, so it remains a pilot entry rather than a matrix-format run.

## Execution and interpretation policy

- Record requested policy and observed activation `MemoryConfig` for every
  layer/role observation.
- A runtime/layout/trace-launch failure is an execution or placement failure;
  retain its log and reason and continue to the next candidate.
- A candidate that runs but misses DRAM-relative PCC/NRMSE is an execution pass
  with a numerical discrepancy. Keep its original PCC, NRMSE, and strict
  pass/fail results.
- Record eager-versus-trace agreement separately from DRAM-relative metrics.
- Do not change global thresholds or fit the cost model from this first sweep.
- Investigate numerical discrepancies after the compatibility matrix, using
  independent references and quality metrics where needed.
- Keep hardware runs serial under the shared device lock. Stop for baseline,
  device-health, unexplained-hang, or identity failures.

## Follow-up debugging status

The original 871 entries above remain unchanged. The first post-matrix fixes
and evidence are tracked in [failure-analysis-followup.md](failure-analysis-followup.md):

| Area | Follow-up status |
|---|---|
| Residual core-sharding + RMSNorm | TTNN-native reduced-accumulator retry implemented; Llama 3.1 8B 1x4 W2 executes in eager/trace, numerical discrepancy remains separately recorded |
| MLP core-sharding | Shape-driven grid/block enumeration and narrow TTNN automatic-program fallback implemented; focused hardware admission in progress |
| Attention width/direct-L1 QKV | Narrow TTNN automatic-program fallback implemented; direct-QKV capacity/geometry remains model- and mesh-dependent |
| Numerical/trace behavior | No thresholds changed; execution, placement, eager/trace, and numerical comparator outcomes remain separate |

## Shape-driven follow-up status

The new auto-grid policies are tracked separately from the original 871-entry
compatibility matrix. An entry marked **resolved by auto selection** means the
previous fixed-grid geometry/capacity rejection is avoided by deriving a legal
grid and program from the observed local tensors; it is not a performance
claim and does not erase the original fixed-grid result.

| Family | Previous issue | Current status | Evidence / remaining work |
|---|---|---|---|
| Residual width sharding | Fixed 2/4-core choices could trigger geometry or CB pressure | **Resolved on validated 1x1, 1x4, and 2x2 cells** | Llama 3.1-8B and Llama 3.2-1B 1x1, Llama 3.1-8B 1x4, and Qwen2.5-1.5B 1x4/2x2 auto grids passed eager+trace with observed L1 placement; the deterministic selector remains shape/capacity driven |
| MLP width/core sharding | Fixed 2/4/8 candidates rejected conservative envelope or geometry | **Hardware-resolved on Qwen2.5-1.5B, Llama 3.1-8B, Llama 3.2-1B, Phi-3.5-mini, and Gemma 3 27B 1x4; Qwen2.5-1.5B 2x2** | Auto planner selected legal grids from local shapes; eager/trace execution and requested L1 placement passed. Numerical discrepancies remain separately recorded |
| Attention width/core sharding | Fixed grid/block combinations rejected envelope/divisibility | **Hardware-resolved on all five paper models 1x4 and Qwen2.5-1.5B 2x2** | Auto planner selected legal grids (including non-square grids); eager/trace execution and requested L1 placement passed. Direct-L1 QKV remains kernel/resource dependent |
| Residual + MLP/attention combination | No prior auto-grid mixed-placement evidence | **Hardware-executed on Qwen2.5-1.5B 1x4/2x2 and Llama 3.1-8B 2x2** | Complete auto policy reached the decoder with all three roles in requested L1 layouts; Llama 3.1-8B 2x2 also passed eager/trace. DRAM-relative numerical discrepancies remain separate observations |
| Llama 3.1-8B 2x2 | Earlier device ETH heartbeat failure before model execution | **Resolved for this fresh run; prior failure was transient** | Fresh probe, DRAM baseline, and complete auto candidate passed on `N150x4`; no routing or placement failure reproduced |

The selector currently chooses the largest feasible core count, then the
lowest estimated live-tensor envelope, with deterministic grid/block tie-breaks.
It does not discard other legal plans: enumeration remains available for a
future measured cost model.

Direct-L1 QKV has an existing focused hardware admission on Qwen2.5-1.5B
1x4 (`attention-direct-l1-admission-20261125-03`): the DRAM baseline and
direct-L1 candidate both passed eager and trace execution, and the recorded
cache tensors were exact for that cell. This is execution evidence for the
kernel path, not a claim that the path is numerically equivalent for every
model or mesh; cross-model admission remains an open matrix item.

A shape-driven width-sharded-QKV retry on Phi-3.5-mini 1x4
(`direct-l1-phi35-1x4-20261206-v2`) also passed eager and trace execution with
observed L1 attention placement and exact trace replay. The planner selected a
`(3, 8)` projection grid. Its DRAM-relative PCC/NRMSE were 0.994735/0.102658;
the candidate is therefore an execution pass with a recorded numerical
discrepancy, not a strict numerical admission. The original full-interleaved
direct-QKV candidate remains separately classified as a worker-L1 envelope
rejection for this model.

A corresponding Llama 3.1-8B 1x4 retry
(`direct-l1-llama31-1x4-20261206`) passed eager and trace execution with the
requested L1 attention placement and an automatically selected `(2, 8)`
projection grid. Its DRAM-relative PCC/NRMSE were 0.848823/0.556693, so it is
also an execution pass with a substantial numerical discrepancy and remains
experimental pending independent-reference quality evaluation.

Gemma 3 27B 1x4 (`direct-l1-gemma3-1x4-20261206`) also passed eager and
trace execution with observed L1 attention placement and an automatically
selected `(1, 8)` projection grid. Its DRAM-relative PCC/NRMSE were
0.404983/1.111753, a substantial discrepancy; this is recorded as an
execution pass but remains experimental pending independent-reference quality
evaluation.

Llama 3.2 1B 1x4 (`direct-l1-llama32-1x4-20261206`) passed eager and trace
execution with observed L1 attention placement and an automatically selected
`(1, 8)` projection grid. Its DRAM-relative PCC/NRMSE were 0.992107/0.125395;
it is an execution pass with a numerical discrepancy and remains experimental.

Qwen2.5-7B 1x4 (`direct-l1-qwen7-1x4-20261206`) passed eager and trace
execution with observed L1 attention placement and an automatically selected
`(1, 4)` projection grid. Its DRAM-relative PCC/NRMSE were 0.944959/0.329304;
it is an execution pass with a numerical discrepancy and remains experimental.

The paired Qwen2.5-7B direct-QKV NLL study
(`direct-qkv-nll-qwen7-1x4-20261130`) recorded average NLL 0.280427 for
DRAM and 0.282724 for direct-L1 QKV, a perplexity ratio of 1.002299. This is
useful model-quality evidence for the experimental policy, but it compares
two hardware implementations rather than an independent higher-precision
reference and therefore does not alter strict admission.

An independent CPU FP32 reference was evaluated on the exact 100-token
Qwen2.5-1.5B sequence used by the 2x2 direct-QKV study
(`direct-qkv-nll-qwen15-2x2-20261130`). The CPU reference measured average NLL
0.004388 and perplexity 1.004398. The hardware DRAM and direct-L1 QKV runs
both measured average NLL 0.192591 and perplexity 1.212386. The absolute
hardware/reference gap is therefore substantial, while DRAM and direct-L1
agree in this cell; this is independent-reference evidence, not a promotion
of the strict DRAM-relative gate.

When `AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=1` is set, the profile-free joint
selector also enumerates the four auto candidates and applies the same
pre-device geometry/capacity checks. A forced Qwen2.5-1.5B 1x4 joint smoke
selected `r_auto__a_auto__m_auto` and executed all 28 layers; the archived
observation records attention grid `(1,4)`, MLP grid `(1,2)`, residual width
sharding, QKV DRAM staging, and matching weight placements. The default joint
ranking remains unchanged when the opt-in is absent.

### Runtime auto-grid admission (Qwen2.5-1.5B, 1x4)

These focused runs used a fresh source identity after the runtime integration
and kept the all-DRAM baseline in each study. A candidate marked *execution
pass* completed the decoder and materialized its requested L1 layout; the
admission gate then reports DRAM-relative numerical/trace status separately.

| Candidate | Selected plan | Capacity/envelope | Execution / placement | Eager/trace | DRAM-relative result |
|---|---|---:|---|---|---|
| `r_dram__a_dram__m_auto` | local `(32,1536)`, `(1536,2240)`, `(2240,1536)`; MLP `(1,2)`, blocks `(1,1,1)` | 152,320 / 1,465,568 bytes/core | **Execution pass**; MLP width-sharded L1 path ran all layers | Eager reached gate; trace not run after gate rejection | PCC 0.998823, NRMSE 0.048699; discrepancy, not execution failure |
| `r_dram__a_auto__m_dram` | input `(1,1,32,384)`, QKV `(384,2048)`, Wo `(1536,384)`; attention `(1,4)`, blocks `(1,1,1)` | 82,944 / 1,465,568 bytes/core | **Execution pass**; attention QKV/Wo width-sharded L1 path ran | Eager reached gate; trace not run after gate rejection | PCC 0.998953, NRMSE 0.046307; discrepancy, not execution failure |
| `r_auto__a_auto__m_auto` | same local Qwen geometry; residual auto plus MLP/attention auto | role-specific plans fit software envelopes | **Execution pass** through decoder; mixed L1 roles materialized | Eager reached gate; trace not run after gate rejection | PCC 0.998967, NRMSE 0.045817; discrepancy, not execution failure |

The numerical differences are retained as observations, not used to claim that
the placements are wrong or that DRAM is ground truth. Independent-reference
quality evaluation remains a separate follow-up. The runs establish that
shape-driven MLP and attention planning no longer fail at the earlier fixed
geometry/capacity boundary on this mesh/model; broader paper-model and 2x2
coverage remains outstanding.

### Cross-model MLP auto admission (Llama 3.1-8B, 1x4)

The non-Qwen checkpoint was run through the capability-study path (the normal
calibration workflow intentionally remains Qwen-only). Both eager and trace
completed at prompt lengths 128 and 2048, and all observed role layouts matched
the requested policy: MLP L1, attention DRAM, residual DRAM. The planner used
local shapes `(32,4096)`, `(4096,3584)`, and `(3584,4096)`, selected grid
`(2,8)`, estimated 34,816 bytes/core, and observed 1,465,568 bytes/core of
unreserved capacity. This is a resolved execution/geometry case despite the
DRAM-relative numerical ranges (minimum PCC 0.8343 / maximum NRMSE 0.5784 at
the recorded snapshots). The discrepancy is retained for independent-reference
analysis and does not invalidate the placement or eager/trace execution result.

### Cross-model attention auto admission (Llama 3.1-8B, 1x4)

The capability-study attention-only candidate also passed execution and
eager/trace consistency at prompt lengths 128 and 2048. Its observed policy
was attention L1 with residual and MLP DRAM. For local input
`(1,1,32,4096)`, QKV `(4096,1536)`, and Wo `(1024,4096)`, the planner
selected `(2,8)` with 39,296 estimated bytes/core and 1,465,568 bytes/core
available. Placement matched on all observed layers. DRAM-relative comparisons
were PCC 0.8242 / NRMSE 0.5957 at the shorter run and PCC 0.8668 / NRMSE
0.5210 at the longer run; these remain numerical observations rather than
execution failures.

### Additional geometry coverage (Llama 3.2-1B, 1x4)

MLP-auto completed eager and trace execution at prompt lengths 128 and 2048
through the capability-study path. The local shapes were `(32,2048)`,
`(2048,2048)`, and `(2048,2048)`; the selected grid was `(2,8)`, with an
estimated 17,408 bytes/core and 1,465,568 bytes/core available. Observed MLP
L1 placement matched the request. DRAM-relative comparisons were PCC 0.9855 /
NRMSE 0.1706 at the shorter run and PCC 0.9741 / NRMSE 0.2281 at the longer
run; these remain numerical observations separate from execution and trace
success.

### Additional geometry coverage (Phi-3.5-mini, 1x4)

MLP-auto completed eager and trace execution at prompt lengths 128 and 2048
through the capability-study path, with observed MLP L1 placement matching the
request. Local shapes were `(32,3072)`, `(3072,2048)`, and `(2048,3072)`; the
selected grid was `(1,8)`, with an estimated 52,224 bytes/core and 1,465,568
bytes/core available. DRAM-relative comparisons were PCC 0.9929 / NRMSE
0.1193 at the shorter run and PCC 0.9786 / NRMSE 0.2067 at the longer run;
these remain numerical observations separate from execution and trace success.

### Larger-Qwen MLP coverage (Qwen2.5-7B, 1x4)

MLP-auto completed eager and trace execution at prompt lengths 128 and 2048,
with observed MLP L1 placement matching the request. Local shapes were
`(32,3584)`, `(3584,5120)`, and `(5120,3584)`; the selected grid was `(1,4)`,
with an estimated 174,080 bytes/core and 1,465,568 bytes/core available.
DRAM-relative comparisons were PCC 0.9065 / NRMSE 0.4340 at the shorter run
and PCC 0.9733 / NRMSE 0.2332 at the longer run. The path is an execution and
eager/trace pass; numerical differences remain a separate reference-quality
question.

### Larger-Qwen attention coverage (Qwen2.5-7B, 1x4)

Attention-auto completed eager and trace execution at prompt lengths 128 and
2048, with observed attention L1 placement matching the request. Local shapes
were input `(1,1,32,3584)`, QKV `(3584,1152)`, and Wo `(896,3584)`; the
selected grid was `(1,4)`, with an estimated 134,272 bytes/core and 1,465,568
bytes/core available. DRAM-relative comparisons were PCC 0.9341 / NRMSE
0.3597 at the shorter run and PCC 0.9690 / NRMSE 0.2493 at the longer run.
This is an execution and eager/trace pass; the numerical differences remain
separate from placement feasibility.

### Non-square-grid coverage (Gemma 3 27B, 1x4)

The Gemma 3 27B capability-study MLP-auto candidate completed eager and trace
execution at prompt lengths 128 and 2048, with observed MLP L1 placement
matching the request. Local tensors were `(32,5376)` and `(5376,5376)`; the
planner selected the non-square `(6,7)` grid, estimated 17,408 bytes/core, and
observed 1,465,568 bytes/core available. This demonstrates that shape-driven
selection considers physical 2-D grids beyond the historical 2/4/8 list.
DRAM-relative comparisons were PCC 0.6504 / NRMSE 0.7598 at the shorter run
and PCC 0.4885 / NRMSE 1.0192 at the longer run; these are recorded numerical
observations and do not change the execution/trace result.

### Non-square attention coverage (Gemma 3 27B, 1x4)

Attention-auto completed eager and trace execution at prompt lengths 128 and
2048, with observed attention L1 placement matching the request. Local tensors
were input `(1,1,32,5376)`, QKV `(5376,2048)`, and Wo `(1024,5376)`; the
planner selected `(1,8)`, estimated 103,424 bytes/core, and observed 1,465,568
bytes/core available. DRAM-relative comparisons were PCC 0.6525 / NRMSE
0.7578 at the shorter run and PCC 0.5364 / NRMSE 0.9427 at the longer run.
These are numerical observations separate from the successful execution and
eager/trace consistency.

### Additional attention geometry coverage (Llama 3.2-1B, 1x4)

Attention-auto completed eager and trace execution at prompt lengths 128 and
2048, with observed attention L1 placement matching the request. Local shapes
were input `(1,1,32,2048)`, QKV `(2048,768)`, and Wo `(512,2048)`; the planner
selected `(1,8)`, estimated 39,296 bytes/core, and observed 1,465,568 bytes/core
available. DRAM-relative comparisons were PCC 0.9925 / NRMSE 0.1226 at the
shorter run and PCC 0.9699 / NRMSE 0.2466 at the longer run. These remain
numerical observations separate from execution and trace success.

### Additional attention geometry coverage (Phi-3.5-mini, 1x4)

Attention-auto completed eager and trace execution at prompt lengths 128 and
2048, with observed attention L1 placement matching the request. Local shapes
were input `(1,1,32,3072)`, QKV `(3072,2304)`, and Wo `(768,3072)`; the
planner selected `(3,8)`, estimated 22,912 bytes/core, and observed 1,465,568
bytes/core available. DRAM-relative comparisons were PCC 0.9952 / NRMSE 0.0983
at the shorter run and PCC 0.9712 / NRMSE 0.2390 at the longer run. These
remain numerical observations separate from execution and trace success.

### First 2x2 auto-grid validation (Qwen2.5-1.5B, 2x2)

Using the existing `N150x4` 2-D mesh mapping, MLP-auto completed eager and
trace execution at prompt lengths 128 and 2048, with observed MLP L1
placement matching the request. Local shapes were `(32,1536)`, `(1536,4480)`,
and `(4480,1536)`; the planner selected `(1,4)`, estimated 152,320 bytes/core,
and observed 1,465,568 bytes/core available. DRAM-relative comparisons were
PCC 0.9689 / NRMSE 0.2449 at the shorter run and PCC 0.9682 / NRMSE 0.2500 at
the longer run. The earlier 2x2 fabric-routing failure did not reproduce in
this fresh baseline-plus-auto study; the cell is now execution-validated,
while broader 2x2 role/model coverage remains.

### First 2x2 attention auto validation (Qwen2.5-1.5B, 2x2)

Attention-auto also completed eager and trace execution at prompt lengths 128
and 2048 on `N150x4`, with observed attention L1 placement matching the
request. Local shapes were input `(1,1,32,1536)`, QKV `(1536,1024)`, and Wo
`(768,1536)`; the planner selected `(1,8)`, estimated 33,280 bytes/core, and
observed 1,465,568 bytes/core available. DRAM-relative comparisons were PCC
0.9596 / NRMSE 0.2796 at the shorter run and PCC 0.9809 / NRMSE 0.1953 at the
longer run. This confirms both shape-driven local roles execute on the 2-D
mesh; wider 2x2 model coverage remains.

### Complete mixed auto policy on 2x2 (Qwen2.5-1.5B, 2x2)

The complete `r_auto__a_auto__m_auto` policy passed eager and trace execution at
prompt lengths 128 and 2048 on `N150x4`, with all residual, attention, and MLP
L1 placements observed as requested. For the residual local shape
`(1,1,32,1536)`, 29 grids were legal and the deterministic selector chose
`(8,6)` (4,096 estimated bytes/core). Attention selected `(1,8)` (33,280
bytes/core) and MLP selected `(1,4)` (152,320 bytes/core); each had 1,465,568
bytes/core available. DRAM-relative comparisons were PCC 0.9722 / NRMSE
0.2316 at the shorter run and PCC 0.9765 / NRMSE 0.2154 at the longer run.
This establishes mixed shape-driven execution on a 2-D mesh; numerical
differences remain separately recorded.

The follow-up observer-source rerun at
`/tmp/shape-auto-observe-mlp-qwen15-2x2-20261205` additionally recorded the
executed MLP plan: grid `(1,4)`, hidden width 4480, and 152,320 estimated
bytes/core. Attention recorded `(1,8)` and 33,280 bytes/core. This confirms
that the shape-driven MLP program, not only its output residency, was pinned
and executed; eager/trace and placement results remained passing.

### Complete mixed auto policy on 2x2 (Llama 3.1-8B, 2x2)

The fresh `N150x4` study at
`/tmp/shape-auto-combined-llama31-2x2-20261205` passed the probe, all-DRAM
baseline, and `r_auto__a_auto__m_auto` candidate at prompt lengths 128 and
2048 in both eager and trace modes. The auto policy selected residual width
sharding on the physical `(8,8)` worker grid, attention local plan `(4,8)`,
and the shape-driven MLP plan (all requested L1 placements were observed on
all 32 layers). The result is an execution and placement pass with zero eager
versus trace mismatches. The DRAM-relative comparator reported minimum PCC
0.8434 and maximum NRMSE 0.5630 for the auto candidate; those values are
retained as numerical observations, not used to classify the placement as an
execution failure or to treat DRAM as ground truth. This run also confirms
that the previously observed 2x2 fabric/heartbeat issue is not a deterministic
blocker for the shape-driven path.

### Complete mixed auto policy on 2x2 (Llama 3.2-1B, 2x2)

The focused `N150x4` study at
`/tmp/shape-auto-combined-llama32-2x2-20261205` passed the probe, all-DRAM
baseline, and `r_auto__a_auto__m_auto` candidate at prompt lengths 128 and
2048 in both eager and trace modes. The residual placement matched the
requested width-sharded L1 policy on all 16 layers; attention selected grid
`(2,8)` for local input `(32,2048)`, QKV `(2048,1536)`, and output `(512,2048)`.
MLP used the shape-driven L1 path, and all three roles matched their requested
placements. There were no eager/trace mismatches. The DRAM-relative comparator
reported minimum PCC 0.9924 and maximum NRMSE 0.1554 across the recorded
snapshots; these remain numerical observations rather than execution failures
or evidence that DRAM is ground truth.

### Complete mixed auto policy on 2x2 (Phi-3.5-mini, 2x2)

The focused `N150x4` study at
`/tmp/shape-auto-combined-phi35-2x2-20261205` passed the probe, all-DRAM
baseline, and `r_auto__a_auto__m_auto` candidate at prompt lengths 128 and
2048 in both eager and trace modes. Residual width sharding matched the
requested L1 layout on all layers, attention selected the shape-driven `(6,8)`
grid for the local `(3072,2304)` QKV and `(768,3072)` output projection, and
MLP L1 placement also matched. There were no eager/trace mismatches. The
DRAM-relative comparator reported minimum PCC 0.9937 and maximum NRMSE 0.2320;
these remain numerical observations rather than execution failures or evidence
that DRAM is ground truth.

### Complete mixed auto policy on 1x1 (Llama 3.2-1B, 1x1)

The focused single-device `N150` study at
`/tmp/shape-auto-combined-llama32-1x1-20261205` passed the probe, all-DRAM
baseline, and `r_auto__a_auto__m_auto` candidate at prompt lengths 128 and
2048 in both eager and trace modes. Residual width sharding matched the
requested L1 layout, attention selected `(4,8)`, and MLP L1 placement matched
across all 16 layers. There were no eager/trace mismatches. The DRAM-relative
comparator reported minimum PCC 0.9927 and maximum NRMSE 0.1208; these remain
numerical observations rather than execution failures or evidence that DRAM is
ground truth.

### Complete mixed auto policy on 1x1 (Llama 3.1-8B, 1x1)

The focused single-device `N150` study at
`/tmp/shape-auto-combined-llama31-1x1-20261205` passed the probe, all-DRAM
baseline, and `r_auto__a_auto__m_auto` candidate at prompt lengths 128 and
2048 in both eager and trace modes. Residual width sharding matched the
requested L1 layout, attention selected the full `(8,8)` grid, and MLP L1
placement matched across all 32 layers. There were no eager/trace mismatches.
The DRAM-relative comparator reported minimum PCC 0.8397 and maximum NRMSE
0.5674; these remain numerical observations rather than execution failures or
evidence that DRAM is ground truth.

### Complete mixed auto policy on 2x2 (Qwen2.5-7B, 2x2)

The focused `N150x4` study at
`/tmp/shape-auto-combined-qwen7-2x2-20261205` passed the probe, all-DRAM
baseline, and `r_auto__a_auto__m_auto` candidate at prompt lengths 128 and
2048 in both eager and trace modes. Residual width sharding matched the
requested L1 layout, the attention planner selected `(1,8)`, and the MLP L1
path matched its requested placement across all 28 layers. There were no
eager/trace mismatches. The DRAM-relative comparator reported minimum PCC
0.9294 and maximum NRMSE 0.3802; these remain numerical observations rather
than execution failures or evidence that DRAM is ground truth.

### Ranking pilot: all execution-pass roles on 1x1 (Llama 3.2-1B)

The capability timing study at
[`results/ranking-llama32-n150-20261206.md`](results/ranking-llama32-n150-20261206.md)
timed all eight basic residency combinations at prompt lengths 128 and 2048.
All eight had passed execution, placement, and eager/trace admission. The
profile-free selector ranked all-DRAM first; measurements selected all-DRAM at
128 and residual-L1 at 2048, with 0.637% regret at the latter near tie. The
result is a ranking pilot only and does not extrapolate to other models or
meshes.

### Ranking pilot: all execution-pass roles on 1x1 (Phi-3.5-mini)

The second fixed-mesh capability timing study is recorded in
[`results/ranking-phi35-n150-20261206.md`](results/ranking-phi35-n150-20261206.md).
All eight basic residency combinations executed with matching placement and
eager/trace behavior. The profile-free selector chose the DRAM baseline first;
residual-L1 was marginally faster at both lengths, with 0.010% and 0.134%
regret respectively. This remains a pilot result and does not promote a
model- or mesh-specific profile.

### Multi-chip ranking pilot: Llama 3.2-1B on 2x2

The probe completed, but two fresh admission attempts stopped during
Metalium Ethernet topology discovery with `ETH core e1-6`, post code
`2040000`, before the DRAM baseline executed. This is recorded in
[`results/ranking-llama32-2x2-20261206.md`](results/ranking-llama32-2x2-20261206.md)
as a fabric-health failure, not a placement or numerical failure. No ranking
conclusion is drawn for this mesh until the hardware recovers.

The machine-readable summary for both single-chip pilots and the blocked 2x2
cell is [`results/ranking-summary.json`](results/ranking-summary.json).

### Health retry update: all multi-chip cells temporarily blocked

On 2026-12-06 the independent `Cluster.ReportSystemHealth` diagnostic was
retried five times under the shared hardware lock, with five-second spacing.
All five attempts failed during topology discovery with post code `2040000`
(failed cores alternated between `e1-0` and `e1-6`). No model or placement
kernel ran, so these attempts add no execution or numerical failure to the
matrix. The raw attempts and exact retry policy are preserved in
[`results/hardware-health-retry-20261206.md`](results/hardware-health-retry-20261206.md).
The affected multi-chip cells remain temporarily blocked and should be
revisited after fabric recovery; single-chip host and evidence work continues.

### Post-reset Qwen2.5-7B 1x4 capability admission

The post-reset Qwen2.5-7B 1x4 sweep completed after the count-2 descriptor
opened a four-device mesh. Ten candidates passed execution, requested memory
placement, eager/trace replay, and strict numerical admission. Seven more
executed with matching placement and trace behavior but had numerical
discrepancies against DRAM; they remain execution passes rather than placement
failures. Two width-override candidates were rejected before execution because
their attention contraction blocks do not divide the local input shard. See
[`results/post-reset-qwen7-1x4-20261206.md`](results/post-reset-qwen7-1x4-20261206.md).

### Post-reset Llama 3.2 1B 1x4 capability admission

The recovered 1x4 mesh admitted all 19 tested candidates for Llama 3.2 1B.
Twelve passed strict execution/placement/eager-trace checks, six executed with
DRAM-relative numerical discrepancies, and one executed with a trace-only
discrepancy. No candidate hit a geometry, allocator, or hardware failure.
The numerical and trace observations remain separate from execution support;
see [`results/post-reset-llama32-1x4-20261206.md`](results/post-reset-llama32-1x4-20261206.md).

### Fabric health gate (2026-12-06)

Repeated multi-chip failures were reproduced with stock TT-Metal topology
tests, `ttnn.get_num_devices()`, and the system-health binary, all before
model or Auto-Shard code. The recurring e1-0/e1-6 heartbeat (`2040000`) is
therefore tracked as an infrastructure block, not a placement failure. See
[`results/fabric-health-investigation-20261206.md`](results/fabric-health-investigation-20261206.md)
for the minimal preflight command, inventory, and operator recovery procedure.

### Post-reset Llama 3.1 8B 2x2 joint smoke

The profile-free joint selector ranked a complete 2x2 plan before device
open, but five serial hardware attempts were blocked during topology
discovery by the same e1-6 Ethernet heartbeat (`2040000`). No model or
placement kernel ran, so this is recorded as a temporary infrastructure block
rather than a placement exclusion. Retry logs and setup details are in
[`results/post-reset-joint-llama31-2x2-20261206.md`](results/post-reset-joint-llama31-2x2-20261206.md).

### Post-reset Phi-3.5-mini 1x4 capability admission

The recovered 1x4 mesh admitted 18 of 19 attempted Phi-3.5-mini candidates.
All 18 execution passes matched requested placement and completed eager and
trace replay. Eleven passed the unchanged strict numerical gate and seven are
execution passes with DRAM-relative numerical discrepancies retained for
independent-reference analysis. The only execution exclusion was the
width-8 attention program, rejected because its contraction block does not
divide the input shard in tiles. See
[`results/post-reset-phi35-1x4-20261206.md`](results/post-reset-phi35-1x4-20261206.md).

### Repeated Gemma 3 27B 2x2 timing matrix

The source-consistent repeated study measured all eight DRAM/L1 residency
combinations three times each under the paper-matched Gemma weight placement.
All 24 invocations passed execution and trace replay. The all-L1 candidate was
the measured winner at 104.71 ms median; the all-DRAM fallback measured
107.73 ms, and every candidate was within 2.88% of the winner. This supports
the five-percent ranking target for this one model/mesh/workload cell only; it
does not extrapolate to other meshes or models. See
[`results/gemma3-2x2-residency-repeats-20261206.md`](results/gemma3-2x2-residency-repeats-20261206.md)
and the raw archive under
`experiments/placement_throughput/results/gemma3-2x2-residency-repeats-20261206-v2`.

### Repeated Llama 3.1 8B 1x1 timing matrix

The seven currently admitted residency candidates were each measured three
times under identical traced decode conditions (21/21 execution passes). The
all-L1 candidate measured 41.57 ms median. The profile-free selector ranked
`r_l1__a_dram__m_l1` first; its measured regret was 0.43%, within the current
five-percent target. The eight-residency matrix is not yet complete for this
cell because `r_dram__a_dram__m_l1` is outside the strict-admission set and is
tracked separately for numerical/reference investigation. See
[`results/llama31-1x1-residency-repeats-20261206.md`](results/llama31-1x1-residency-repeats-20261206.md).

### Repeated Phi-3.5-mini 1x1 timing matrix

All eight basic residency candidates were measured three times (24/24
execution and trace passes). The all-L1 candidate measured 27.48 ms median.
The profile-free selector ranked `r_l1__a_dram__m_l1` first; its measured
regret was 0.29%, within the five-percent target. See
[`results/phi35-1x1-residency-repeats-20261206.md`](results/phi35-1x1-residency-repeats-20261206.md).

### Repeated Llama 3.2 1B 1x1 timing matrix

All eight basic residency candidates were measured three times (24/24 final
execution and trace passes). The all-L1 candidate measured 12.57 ms median.
The profile-free selector ranked `r_l1__a_dram__m_l1` first; its measured
regret was 1.27%, within the five-percent target. One baseline invocation
needed two heartbeat retries; those infrastructure attempts are retained
separately. See
[`results/llama32-1x1-residency-repeats-20261206.md`](results/llama32-1x1-residency-repeats-20261206.md).
## Gemma 3 27B 1x4 repeated residency ranking (2026-12-07)

The paper-matched 1x4 Gemma cell now has three successful repetitions for all
eight interleaved DRAM/L1 residency combinations. The measured winner was
`r_l1__a_l1__m_l1` at 83.52 ms, 2.40% faster than the all-DRAM baseline; the
candidate spread was 2.45%. The unchanged analytical model selected
`r_l1__a_dram__m_l1`, with Spearman correlation 0.602 and measured top-3
overlap of two candidates. Per-repetition timing variability and the complete
predicted/measured rankings are in
[the compact Gemma report](results/gemma3-1x4-residency-repeats-20261207.md).

This timing study does not promote unmeasured core-sharded candidates. The
joint registry now exposes the complete 27-way product of independently chosen
DRAM-interleaved, L1-interleaved, and shape-driven L1 core-sharded roles; the
next capability sweep must validate those combinations before ranking them.

## Qwen2.5-1.5B 1x1 three-way placement admission (2026-12-07)

The complete 27-way independent role product was attempted on N150. All 31
registered candidates (including separately retained alternatives) executed,
matched requested placement, and passed eager/trace consistency. Fifteen were
strictly admitted under the unchanged DRAM-relative gate; sixteen were
execution passes with numerical discrepancies and remain separate from
automatic eligibility pending independent-reference quality validation. See
[the compact admission report](results/qwen15-1x1-27way-20261207.md).

## Llama 3.2 1B 1x1 three-way placement admission (2026-12-07)

The same complete 27-way role product (plus four retained alternatives) was
attempted on N150. All 31 candidates executed, matched placement, and passed
eager/trace checks; 15 passed the strict gate and 16 remained execution passes
with DRAM-relative numerical discrepancies pending independent-reference
validation. No geometry, capacity, kernel, or runtime exclusion occurred. See
[the compact admission report](results/llama32-1x1-27way-20261207.md).

## Phi-3.5-mini 1x1 three-way placement admission (2026-12-07)

All 27 basic DRAM/L1-interleaved/shape-driven L1 core-sharded role
combinations executed successfully on N150, matched requested placement, and
passed eager/trace consistency. Fourteen candidates passed the unchanged
strict DRAM-relative gate; sixteen execution passes remain numerical
discrepancies pending independent-reference validation. A separately retained
`wo_w4` weight alternative was rejected by the existing attention envelope
budget (`373248 > 262144` bytes/core); this is not a rejection of a basic
placement tuple. See
[the compact admission report](results/phi35-1x1-27way-20261207.md) and the
compressed admission archive under
`block_hardware_results/phi35-1x1-27way-20261207/`.

## Llama 3.1 8B 1x1 three-way placement admission (2026-12-07)

All 27 basic DRAM/L1-interleaved/shape-driven L1 core-sharded role
combinations and four retained alternatives executed successfully on N150,
matched requested placement, and passed eager/trace consistency (31/31).
Fifteen candidates passed the unchanged strict DRAM-relative gate; sixteen
execution passes remain numerical discrepancies pending independent-reference
validation. No geometry, capacity, kernel, runtime, or hardware exclusion
occurred in this single-chip cell. See
[`results/llama31-1x1-27way-20261207.md`](results/llama31-1x1-27way-20261207.md)
and the compressed admission archive under
`block_hardware_results/llama31-1x1-27way-20261207/`.

## Qwen2.5-7B 1x1 three-way placement admission (2026-12-07)

All 27 basic DRAM/L1-interleaved/shape-driven L1 core-sharded role
combinations and four retained alternatives executed successfully on N150,
matched requested placement, and passed eager/trace consistency (31/31).
Fifteen candidates passed the unchanged strict DRAM-relative gate; sixteen
execution passes remain numerical discrepancies pending independent-reference
validation. No geometry, capacity, kernel, runtime, or hardware exclusion
occurred in this single-chip cell. See
[`results/qwen7-1x1-27way-20261207.md`](results/qwen7-1x1-27way-20261207.md)
and the compressed admission archive under
`block_hardware_results/qwen7-1x1-27way-20261207/`.

