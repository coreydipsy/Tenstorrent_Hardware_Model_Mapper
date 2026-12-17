# Plan review and implementation verification

## Plan review

Two independent read-only agent reviews examined both plans and the source at
base commit `68b13de272` before implementation began.

| Reviewer | Focus | Verdict |
|---|---|---|
| `verify_short_term` | Residency contract, execution boundaries, norm APIs and implementation scope | Agree; no blockers |
| `verify_long_term` | Feasibility, staging, measurement, calibration and joint selection roadmap | Agree; no blockers |

Both confirmed the dynamic environment lookup, enum/string mode mismatch,
no-op collective and fractured-stack entry gaps, implicit norm/residual outputs,
and Gemma's missing memory arguments.

Implementation requirements from the reviews:

- Freeze the policy before the base Transformer constructs decoder layers.
- Preserve prefill configurations and the final norm/LM-head handoff.
- Do not free caller-owned tensor aliases in boundary conversion helpers.
- Distinguish CPU execution-wiring tests from hardware correctness/capacity proof.
- Use model/dtype-specific numerical tolerances on hardware and begin with a
  known supported model/mesh before expanding coverage.

## Implementation review

`verify_short_term` reviewed the production diff and agreed with the implementation
by static inspection. Its prefill-lifetime concern was addressed: existing input
release behavior is retained while execution modes are normalized.

`verify_long_term` independently reviewed the final code/docs/test approach and
ran the documented CPU test command: all 19 tests passed. No implementation
blockers were reported. Both reviews distinguish requested memory configurations
from hardware legality and numerical correctness.

## Fresh post-implementation verification

At the user's request, `verify_completed_residency` performed a separate read-only
review of the completed implementation, docs and tests. It found no blocking
defects, independently reran all 19 CPU tests successfully, and confirmed
`git diff --check` passed. It verified policy propagation, skipped-collective
boundaries, reference/optimized/Gemma coverage and the final DRAM handoff.
Hardware acceptance remains pending; the review makes no numerical or
performance claim.

## Validation status

Manual activation selection is implemented and CPU-checked on `data-placement`.

```bash
python -m unittest discover \
  -s models/tt_transformers/tt/auto_shard/tests/residency -p 'test_*.py' -v
```

Result: **19 tests passed**, including expanded cases for both policies, multiple
mesh shapes, replicated/fused/stack-fractured residual paths, Gemma, reference and
optimized attention/MLP, local/distributed norm output requests, no-op collective
boundaries, construction-time freezing and DP replica propagation. Mandatory
L1/bfloat16 QKV staging and DRAM SDPA output requests are checked separately.
Host function tests execute unchanged function bodies loaded from source AST;
module tests load production modules against a recording runtime. They do not
simulate numerical results, allocation limits, real fabric or trace execution.

Additional checks passed: syntax compilation of all 15 changed/new Python files,
`git diff --check`, documentation link resolution, and confirmation that no
cost-model files changed.

The initial CPU phase used the default interpreter without torch/pytest/TTNN.
Subsequent inspection found an existing Metalium environment and devices visible
outside the sandbox. The full regression suite has not been run. Hardware
component results are recorded below; no performance measurement was performed.

## Synthetic hardware component results

The real-hardware [component report](../../experiments/activation_residency/RESULTS.md)
records **16 passing cases and 24 fixed-input trace replays** using deterministic
synthetic BF16 weights on one chip. Actual norm/MLP/residual outputs respected
DRAM/L1 decode selection; prefill remained DRAM. Minimum CPU-reference correlation
was 0.999947. Reference and optimized MLP implementations were checked at widths
256/1024 and 2048/8192.

These are manually assembled component pipelines, not full decoder integration.
An independent read-only agent verified the result JSON against logs. The report
also preserves an initial analytical-selector fabric-discovery failure and
explains the existing memory-first objective used for successful single-chip runs.

## Synthetic attention and decoder-block results

The [decoder report](../../experiments/activation_residency/DECODER_RESULTS.md)
records 10 additional single-chip BF16/HF-RoPE configurations: **104 eager decode
positions and 104 changing-input trace replays**. Both reference/optimized modules
and DRAM/L1 policies passed. Output CPU correlation was at least 0.9998584 and
used-KV correlation at least 0.9999815. Every trace output matched eager exactly,
and DRAM/L1 comparisons were identical. Two 36-step cases cross the 32-token KV
page boundary. An independent agent verified the source hash, logs and results.

These tests use the real Attention/TransformerBlock constructors with synthetic
weights and independent CPU attention/block math, sharing only the repository's
rotary frequency generator. They cover one decoder block's decode path, not a
full Transformer, prefill, other precision/rotary profiles or distributed paths.

## Normal rotary and performance-precision check

The [normal-profile report](../../experiments/activation_residency/DEFAULT_PROFILE_RESULTS.md)
records four single-chip decoder cases: reference/optimized × DRAM/L1, with
**144 eager decode positions and 144 changing-input trace replays**. The native
profile uses Meta/fused-QK rotary, BFP4 gate/up MLP weights and BFP8 remaining
projection weights/KV/CCL. It retains production precision settings rather than
forcing all-BF16 tensors.

All cases crossed token 31→32, every trace output matched eager exactly, and
DRAM/L1 outputs were identical. Minimum output CPU correlation was 0.9961434;
minimum used-KV correlation was 0.9999034. Independent agent
`verify_completed_residency` checked the guide, harness, logs, position sequences,
profile metadata and result hashes and found no blocker.

The earlier exact BF16/HF harness is archived at
[`synthetic_decoder_bf16_hf.py`](../../experiments/activation_residency/snapshots/synthetic_decoder_bf16_hf.py),
preserving its original result hashes while the current harness adds profiles
and validates step capacity and baseline compatibility.

The focused manual-selection milestone has enough evidence to proceed for these
recorded single-chip synthetic decode configurations. Broader coverage is a
separate expansion, not a claim that every supported model/mesh has been tested.

## Pending broader hardware acceptance

The single-chip synthetic suites above establish actual residency, numerical
agreement, cache history and trace replay only for their recorded configurations.
Remaining acceptance work includes:

- Attention/block prefill and full Transformer embedding/final norm/LM-head integration.
- Multi-chip fabric/collectives, fused/fractured residual paths and distributed norms.
- Gemma and further model shapes, batches and contexts.
- Numerical quality with pretrained checkpoints when accessible.
- Capacity stress and visible failure for an L1-infeasible configuration, without silent fallback.

Keep inputs, precision, sampling and fusion settings identical when comparing
residency policies; record exact source, runtime and hardware versions.

Broader hardware acceptance remains pending until this evidence is recorded.
The synthetic component checks demonstrate correctness only for their tested
configurations. They do not establish L1 speedup or general capacity safety.

## Independent role follow-up

Agent `verify_granular_plan` approved the detailed plan before implementation and
approved the completed source without blocking defects. It independently ran
28 passing CPU tests. Real hardware subsequently passed 24 configurations and
352 eager / 352 trace steps, covering all eight role combinations on reference
and optimized modules and long single-role-L1 checks. See the
[results and scoped limitations](../../experiments/activation_residency/GRANULAR_RESULTS.md).

Final agent evidence review verified all source/report hashes, matrix coverage,
4,048 memory observations and successful launch records. No blockers remained.

## Local residual layouts

Agent `verify_local_layout` approved the plan before implementation and reviewed
the implementation without blockers. It checked norm/collective staging, Gemma
ordering, fused local geometry, policy validation and final model handoff. Its
mixed-memory test and staging-config documentation recommendations were applied.
CPU suite: 35 passing tests. See the [hardware report](../../experiments/activation_residency/LOCAL_LAYOUT_RESULTS.md)
for the tested layouts, exact baselines and preserved topology-setup failure.

Final independent review approved the source, harness assertions, sampled actual
shard records and scope of the evidence. The primary agent separately checked
the complete matrix, raw/source hashes, trace sequences, thresholds and baseline
comparisons programmatically. No blocking findings remained.

## Core-sharded MLP execution

Agent `verify_mlp_layout` approved the plan's technical feasibility and fit with
auto-shard's future legal-candidate search. Source review caught an input-lifetime
undercount; corrected ownership/lifetimes and a regression case were independently
reviewed, and41CPUtests passed independently. The agent also reviewed separate
compute numerical gates after a preserved memory-only baseline failure. Existing
memory-only gates remain unchanged; matched BF16 runs use them.

Main hardware evidence:12successful configurations,304eagersteps/304exacttrace
replays, both backends, two MLP grids and residual composition. The report includes
the failed original baseline comparison and default-budget BF16 rejection.
See [results and limitations](../../experiments/activation_residency/MLP_LOCAL_LAYOUT_RESULTS.md).

Final independent evidence review approved: all source/raw hashes matched, the
complete 12-case matrix contained 304 eager steps and 304 exact trace replays,
and actual compute shard configs and fixed numerical gates were verified. The
agent confirmed this expands executable candidates in line with auto-shard's
goal. Runtime binary identity was added as requested. No blockers remain.
