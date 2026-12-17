# Shape-driven data-placement capability gaps

This note records the boundary of the validated shape-driven implementation
before the next optimization stage. The historical 871-entry compatibility
matrix remains unchanged; the follow-up table in
[`capability-matrix.md`](capability-matrix.md) records which fixed-grid
exclusions were resolved by automatic selection.

## Validated today

- Residual, MLP, and attention auto-grid planners derive candidates from the
  padded local tensor shape, tile divisibility, physical worker grid, and a
  conservative live-tensor/workspace envelope.
- The planners retain all legal candidate grids and program tuples. Runtime
  uses a deterministic largest-feasible choice only as the initial fallback;
  this is not a permanent performance ranking.
- Eager/trace execution with requested L1 placement has been exercised on the
  documented 1x1, 1x4, and 2x2 cells. The forced joint Qwen2.5-1.5B 1x4
  smoke reached all 28 layers and recorded the selected attention and MLP
  plans.
- The joint selector can expose the shape-driven candidates with
  `AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=1`; when `AUTO_SHARD_JOINT_SELECTION=1`
  is set, that joint opt-in also enables them without a second flag. Legacy
  independent selection and manual overrides are unchanged. DRAM remains the
  fallback when no local candidate is eligible.
- Shape-driven candidates are now admitted by structural identity (named
  decoder, two-dimensional mesh, and explicit weight placements), rather than
  by the historical model-specific strict-admission set. The existing
  geometry, tile, capacity, and runtime checks remain the gate; this makes the
  planner available to Gemma and future decoder families without copying an
  allowlist.
- The runtime scope uses the same model-family declaration as the pre-device
  selector. Qwen3-8B and both Mistral-7B names are therefore no longer exposed
  to host ranking only to be rejected later during model construction.
- The profile-free structural set now exposes all seven non-baseline DRAM/L1
  role combinations (residual, attention, and MLP independently), rather than
  only the previously validated role-isolated and all-L1 policies. Every L1
  role still resolves its own grid and can be rejected independently by shape,
  tile, capacity, or kernel checks.
- The shape-driven set includes `r_dram__a_auto_qkv_l1__m_dram`, which keeps
  QKV in L1 while deriving a width-sharded projection grid from the actual
  local tensors. This is distinct from the legacy full-interleaved direct-QKV
  candidate and avoids assuming that an entire QKV result must fit on every
  worker core. Both direct-QKV candidates are withheld unless
  `AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY=1`; profile admission alone never
  enables a quality-tolerant QKV path at runtime.
- Direct-L1 QKV is likewise exposed as a structural candidate when both
  `AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=1` and
  `AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY=1` are set. The second flag is an
  explicit quality policy for the alternate projection kernel; it does not
  alter PCC/NRMSE thresholds or convert a numerical discrepancy into a pass.
- Hugging Face repository aliases are normalized at every pre-device boundary:
  runtime scope, profile matching, and model-specific MLP padding. For
  example, `Qwen/Qwen2.5-7B-Instruct` receives the same family identity and
  hidden-width padding as `Qwen2.5-7B`. This avoids a software-only alias
  mismatch being mistaken for an unsupported shape or missing profile.

## Remaining gaps and their current classification

| Area | Current evidence | Classification | What remains |
|---|---|---|---|
| Gemma 3 27B on 1x1 and 2x2 | The probes ran, but the all-DRAM baseline OOMed before candidate admission under the tested weight sharding. Gemma 1x4 completed the shape-driven sweep. | Hardware/model capacity under the tested mesh and weight placement; not a placement-kernel failure. The exact peak allocation should still be recorded before calling the mesh fundamentally infeasible. | Quantify weight, KV, activation, and workspace lifetimes and retry only with a legal alternative weight placement or mesh. |
| Direct-L1 QKV | The existing full-interleaved path has a focused Qwen2.5-1.5B 1x4 admission with eager/trace execution and exact recorded cache tensors. Phi-3.5-mini 1x4 was rejected before execution because its estimated full-QKV envelope is 1.84 MiB/core versus 1.47 MiB unreserved L1. The new width-sharded-QKV candidate executed on all five paper families: Phi `(3,8)`, Llama 3.1 `(2,8)`, Gemma `(1,8)`, Llama 3.2 `(1,8)`, and Qwen2.5-7B `(1,4)`, all with exact trace replay. | The original Phi rejection is a conservative/full-interleaved resource limit, not a measured kernel failure. Width-sharded QKV is executable, but DRAM-relative PCC/NRMSE were 0.994735/0.102658 (Phi), 0.848823/0.556693 (Llama 3.1), 0.404983/1.111753 (Gemma), 0.992107/0.125395 (Llama 3.2), and 0.944959/0.329304 (Qwen2.5-7B), so these remain quality discrepancies. | Repeat width-sharded-QKV admission across remaining meshes and compare against an independent higher-precision reference before promoting it. |
| Numerical discrepancies | L1/core-sharded kernels can miss the unchanged DRAM-relative PCC/NRMSE gate while executing with the requested layout and stable eager/trace behavior. The decoder NLL instrumentation now forces host-visible logits and feeds identical targets. Qwen2.5-7B direct-QKV shows a 1.00230 perplexity ratio versus DRAM. For Qwen2.5-1.5B 2x2, CPU FP32 NLL is 0.004388 (PPL 1.004398), while both hardware DRAM and direct-L1 are 0.192591 (PPL 1.212386). | Numerical-comparator limitation until an independent reference or quality metric is available; DRAM is not ground truth. The NLL ratios and CPU comparison are quality evidence, not strict numerical-equivalence passes. | Extend the independent-reference study to the remaining paper models before changing admission policy. |
| Core grids and matmul programs | Shape-driven enumeration keeps legal rectangular grids and the existing block/subblock/program tuples; runtime selects one deterministic feasible tuple. | Candidate-generation and ranking are intentionally separate. The host envelope is conservative and does not replace TTNN allocator or circular-buffer checks. | Feed the retained candidate set to measured cost ranking; do not remove alternatives solely because the initial heuristic did not choose them. |
| Prefill and larger batches | Local auto-grid admission is validated for the documented decode, batch-1, trace scope. | Unsupported execution scope, not a claim of hardware impossibility. | Add separate shape/lifetime rules and hardware validation for prefill and larger batch sizes. |
| DP and alternate weight placements | Local corrections and profile matching require the tested mesh/TP-DP/weight identity; no topology extrapolation is used. | Missing calibration/validation scope, not proof that DP or another weight placement is illegal. | Validate each mesh and weight-placement identity before admitting it to automatic ranking. |

The structural change above does not claim that every model/mesh will fit. A
candidate can still be rejected after its local tensor shapes are derived, and
the all-DRAM baseline remains the fallback when no L1 plan fits.

## Ranking evaluation

Exploratory capability timings are evaluated with
`experiments/placement_throughput/block_placement_model.py::capability_comparison`.
It consumes only execution-pass timing rows and profile-free analytical scores;
it does not require an admitted latency profile or an automatic execution row.
For each prompt length it reports the predicted choice, measured median winner,
and regret against the measured winner. The current single-chip pilots are
within the 5% target, while the 2x2 ranking cell is intentionally unresolved
because Ethernet topology discovery failed before the DRAM baseline ran. This
keeps ranking evidence separate from strict numerical admission and avoids
promoting a model-specific profile from one hardware cell.

## Interpretation rule

An execution pass means the requested placement was observed and eager/trace
behavior was recorded. A numerical discrepancy is reported alongside that pass;
it is not relabeled as an execution failure. A software-feasibility rejection
is reported separately from a measured allocator/kernel failure. This keeps the
matrix useful for expanding general capability rather than turning today's
heuristic envelope into a permanent allowlist.

No new cost-model coefficients or numerical thresholds are introduced by this
document.

## Geometry features retained for ranking (2026-12-06)

Joint-plan prediction records now include the candidate's residual/MLP/attention
layouts, core-grid selections, block and subblock widths, and QKV staging mode.
The local analytical model also exposes active-core and program-geometry terms;
their coefficients default to zero until matched hardware measurements are
available. This keeps the current profile-free estimate unchanged while
allowing later calibration to rank legal alternatives instead of discarding
them after the deterministic feasibility choice.

## Timing candidates for ranking studies

Capability studies now keep two intentionally separate sets in
`admission.json`: `execution_passed` contains every candidate that executed,
matched its requested placement, and completed eager/trace checks, while
`eligible` contains only candidates that also pass the existing strict
numerical admission policy. The `collect` stage times `execution_passed` for a
capability study so ranking analysis can measure numerically discrepant but
otherwise valid kernels. It does not promote those rows, fit them into a
production profile, or change runtime admission. Normal (non-capability)
studies continue to time only `eligible` candidates.

## Quality-gate and multi-sequence NLL update (2026-12-06)

The shape-driven registry now treats `r_dram__a_auto_qkv_l1__m_dram` as an
experimental candidate, not as an ordinary residency role. It is exposed by
the registry only when `AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY=1`, matching the
legacy `r_dram__a_l1_qkv_l1__m_dram` path. The selector, pinned execution
check, and profile loader retain the same explicit opt-in and do not alter the
strict PCC/NRMSE thresholds. The audit therefore found no unconditional
automatic-admission bug; the registry boundary was tightened so manual access
cannot accidentally bypass the policy.

The teacher-forced evaluator now supports independent held-out sequences via
`evaluate_sequences`, token-count-weighted `aggregate`, and paired
`compare_many`. Optional scalar target-NLL trajectories are enabled with
`TT_TEACHER_FORCING_RECORD_TOKEN_NLL=1`; complete vocabulary logits are still
discarded. This permits DRAM and L1 runs to consume identical target tokens and
to be compared against the same higher-precision reference sequence by
sequence, while preserving the existing correctness gates and performance
instrumentation. The `aggregate_teacher_forced_nll.py` utility pools paired
JSON outputs from separate decoder invocations, so a held-out set can be
expanded without changing the decoder or retaining full-vocabulary logits.
Hardware collection of the remaining Gemma/reference cells is still pending
fabric recovery.
