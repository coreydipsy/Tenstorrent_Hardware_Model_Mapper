# Direct-L1 QKV: complete joint Auto-Shard support plan

## Goal

Make the decode QKV projection's activation input and output use L1, expose
that execution as a distinct candidate in the default joint Auto-Shard search,
and execute the selected candidate exactly. Keep QKV weights and the KV cache
in their existing DRAM storage. Treat numerical difference from the DRAM
matmul as a quality question: DRAM comparison metrics are useful diagnostics,
but alone do not decide whether a different matmul implementation is
acceptable.

The scope is decode on the reference backend, batch 1, DP 1, initially on
Qwen2.5-1.5B with its working 1×4 topology. Prefill, batch greater than one,
DP greater than one, optimized backend, L1 KV cache, and other model/mesh
combinations are later scopes.

## What exists already

- `ActivationResidency` has `attention_qkv_memory`, separating the QKV input
  and output residency from the attention activation's residency.
- `attention_auto_shard.py` has a direct interleaved-L1 QKV route that pins a
  2D multicast matmul program. Width-sharded QKV/Wo projection is a separate
  program and is outside this plan.
- `block_execution.py` already names the direct-L1 policy
  `r_dram__a_l1_qkv_l1__m_dram`, distinct from attention L1 with QKV staged
  through DRAM.
- Qwen2.5-1.5B direct L1 passed strict DRAM-relative tensor checks and exact
  trace checks on one chip. It also passed strict eager/trace admission on
  1×4, but its held-out latency profile was not promoted: at prompt length
  768, it had 6.86% measured regret. That performance-profile rejection does
  not imply a correctness failure.
- The profile-free local traffic estimate and default joint selector now
  exist. Direct QKV is not yet admitted into that selector's supported
  candidate set.

## Quality policy

Keep the strict PCC >= 0.999, NRMSE <= 0.05 and exact eager/trace gates
unchanged for candidates claiming strict numerical equivalence. A candidate
that misses the DRAM-relative thresholds is not automatically wrong; report
those metrics as diagnostics and evaluate quality with identical inputs and
weights:

1. **Teacher-forced NLL/perplexity:** use a fixed held-out text/token corpus.
   At every step, score the same target token and feed that target to all
   implementations, so sequence divergence cannot change later inputs.
   Stream target log probabilities; do not retain full-vocabulary logits.
   Force the host-logit path for all candidates and verify vocabulary shards
   are assembled correctly over the four chips.
2. **Free generation:** compare outputs on fixed prompts with identical
   decoding conditions and report token-level agreement and examples. Treat
   divergence as an observation, not by itself a quality failure.
3. **Higher-precision reference:** compare against one where practical, since
   DRAM execution is not itself a guarantee of greater numerical accuracy.

Use a predeclared, explicit quality-tolerance policy for this named direct-L1
QKV candidate if it differs numerically. Record the metrics, data, conditions,
and acceptance rationale. That exception must not admit unrelated failing
candidates or alter strict thresholds. If the quality evidence is not
acceptable, keep the candidate out of automatic selection while retaining the
manual diagnostic path.

## Milestones

### 1. Reproduce and measure direct-QKV quality

- Reuse the existing Qwen2.5-1.5B 1×4 result as prior evidence; do not infer
  accuracy from the 6.86% latency-profile miss.
- Run a fresh, source-identified paired study of DRAM attention, L1 attention
  with QKV in DRAM, and direct-L1 QKV. Keep checkpoint, prompt/token corpus,
  weight placements, precision, mesh, runtime, decoding setup, and timing
  boundaries fixed.
- Run the teacher-forced NLL/perplexity test first, followed by free
  generation and a practical higher-precision comparison. Preserve strict
  PCC/NRMSE and eager/trace results unchanged as separate diagnostics.
- Record the exact QKV matmul program, activation memory configs, input/output
  buffers, all-reduce, and trace behavior. Stop on a DRAM baseline, device, or
  unexplained runtime failure; do not reinterpret infrastructure failures as
  quality results.

### 2. Make admission and policy explicit

- Extend the existing direct-L1 candidate metadata with a quality status and
  named policy identifier (strict or quality-tolerant). Keep the existing
  candidate name distinct from the QKV-in-DRAM policy.
- Add host-side checks for supported model, mesh, weight pair, batch/DP scope,
  tiled input/weight geometry, core grid, and conservative live L1 envelope.
  Recheck actual device capacity and allocation at construction/runtime.
- Keep the manual path available for diagnosis. Only mark the candidate
  eligible for automatic search after the quality evidence is reviewed and
  the named opt-in/policy is active where required.

### 3. Add direct L1 QKV to profile-free joint ranking

- Add the admitted candidate to `local_analytical.supported_names()` for the
  exact validated model/mesh/weight combination. Do not make a per-candidate
  latency profile mandatory.
- Extend the analytical local traffic estimate to account for the direct
  QKV program's L1 input/output and required casts/staging. The estimator
  should distinguish it from QKV-in-DRAM and avoid charging the same boundary
  twice. Use the same analytical DRAM cross-chip baseline and add only a local
  correction.
- Keep the DRAM plan eligible on all feasible meshes. An exact, validated
  latency profile may refine the analytical estimate when present, but is
  optional. Do not transfer coefficients across model, runtime, or topology.
- Ensure experimental-quality admission is checked both when enumerating the
  candidate and when validating the pinned runtime plan.

### 4. Verify selection and exact execution

- Host tests cover candidate identity, quality-policy gating, geometry and L1
  rejection, cost delta, absent-profile behavior, exact-profile refinement,
  manual overrides, and DRAM fallback.
- A fixed 1×4 hardware smoke with the profile-free joint selector confirms
  that direct-L1 QKV is selected only under its allowed policy and that every
  decoder layer uses the pinned QKV program and L1 input/output configs.
- Compare the selected policy with actual construction observations; do not
  allow construction or block code to rerank it independently.

### 5. Broaden only after the first path works

Repeat quality admission and execution checks for Qwen2.5-7B, then other
available families. Add each model, topology, weight pair, batch, or backend
combination separately after its own geometry and quality checks. 2×2 is
currently blocked by a DRAM reduce-scatter routing error, so direct-L1
validation there waits for a working baseline. DP>1 requires a validated
local execution path of its own.

## Completion criteria

- Direct-L1 QKV input and output are visible in execution and verified across
  all layers for the initial supported setup.
- NLL/perplexity and free-generation evidence supports the explicit quality
  policy, with the strict DRAM-relative metrics still recorded unchanged.
- The default joint selector enumerates and ranks the candidate without
  requiring an exact latency profile, and runtime executes the selected plan
  exactly.
- DRAM and QKV-in-DRAM remain available choices; infeasible or unapproved
  candidates remain excluded.
- The implementation and evidence state clearly that QKV weights and KV cache
  remain in DRAM.
