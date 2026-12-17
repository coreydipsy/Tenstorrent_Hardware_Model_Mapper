# Second real-model validation: Qwen2.5-1.5B

## Scope and predeclared checks

Review and commit the pending v2 work, then validate a public Qwen2.5-1.5B base
checkpoint on the same single-chip, batch-1 reference decode path. Keep v2
coefficients frozen. This geometry was already used in synthetic development;
the new evidence is transfer to real weights, real activations and the complete
model, not a new unseen-shape prediction claim.

1. Download and pin the public checkpoint revision and tokenizer. Support both
   monolithic and indexed safetensors in experiment checkpoint validation.
2. Capture actual normalized MLP inputs and baseline outputs from layers 0, 13
   and 27 at decode positions 128, 143 and 191. Use the three existing natural
   contexts (science, programming, story), each verified to contain 128 tokens.
3. Replay all candidates through production settings. Require the unchanged
   PCC >= 0.999, baseline NRMSE <= 0.05 and CPU-reference NRMSE increase <= 0.01
   on every captured case before admitting a candidate. Check geometry and L1
   capacity first. Baseline replay must exactly match captured outputs.
4. Evaluate frozen v2 latency estimates on the admitted real-input candidates.
   Require worst error <= 20% and measured selection regret <= 1% for every
   captured case. Report strict winners separately. Do not refit to pass.
5. Only if both numerical and prediction gates pass, create a separate model-
   scoped profile using the existing formula and coefficients, actual dtype/
   kernel/runtime/worker-grid context and the new candidate allowlist.
6. Confirm full-model execution and allocation with DRAM, automatic selection
   and admitted manual candidates. Compare generated text and check that the
   estimator logs its predicted choice. Sample three fresh runs on one prompt
   and integration checks on the other prompts. Text agreement is an integration
   check, not a language-quality evaluation.

## Plan verification against the code

- Qwen2.5-1.5B has 28 layers, matching the selected capture indices. Verify the
  downloaded config before hardware work rather than assuming dimensions.
- Derive replay dimensions and layer indices from the checkpoint/capture metadata;
  the existing collector hard-codes Qwen 7B geometry and must be generalized.
- A smaller checkpoint may have one safetensors file without an index. Validate
  it directly; do not fabricate a checkpoint index for production loading.
- Feasible sharded grids differ by shape. For 1536/8960 and block/subblock 2,
  4x1 is a candidate; the Qwen-7B 8x1 allowlist cannot simply be reused.
- Runtime selection already accepts a separate exact-context profile. Do not
  weaken global domain guards or change the existing 7B profiles or defaults.
- The actual default matmul program may be faster or more accurate for another
  shape. Reject failed candidates and report failed estimator gates honestly.
- Keep unsupported optimized/multi-chip/prefill execution outside the extension.

The new model-specific profile is permitted only after its gates pass. A failure
leaves the existing scope unchanged. The current reviewed v2 baseline is committed;
new work stays local and uncommitted until requested. Nothing is pushed.

## Implementation verification

Completed the declared stages with unchanged v2 coefficients. DRAM, L1 and 4x1
sharded L1 each passed all 27 real captured cases. The other grids were filtered
before execution. Worst prediction error was 6.37%; all 27 choices matched the
measured winner. All 20 full-model runs passed, with matching printed outputs.
The separate audit checked source/data hashes, replay timings, runtime selection
logs and exact profile domain isolation. A separate opt-in Qwen1.5B profile was
saved after those gates passed. See
[SECOND_MODEL_RESULTS.md](../../experiments/placement_throughput/SECOND_MODEL_RESULTS.md)
for evidence, reproduction and limitations.
