# Shared decoder placement: hardware handoff

For a ready-to-paste agent task, see [the TT-machine Codex prompt](tt-machine-agent-prompt.md).

This prepares automatic residual, attention, and MLP activation placement using
existing TTNN execution paths. The implementation can be checked locally; **no
new measured profile is included**. Combined memory fit, numerical correctness,
trace replay, and selection quality still need the hardware stages below.

## Execution scope

Version 1 targets the reference backend, one Wormhole chip (device 0), batch 1,
one request, 128 decode iterations, tracing, host sampling, native fused-QK rotary,
and the existing `memory_first` cross-chip objective. It selects one
policy for every decoder block before layers are constructed. Maximum sequence
allocation is fixed at 4096, with 64 pages of 64 tokens each.

Supported checkpoints are the existing local Qwen2.5-7B and Qwen2.5-1.5B base
models. A profile binds checkpoint contents, model dimensions, every layer's
precision and KV metadata, runtime binary, physical device, host, worker grid, source files, page
geometry, and the timing boundary. Hashing checkpoint contents is startup work
outside the decode measurement; it may add noticeable startup time.

The initial registry has eight interleaved DRAM/L1 combinations for the three
roles. A separate expanded study adds residual width sharding on 2/4/8 cores
and the existing 2/4/8-core MLP programs. Shape/grid and component L1-envelope
filters reject candidates early. These filters do not account for every other
live allocation; hardware admission is required for each combined setup.

Attention residency controls the supported projection and handoff buffers.
Weights, KV-cache placement, required attention staging, prefill, and the final
norm/LM-head boundary keep their existing execution contracts.

## Run on the TT machine

Use a checkout containing these implementation changes and the installed
Metalium environment. The example paths below come from the earlier experiments;
adjust the three machine-specific variables if the installation moved. Activate
the existing Metalium environment first so its runtime/library setup is present.

From the repository root:

```bash
conda activate metalium
TT_BLOCK_PYTHON=/home/abhi/miniforge3/envs/metalium/bin/python
TT_BLOCK_RUNTIME=/home/abhi/tt-metal
TT_BLOCK_CHECKPOINT=/home/corey/models/Qwen2.5-7B
TT_BLOCK_STUDY="$PWD/experiments/placement_throughput/generated/block-qwen7b-interleaved"

# Host-only: list the study and its upper-bound run count.
"$TT_BLOCK_PYTHON" experiments/placement_throughput/block_placement.py plan \
  --directory "$TT_BLOCK_STUDY"

# Opens one chip and records the current environment, without constructing a model.
"$TT_BLOCK_PYTHON" experiments/placement_throughput/block_placement.py probe \
  --directory "$TT_BLOCK_STUDY" \
  --checkpoint "$TT_BLOCK_CHECKPOINT" \
  --python "$TT_BLOCK_PYTHON" \
  --runtime-root "$TT_BLOCK_RUNTIME"

# Hardware: baseline token trajectories, then numerical/layout/trace admission.
"$TT_BLOCK_PYTHON" experiments/placement_throughput/block_placement.py admit \
  --directory "$TT_BLOCK_STUDY"

# Hardware: development contexts only; three independent processes per setup.
"$TT_BLOCK_PYTHON" experiments/placement_throughput/block_placement.py collect \
  --directory "$TT_BLOCK_STUDY"

# Host-only: fit and freeze the provisional profile from the recorded results.
"$TT_BLOCK_PYTHON" experiments/placement_throughput/block_placement.py fit \
  --directory "$TT_BLOCK_STUDY"

# Hardware: held-out manual and automatic runs, then a measured-regret gate.
"$TT_BLOCK_PYTHON" experiments/placement_throughput/block_placement.py validate \
  --directory "$TT_BLOCK_STUDY"

# Hardware: ordinary generation with the promoted profile, without teacher forcing.
"$TT_BLOCK_PYTHON" experiments/placement_throughput/block_placement.py smoke \
  --directory "$TT_BLOCK_STUDY"
```

Run Qwen1.5B separately by changing `TT_BLOCK_CHECKPOINT` to
`/home/corey/models/Qwen2.5-1.5B` and using a fresh study directory such as
`generated/block-qwen15-interleaved`. Run each stage serially. The existing device
lock and ownership checks prevent collection while the machine is busy.

After the interleaved study, use another fresh directory and pass
`--include-shards` to both `plan` and the initial `probe` command to create an
expanded study. Candidate admission will recheck geometry and current capacity;
do not assume all 50 raw combinations are executable. The recorded historical
capacity leaves at most 30 combinations per model before combined checks.

## What the stages measure

Development prompt lengths are 128, 512, 1024, and 2048; held-out lengths are
256, 768, and 1536. The prompt fixtures are tokenized and checked for exact lengths.
Each process uses the same seeded page table and a recorded DRAM-baseline token
trajectory. Timing runs retain host sampling and the production decode trace;
the next input token is supplied by the trajectory rather than the sampled result.

The target is the demo's **end-to-end decode time per token**, including host
sampling. Decode iteration zero compiles/captures and is excluded. For prompt
length `P`, the 127 timed positions are `P+1` through `P+127`, with effective
histories `P+2` through `P+128`. The driver saves unrounded durations rather than
fitting the rounded console summary.

Correctness runs are separate from timing runs. At decode offsets 0, 63, and
127 they capture every block's active hidden output, final logits, and the
current physical KV page for every layer. They check requested role/output
layouts. Trace checks restore pre-capture KV state before replay and require
exact agreement with the same candidate's eager snapshots. Comparisons with the
DRAM baseline require finite outputs, PCC >= 0.999, and normalized RMS error <=
0.05. These checks establish bounded numerical admission, not language quality.

The predictor fits each eligible policy's complete model TPOT. It compares a
constant and a nonnegative affine function of mean tile-rounded KV-history MB,
using development leave-one-context-out error. The feature is an empirical proxy,
not a measured link bandwidth or a physical kernel decomposition.

Coefficients and eligibility freeze before held-out measurements. Validation
requires the automatically selected plan to be within 3% of the measured best
eligible plan on every held-out workload. Three fresh-process repetitions are
collected first, reversing candidate order in the second pass. If observed ranges
straddle the gate, two additional repetitions are collected. Remaining ambiguous
cases are inconclusive and do not produce a validated profile.

The eight-candidate study takes up to 177 performance processes per model:
96 development, 72 held-out manual, and 9 automatic. Correctness, trajectory,
smoke, and optional noise-resolution runs are additional. The expanded raw
registry can be much larger; `plan` reports its unfiltered upper bound.

## Resume and failures

Repeat the same stage command with the same directory. Completed passing and
expected rejected runs are reused only if their identities and result hashes
match. Saved correctness tensors are also checked. Interrupted running jobs
can be retried after the hardware lock confirms the device is available.

The manifest fixes interpreter, checkpoint, sources, measurement code, seed,
and candidate set. Changing source files or adding shards requires a fresh
directory. `fit` verifies and reuses the same frozen calibration on repeat runs;
it never replaces changed coefficients with a refit.

Allocation and numerical failures reject individual candidates and remain in
the admission report. A failing DRAM baseline, unknown API/setup error, timeout,
or device-health failure stops the study for inspection. Timing failure of a
previously admitted policy also stops collection rather than silently changing
eligibility. After resolving a failed study or changing code, create a new
directory; converted-weight caches may still be reused.

## Files to return

Return the study metadata and logs, preserving relative paths. Exclude the
`tensor-cache/` directory: converted weights can be large and are not needed to
fit or inspect results.

- `manifest.json`, `probe.json`, and the generated prompt/trajectory fixtures.
- `admission.json`, including rejected candidates and reasons.
- `runs/*/spec.json`, `state.json`, `result.json`, and `output.log`.
- `correctness/*.pt` when numerical failures need investigation; hashes are saved
  in the run results even when sharing those tensors separately.
- `profile-provisional.json`, `freeze.json`, and `validation.json`.
- `profile-validated.json` only if validation passed.

For a compact handoff without caches or tensor snapshots:

```bash
tar --exclude='./tensor-cache' --exclude='./correctness' \
  -czf "${TT_BLOCK_STUDY}-results.tar.gz" -C "$TT_BLOCK_STUDY" .
```

Keep correctness snapshots on the TT machine so individual files can be shared
later if an admission failure needs investigation.

Fitting and report inspection can run locally from these artifacts without TT
hardware. The hardware identity cannot be inferred or certified by local tests.
Keep the measured source version available; changing execution sources requires
new profiles rather than relabeling old results.

## Enable a validated profile in the demo

After successful validation, use the same model, runtime, trace/sampling settings,
page configuration, and workload domain recorded by the profile:

```bash
export AUTO_SHARD_BLOCK_COST_MODEL="$TT_BLOCK_STUDY/profile-validated.json"
export HF_MODEL="$TT_BLOCK_CHECKPOINT"
export TT_METAL_HOME="$TT_BLOCK_RUNTIME"
export TT_METAL_RUNTIME_ROOT="$TT_BLOCK_RUNTIME"
export FORCE_HOST_SAMPLING=1
export AUTO_SHARD_OPTIMIZED=0
export AUTO_SHARD_OBJECTIVE=memory_first
export MESH_DEVICE=N150
export AUTO_DP=0

"$TT_BLOCK_PYTHON" -m pytest \
  models/tt_transformers/demo/simple_text_demo_auto_shard.py \
  -k 'performance and batch-1 and not ci' -q -s \
  --batch_size 1 --data_parallel 1 --repeat_batches 1 \
  --max_seq_len 4096 --max_generated_tokens 128 \
  --stop_at_eos 0 --enable_trace --instruct 0 --mode full \
  --page_params '{"page_block_size":64,"page_max_num_blocks_per_dp":64}' \
  --input_prompts "$TT_BLOCK_STUDY/prompts/256.json"
```

Set `HF_MODEL` to the same checkpoint and use the runtime setup recorded by the
study. Unset manual placement variables and `AUTO_SHARD_MLP_COST_MODEL` before
using the block selector. Explicit manual placement, including explicitly forced
DRAM, takes precedence. Requesting both automatic selectors is an error. Unknown
`AUTO_SHARD_*` controls and unsupported execution overrides cause a logged skip,
even if an override is set to zero.

A missing, malformed, synthetic, or unvalidated requested profile fails clearly.
A valid profile outside its execution/history domain leaves the existing policy
in place and logs the reason. Selection is frozen for the model instance; construct
a new model for a different placement workload. Runtime allocation/execution
failures are reported rather than silently changing the chosen plan.

## Local checks only

From the repository root, these commands do not open a chip:

```bash
python -m unittest discover \
  -s models/tt_transformers/tt/auto_shard/tests/residency -p 'test_*.py'
python -m unittest experiments.placement_throughput.test_block_placement
python experiments/placement_throughput/block_placement.py plan \
  --directory /tmp/block-placement-plan
```

The tests use artificial observations only for fitting, schema, resume, and
configuration arithmetic. They do not emulate hardware or supply a production
calibration. No hardware stage was run while preparing this handoff.

Preparation checks completed locally:

- 81 tests passed: 72 residency/selector tests and 9 study tests.
- All configured repository hooks passed on the changed files.
- Syntax checks passed for the nine changed Python files.
- All five existing MLP profiles still match their execution-source fingerprints.
- Independent code reviews checked constructor/provenance handling and the
  hardware workflow; their concrete metadata, snapshot-layout, and rotary-mode
  findings were resolved.

The implementation is ready for the hardware probe/admission stage, with chip
execution, combined memory capacity, numerical results, and measured profile
quality explicitly unverified. Transfer this implementation to the TT checkout
and keep its execution sources fixed throughout each study.
