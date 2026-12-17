# Local MLP cost model: plan, calibration and runtime verification

Follow-up: [additional shapes and natural-language validation](EXTENDED_MLP_VALIDATION.md)
passed the new Qwen numerical checks but failed the additional shape-prediction
gate. The scope remains opt-in and unchanged.

Implemented the [reviewed plan](../../docs/data-placement/mlp-cost-model-plan.md).
The new estimator follows the existing model's methodology: physically motivated
formulas, fitted hardware constants, and evaluation on shapes excluded from fitting.
It ranks complete local MLP execution candidates after cross-chip placement.
It is opt-in; default behavior and the existing cross-chip estimator are unchanged.

## Candidate representation and execution

Candidates include residency, interleaved/width-sharded layout, core grid,
gate/up contraction block, down contraction block, output subblock and tensor
budget. Production sharded execution now reads those explicit settings, retaining
block/subblock 1 by default. New manual environment settings:

```text
AUTO_SHARD_MLP_GATE_BLOCK_W
AUTO_SHARD_MLP_DOWN_BLOCK_W
AUTO_SHARD_MLP_OUT_SUBBLOCK_W
```

The registry contains DRAM interleaved, L1 interleaved, and row grids 2x1, 4x1
and 8x1 with block/subblock 2 and explicit 512-KiB tensor budget. Geometry,
program divisibility and the existing tensor-plus-workspace envelope are checked
before sharded candidates execute. The known numerically rejected 16-core
programs are not in this automatic candidate registry.

## Measurement design and data

Fixed reference MLP, one Wormhole chip, batch 1, padded height 32, BF16 input,
BF4 gate/up weights, BF8 down weights and the existing Qwen performance compute
configuration. Five timing blocks of 50 warmed trace replays per accepted case;
compilation and downloads are excluded. Every candidate includes the same input
clone, so the estimated time includes that common diagnostic overhead.

| Shape source | Dim | Hidden | Use |
|---|---:|---:|---|
| Qwen2.5-0.5B | 896 | 4864 | fit |
| Qwen2.5-1.5B | 1536 | 8960 | fit |
| Qwen2.5-7B | 3584 | 18944 | fit |
| Phi-3.5-mini | 3072 | 8192 | fit |
| Qwen2.5-3B | 2048 | 11008 | held out |
| Llama-3.1-8B | 4096 | 14336 | held out |

These are shape experiments with deterministic dense synthetic weights and two
BF16 input seeds, not downloaded Llama/Phi model runs. The same fixed precision
profile is used across shapes; the shape names do not imply reproduction of each
model's default precision configuration or language quality.

Of 60 screened shape/input/candidate cases, **38 passed** the numerical gates and
exact eager/trace comparison, and **22 were filtered** by feasibility checks.
There were no numerical rejections among the feasible candidates in this dataset.
All eligible groups passed on both seeds before entering fitting or evaluation.

Separately, production candidate settings were replayed against the nine real
Qwen captures from the earlier [validation](REAL_MLP_VALIDATION.md): **27 passed**
(DRAM, L1 and 8-core/block-2 on every input), **18 filtered** (smaller grids).
DRAM exactly reproduced the captured full-model outputs. This replay uses the
production fields directly, without experimental program monkeypatches.

The fixed gates remain PCC >= 0.999, baseline normalized RMS error <= 0.05 and
CPU-reference normalized RMS error increase <= 0.01. Synthetic numerical checks
alone do not authorize automatic selection on other real models.

## Formula and fitting

For this decode scope, dense quantized weight traffic is a useful scaling term.
The formulas are:

```text
interleaved time (ms) = intercept_ms + ms_per_mb * total_quantized_weight_MB
row-sharded time (ms) = intercept_ms + ms_per_mb * total_quantized_weight_MB / cores
```

Weight bytes account for BFP tile metadata: two BF4 matrices at 576 bytes/tile
and one BF8 matrix at 1088 bytes/tile. Decimal MB is used. Separate nonnegative
intercept and slope are fitted for DRAM, L1 and row-sharded execution, minimizing
relative residuals with NNLS. The intercept covers execution costs not captured
by the weight-size term; it is not a measured pure launch latency.

| Family | Intercept ms | Slope ms/MB |
|---|---:|---:|
| DRAM interleaved | 0.158592 | 0.00390540 |
| L1 interleaved | 0.159832 | 0.00370606 |
| Row-sharded block-2 | 0.169794 | 0.07095657 |

No communication term is fitted because these are one-chip runs. This is not an
addition to the old total MLP estimate: the local scorer is a separate selection
stage, so it does not count the old compute estimate and the measured total twice.
It does not alter global mesh ranking or optimize local placement jointly with TP.

## Held-out evaluation

The Qwen 3B and Llama 8B shapes were declared held out before collecting data.
Neither entered coefficient fitting. The largest held-out candidate latency
error is **13.12%**, below the plan's 20% limit. The estimator selects the measured
winner, **L1 interleaved**, on both held-out shapes.

This establishes a small first calibration, not general prediction across all
models, workloads, grids or precisions. In particular, all held-out winners here
are interleaved; the data does not establish a workload where sharding wins.
Per-candidate measurements and residuals remain in the calibration file.

## Full-model production verification

Full Qwen2.5-7B base model, 28 layers, one chip, batch 1, exact existing-suite
128-token prompt plus 128 generated tokens, context 256, reference performance
backend, tracing and host sampling. Three fresh processes per configuration,
with the second pass in reverse order. All **12 tests passed**:

| Configuration | Run 1 tok/s | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Existing DRAM default | 25.99 | 26.36 | 26.02 | 26.02 |
| Manual MLP-role L1 (including input norm) | 26.93 | 26.40 | 27.06 | 26.93 |
| Cost-selected MLP | 26.88 | 26.51 | 26.56 | 26.56 |
| Manual production 8-core/block-2 | 17.12 | 17.06 | 17.03 | 17.06 |

The scorer chose L1 in all 28 layers on every automatic run. Manual MLP-role L1
also changes the preceding norm's output placement. This first local scorer
operates inside the MLP and retains the preceding norm's DRAM output, including
the input conversion covered by the calibration. Those are different boundaries;
the observed automatic/manual difference cannot be attributed solely to choosing
a policy automatically. Their short-run timing ranges also overlap.
The automatic median is about 2.1% above the DRAM median. No broad model-quality
claim follows from this integration benchmark.

After adding the final worker-grid compatibility check, a separate DRAM/automatic
smoke pair verifies the final scoped selector. These extra runs are recorded
separately from the three-repetition table.
One final automatic run after adding the DRAM-input-boundary guard also passed
and selected L1 in all layers, bringing integration verification to **15 passing
full-model runs**. Its throughput was 26.60 tok/s; it is a smoke result, not an
additional three-repetition comparison.

## Runtime safety and scope

The calibration is loaded only when `AUTO_SHARD_MLP_COST_MODEL` is set. Automatic
selection requires the real-input-validated Qwen 7B dimensions and model name,
one-chip mesh, batch 1, exact input/weight/output dtypes, compute-kernel settings,
runtime binary hash, worker grid and execution-source hashes. Incoming MLP data
must use the calibrated DRAM-interleaved boundary. The candidate
registry and calibration schema must match. The fit and real validation must
both pass; candidate geometry and L1 capacity are checked again at selection.

Manual MLP policies or explicit shared activation settings take precedence.
Unknown domains retain the existing policy. Malformed calibration raises an
error. Prefill, optimized MLP, multi-chip execution, attention and residual
selection are outside this scorer. The cost is frozen on first decode, before
ordinary trace capture, rather than reloading calibration each token.

The real-input corpus remains one prompt and three layers. Broadening automatic
selection requires additional numerical and runtime evidence, even when the
formula can produce a diagnostic latency prediction for another shape.

## Changed files and reproduction

- `act_layout.py`: explicit immutable program fields and environment parsing.
- `mlp_local_layout.py`: program feasibility checks and per-projection execution.
- `mlp_auto_shard.py`: opt-in local selection on reference decode.
- [mlp_execution.py](../../models/tt_transformers/tt/auto_shard/cost_model/mlp_execution.py):
  complete candidates, formula scoring, compatibility and manual/fallback rules.
- [Calibration](../../models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v1.json):
  fitted coefficients, held-out evaluation, source/runtime scope and eligibility.
- [Collector](collect_mlp_costs.py), [fitter](fit_mlp_costs.py),
  [shape data](mlp-cost-shapes.json), [real replay](mlp-cost-real.json),
  [hardware scope](mlp-hardware-scope.json) and [integration evidence](mlp-cost-integration.json).
- CPU tests cover program delivery, invalid geometry, candidate eligibility,
  negative coefficients, source/runtime/domain changes, manual precedence and
  automatic selection. All **50 residency/cost tests pass**.

Use the configured TTNN environment and idle-device lock from the existing runner.
Run collection with a fresh output, then fit without changing the declared split:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python experiments/placement_throughput/collect_mlp_costs.py \
  --checkpoint /home/corey/models/Qwen2.5-7B --output /tmp/new-mlp-shapes.json
/home/abhi/miniforge3/envs/metalium/bin/python experiments/placement_throughput/fit_mlp_costs.py \
  --measurements /tmp/new-mlp-shapes.json \
  --real-validation experiments/placement_throughput/mlp-cost-real.json \
  --hardware-scope experiments/placement_throughput/mlp-hardware-scope.json \
  --output /tmp/new-mlp-calibration.json
```

To enable the checked-in profile for a compatible auto-shard reference run, set:

```bash
export AUTO_SHARD_MLP_COST_MODEL="$PWD/models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v1.json"
```

Leave manual activation/MLP overrides unset when requesting automatic selection.
The selector logs its candidate and estimated MLP time. Existing execution remains
the default when the variable is unset. Compilation and setup are excluded from
the collected timings. Failed setup probes and the initial collector setup error
are retained locally; no device reset was performed.
