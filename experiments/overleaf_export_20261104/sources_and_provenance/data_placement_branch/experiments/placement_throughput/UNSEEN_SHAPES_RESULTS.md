# Additional unseen geometries: frozen v2 results

The existing v2 coefficients passed the predeclared eight-shape study. No
coefficient, production kernel, candidate program, default or automatic-selection
domain changed. The small extrapolation case was close to the error limit;
this result supports further validation rather than unrestricted deployment.

The [plan](../../docs/data-placement/unseen-shapes-validation-plan.md) was frozen
before collection. All eight pairs were checked against the nine development
pairs and six previous fresh pairs. Complete measurements, frozen hashes and
predictions are in [unseen-shapes-v2-results.json](unseen-shapes-v2-results.json).

## Hardware and numerical checks

Used one Wormhole chip, batch-1 reference auto-shard MLP decode, BF16 inputs,
BF4/BF4/BF8 weights and the existing five-candidate registry. The public Qwen7B
checkpoint supplies configuration; all measured weights and inputs are synthetic.
Two input seeds per shape, five timing blocks of 50 warmed trace executions per
candidate/input, with the median of the two seed medians used for prediction
evaluation. Compilation and warmup are outside the timed intervals.

Of 80 shape/candidate/input cases, **58 passed** numerical and trace checks and
**22 were filtered** by geometry, program divisibility or L1 envelope. No feasible
candidate was numerically rejected. That gives 29 admitted shape/candidate pairs.
Both DRAM and L1 baselines remained admitted for all eight shapes. All 2/4/8-core
program families received coverage, although not every grid fits every shape.

All passed cases met PCC >= 0.999, NRMSE <= 0.05 and CPU-reference NRMSE increase
<= 0.01, with exact trace/eager agreement. These are component correctness checks,
not full-model output or language-quality checks.

## Frozen prediction results

| Input / hidden | Admitted candidates | Predicted and measured winner | Winner latency (ms) | Worst candidate error |
| --- | ---: | --- | ---: | ---: |
| 512 / 2048 | 5 | L1 sharded, 8x1, block/subblock 2 | 0.179744 | 19.93% |
| 1280 / 5120 | 4 | L1 interleaved | 0.218094 | 1.82% |
| 1792 / 7168 | 3 | L1 interleaved | 0.256077 | 7.09% |
| 2048 / 8192 | 4 | L1 interleaved | 0.300359 | 1.69% |
| 2560 / 10240 | 4 | L1 interleaved | 0.351784 | 8.96% |
| 3072 / 10240 | 4 | L1 interleaved | 0.392703 | 8.84% |
| 3840 / 15360 | 2 | L1 interleaved | 0.695283 | 5.22% |
| 4096 / 18432 | 3 | L1 interleaved | 0.837079 | 4.68% |

The worst error was **19.9269%**, below the fixed 20% gate by only **0.0731
percentage points**. It came from the 512/2048 8-core candidate: prediction
0.143927 ms versus measurement 0.179744 ms. This extrapolation is below the
previous minimum input width of 768, so small-shape absolute predictions deserve
more scrutiny. Do not interpret a narrow one-session pass as a robust margin.

For the seven pairs within previously observed dimension ranges, the worst
candidate error was **8.9566%**. These are new dimension pairs, not necessarily
unseen individual widths.

Strict winner agreement was **8/8**, with **zero regret** on the declared
two-seed median metric. The worst individual-seed regret was **0.1171%**: the
smallest shape had a near tie on one seed. These samples do not establish
statistically significant differences or confidence intervals across sessions.

The smallest synthetic shape is a useful counterexample to assuming core
sharding is always slower. Its predicted and measured winner was 8-core sharding;
the seven larger probes favored L1 interleaved. This does not authorize that
small shape for production automatic selection or imply pretrained-model speedup.

## Implementation and verification

`validate_unseen_shapes.py` adds prepare/collect/evaluate stages around the existing
collector's synthetic shape-list hook. It does not modify the production collector.
Preparation verifies disjointness and freezes the plan, sources, model profiles,
candidate registry and expected feasibility. Evaluation checks hashes, runtime,
complete shape/candidate/seed coverage, numerical gates and timing medians before
scoring. Rejected candidates cannot enter comparisons.

Five new CPU tests cover overlap/duplicates, incomplete seed coverage, exclusion
after a numerical failure, invalid passing claims and selection-regret failure
despite small latency error. They passed alongside the existing 54 placement/profile
tests and three checkpoint tests: **62 CPU tests passed** in this task.

A separate final calculation checked the saved hashes and recomputed latency
predictions directly from quantized weight bytes and affine coefficients, without
calling the study evaluator. It reproduced 29 candidate pairs, the worst error
and all eight winners. Both production profiles remain byte-for-byte unchanged.

## Reproduction

Use the installed Metalium Python environment and idle hardware. The collector
retains the shared lock and device ownership checks and performs no reset.
For this machine, set the existing runtime environment:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/corey/.cache/huggingface
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MESH_DEVICE=N150 ARCH_NAME=wormhole_b0
export TT_METAL_HOME=/home/abhi/tt-metal TT_METAL_RUNTIME_ROOT=/home/abhi/tt-metal
export TT_METAL_CACHE=/home/corey/.cache/tt-metal-residency
export TT_CACHE_PATH=/home/corey/.cache/tt-placement-throughput/Qwen2.5-7B
python experiments/placement_throughput/validate_unseen_shapes.py prepare \
  --directory /tmp/unseen-v2-fresh --checkpoint /home/corey/models/Qwen2.5-7B
timeout 900 python experiments/placement_throughput/validate_unseen_shapes.py collect \
  --directory /tmp/unseen-v2-fresh
python experiments/placement_throughput/validate_unseen_shapes.py evaluate \
  --directory /tmp/unseen-v2-fresh --output /tmp/unseen-v2-results.json
python -m unittest experiments.placement_throughput.test_unseen_shapes
```

The actual collection was saved under
`generated/unseen-shapes-attempt1`, with log `/tmp/tt-unseen-shapes-attempt1.log`.
That raw log and directory are local; the versioned results JSON embeds the
measurements and frozen manifest needed to inspect this result.

The next proposed step is another pretrained full-model transfer study. Any
small-shape refit or broader runtime eligibility requires a separate plan and
fresh evaluation. No such expansion is part of this change.
