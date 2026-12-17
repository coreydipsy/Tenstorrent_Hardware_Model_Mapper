# S width-sharding regression comparison

Checkpoint: 2026-12-08, branch `data-placement`.

## Result

The tested MLP width-sharded execution is **not regressed** between the
previously validated source snapshot and the current working tree when the
same mapping and matmul program are pinned. The Qwen2.5-7B passing regression
configuration passed again on both source snapshots. A Qwen2.5-1.5B isolated
MLP replay also produced bit-identical DRAM and S outputs across the old and
current sources for identical fixed inputs and program settings.

The current Qwen2.5-1.5B full-decoder auto-S study still misses the strict
DRAM-relative PCC threshold at the logits output. Its first MLP layer alone
passes the threshold, with PCC `0.9995151` and NRMSE `0.0312519`; that exact
layer output is identical on old and current sources. This points to small
shape-dependent arithmetic differences accumulating through the decoder,
rather than a regression in the changed analytical grid scorer. The old
Qwen2.5-1.5B full decoder was not rerun in this checkpoint, so this is not yet
an end-to-end old-versus-current proof.

## Previously passing Qwen2.5-7B regression

The original validation artifact is `experiments/placement_throughput/real-mlp-results.json`.
It pins source commit `7f80a774eb7079deaecb43e75bb7e3bffdc19cfa`, nine real
normalized activations from layers 0, 13 and 27 at positions 128, 143 and 191,
and the unchanged gates PCC >= `0.999`, NRMSE <= `0.05`, and CPU-reference
NRMSE increase <= `0.01`. The captured input file SHA256 is
`0be1514cad0a45153ceb6524298c08d78fd9e6cf51a31aa910b3429274943ae6`.

The pinned S candidate is:

- Model/device: Qwen2.5-7B, Wormhole N150, mesh 1x1, batch 1.
- Local shape: input/output width 3584, MLP intermediate width 18944, padded
  decode height 32.
- Storage: L1 width-sharded, grid 8x1, 512 KiB tensor budget.
- Compute program: gate and down `in0_block_w=2`, `out_subblock_w=2`, with
  `optimized=False`; `per_core_M=1`, `mcast_in0=True`, and `per_core_N=74`
  for gate/up and 14 for down. BF16 activation, BFLOAT4_B gate/up weights and
  BFLOAT8_B down projection.
- Outcome on original `7f80a774…`: 9/9 cases accepted, PCC 1.0, NRMSE 0,
  exact eager/trace, CPU-reference error increase 0.
- Outcome on current base `82527b4901a7941dd7cb96c96ab8d99a5c391339` plus the
  recorded working-tree source changes: 9/9 cases accepted under the same
  harness, fixture, thresholds and program override, with the same metrics.

`validate_real_mlp.py` was not present at the historical commit, so the exact
same validation harness (SHA256
`fbbd750b69439034508cebd9a9b895ca08906ac74bad528314d5286cb2aa54b7`) was copied
into a detached worktree at `7f80a774…` and run against the original model
implementation. The data and result files are in
`experiments/placement_throughput/results/mlp-regression-qwen7b-8x1-block2-20261208/`.

## Selector-predicted Qwen2.5-7B 4x4 candidate: original versus current

As a follow-up, the current analytical selector's Qwen2.5-7B prediction was
pinned and checked against the exact same nine captured inputs on both source
snapshots. This is a new candidate validation, not the previously passing
regression configuration. The known-good 8x1/block-2 regression above was run
first on the original commit and then on current code; it passed 9/9 on each.

The follow-up candidate used N150 1x1, padded decode height 32, input/output
width 3584, intermediate width 18944, 262144-byte tensor budget, L1
width-sharded storage grid 4x4 and the existing explicit TTNN matmul program
with `in0_block_w=1`, `out_subblock_w=1`, `per_core_M=1`, and `mcast_in0=True`;
the derived `per_core_N` was 37 for gate/up and 7 for down. Activation was
BF16, gate/up weights BFLOAT4_B, and down weights BFLOAT8_B. The mapper's
current MLP S path uses the selected storage rectangle as
`compute_with_storage_grid_size`, so this candidate's storage and compute
grids are coupled. The block/subblock/precision choices are separate program
settings. They differ from the historical known-good candidate (8x1 with
block/subblock 2), so these results do not isolate grid geometry from the
arithmetic program.

The unchanged strict gates are PCC >= 0.999, NRMSE <= 0.05, CPU-reference
NRMSE increase <= 0.01, and exact eager/trace replay. DRAM passed 9/9 on both
source versions. The 4x4/block-1 S candidate passed 4/9 and failed 5/9 on
both. Per-sample PCC, NRMSE, CPU-reference error increase, gate status, and
eager/trace result are exactly identical between original source
`7f80a774eb7079deaecb43e75bb7e3bffdc19cfa` and current source
`9891d75087823086d29ba24e20be3c0deef94cc2`. All nine S traces were exact.
The failures were:

| Captured activation | PCC | NRMSE | CPU NRMSE increase | Failed gate |
| --- | ---: | ---: | ---: | --- |
| layer 0, position 128 | 0.99882078 | 0.04882957 | -0.00322363 | PCC |
| layer 0, position 191 | 0.99893880 | 0.04609796 | -0.00108153 | PCC |
| layer 27, position 128 | 0.99932736 | 0.03976383 | 0.01194895 | CPU-reference delta |
| layer 27, position 143 | 0.99903595 | 0.05929785 | 0.02889535 | NRMSE and CPU-reference delta |
| layer 27, position 191 | 0.99922103 | 0.04359756 | 0.01384527 | CPU-reference delta |

This establishes that the 4x4/block-1 result is not a source regression: the
same candidate has the same five strict-gate failures on original and current
code. It is also not a universal Qwen7B S failure, since the separate pinned
8x1/block-2 candidate passes 9/9 on both. The current evidence cannot yet say
whether the 4x4 candidate's discrepancy comes from storage/compute-grid
geometry, block/subblock arithmetic, or their interaction. The next isolating
comparison should hold the program settings fixed while changing only the
grid, then hold the grid fixed while changing only block/subblock settings.
Until that admission is resolved, do not mark the selector-predicted
4x4/block-1 candidate numerically eligible or change the strict gates.

The compact machine-readable comparison is
`docs/data-placement/results/s-selector-qwen7b-4x4-admission-20261208.json`.
Raw source-specific records are
`experiments/placement_throughput/results/mlp-auto-selected-qwen7b-4x4-block1-20261208.json`
and
`experiments/placement_throughput/results/mlp-auto-selected-qwen7b-4x4-block1-20261208-original-7f80.json`.
Both used harness SHA256
`8a71310a89c7e2a8bcdaf8df694ec705aec0f066f69bd7fc52b2384e22b82128`, the
same fixture SHA recorded above, and installed runtime commit
`38cbce4d3b7f3808940100bf47e7360c35adcfda`.

## Controlled storage-grid versus matmul-program isolation

To identify what produced the 4x4 candidate's numerical discrepancy, the same
nine captures were replayed on the original source first and then current
source while varying one program dimension at a time. Each source/configuration
pair used identical DRAM and S inputs, weights, precision, gates and trace
checks. The harness recorded the actual TTNN
`MatmulMultiCoreReuseMultiCast1DProgramConfig` arguments and SHA256 of each
downloaded float32 output.

| Storage/compute grid | `in0_block_w` | `out_subblock_w` | Tensor budget | Original pass | Current pass | Observation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8x1 | 1 | 1 | 512 KiB | 4/9 | 4/9 | Baseline block-1 program |
| 8x1 | 1 | 2 | 512 KiB | 4/9 | 4/9 | Output hashes identical to 8x1 block-1/subblock-1 |
| 4x4 | 1 | 1 | 256 KiB | 4/9 | 4/9 | Output hashes identical to 8x1 block-1/subblock-1 |
| 8x1 | 2 | 2 | 512 KiB | 9/9 | 9/9 | Previously validated arithmetic program |

All nine DRAM baselines passed and all nine traces replayed exactly for each
valid row. Within every row, original/current DRAM and S output hashes and
quality metrics matched exactly. At fixed `in0_block_w=1`, changing the
storage/compute grid from 8x1 to 4x4 changed the program's `per_core_N` from
74 to 37 for gate/up and 14 to 7 for down, but did not change a single output
hash. Changing `out_subblock_w` from 1 to 2 on 8x1 also did not change outputs.
By contrast, at fixed 8x1 grid and `out_subblock_w=2`, changing
`in0_block_w` from 1 to 2 changed outputs and admission from 4/9 to 9/9 on
both source snapshots. This points to the MLP contraction blocking/program
setting as the source of the strict numerical difference in this captured
workload, rather than core-grid placement. It is consistent with a different
K-tile grouping/accumulation path; it does not establish DRAM as a numerical
ground truth.

The dimensions explain why the passing program is not legal on every grid.
At 4x4, each input-width shard is 224 elements, or 7 tiles, so TTNN rejects
`in0_block_w=2` because 7 is not divisible by 2. The output block is 37 tiles,
so `out_subblock_w=2` is also rejected because 37 is not divisible by 2.
These are actual TTNN program constraints, not our L1 capacity estimate. The
8x1 input shard has 448 elements, or 14 tiles, and its 74-tile output block
permits the known block-2/subblock-2 program. The attempted 8x1/block-1 run
with only a 256 KiB tensor budget was rejected by our pre-kernel envelope
check (322048 bytes/core); rerunning with the historical 512 KiB budget passed
execution and produced the numerical result shown above.

In this MLP S runtime path, `compute_with_storage_grid_size` is set to the
selected storage grid. The grid therefore affects both storage and compute
mapping, although its change did not affect the captured outputs when the
matmul block settings were held fixed. `in0_block_w` and `out_subblock_w` are
separate compute-program choices. The current automatic selector's 4x4,
block-1 plan remains numerically unadmitted under the unchanged gates. Do not
switch it to block 2 merely to make a placement pass: block 2 is a distinct
arithmetic program, and the 4x4 mapping cannot legally use it for this input
shape. Preserve the current gate and report execution feasibility separately
from numerical admission.

The full machine-readable candidate comparison, including per-sample metrics,
input/output hashes, actual program arguments and rejected program constraints,
is `docs/data-placement/results/s-width-shard-qwen7b-grid-program-isolation-20261208.json`.
The reproducible harness is
`experiments/placement_throughput/mlp_fixed_grid_program_replay.py`; the raw
source-specific JSONs and console logs are under
`experiments/placement_throughput/results/mlp-grid-program-isolation-20261208/`.

## Qwen2.5-1.5B shape-specific replay

The same fixed input was replayed against the original MLP code at
`7f80a774eb7079deaecb43e75bb7e3bffdc19cfa` and the current dirty tree based on
`82527b4901a7941dd7cb96c96ab8d99a5c391339`. Both used the same saved first
decode MLP activation, Qwen2.5-1.5B checkpoint, BF16 input, BFLOAT8_B projection
outputs, N150 1x1 mesh, 262144-byte tensor budget, and explicit S grid 2x4.
This is the grid selected by the current shape-driven selector for this shape.

Actual TTNN linear program on both source snapshots:

- Gate/up: `compute_with_storage_grid_size=2x4`, `in0_block_w=1`,
  `out_subblock_w=1`, `per_core_M=1`, `per_core_N=35`, `mcast_in0=True`.
- Down: same grid/block/subblock, `per_core_N=6`.
- Inputs and outputs use L1 width-sharded memory for the three linears.

Results are exact across the two source snapshots: DRAM output SHA256
`91168186157f5a03a81ffd60b1d6933da72c7bf8e57b44110470e875a6ff93fd`; S output
SHA256 `020a52351fc0f71b3fbbdcb3e732e40477d4e1302a23e7244b4209e30775b162`;
input SHA256 `2e32dfac5215de4700e59dd9055b4bd42822a60549f479a730d6a766396063c5`.
Against DRAM, both versions have PCC `0.9995150566` and NRMSE `0.0312519073`,
which passes the component gate. The matching reports are
`experiments/placement_throughput/results/mlp-regression-qwen15-2x4-block1-20261208/`.

The current full decoder with automatic Qwen2.5-1.5B MLP S still fails at
`logits/128` (PCC `0.9989246`, NRMSE `0.0389909`); later first hidden failures
are layer 9 at position 191 and layer 4 at position 255. This is a separate
end-to-end result from the passing one-layer replay. An original-source
full-decoder replay is still needed before claiming end-to-end equivalence.

## Attention context

The historical passing attention candidate was specifically **Wo-only** S:
QKV and KV cache remained DRAM; only the Wo/output projection used L1
width-sharding, grid 2x1, `output_block_w=2`, with all other roles DRAM. Its
historical Qwen2.5-1.5B 28-layer, 128-token eager/trace admission passed. It is
not the same scope as a candidate that shards direct-L1 QKV.

The current first-block `wo_w2` stage diagnostic has exact inputs, QKV and
SDPA outputs, and a small difference beginning at Wo: PCC `0.99999684`, NRMSE
`0.00259292`; the post-collective tensor has the same metrics. Against an
independent FP32 matmul using effective device weights, DRAM Wo has PCC
`0.99993694`, NRMSE `0.01155199`, while S Wo has PCC `0.99993706`, NRMSE
`0.01153613`. These are first-block diagnostics, not a new full-decoder
admission. The later attention-cache discrepancy in the combined automatic
study first appears after upstream decoder differences have accumulated; it
does not identify the Wo kernel as the first source of divergence.

Two initial diagnostic setup attempts stopped before executing an MLP: the old
`ModelArgs` required `HF_MODEL`, and Qwen2.5-1.5B uses a single
`model.safetensors` file rather than the index file used by Qwen2.5-7B. The
replay utility now sets `HF_MODEL` and supports both checkpoint layouts. No
placement code or numerical gate was changed for these fixes.

## Storage grid versus compute program

The tested width-sharded MLP implementation couples the storage rectangle to
`compute_with_storage_grid_size`; the same grid determines shard distribution
and TTNN work distribution. The matmul accumulation block, output subblock,
math-fidelity settings and dtype are separately configurable. The old/current
replays pinned both the storage/compute grid and those program settings, so
they isolate source changes without attributing a changed arithmetic program
to memory placement.

The current selector is not yet validated as an automatic **numerical**
selector. Host-only evaluation selects Qwen2.5-7B grid 4x4 with block tuple
`(1,1,1)`, whereas the previously validated Qwen2.5-7B S configuration is
8x1 with block tuple `(2,2,2)`. The current Qwen2.5-1.5B selector chooses 2x4
with `(1,1,1)`. A storage-grid ranking result must not be presented as a
numerically admitted execution plan until its selected TTNN program passes the
existing gates. To isolate grid effects, hold block sizes, precision and
other compute settings fixed; treat a program change as a separate candidate
that requires its own admission.

## Reproduction

Use the installed Metalium Python environment and acquire the shared hardware
lock. The old-versus-current one-layer replay commands are in the run specs
next to the JSON results; the common script is
`experiments/placement_throughput/mlp_fixed_input_replay.py`. It records the
actual TTNN program configuration and does not change production code or
numerical thresholds.

For the Qwen2.5-7B regression, create the historical detached worktree at
`7f80a774eb7079deaecb43e75bb7e3bffdc19cfa`, copy the current
`validate_real_mlp.py` into that worktree (the harness did not exist in the old
commit), then run the same command in the old and current checkouts, changing
only the output filename:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/placement_throughput/validate_real_mlp.py \
  --checkpoint /home/corey/models/Qwen2.5-7B \
  --captures /home/corey/tt-metal-mapper/experiments/placement_throughput/generated/real-mlp-inputs-attempt1 \
  --output /home/corey/tt-metal-mapper/experiments/placement_throughput/results/mlp-regression-qwen7b-8x1-block2-20261208/RUN.json \
  --timing-replays 1 --timing-repeats 3
```

For Qwen2.5-1.5B, run `mlp_fixed_input_replay.py` twice with the same checkpoint
and `dram/stages.pt`, `REGRESSION_GRID=2x4`, `REGRESSION_BUDGET=262144`, and
`REGRESSION_REPO_ROOT` set first to the detached old tree, then to the current
checkout. The exact activation SHA, source root and actual TTNN program config
are emitted in each output JSON.

Current working-tree hashes for the MLP selector and execution modules at the
time of the replay are recorded in the machine-readable result JSON. The
working tree also contains unrelated/in-progress S selector changes; do not
identify the current run solely by the base commit hash.

Both source variants used the same installed runtime checkout at
`/home/abhi/tt-metal`, commit `38cbce4d3b7f3808940100bf47e7360c35adcfda`,
Metalium Python environment `/home/abhi/miniforge3/envs/metalium/bin/python`,
and Wormhole firmware bundle `19.5.0`. The runtime checkout has unrelated
pre-existing dirty experiment files; no runtime source was changed for these
replays.
