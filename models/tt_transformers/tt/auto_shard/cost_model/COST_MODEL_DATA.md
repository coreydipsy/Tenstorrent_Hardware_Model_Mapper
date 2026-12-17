llama 1x4
stock: 31.5
curr auto_shard (no fused gate+up): 37.5
auto_shard w/ linear ccl: 36
auto_shard w/ neighbor: doesn't work
auto_shard w/ linear fabric/ccl + num_links=1: 36 (no change with num_links hardcoded)
auto_shard w/ linear fabric/ccl + num_links=1, AUTO_SHARD_STOCK_PARITY=1: 35.5





# Auto-shard cost model: measured data

All runs on Boromir (2x N300, 4 chips), `simple_text_demo_auto_shard`, batch 1, trace on,
seq_len 1024. Decode times are ms per token.

Placement is `i1/mNone` everywhere **except** the Gemma 2x2 row, which is the first run at a split
model dim (attention `i0/m1`, MLP `i1/m0`). That row also needs the KV-cache striding fix below —
without it the placement generates correct text for a while and then degenerates.

**These numbers are only comparable to each other because the Qwen special case in
`DecodersPrecision.performance` was disabled (`if False and ...`).** Stock, that branch runs Qwen at
BF16 wqkv/wo + HIFI4 attention while Llama runs BFP4 FF1/FF3 + LOFI — so a stock Qwen-vs-Llama
comparison measures precision, not sharding. Re-measure everything if that branch comes back.

## Method

Two layer counts per config (`FORCE_N_LAYERS`) split each into a fixed per-token cost and a
per-layer cost:

    t = C + n_layers * P        P = (t28 - t4) / 24        C = t4 - 4 * P

`C` = embedding, final norm, lm_head, sampling. `P` = one decoder block.

## Decode

| model | mesh | sampling | t @ 4L | t @ 28L | P (ms/layer) | C (ms) |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 1x1 | on-device | 79.28 | 104.32 | 1.043 | **75.11** |
| Llama-3.1-8B | 1x2 | on-device | 26.10 | 45.65 | 0.815 | 22.84 |
| Llama-3.1-8B | 1x4 | on-device | 6.00 | 21.49 | 0.645 | 3.42 |
| Llama-3.1-8B | 1x4 | host (forced) | — | 27.63 @ 32L | (0.645) | 6.99 |
| Qwen2.5-7B | 1x1 | host | 10.28 | 38.62 | 1.181 | 5.56 |
| Qwen2.5-7B | 1x2 | host | 10.40 | 31.25 | 0.869 | 6.93 |
| Qwen2.5-7B | 2x2 | host | 12.05 | 31.21 | 0.798 | 8.86 |
| Qwen2.5-7B | 1x4 | on-device | 24.31 | 40.00 | 0.654 | 21.70 |
| Qwen2.5-7B | 1x4 | host (forced) | 9.72 | 25.32 | 0.650 | 7.12 |
| gemma-3-27b-it | 1x4 | host | 20.03 @ 4L, 45.53 @ 28L | 82.87 @ 62L | **1.084** | **15.50** |
| gemma-3-27b-it | 2x2 | host | — | 92.22 @ 62L | ~1.21 † | — |

The Llama 1x4 host row is one layer count only: `P` is already known for that mesh and does not
depend on the sampling path, so `C = 27.63 - 32*0.645 = 6.99`.

Gemma 1x4 is the only config measured at **three** layer counts (4 / 28 / 62), so its `P` and `C`
come from a regression rather than a difference. Residuals are −0.97% / +0.73% / −0.17%, i.e.
`t = C + n*P` holds to under 1% across a 15x range in layer count. That is also the only bound we
have on run-to-run noise, since nothing here was ever repeated: three independent runs land on a
line to better than 1%, which retroactively makes the 8% and 10% effects below credible as real.

† The Gemma 2x2 row is still one layer count, and unlike the 1x4 its `P` is not known
independently. The ~1.21 assumes the host-2D `C` predicted for Gemma (17.3 ms). That is a weaker
assumption than it looks — see the both-dims finding below, where the additive-vs-scaled question
moves it between 1.17 and 1.21. A second `FORCE_N_LAYERS` run on 2x2 settles it and is now the
single most valuable outstanding run.

Qwen's full model is 28 layers, so its 28L rows are full-model runs. Llama's is 32. Gemma's is 62.

## Full-model reference runs (tok/s)

Measured independently, before the layer-count sweep. Used to check the fit extrapolates.

| model | 1x1 | 1x2 | 2x2 | 1x4 | notes |
|---|---|---|---|---|---|
| Llama-3.1-8B | — | 20 | 31 | 41 | on-device sampling throughout |
| Qwen2.5-7B | — | 27.44 | 26.9 | 23 | **stock** perf branch (BF16/HIFI4) |
| Qwen2.5-7B | 25.89 | 32 | 32.04 | 25 | perf branch disabled — matches the table above |
| Qwen2.5-7B | — | 35 | — | 27 | perf branch disabled + `AUTO_SHARD_NO_CCL=1` |
| gemma-3-27b-it | — | — | 10.84 | 12.07 | host sampling; 62 layers, 27B params. 2x2 is `i0/m1` |

### Stock path (non-auto-shard) baseline

Same models and mesh through `simple_text_demo` — the stock fractured model — rather than
`simple_text_demo_auto_shard`. This is the number auto-sharding has to beat.

| model | mesh | stock | auto-shard | speedup |
|---|---|---|---|---|
| Llama-3.1-8B | 1x4 | 31.5 | 41 | 1.30x |
| Qwen2.5-7B | 1x4 | 16 | 25 | 1.56x |
| gemma-3-27b-it | 1x4 | 8.01 | 12.07 | 1.51x |

The Qwen ratio is the softer of the two Llama/Qwen numbers: the auto-shard 25 is with the perf branch
disabled, and the precision branch state of the stock runs was not recorded. Against the
stock-perf-branch auto-shard number (23) it would be 1.44x. Llama has no such branch, so its 1.30x is
like-for-like.

**The stock rows above predate the CCL-dtype fix and are no longer comparable.** Stock used to put
these collectives on the wire in bf16 while auto-shard used bf8. `tt_all_reduce` takes a `dtype=`, and
`mlp.py`/`attention.py` passed `ccl_dtype` (bf8) into it, but on a 1xN mesh `ccl.py` returns from the
reduce_scatter branch at :191 and the cast that would honor it sits at :195 — the argument was
accepted and discarded. Stock already had the right technique and gated it on TG (`dtype=ccl_dtype if
TG`), so the fix was to drop that gate on the two producing matmuls whose output actually reaches the
wire: `mlp.py` w2 and `attention.py` decode wo. Both now emit `ccl_dtype` unconditionally, matching
auto-shard.

Scope worth remembering. The bug was 1xN-only: at 2x2 neither early return fires, control reaches the
:195 cast, and the wire was already bf8 — so this cannot explain any 2x2 gap. The DistributedNorm
gathers stay bf16, which is parity — auto-shard's residual gathers pass no dtype either. Expect the
effect to be modest: `AUTO_SHARD_NO_CCL=1` removing *all* bf8 comm buys only 8-9%, which bounds what
halving the bytes on two of four collectives can be worth.

**Full precision parity (second pass).** Fixing only the two on-the-wire matmuls left the paths
unequal elsewhere. This pass closed every remaining *dtype* divergence (see the third pass below for
what it still missed):

- *Stock's activation precision used to depend on mesh shape.* The FF1/FF3 and QKV matmuls were
  `bfloat8_b if TG else bf16`. On 1xN their `cluster_axis=1` all-reduce is skipped by the `ccl.py:153`
  guard so they stayed bf16; at 2x2/TG the collective ran and cast them to bf8. Same code, different
  numerics per mesh. All four now emit `ccl_dtype` unconditionally, which both removes that
  inconsistency and matches auto-shard, whose reduce over that axis has always produced bf8.
- *Two `minimal_matmul` calls passed no dtype at all* — stock MLP prefill w2 and the prefill QKV on
  both paths. The op accepts `dtype=`; all now pass `ccl_dtype`.
- *Auto-shard was double-rounding.* Its unfused FF1/FF3 and prefill QKV computed at bf16 and let
  `all_reduce` typecast to bf8, versus stock rounding once at the matmul. Those linears now emit
  `ccl_dtype` directly — identical rounding, one fewer op. The fused `matmul_reduce_scatter` paths
  already rounded once.

Verified equal and left alone: weight dtypes and math fidelity (same `decoders_optimizations`
lookups, same six `OpGroup`s), `lm_head`, the `q_heads` typecast, prefill wo, and the residual adds.

**Third pass — an adversarial audit of the 1x4 case found two more, both since fixed.** Neither was a
`decoders_optimizations` dtype, which is why the first two passes missed them:

- *RMSNorm `fp32_dest_acc_en`, Qwen only.* `decoder.py` turns the fp32 dest accumulator **off** for
  `Qwen2.5-7B`/`Qwen2.5-VL-7B`; `decoder_auto_shard.py`'s `norm()` helper never passed the kwarg, so
  it defaulted **on**. Every `attention_norm`/`ff_norm` in every layer ran at a different math
  fidelity. Auto-shard's `RMSNorm` already accepted the argument; it is now passed. Llama was
  unaffected (its trigger is a Galaxy `(1, 8)` submesh, which is not mirrored).
- *Rope input precision in prefill.* `rotary_embedding_llama` requires bf16. Stock's
  `_hf_rope_prefill` has always cast up to bf16 first, but `_mllama_rope_prefill` — the default path,
  since `use_hf_rope` is False for both Llama and Qwen — did not. That was harmless while prefill QKV
  was bf16, but the second-pass change above made it `ccl_dtype`, so stock began feeding bf8 into an
  op that requires bf16 while auto-shard (which already had the guard) fed bf16. Stock's mllama
  variant now carries the same guard. This also fixes stock on 2x2, where the QKV all-reduce cast it
  to bf8 and fed the rope op bf8 long before any of these changes.

Correction to an earlier claim here: the norms are **not** always different algorithms.
`is_distributed_norm` (`model_config.py:2496`) is False on a 1xN mesh unless `dim > 4096` in prefill,
and 3584 (Qwen) and 4096 (Llama) both fail that test — so on a 1x4 both paths run a plain local
`rms_norm` and only the `fp32_dest_acc_en` above separated them. The two-stage `DistributedNorm`
algorithm only engages on a 2D mesh, so the accumulation-order difference is a 2x2 concern, not 1x4.

Net effect on stock: FF1/FF3 and QKV activations drop bf16 → bf8 on 1xN. That is the parity-achieving
direction, since auto-shard has always been bf8 there, but it does lower stock's accuracy on those
meshes versus before — re-baseline accuracy, not just throughput.

To redo these like-for-like, pin both runs on both axes. Precision needs no work beyond selecting the
same `performance`/`accuracy` id: both demos share `demo/conftest.py` and the same `optimizations`
parametrize, both pass `dtype=ttnn.bfloat8_b`, and the auto-shard modules read every dtype and
fidelity off the same `args.decoders_optimizations`. The Qwen perf branch lives in shared
`model_config.py` (the `if False and base_model_name in [...]` at ~191), so whichever way it is set it
is set for both. Sampling is the axis that actually diverges, since auto-shard forces the host path on
a 2D mesh — `FORCE_HOST_SAMPLING=1` now pins both demos to host, which is the only direction that can
be forced (on-device cannot be turned on where the 64K gate fails).

Gemma's stock run is `models/demos/multimodal/gemma3/demo/text_demo.py` (124.81 ms/token, TTFT
164.69 ms) — a different demo, not `simple_text_demo`, because the shared one cannot build Gemma's
ModelArgs. Read its 1.51x with care: that demo's `performance` preset applies Gemma-only precision
overrides (BFP4 FF1/FF3 with BF16 wqkv/wo/KV-cache, HIFI4 attention) that
`simple_text_demo_auto_shard` does not, so part of the gap is precision rather than sharding.

## Prefill (TTFT, ms)

Harvested from the same logs. Decomposed the same way as decode, but **not validated**.

| model | mesh | sampling | 4L | 28L | P_pf (ms/layer) | C_pf (ms) |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 1x1 | on-device | 86.82 | 141.03 | 2.259 | 77.78 |
| Llama-3.1-8B | 1x2 | on-device | 29.31 | 63.07 | 1.407 | 23.68 |
| Llama-3.1-8B | 1x4 | on-device | 12.90 | 40.23 | 1.139 | 8.34 |
| Qwen2.5-7B | 1x1 | host | 14.89 | 71.34 | 2.352 | 5.48 |
| Qwen2.5-7B | 1x2 | host | 11.72 | — | — | — |
| Qwen2.5-7B | 2x2 | host | 10.66 | 46.77 | 1.505 | 4.64 |
| Qwen2.5-7B | 1x4 | on-device | 29.60 | — | — | — |
| Qwen2.5-7B | 1x4 | host | 9.07 | 37.68 | 1.192 | 4.30 |
| gemma-3-27b-it | 1x4 | host | 18.09 | 57.27, 116.31 @ 62L | 1.696 | 10.74 |
| gemma-3-27b-it | 2x2 | host | — | 157.09 @ 62L | — | — |

Llama 1x4 host at 32L: TTFT 44.36 (batch 1). TTFT ordering across these is not always monotonic in
layer count, so treat it as raw until someone checks what it includes. Gemma's three-point regression
has residuals of −3.1% / +1.7% / −0.3%, noticeably worse than the same fit on decode (under 1%), so
prefill is either less linear in layer count or noisier.

### Prefill's split scaling is nothing like the model's

`cost_models._regime` charges prefill as `flops / split / tflops` — a clean divide, exponent 1, on
the theory that prefill is throughput-bound so a split genuinely divides the work. The table above
says otherwise:

| model | P_pf @ split 1 / 2 / 4 | implied exponent, adjacent pairs |
|---|---|---|
| Llama-3.1-8B | 2.259 / 1.407 / 1.139 | 0.683, 0.305 |
| Qwen2.5-7B | 2.352 / 1.505 / 1.192 | 0.645, 0.336 |

(Qwen's split-2 point is its 2x2 row, which is `i1/mNone` and so splits 2 ways. `P` is a difference
of layer counts, so none of this depends on `C`.)

Two things are wrong. The exponent is 0.3–0.7, not 1, so prefill is credited with far more benefit
from splitting than it gets — and unlike decode, where the exponent held steady across both pairs
(0.356/0.338 and 0.443/0.419), it **halves** between the pairs, so a single power law will not fit it
either. Both models agree closely on the shape, which argues it is real rather than noise.

Prefill also gets more efficient per flop as the model grows — 2.611 / 2.558 / 2.051 ms per Mflop
for Llama / Qwen / Gemma at split 4 — so Gemma extracts 21% more throughput from the same flops.
That is the opposite of decode, where the per-flop rate was flat across all three (6% spread). It is
consistent with larger matmuls reaching better utilization, which is exactly the effect decode was
wrongly suspected of having.

None of this is costed today: `mesh_cost` adds no fixed prefill cost at all, though `C_pf` above is
clearly 4–78 ms and mesh-dependent. Note `C_pf` is *not* interchangeable with the decode `C` — they
agree within 4% on the 1x1 and 1x2 rows and diverge on every 4-chip row.

## Batch 32

One point only. Llama 1x4, host sampling, 32L: 32.36 ms/token, 30.91 tok/s/user, TTFT 16.31.
Everything else here is batch 1.

## Derived constants

Live in `params.py` and `mesh_selection.py`.

### Per-layer: `P = flops/R * split**-k`

`split` = `num_intermediate_shards * num_model_shards`, **not** the chip count (`i1/mNone` on a 2x2
splits 2 ways and replicates twice).

Measured P at splits 1 / 2 / 4:

| model | 1 | 2 | 4 | k per adjacent pair |
|---|---|---|---|---|
| Llama | 1.043 | 0.815 | 0.645 | 0.356, 0.338 |
| Qwen | 1.181 | 0.869 | 0.650 | 0.443, 0.419 |

Joint fit over all six points, comm subtracted first: `k = 0.557`, `R = 4.070e11 flop/s`.
Worst residual 6.8%.

This replaced an Amdahl form (`serial + parallel/split`). On two splits Amdahl fit exactly — two
constants, two points, zero residual — so it looked validated and wasn't. The single-chip point broke
it: refitting Amdahl on each adjacent pair moves its parallel constant 29% (Qwen) / 33% (Llama),
while the power-law exponent moves 5% for both.

Per-model k genuinely differs (0.35 vs 0.43) and nothing in the shapes explains it. A third model
would show whether that is real or fit noise.

### Comm

From the `AUTO_SHARD_NO_CCL=1` runs: 0.0957 ms/layer (1x2), 0.1057 ms/layer (1x4), over 2
all-reduces per layer. So `ALPHA = 5.04e-5 s` per all-reduce — the previous 1.156e-4 was 2.3x too
big. Comm is ~8% of a decode step and does **not** grow from a 2-chip to a 4-chip reduce.

Fit `R` against per-layer cost with this comm subtracted. Fitting against raw P lets the constant
absorb the collectives, which `_regime` then adds again — that bug made predictions uniformly
9-20% slow.

### Fixed per-token: `C`

The two paths key on different things, so they are modeled differently.

**On-device** is set by the padded TopK width; the lm_head matmul is lost next to it.

| padded width | C (ms) | evidence |
|---|---|---|
| 32768 | 3.4 | Llama 1x4 |
| 65536 | 22.0 | Qwen 1x4 (21.70), Llama 1x2 (22.84) |

**Host** has no TopK, so the unsplit lm_head matvec dominates and C scales with its flops:

    C = 0.254 ms + 4.868 ms/Gflop * (2 * dim * vocab)     lm_head + host argmax, every mesh
      + 1.518 ms                                          logits gather, when devices > 1
      + 1.782 ms                                          second gather over axis 0, 2D mesh only

| config | lm_head flops | C observed | C fit | error |
|---|---|---|---|---|
| Qwen 1x1 | 1.090G | 5.56 | 5.56 | +0.0% |
| Qwen 1x2 | 1.090G | 6.93 | 7.08 | +2.1% |
| Qwen 1x4 | 1.090G | 7.12 | 7.08 | −0.6% |
| Qwen 2x2 | 1.090G | 8.86 | 8.86 | +0.0% |
| Llama 1x4 | 1.051G | 6.99 | 6.89 | −1.5% |
| gemma-3-27b 1x4 | 2.819G | 15.50 | 15.50 | −0.0% |

Four constants over six points, worst residual 2.1%. The implied lm_head rate is 2.1e11 flop/s,
about half `TFLOPS_DECODE` — the right order for one unsplit matvec.

This **replaces the earlier claim that host C is fixed overhead, not payload**, which read a flat
7.0 ms off Llama and Qwen. That agreement was a coincidence, not a law: Qwen's smaller `dim` (3584 vs
4096) almost exactly cancels its 19% larger vocab, so the two models' lm_heads are within 4% of each
other in flops. They were never a test of the claim. Gemma has 2.7x the flops and costs 15.5 ms, so
the flat constant was **2.2x low** on it. Vocab alone does not fit either — it misses the two 7-8B
models by −10% and +13% — so `dim` has to be in there, which is what identifies the term as the
lm_head matmul rather than the gather or the argmax.

Two of the four constants rest on one measurement each. `base` is pinned by Qwen 1x1 (the only
single-chip host run, hence the only one with no gather) and `GATHER_2D` by Qwen 2x2. Neither is
validated, only fitted.

## Findings

### Why the two models scale differently across meshes

Not the blocks. Per-layer cost differs under 4% between the models on the same mesh, and Qwen's
scales slightly *better*. The difference is entirely `C`, which is discontinuous: `model.py` runs
sampling on device only when `vocab_size // num_devices <= 64K`, and `model_auto_shard` forces host
on any 2D mesh — so **mesh shape decides which code runs**, not just how fast it runs.

The two models sit on opposite sides of the same cliff:

- **Llama** crosses *down* 65536 → 32768 going 1x2 → 1x4, gaining 19.4 ms. That is 80% of its total
  gain — its celebrated 2.05x scaling was mostly a sampling artifact.
- **Qwen** is locked out of on-device at 1x2 by the 64K gate (76032 > 65536), then lands *on* 65536
  at 1x4, losing 14.6 ms.

Doubling the padded TopK width costs ~6.5x, which is the single-core TopK regression in issue #40399.

### (Withdrawn) The power-law fit does not under-predict a third model by 13%

This section previously reported that Gemma-3-27B, the first model the fit was not trained on, came
in **−13.5%** low, and concluded the fit was biased low with the bias growing in layer size. Two
mechanisms were proposed and neither was ever tested: `R` varying with matmul shape, or `comm`
scaling with the 5376-wide residual stream.

Both are unnecessary. The −13.5% was **entirely an artifact of the borrowed `C = 7.0`**. Measuring
Gemma 1x4 at 4 and 28 layers gives `C = 15.50`, not 7.0, and the miss collapses:

| | flops/layer | P predicted | P observed | error |
|---|---|---|---|---|
| Llama-3.1-8B | 436.2M | 0.601 | 0.645 | −6.8% (in-sample) |
| Qwen2.5-7B | 466.1M | 0.635 | 0.650 | −2.3% (in-sample) |
| gemma-3-27b-it | 825.8M | 1.043 | **1.084** | **−3.8%** |

−3.8% sits between the two in-sample residuals. The fit extrapolates to a model with 1.89x Llama's
per-layer flops with no loss of accuracy at all.

`R` is also not shape-dependent, which was the leading hypothesis. Backing the modeled comm out of
each measured `P` at `split=4` and solving for the implied rate:

| model | P − comm (ms) | implied R |
|---|---|---|
| Llama-3.1-8B | 0.539 | 3.74e11 |
| Qwen2.5-7B | 0.544 | 3.96e11 |
| gemma-3-27b-it | 0.978 | 3.90e11 |

Gemma lands *between* the two models it was supposed to be an outlier from, and the whole spread is
6%. Nothing here motivates a shape term. The `AUTO_SHARD_NO_CCL` run on Gemma that was queued to
separate the two hypotheses is not needed.

The lesson is about method, not about Gemma. The bad number came from importing a constant measured
on other models instead of measuring it, and the importing was justified by a two-model agreement
that turned out to be a coincidence (see `C` above). One extra `FORCE_N_LAYERS` run would have caught
it at any point.

Mesh ranking was right before and is right now: `mesh_selection` put 1x4 ahead of 2x2 for Gemma by
15.5%, measured 11.3%.

### Bug (fixed): KV-cache striding broke every split model dim

Gemma on 2x2 is the first run the cost model ever sent to a split model dim (`i0/m1`), and it
generated ~60 coherent tokens and then degenerated into a repeated token. Qwen2.5-7B pinned to the
same placement fails identically, so it was never Gemma-specific — just the first model whose costs
picked that corner. Every earlier run used `i1/mNone`, where the path is dead.

`attention_auto_shard` sets `num_device_groups = num_model_shards`, then strides the device list by
it to pick "this group's chips" for the prefill cache write. That is a data-parallel operation
applied to a tensor-parallel axis. On a 2x2 at `i0/m1` a head group is a mesh *row*, but striding the
flat device list by 2 takes one chip from each row, so half the mesh finished prefill with an
unfilled cache — hence correct output until decode leaned on the missing entries.

The write did not need subsetting at all: the cache is `ReplicateTensorToMesh` sized for this chip's
head group, and `k_fill` is already split on the head axis and identical along the model axis (the
column matmul's all-reduce replicates on a 2D mesh), so every chip already holds exactly what it must
store. The guard now also requires batch to be genuinely split across groups, which is the real
data-parallel condition and is currently never true. `i1/mNone` and the line meshes are unaffected.

`is_correct` was right to allow `i0/m1` — the rule was sound and the implementation was broken. It
should not be tightened, and 2x2 stays usable for models that need both dims split to fit.

### Splitting both dims costs ~10% per layer at the same split count

Gemma 1x4 (`i1/mNone`) and 2x2 (`i0/m1`) both split the weights 4 ways
(`num_intermediate_shards * num_model_shards`), so `P` should match. It does not.

The 1x4 side is now measured directly: `P = 1.084`. The 2x2 side is still one layer count, so it
inherits whatever host-2D `C` the model predicts for Gemma, and the answer depends on a term that has
exactly one sample behind it:

| assumption for the second gather | C_2D | P (2x2) | vs 1x4 |
|---|---|---|---|
| additive, +1.78 ms (what the code does) | 17.28 | 1.208 | **+11.4%** |
| scales with payload, x1.26 | 19.55 | 1.172 | **+8.1%** |

So the penalty is 8–11%: robust in sign, uncertain in size, and the uncertainty is entirely the
unmeasured 2D gather rather than anything about the placement. The earlier +9.8% came from a `C` that
is now known to be wrong, so the agreement with this range is luck. **A Gemma 2x2 `FORCE_N_LAYERS`
run resolves both at once** — it pins `P` directly and gives the second host-2D sample that
discriminates additive from scaling.

Splitting the model dim is not free. At `i1/mNone` the column matmul's all-reduce is a no-op
(`model_axis` is None) and only the row matmul reduces; at `i0/m1` both matmuls reduce, over
different axes, and on a 2D mesh each all-reduce is a reduce_scatter *plus* an all_gather. So the
placement buys DRAM headroom — the only way 27B fits on a 2x2, 6.68 vs 13.36 GiB/chip — and pays for
it in collectives.

Note this runs opposite to the Qwen 1x2-vs-2x2 comparison below, which found 2x2 8% *faster*. That
pair held the placement fixed and changed only the wiring; this one changes the placement. Both can
be true, and neither is explained yet.

### The divergent MLP placement beats stock uniform `i0/m1` on 2x2

The first like-for-like test of letting attention and MLP pick *different* placements. Two full
62-layer gemma-3-27b runs on 2x2 (`N150x4`), host sampling, batch 1, seq 1024, both through
`simple_text_demo_auto_shard`, differing only in the MLP placement:

| run | attn | MLP | decode ms/tok | tok/s/u | TTFT ms |
|---|---|---|---|---|---|
| cost-model pick | i0/m1 | **i1/m0** | 92.45 | 10.82 | 157.29 |
| stock uniform | i0/m1 | i0/m1 | 94.94 | 10.53 | 168.13 |

The divergent pick is **2.6% faster to decode** (2.49 ms/token) and **6.4% faster to first token**
(10.84 ms). The auto-shard number reproduces the earlier full-model 2x2 point (10.84 tok/s) within
noise, which is the only cross-check available; the uniform row is new.

The result is counterintuitive on collectives. By the decoder's path-selection logic the *uniform*
run qualifies for the within-block residual-fusion fast path — `_fused_residual_axis` returns axis 1
(equal placements, and attn output axis = MLP `reduce_col_over` = MLP output axis = 1), so
`forward` takes the fused branch and drops one of the two per-block residual gathers. The divergent
run has unequal placements, so `_fuse_axis` is None, `fuse_residual` is False, and it pays the full
re-replicating gather after *both* modules. So the faster config is doing strictly *more* collective
work: the MLP's transposed matmul layout (`i1/m0`) saves more than the extra gather plus the lost
fusion together cost.

This is the concrete counterexample to the worry that ranking attention and MLP independently — with
a cost model that prices neither the inter-module residual gather nor the fusion bonus — leaves
performance on the table. Here the greedy per-module choice lands on the right side by 2.6% end to
end, even against the placement that fusion was built to reward. It is one unrepeated pair and
end-to-end only (not decomposed into `P` and `C`), so it shows the sign, not the mechanism split
between the cheaper MLP matmul and the extra collectives. Backing that split out — an
`AUTO_SHARD_NO_CCL` pair over the two placements — would say how much of the 2.6% is the matmul
versus the gather, and is the natural companion to open gap 2.

### Topology does not affect P

Qwen 1x2 vs 2x2 holds model, sampling path and split fixed and changes only the wiring — axis 1 drops
from a 6-wire bundle to 2 wires, a 3x narrower all-reduce. P went 0.869 → 0.798, i.e. 8% *faster* on
the narrower mesh. So comm does not set P and the per-layer term needs no topology term. (The small
gain is most likely `ccl_topology`: a 2D mesh gets Linear, a 1x4 line gets Ring.)

### Bug: single-chip logits padding

`model_config.py`:

    self.pad_logits_to_power_of_2 = self.cluster_shape != [1, 1] and (should_pad...)

On a `[1,1]` mesh the power-of-2 padding is switched off, while `model.py` still splits the vocab by
2 (its own `[1,1]` case). So Llama runs TopK on 128256/2 = 64128 — not a power of two — and hits the
exact regression `should_pad_sampling_logits_to_power_of_2` exists to avoid. **C = 75.11 ms instead
of ~22.** The guard costs ~53 ms/token on the case it special-cases. Qwen escapes only by accident:
76032 fails the 64K gate, so it takes the host path.

`fixed_decode_cost` does not model this — one measurement of one broken case is not a basis for a
term. A `[1,1]` candidate's C is optimistic until the guard is fixed.

### Bug: the 64K gate is a capability check used as a performance check

`model.py:157` enables on-device sampling when the shard *fits*, not when it is *faster*. For a
152064 vocab it is 22 ms against host's 7 ms. This silently degrades large-vocab models on >= 4
devices.

## Reproducing

    FORCE_N_LAYERS=<n>        truncate the decoder stack          model_config.py
    FORCE_HOST_SAMPLING=1     force the host sampling path        model.py (both demos)
    AUTO_SHARD_NO_CCL=1       stub out per-layer collectives      ccl_auto_shard.py
    PAD_MLP_CORES=<n>         ffn padding (stock; Qwen defaults to 16)
    AUTO_SHARD_LOG_CORES=1    log the matmul core grids           ccl_auto_shard.py

    MESH_DEVICE=AUTO          let mesh_selection pick (uses PLANS)
    MESH_DEVICE=N300x1x2      1x2
    MESH_DEVICE=N300x2x2      2x2
    (unset)                   1x4, the default line open

`FORCE_N_LAYERS` and `FORCE_HOST_SAMPLING` are experiment knobs, not upstream features. Both are
inert when unset. `FORCE_HOST_SAMPLING` keeps the output valid; the others produce garbage text and
are only good for timing.

Check `device_name` in the log to confirm what actually ran: `N150` = 1 chip, `N300` = 2,
`N150x4` = 4. A submesh carve that silently fails shows up here first.

## Open gaps

Roughly in priority order.

1. **Gemma 2x2 at a second `FORCE_N_LAYERS`** (1 run). The best run available. It pins the 2x2 `P`
   directly, settling the both-dims penalty at 8% or 11%, *and* gives the second host-2D sample that
   decides whether the 2D gather is additive or scales with the payload. That constant currently
   rests on Qwen 2x2 alone and is applied to every 2D candidate — i.e. to every model big enough to
   need 2x2, which is the case the auto-sharder exists for.
2. **Comm on a 2D mesh at `i0/m1`** (1-2 runs, `AUTO_SHARD_NO_CCL=1`, Qwen fits). `ALPHA` is fitted
   from two points, both 1D, both `i1/mNone`, both one model. There is no comm measurement anywhere
   on a 2D mesh or on a split model dim — precisely where both matmuls reduce and each all-reduce
   becomes reduce_scatter + all_gather. That mechanism is the whole proposed explanation for the
   both-dims penalty and has never been measured.
3. **Repeat any one config three times** (3 runs). Still nothing here has been repeated. Gemma's
   three-point decode regression is an indirect bound — its residuals stay under 1%, which is the
   only reason the 8-11% effects above are believable — but that mixes noise with nonlinearity and
   covers one config. The cheapest run on this list.
4. **Llama on one chip with the padding bug fixed** (2 runs). Force `pad_logits_to_power_of_2` on for
   `[1,1]`; C should fall 75.11 → ~22. Worth doing before the single-chip row is read as evidence
   that one chip is hopeless for an 8B — most of that 104 ms is a fixable sampling path. Note
   `fixed_decode_cost` predicts 22.0 for this case *today*, so a `[1,1]` candidate is being ranked
   53 ms/token too cheap until either the guard or the model is fixed.
5. **Mistral-7B, full split sweep** (6 runs). Does triple duty: a third `k` (settling whether
   0.35 vs 0.43 is per-model or fit noise), a third flops/layer point at the *low* end — Gemma only
   extended upward, and it fits well, but the fit has still never been tested below Llama — and the
   **8192/16384 on-device widths**. That last matters most: the on-device table has two entries
   across a 6.5x cliff, and anything else falls back to the nearer one with a warning. Mistral fits
   at split 1, unlike Gemma.
6. **Batch > 1.** `tt_sampling` rounds `max_batch_size` up to 32, so on-device cost should be flat to
   batch 32 while host grows — the two branches converge as batch rises and may swap order. One
   on-device batch-32 run against the existing host point tests whether the ranking survives batch.
7. **Prefill.** Now decomposed (above) and the model is clearly wrong: the split exponent is 0.3-0.7
   against the modeled 1.0, and not even constant. Needs a form, not just a fit. A second prompt
   length would also test the linear-in-tokens assumption, which every point so far shares.

Retired: the `AUTO_SHARD_NO_CCL` run on Gemma 1x4, queued to explain a −13.5% out-of-sample miss that
turned out to be a bad `C` rather than a real effect.
