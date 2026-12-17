DECODE THROUGHPUT on Demo Numbers (prefill seq_len =  decode steps = 200)
All on un-optimized path (no gate+up proj)
Stock has different kernels, different memory pattern (DRAM, L1, ...); not the best numerical comparison, more just for sanity
More important is being able to run on any mesh, and then running the
batch_size=1, so users=1

llama 3.1 8b (all with FORCE_HOST_SAMPLING=1, batch_size=1)
- stock (1x4) 28.4 tok/s
- auto_shard (1x1): 25.7 (attn: iNone, mNone, MLP: iNone, mNone)
- auto_shard (1x4): 32.0 tok/s   (attn: i1, mNone, MLP: i1, mNone)
- auto_shard (1x2): 30.5 tok/s (attn: i1, mNone, MLP: i1, mNone)
- auto_shard (2x2): 31.5 tok/s (attn: i0, mNone, MLP: i1, m0)

Qwen 2.5 7b (all with FORCE_HOST_SAMPLING=1, batch_size=1)
- stock (1x4) 28.9 tok/s
- auto_shard (1x1): 26.5 tok/s (attn: iNone, mNone, MLP: iNone, mNone)
- auto_shard (1x4): 39.0 tok/s   (attn: i1, mNone, MLP: i1, mNone)
- auto_shard (1x2): 33.8 tok/s (attn: i1, mNone, MLP: i1, mNone) (count2 descriptor: 28.2 tok/s)
- auto_shard (2x2):  33.3 tok/s (attn: i0, mNone, MLP: i1, m0)

Phi 3.5 Mini Instruct (all with FORCE_HOST_SAMPLING=1, batch_size=1)
- stock (1x4) 48.8 tok/s
- auto_shard (1x1): 39.7 (attn: iNone, mNone, MLP: iNone, mNone)
- auto_shard (1x4): 46.9 tok/s   (attn: i1, mNone, MLP: i1, mNone) (fused gate+up reaches 52 tok/s)
- auto_shard (1x2): 43.5 tok/s (attn: i1, mNone, MLP: i1, mNone)
- auto_shard (2x2): 44.4 tok/s (attn: i0, mNone, MLP: i1, mNone)

Gemma 3 27B  (all with FORCE_HOST_SAMPLING=1, batch_size=1)
- stock (1x4)  tok/s
- auto_shard (1x1): OOM (mapper reports illegal)
- auto_shard (1x4): 11.2 tok/s   (attn: i1, mNone, MLP: i1, mNone)
- auto_shard (1x2): OOM (mapper reports illegal)
- auto_shard (2x2): 10.3 tok/s (attn: i0, m1, MLP: i1, m0) (special placement)


DECODE THROUGHPUT on Demo Numbers (prefill seq_len =  decode steps = 200)
AUTO-DP enabled

Sweep over batch size = {1, 4, 8, 16, 32}

llama 3.1 8b, FORCE_HOST_SAMPLING=1, MESH_DEVICE=AUTO, 200 decode steps, seq_len 1024.
batch_size is the micro batch (what one DP group serves), so global batch = batch_size * dp.

Four configs at each batch. With AUTO_DP=1 the cost model picks 1x1 x dp4; comment the 1x1 out of
PLANS and it picks 1x2 x dp2 instead. Both open the 1x4 line and carve DP groups off it. The 1x4
column is the same demo pinned with FORCE_MESH=1x4, and the 1x1 column is one copy on its own
(AUTO_DP off), which is the yardstick for how well DP scales.

| micro batch | 1x1, dp1 | 1x1 x dp4 (auto pick) | 1x2 x dp2 (auto pick, no 1x1) | 1x4, dp1 |
|---|---|---|---|---|
| 1  | 26.36 t/s, 26.36 t/s/u | 82.21 t/s, 20.55 t/s/u | 56.42 t/s, 28.21 t/s/u | 32.92 t/s, 32.92 t/s/u |
| 4  | 103.67 t/s, 25.92 t/s/u | 321.95 t/s, 20.12 t/s/u | 223.01 t/s, 27.88 t/s/u | 130.23 t/s, 32.56 t/s/u |
| 8  | 204.78 t/s, 25.60 t/s/u | 613.68 t/s, 19.18 t/s/u | 436.66 t/s, 27.29 t/s/u | 261.14 t/s, 32.64 t/s/u |
| 16 | 397.70 t/s, 24.86 t/s/u | 1134.11 t/s, 17.72 t/s/u | 825.55 t/s, 25.80 t/s/u | 510.83 t/s, 31.93 t/s/u |
| 32 | 734.97 t/s, 22.97 t/s/u | 1755.57 t/s, 13.72 t/s/u | 1485.04 t/s, 23.20 t/s/u | 918.96 t/s, 28.72 t/s/u |

Measured throughput order is dp4 > dp2 > 1x4 at every batch, which is the cost model's ranking order
(2038 < 3400 < 5270 ms per micro batch at batch 1, 2x2 last at 6564). It ranks by seconds per micro
batch, so those margins are directly comparable to the measured ratios:

| micro batch | dp4 vs 1x4 predicted | measured | dp2 vs 1x4 predicted | measured |
|---|---|---|---|---|
| 1  | 2.59x | 2.50x | 1.55x | 1.71x |
| 4  | 2.49x | 2.47x | 1.54x | 1.71x |
| 8  | 2.39x | 2.35x | 1.53x | 1.67x |
| 16 | 2.23x | 2.22x | 1.51x | 1.62x |
| 32 | 2.03x | 1.91x | 1.49x | 1.62x |

Against 4x the single-chip column, dp4 realizes 78% at micro batch 1 falling to 60% at 32. That gap is
the contention `mesh_cost` says it does not model: the copies share host, DRAM and the same eth wires,
and host sampling is charged once per copy as if the copies sampled in parallel. It is also why the two
DP configs miss in opposite directions — dp4 comes in under prediction at high batch, while dp2, with
half as many copies competing, comes in over it at every batch.

Per-user latency is what DP spends, and it falls off with the copy count: 32.92 t/s/u on the 1x4,
28.21 at dp2, 20.55 at dp4 (micro batch 1). So at equal *global* batch the 1x4 still wins — global 32
is 918.96 t/s on the 1x4 at batch 32 against 613.68 for dp4 at micro batch 8 — and DP pays off only
when the extra users are demand you actually have.

One 1x2 x dp2 run (micro batch 16) died at device open with `ETH core heartbeat check failed` out of
`utils._cluster_desc`, before any model work; a plain retry passed and that is the number above.

## Same sweep, qwen 2.5 7b

Identical setup. All four configs came from env vars this time -- FORCE_MESH=1x2 with AUTO_DP=1 gives
the same plan the auto pick gives when the 1x1 is commented out (dp2 out of the 1x4, count2
descriptor), confirmed by both routes landing on 62.1 t/s at micro batch 1, so PLANS needs no edit.

| micro batch | 1x1, dp1 | 1x1 x dp4 (auto pick) | 1x2 x dp2 | 1x4, dp1 |
|---|---|---|---|---|
| 1  | 26.46 t/s, 26.46 t/s/u | 80.29 t/s, 20.07 t/s/u | 62.12 t/s, 31.06 t/s/u | 38.69 t/s, 38.69 t/s/u |
| 4  | 105.00 t/s, 26.25 t/s/u | 311.15 t/s, 19.45 t/s/u | 244.70 t/s, 30.59 t/s/u | 154.22 t/s, 38.56 t/s/u |
| 8  | 204.65 t/s, 25.58 t/s/u | 600.34 t/s, 18.76 t/s/u | 467.52 t/s, 29.22 t/s/u | 298.92 t/s, 37.37 t/s/u |
| 16 | 404.33 t/s, 25.27 t/s/u | 1069.24 t/s, 16.71 t/s/u | 876.10 t/s, 27.38 t/s/u | 591.97 t/s, 37.00 t/s/u |
| 32 | 755.40 t/s, 23.61 t/s/u | 1818.24 t/s, 14.20 t/s/u | 1509.30 t/s, 23.58 t/s/u | 1072.14 t/s, 33.50 t/s/u |

Same order as Llama -- dp4 > dp2 > 1x4 > 1x1 at every batch -- and Qwen is faster than Llama in every
config. But the DP margin is smaller, because Qwen's 1x4 is the config that gains most (38.69 vs
Llama's 32.92 at micro batch 1, against 80.29 vs 82.21 for dp4), and the cost model does not see that:

| micro batch | dp4 vs 1x4 predicted | measured | dp2 vs 1x4 predicted | measured | dp4 efficiency |
|---|---|---|---|---|---|
| 1  | 2.76x | 2.08x | 1.66x | 1.61x | 76% |
| 4  | 2.65x | 2.02x | 1.64x | 1.59x | 74% |
| 8  | 2.52x | 2.01x | 1.62x | 1.56x | 73% |
| 16 | 2.33x | 1.81x | 1.59x | 1.48x | 66% |
| 32 | 2.09x | 1.70x | 1.54x | 1.41x | 60% |

Predicting 2.76x and measuring 2.08x is a 33% overshoot, against 4% for Llama at the same point, and
here both DP configs come in *under* prediction rather than straddling it. dp4 efficiency against 4x
the single chip is Llama's, 76% -> 60%, so contention alone does not explain it: what the model misses
is on the 1x4 side, which it underrates for Qwen specifically.

**Qwen on the 1x4 needs its own weight cache.** `determine_device_name` names any 4-device mesh
`N150x4`, so `model_cache/Qwen/Qwen2.5-7B/N150x4` is shared between a 2x2 and a 1x4. Tensors an
earlier 2x2 run cached there replay onto a 1x4 as `TT_FATAL: Coordinate MeshCoordinate([1, 0]) not
found in mesh MeshShape([1, 4])` in the embedding's ShardTensor2dMesh, then segfault -- at every batch,
before any model work. `TT_CACHE_PATH=<scratch>` for the 1x4 runs is the workaround; keying the cache
on mesh shape rather than device count is the fix. Llama missed it only because its 1x4 sweep ran
first and wrote that cache itself.

Repeated segfaults tear down with devices open and wedge the cards (`run_mailbox`, then ARC startup
timeouts on the next run), needing `tt-smi -r 0,1`. Wrap sweep runs in `timeout`: pytest's own
`--timeout` is signal-based and cannot interrupt a hang inside a blocking ttnn call.

## Same sweep, phi 3.5 mini instruct

Every group ran under its own `TT_CACHE_PATH`, so no shape could inherit another's tensors.

| micro batch | 1x1, dp1 | 1x1 x dp4 (auto pick) | 1x2 x dp2 | 1x4, dp1 |
|---|---|---|---|---|
| 1  | 39.68 t/s, 39.68 t/s/u | 136.55 t/s, 34.14 t/s/u | 77.75 t/s, 38.87 t/s/u | 47.02 t/s, 47.02 t/s/u |
| 4  | 153.11 t/s, 38.28 t/s/u | 532.27 t/s, 33.27 t/s/u | 323.11 t/s, 40.39 t/s/u | 187.05 t/s, 46.76 t/s/u |
| 8  | 281.31 t/s, 35.16 t/s/u | 982.78 t/s, 30.71 t/s/u | 617.40 t/s, 38.59 t/s/u | 369.94 t/s, 46.24 t/s/u |
| 16 | 509.06 t/s, 31.82 t/s/u | 1753.33 t/s, 27.40 t/s/u | 1121.21 t/s, 35.04 t/s/u | 709.68 t/s, 44.35 t/s/u |
| 32 | 840.87 t/s, 26.28 t/s/u | 2916.68 t/s, 22.79 t/s/u | 1976.13 t/s, 30.88 t/s/u | 1248.34 t/s, 39.01 t/s/u |

| micro batch | dp4 vs 1x4 predicted | measured | dp2 vs 1x4 predicted | measured | dp4 efficiency |
|---|---|---|---|---|---|
| 1  | 3.34x | 2.90x | 1.76x | 1.65x | 86% |
| 4  | 3.23x | 2.85x | 1.75x | 1.73x | 87% |
| 8  | 3.10x | 2.66x | 1.74x | 1.67x | 87% |
| 16 | 2.89x | 2.47x | 1.72x | 1.58x | 86% |
| 32 | 2.60x | 2.34x | 1.69x | 1.58x | 87% |

Same order again, and Phi is where DP pays best: 2916.68 t/s is the highest number in this file, 1.7x
Llama's dp4 peak on the same four chips. dp4 efficiency is 86-87% and, unlike the other two models,
does *not* decay with batch -- 3.8B weights leave enough DRAM bandwidth per copy that four copies stay
out of each other's way to micro batch 32. Phi also holds the best per-user latency anywhere here,
44-47 t/s/u on the 1x4 through micro batch 16.

## The three models together

| | Llama-3.1-8B | Qwen2.5-7B | Phi-3.5-mini |
|---|---|---|---|
| auto pick, every batch | 1x1 x dp4 | 1x1 x dp4 | 1x1 x dp4 |
| dp4 peak (micro batch 32) | 1755.57 t/s | 1818.24 t/s | 2916.68 t/s |
| dp4 vs 1x4, micro batch 1 | 2.50x | 2.08x | 2.90x |
| dp4 efficiency, 1 -> 32 | 78% -> 60% | 76% -> 60% | 87% -> 87% |
| worst prediction error | 6% | 33% | 15% |

Three findings hold across all three: the auto pick is always 1x1 x dp4, measured order is always
dp4 > dp2 > 1x4 > 1x1, and per-user latency always runs the other way. What differs is how well the
cost model calls the margin -- within 6% on Llama, 15% on Phi, but 33% high on Qwen, where the 1x4 it
underrates is exactly the config Qwen is best at. The efficiency row says contention is not the
explanation: it is model size, and the two 7-8B models degrade the same way while Phi does not degrade
at all.


# Auto-shard results

Boromir (2x N300, 4 chips), batch 1, trace on, seq_len 1024. Stock = `simple_text_demo`,
auto-shard = `simple_text_demo_auto_shard`.

## Headline

| Model (batch=1) | Stock demo 1x4 | Auto-shard |
|---|---|---|
| Llama-3.1-8B | 31 tok/s | 37 tok/s (1x4) |
| Qwen2.5-7B | 28 tok/s | 34 tok/s (1x4) |
| Phi-3.5-mini-instruct * | 50 tok/s | 50 tok/s (1x4) |
| gemma-3-27b-it * | 9 tok/s | 11 tok/s (1x4) |

Qwen's best mesh is 1x4, not the 2x2 an earlier revision of this table quoted. The 2x2 reading came
from a sweep that let the sampling path vary with the mesh; holding it to the host puts every model's
peak on the 1x4. See the mesh sweep below.

\* Gemma's stock number is `models/demos/multimodal/gemma3/demo/text_demo.py`, not the shared demo,
and that demo applies Gemma-only precision overrides (BFP4 FF1/FF3, BF16 wqkv/wo/KV-cache, HIFI4
attention) that the auto-shard demo does not — so part of that gap is precision, not sharding. The
Phi asterisk is carried over from the source table.

## Where the Llama 1x4 number comes from

| variant | tok/s |
|---|---|
| stock | 31.5 |
| auto-shard (no fused gate+up) | 37.5 |
| auto-shard, linear CCL | 36 |
| auto-shard, linear fabric/CCL + `num_links=1` | 36 |
| auto-shard, same + `AUTO_SHARD_STOCK_PARITY=1` | 35.5 |
| auto-shard, neighbor | doesn't work |

## Mesh sweep (full-model tok/s)

Measured before the layer-count sweep, with the Qwen precision branch in `DecodersPrecision.performance`
disabled so Qwen and Llama are comparable.

| model | 1x1 | 1x2 | 2x2 | 1x4 |
|---|---|---|---|---|
| Llama-3.1-8B | — | 20 | 31 | 41 |
| Qwen2.5-7B | 25.89 | 32 | 32.04 | 25 |
| gemma-3-27b-it | — | — | 10.84 | 12.07 |

In that sweep Qwen peaked on 2x2 rather than 1x4. It was not the blocks: per-layer cost differs under
4% between the two models on the same mesh. It was the fixed per-token cost `C`, which is
discontinuous — `model.py` uses on-device sampling only when `vocab_size // num_devices <= 64K`.
Llama crosses *down* to a 32768 TopK at 1x4 and gains 19.4 ms; Qwen lands *on* 65536 at 1x4 and loses
14.6 ms. Doubling the padded TopK width costs ~6.5x (issue #40399).

**Confirmed, and it was entirely the sampling path.** Re-running every mesh with
`FORCE_HOST_SAMPLING=1` so `C` no longer moves with the mesh puts Qwen's peak on the 1x4 at 39.0
tok/s, above its 2x2 at 33.3. Those runs are the `FORCE_HOST_SAMPLING` block at the top of this file
and they supersede this sweep for cross-mesh comparisons.

## Cost decomposition

Two layer counts per config (`FORCE_N_LAYERS`) split each run into a fixed per-token cost `C`
(embedding, final norm, lm_head, sampling) and a per-layer cost `P`: `t = C + n_layers * P`.

| model | mesh | sampling | P (ms/layer) | C (ms) |
|---|---|---|---|---|
| Llama-3.1-8B | 1x1 | on-device | 1.043 | 75.11 |
| Llama-3.1-8B | 1x2 | on-device | 0.815 | 22.84 |
| Llama-3.1-8B | 1x4 | on-device | 0.645 | 3.42 |
| Qwen2.5-7B | 1x1 | host | 1.181 | 5.56 |
| Qwen2.5-7B | 1x2 | host | 0.869 | 6.93 |
| Qwen2.5-7B | 2x2 | host | 0.798 | 8.86 |
| Qwen2.5-7B | 1x4 | on-device | 0.654 | 21.70 |
| gemma-3-27b-it | 1x4 | host | 1.084 | 15.50 |

Gemma 1x4 is the only config measured at three layer counts (4/28/62); the fit holds to under 1%
across a 15x range in layer count, which is also the only bound we have on run-to-run noise.

Comm is `ALPHA = 5.04e-5 s` per all-reduce — about 8% of a decode step, and it does not grow from a
2-chip to a 4-chip reduce.

### Per-layer compute: the power law was replaced

This decomposition was originally fitted as `P = flops/R * split**-k`, `k = 0.557`, `R = 4.070e11`.
The host-sampling sweep at the top of this file refuted it on two counts, and `params.py` now carries
`flops / (split * TFLOPS_DECODE) + n_matmuls * DECODE_OP_S` instead — a weight-streaming term the
split divides plus a fixed cost per matmul that it does not. Same parameter count.

* **The falloff is not a power law.** Comm-subtracted, the first doubling of the split has exponent
  0.49 (Phi) / 0.57 (Llama) / 0.71 (Qwen) and the second only 0.15 / 0.10 / 0.32. One exponent has to
  average a steep first doubling against a nearly flat second, and then over-credits every 4-way
  split. Under the new form the falloff is emergent and per-model rather than fitted.
* **Small models are slower per flop.** Implied single-chip rate is 4.16e11 (Llama) and 4.06e11
  (Qwen) but 3.02e11 for Phi, whose layer is 0.52x their flops. A fixed per-matmul cost is a larger
  share of a small layer, so this needs no separate size term.

Calibrated on Llama and Qwen only (8 points), worst residual 16.7% — the Llama 1x4 point, see below —
rms 7.6%. **Held out:** Phi-3.5-mini lands within 7.5% on all four meshes against 43.2% for the power
law, which is the case for the change, since both forms have two parameters. Gemma-3-27B 1x4 goes the
other way: within 1% under the power law, 28% fast under the new one. Gemma's layer is not the
5-matmul inventory `n_matmuls` assumes — it adds q/k RMSNorm and 5 of every 6 layers use
sliding-window attention — and the gap is about 4 unmodeled ops at `DECODE_OP_S`. Counting real op
inventories is the fix; do not lower `TFLOPS_DECODE` to buy Gemma back, because that re-breaks Phi.

### Llama 1x4 regressed between campaigns

Llama 1x4 measures 0.761 ms/layer under host sampling against the 0.645 in the table above, +18% on a
config that is not 2D and so cannot be blamed on the sampling constants. Qwen 1x4 reproduces its old
slope (0.663 vs 0.654). The ladder in "Where the Llama 1x4 number comes from" bottoms out at 35.5
tok/s under `AUTO_SHARD_STOCK_PARITY=1` and the new run is 32.0, so something beyond the fused
gate+up came out. This is the single worst residual in the current fit; it is a code regression to
find, not a constant to retune.

### Ranking check

`mesh_cost` scored decode-only (`prefill_len=0`, `decode_steps=1`), host sampling, batch 1, each mesh
at its own best placement, against the `FORCE_HOST_SAMPLING` runs at the top of this file.

| model | 1x1 | 1x2 | 2x2 | 1x4 | winner | worst / mean error |
|---|---|---|---|---|---|---|
| Phi-3.5-mini *(held out)* | 40.5 / 39.7 | 42.1 / 43.5 | 42.1 / 44.4 | 47.8 / 46.9 | 1x4, correct | 5.2% / 3.1% |
| Llama-3.1-8B | 25.4 / 25.7 | 30.1 / 30.5 | 30.1 / 31.5 | 36.1 / 32.0 | 1x4, correct | 12.7% / 4.9% |
| Qwen2.5-7B | 27.3 / 26.5 | 32.5 / 33.8 | 32.8 / 33.3 | 39.0 / 39.0 | 1x4, correct | 3.8% / 2.1% |

Predicted / measured tok/s. All three pick the right winning mesh, and every pair the model prices
more than 2% apart is ordered correctly. Llama's 12.7% is the 1x4 regression above.

The 1x2-vs-2x2 pair is the one the model declines to call, and that looks right: it prices them within
0.8% for all three models, while the runs disagree in *sign* — 2x2 faster by 2.0% (Phi) and 3.2%
(Llama), slower by 1.5% (Qwen). With `GATHER_2D` at zero and split-2 placements on both meshes, the
per-layer terms are identical by construction, so a tie is the honest output rather than a fitted
coin-flip. A run at two layer counts on both meshes would settle whether any real difference exists.

## Placement findings

**Divergent attention/MLP placements beat uniform.** Two full 62-layer gemma-3-27b runs on 2x2,
identical except for the MLP placement:

| run | attn | MLP | decode ms/tok | tok/s/u | TTFT ms |
|---|---|---|---|---|---|
| cost-model pick | i0/m1 | i1/m0 | 92.45 | 10.82 | 157.29 |
| stock uniform | i0/m1 | i0/m1 | 94.94 | 10.53 | 168.13 |

2.6% faster to decode and 6.4% faster to first token — while doing strictly *more* collective work,
since unequal placements disqualify the fused-residual fast path.

Caveat on that win: the cost model separates those two placements by 0.076%, so it did not predict a
2.6% difference — mirrored axis assignments are cost-tied because batch-1 decode comm is 99.7–99.9%
`ALPHA`, the payload term being ~0.0002 ms against 0.0504. Which axis carries which reduce is settled
by enumeration order, not by the model. Only the *split count* is genuinely discriminated.

**Splitting both dims costs 8–11% per layer** at the same split count (Gemma `i1/mNone` on 1x4 vs
`i0/m1` on 2x2). Robust in sign, uncertain in size; the uncertainty is the unmeasured 2D gather.
The placement buys DRAM headroom — 6.68 vs 13.36 GiB/chip, the only way 27B fits on a 2x2.

`cost_models._regime` now charges this: a placement splitting both dims pays one extra all-reduce,
for the gather that reassembles a row-matmul output which is sharded over the model axis as well as
reduced over the intermediate one. Two 2D modules at `ALPHA` each is 9.3% of Gemma's 1.084 ms layer,
mid-range of the 8–11% above, and this is the only measurement of the term — neither Llama nor Qwen
was used. It matters because without it a both-dims-split MLP looks worth taking on a 2x2 and
measurably is not: Llama and Qwen both took the split-4 placement there and their 2x2 per-layer costs
still landed within 4% of their own 1x2.

**There is no 2D sampling-gather penalty.** `_SAMPLING_HOST_GATHER_2D_S` held 1.782e-3 on one sample
(Qwen 2x2) — the one configuration where it is confounded with the split-4 MLP credit just described,
so a fitted fixed penalty is exactly what absorbs a compute win that never arrived. At zero, each
model's 2x2 per-layer cost lands within 4% of its own 1x2 (Phi −2.3%, Llama −4.0%, Qwen +2.0%) across
two different 2x2 placement structures, which is the mechanically expected answer: a split-2
placement puts the same weight bytes on every chip either way, and batch-1 decode is weight-load
bound. It also made the ranking wrong rather than imprecise — Phi's 1x2 and 2x2 shard identically, so
that constant was the only thing separating them, and it put the 2x2 last instead of second.

**Topology does not affect P.** Qwen 1x2 vs 2x2 changes only the wiring (axis 1 drops from 6 wires to
2) and P went 0.869 → 0.798, i.e. 8% *faster* on the narrower mesh.

## Reproducing

    FORCE_N_LAYERS=<n>        truncate the decoder stack
    FORCE_HOST_SAMPLING=1     force the host sampling path (both demos)
    AUTO_SHARD_NO_CCL=1       stub out per-layer collectives
    MESH_DEVICE=N300x1x2      1x2
    MESH_DEVICE=N300x2x2      2x2
    (unset)                   1x4, the default line open
    MESH_DEVICE=AUTO          let mesh_selection rank the candidates
    AUTO_DP=1                 credit each candidate with the DP copies it could run
    FORCE_MESH=1x4            pin one candidate, skipping the ranking

Full method, precision-parity history and open gaps: [cost_model/COST_MODEL_DATA.md](cost_model/COST_MODEL_DATA.md).
