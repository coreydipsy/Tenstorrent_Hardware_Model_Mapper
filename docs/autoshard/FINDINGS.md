# Consolidated Research Findings & Limitations

This document summarizes the empirical findings, negative results, and open limitations of the AutoShard intra-chip and joint placement research.

---

## 1. Major Quantitative Findings

1. **First-principles unfitted analytical selection achieves sub-1% regret (`0.58%` mean):**
   Across all 5 single-chip models (`Llama-3.2-1B`, `Qwen2.5-1.5B`, `Phi-3.5-mini-instruct`, `Llama-3.1-8B`, `Qwen2.5-7B`) at both `P=128` and `P=2048` (`27/27` policies measured per workload, `270` total):
   - Mean regret vs. fastest numerically admitted policy: **`0.58%`** (`0.61%` vs. fastest raw; max **`2.66%`** on `Qwen2.5-1.5B P=128`).
   - Mean decode latency reduction vs. `DDD`: **`2.61%`** (whereas `Always-DDD` incurs `3.32%` regret).
   - Mean Spearman rank correlation: **`0.617`**.
   - Simple fixed-policy comparison: `Always-III` achieves `0.61%` mean regret, and `Always-IDI` achieves `0.27%` mean regret on `1x1` (though `Always-IDI` cannot adapt when `S` wins under model-axis sharding).
2. **Consistent speedup over all-DRAM (`DDD`) across six models (`3.2%` mean):**
   Comparing same-mesh `DDD` against the analytically selected local placement across `Llama-3.2-1B` (`1x1`, `-4.38%`), `Qwen2.5-1.5B` (`1x1`, `-3.14%`), `Phi-3.5-mini` (`1x4`, `-3.12%`), `Qwen2.5-7B` (`1x4`, `-2.91%`), `Llama-3.1-8B` (`1x4`, `-3.30%`), and `Gemma-3-27B` (`1x4`, `-2.14%`) yields a **3.17% (`3.2%`)** mean decode latency reduction.
3. **Joint optimization improves 24 of 27 feasible inter-chip plans for `Llama-3.1-8B`:**
   Across `1x1`, `1x2`, `1x4`, and `2x2` meshes (`P=128, G=128`), the analytically selected local placement beats `DDD` on **24/27** configurations (up to **`-8.24%`** on `1x2 [1,null]/[1,null]` `IDI`, `34.22 -> 31.40 ms/token`), with 3 near-ties (`-0.21%`, `-0.58%`, `-1.02%`). Sequential and Joint AutoShard select the same global winner (`1x4 [1,null]/[1,null] IDI`, `28.090 ms/token`, `-3.30%` vs. `DDD`).
4. **Inter-chip weight sharding reverses the preferred intra-chip `I` vs. `S` policy (`1x4` crossover):**
   - Under **intermediate-axis** MLP sharding (`[1,null]`, local hidden width `3584`), width-sharded `S` uses a `4x4` grid (`16` cores) and pays `+0.45 ms/tok` `S`-NoC (`row_all_reduce`) + `+0.38 ms/tok` extra dispatch (`16,256` ops), making `IDS` **slower** than `IDI` (`29.78` vs. `28.09 ms/token`).
   - Under **model-axis** MLP sharding (`[null,1]`, local hidden width `14336`), `S` expands to a `4x8` grid (`32` cores) and achieves **`-1.28 ms/tok`** `S`-NoC savings (`column_all_reduce`), outweighing `+0.58 ms/tok` extra dispatch (`24,384` ops) so `IDS` **beats** `IDI` (`34.63` vs. `35.26 ms/token`, `-4.63%` vs. `DDD 36.31 ms/token`).

---

## 2. Negative Results, Failures & Abandoned Approaches

- **Why `S` rarely wins at `batch=1` (`1x1`):** At `B=1`, `S` (width-sharded L1) incurs extra shard/reshard dispatch ops (`3.0 µs/op`) and matmul all-reduce NoC traffic while per-layer activation tensors are small (`[1, 32, hidden]`). Consequently, `III` or `IDI` beats `S` on most `1x1` workloads unless the local intermediate dimension is very wide (e.g., `14336` under `1x4` model-axis sharding).
- **Numerical correctness failures on `S` configurations:** Several `S` attention and MLP policies failed strict `PCC >= 0.999` / `NRMSE <= 0.05` admission on `1x1` (e.g., `15/27` policies on `Qwen2.5-1.5B` and `Qwen2.5-7B`; `9/27` on `Llama-3.1-8B`, including `IIS` which was `0.2%` faster raw than `SII` on `Llama-3.1-8B P=128`). These failures are preserved in the evaluation tables rather than silently dropped.
- **Abandoned measurement-fitted local models (`v1`/`v2`/`v3`):** Earlier regression-fitted local cost models required per-model/per-hardware-revision calibration and suffered from overfitting when transferred across shapes. They were superseded by the unfitted first-principles analytical model in `local_analytical.py`.
- **Sequential vs. Joint tie on `Llama-3.1-8B`:** Because `1x4 [1,null]/[1,null]` already has a `>2 ms/token` inter-chip advantage over runner-up weight splits, local placement deltas (`~0.4–1.0 ms/token`) do not reorder the top inter-chip plan on `Llama-3.1-8B`. Joint optimization is still necessary in general when inter-chip plans are near-tied or when `S` crossover shifts per-plan latency.

---

## 3. Remaining Model Weaknesses & Future Directions

1. **Absolute latency underprediction on model-axis `1x4`:** The analytical model underpredicts absolute `1x4` model-axis TPOT by `6–7 ms/token` (`~29 ms` predicted vs. `~35 ms` measured), even though it correctly predicts the relative `IDS < IDI < DDD` ordering. Improving collective/all-reduce overlap modeling for `model_axis` splits is a clear next step.
2. **Batch-size (`B > 1`) & Data-Parallel (`DP > 1`) local placement:** Larger batches amortize dispatch overhead and increase activation-to-weight traffic, making `S` much more attractive; extending and validating `local_analytical.py` and `act_layout.py` beyond `B=1, DP=1` across all models is the highest-impact future direction.
3. **Full numerical validation of remaining multi-mesh pairs:** In the `Llama-3.1-8B` 27-config joint matrix, 4 key pairs (`1x1 III`, `1x2 IDI`, `1x4 IDI`, `1x4 IDS`) passed strict `PCC/NRMSE/trace` validation; the other 23 pairs remain timing-only.
