# Attention output-shard divergence analysis

A first-block hardware capture isolates the initial difference to the raw width-sharded Wo matmul. QKV creation, rotary, paged SDPA, and the Wo input are exact. The Wo matmul is PCC 0.99999684 / NRMSE 0.00259292. The post-matmul conversion and collective retain exactly those metrics, so layout conversion is not adding error.

Saved full-decoder tensors show gradual amplification. At decode position 128, layer-0 hidden is PCC 0.99990940 / NRMSE 0.01348857 and all hidden layers remain within the gate. At position 191, several middle layers cross the gate. At position 255, the worst middle-layer hidden reaches approximately PCC 0.99303 / NRMSE 0.11968 before later residual paths partially reduce the difference.

The identical result for 2, 4, and 8 cores is consistent with a program-level accumulation/rounding difference rather than incorrect shard indexing or grid geometry. The kernel uses the existing FP32-destination compute configuration; the remaining difference comes from the explicit width-sharded matmul program's operation order and BF8 output rounding.

No evidence currently indicates a layout-conversion bug. A kernel fix is required only if width-sharded attention must satisfy the existing strict DRAM-trajectory equivalence gate. Until then, the safe action is to keep these candidates out of automatic selection. Any alternative validation based on CPU-reference accuracy or task quality would be a deliberate methodology change and must not be presented as passing the current gate.
