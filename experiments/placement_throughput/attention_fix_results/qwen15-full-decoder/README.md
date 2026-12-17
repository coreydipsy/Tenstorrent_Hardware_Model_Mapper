# Qwen2.5-1.5B corrected L1-attention full-decoder validation

Real Wormhole device 0, reference backend, batch 1, 28 layers, 128 decode iterations, prompt length 128, trace enabled, host sampling, and a recorded baseline token trajectory.

Both `dram` and `attention_l1_qkv_dram` passed eager admission and exact trace replay. The corrected candidate matched the baseline exactly for all 255 captured comparisons: every layer's active hidden output, final logits, and every layer's physical K/V page at decode offsets 0, 63, and 127. The harness executed and recorded all 128 decode positions and observed the requested layouts throughout all layers.

Matched TPOT medians over three fresh processes and 127 timed steps were 17.103858 ms/token (58.4663 tokens/s) for DRAM and 17.402937 ms/token (57.4616 tokens/s) for corrected L1 attention. This focused study establishes functional and trace correctness for Qwen2.5-1.5B. It does not calibrate or promote a cost model.

The sibling `.tar.gz` contains manifests, fixtures, run specs, states, results, and logs. It excludes converted-weight caches and correctness tensor snapshots; those remain in the generated study directory on the hardware machine.
