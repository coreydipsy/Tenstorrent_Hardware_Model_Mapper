# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single place to change the attention auto-sharding parameters.

cost_models.py and the toy_problem/llama_attention_examples stack tests all import from here, so
every knob lives in one file. Only the mesh shape stays per-test, since that is what each stack
file exists to vary.
"""

import ttnn

DEBUG = True

## Model
HF_MODEL = "meta-llama/Llama-3.1-8B"
DTYPE = ttnn.bfloat8_b  # weights + KV cache

## Workload: one prefill (PREFILL_LEN tokens) then DECODE_STEPS decodes, per layer, per step
N_LAYERS = 32
BATCH = 1
MAX_SEQ_LEN = 32 * 1256  # 32768
STEPS = 100  # timed steps; step 0 is dropped (JIT warmup)
DECODE_STEPS = 4  # decodes per prefill, per layer, per step
PREFILL_LEN = 128  # prompt length used to fill the KV cache before decoding

## Cost model constants
# Measured on the (1, 4) mesh at batch 1. COST_MODEL_DATA.md has the runs and the fits.
BYTES = 2  # bf16 activation

TFLOPS_PREFILL = 5.213e13  # achieved bf16 throughput, prefill (many tokens)
ALPHA = 5.04e-5  # per-all-reduce launch latency, s
BETA = 3.946e10  # all-reduce bandwidth per axis, bytes/s

# Decode compute for one module, per pass:  flops / (split * TFLOPS_DECODE) + n_matmuls * DECODE_OP_S
#
# A weight-streaming term that the split really does divide, plus a fixed cost per matmul that it
# does not. Two constants, the same count as the power law this replaced (TFLOPS_DECODE plus a
# DECODE_SPLIT_EXPONENT of 0.557), and it is what the two anomalies that killed the power law both
# reduce to:
#
#   * The split falloff is not a power law. Splitting twice never pays what splitting once did,
#     because the fixed part doesn't shrink. This form makes the falloff emergent and
#     model-dependent rather than a fitted constant -- implied k(1->2)/k(2->4) come out
#     0.53/0.36 for Llama, 0.55/0.38 for Qwen, 0.37/0.23 for Phi. A single exponent has to
#     average a steep first doubling against a nearly flat second one, and then over-credits every
#     4-way split.
#   * Small models are slower per flop. A fixed per-matmul cost is a larger share of a small
#     layer, so no separate size term is needed. Phi-3.5-mini is 0.52x Llama's per-layer flops and
#     the old form had it 25-40% too fast on every mesh.
#
# Calibrated on Llama-3.1-8B and Qwen2.5-7B only -- 8 points, meshes 1x1/1x2/2x2/1x4, host sampling,
# batch 1, comm subtracted first. Worst residual 16.7% (Llama 1x4, see below), rms 7.6%.
#
# Held out, never fitted: Phi-3.5-mini lands within 7.5% on all four meshes (rms 4.7%) where the
# power law was 43.2% worst / 32.1% rms. That is the whole case for this form -- both have two
# parameters, so it is generalization, not extra flexibility. Adding a falloff table on top of these
# two terms is not identifiable: the least-squares fit drives its overhead to 1.1us and collapses
# back to the power law.
#
# Also held out: gemma-3-27b-it 1x4 comes in 28% fast, where the power law had it within 1%. Do not
# tune this to fix that. Gemma's layer is not the 5-matmul inventory n_matmuls assumes -- it adds q/k
# RMSNorm, and 5 of every 6 layers use sliding-window attention -- and the 0.28 ms/layer gap is about
# 4 unmodeled ops at DECODE_OP_S. Counting a model's real op inventory is the fix; lowering
# TFLOPS_DECODE would buy Gemma back by re-breaking Phi, which is the clean test of the two (its
# layer really is 5 matmuls). Both held-out models are 1 point and 4 points respectively, so treat
# neither as settled.
#
# Subtracting comm before fitting matters: fit against raw per-layer cost and these constants absorb
# the collectives, which _regime then adds again via ALPHA. That bug made predictions 9-20% slow.
# For the same reason these were refitted when the 2D-gather term was added to _regime -- the two
# have to move together or the calibration is against a comm model that no longer ships.
TFLOPS_DECODE = 6.359e11  # asymptotic decode rate, flop/s -- NOT the achieved rate at any real size
DECODE_OP_S = 7.566e-5  # fixed cost per matmul in a decode pass, s; independent of the split

# ALPHA comes from the same runs, not a microbenchmark: AUTO_SHARD_NO_CCL=1 prices every per-layer
# collective out of a decode step, and the delta is ~0.10 ms/layer over 2 all-reduces. That is 2.3x
# cheaper than the 1.156e-4 this held before. Comm is ~8% of a decode step and does not grow from a
# 2-chip to a 4-chip reduce, so the missing hop-count term in cost_models is a small error.

# Stale: these predate the power-law decode term and the ALPHA recalibration, so TFLOPS_DECODE and
# ALPHA here are not comparable to the values above. Re-measure before using them.
# (2, 2)
# TFLOPS_PREFILL = 5.248e13
# TFLOPS_DECODE = 2.000e11
# ALPHA = 1.180e-4
# BETA = 3.894e10
