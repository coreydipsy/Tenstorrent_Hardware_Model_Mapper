# Data-placement failure follow-up

This document records the first implementation pass after the 871-entry
compatibility matrix. The original matrix is preserved as the regression
baseline in `capability-matrix.md`; this file records changes and evidence
without rewriting those results.

## Residual core-sharding and normalization

The reproducible failure was a TTNN resource conflict, not an invalid tensor
shape: the explicit FP32 RMSNorm configuration allocated static circular
buffers that overlapped the L1 buffers required by a core-sharded residual.
The smallest general fix is in `rmsnorm_auto_shard.py`: retry only this exact
TTNN error with the same fidelity, approximation, and packer settings but
with `fp32_dest_acc_en=False`. Other allocator, geometry, and kernel errors
are still raised. The retry is used for local, pre-all-gather, and
post-all-gather norm calls.

Hardware evidence: Llama 3.1 8B, 1x4, residual W2 core-sharding now executes
in eager and trace modes at prompt lengths 128 and 2048, with the requested
residual L1 placement and no eager/trace mismatch. Its DRAM-relative PCC and
NRMSE remain outside the strict comparator gate, so it is an execution pass
with a numerical discrepancy, not an automatically admitted profile.

## MLP core-sharding

The planner previously used a fixed registry of grids and block widths. Shape
enumeration now derives legal rectangular grids and block factors from local
widths, tile divisibility, and the physical worker grid. The runtime keeps the
explicit 1-D program when it works. If TTNN reports the exact static
circular-buffer/L1 overlap, it retries with `program_config=None`, delegating
program selection to TTNN. This does not bypass the envelope or L1-capacity
checks and does not catch unrelated failures.

Hardware result (`debug-mlp-w2-study.0LzO3m`, Llama 3.1 8B, 1x4): the DRAM
baseline and `r_dram__a_dram__m_sharded_4_b2` both passed eager and trace at
prompt lengths 128 and 2048. The MLP candidate was strictly admitted with
requested placement observed, no eager/trace discrepancy, and no
DRAM-relative numerical discrepancy. This converts that particular static-CB
rejection from a matrix failure into a validated execution path; broader MLP
grids and models still require their own checks.

## Attention width-sharding and direct-L1 QKV

Attention uses the same narrow TTNN-native fallback for explicit projection
programs. The fallback covers static CB/L1 conflicts only; it does not change
SDPA, KV-cache residency, or the strict numerical thresholds. Direct-L1 QKV
is a distinct path: its existing successful cases are limited by the actual
QKV tensor envelope and projection geometry. A model is not rejected merely
because its kernel uses a different accumulation order; execution, placement,
eager/trace, and numerical-comparator results remain separate fields.

Current evidence shows direct-L1 QKV fits Llama 3.2 1B and Qwen2.5 7B, while
larger QKV envelopes exceed the measured worker-L1 budget for some models.
Those are capacity/geometry facts to recheck with allocator traces, not a
model-name allowlist or a claim that DRAM is ground truth.

A focused Qwen2.5-7B 1x4 width-sharded attention admission also established
that the current experimental candidate is rejected before device execution:
its estimated attention envelope is 268,544 bytes/core versus the configured
262,144-byte budget. The DRAM baseline passed all four eager/trace checks.
This is a software feasibility-envelope rejection, not evidence of a TTNN
kernel failure or physical allocation failure; a follow-up diagnostic should
measure live allocator headroom before changing the budget.

## Numerical discrepancies and eager/trace mismatches

DRAM is retained as a comparator for regression, not as a correctness oracle.
The matrix records execution, actual placement, eager/trace consistency, and
DRAM-relative PCC/NRMSE independently. A candidate that executes with the
requested layout but differs numerically is therefore an execution pass with
a discrepancy requiring a higher-precision or model-quality comparison.

The existing evidence localizes several attention discrepancies to the
width-sharded Wo matmul and shows exact QKV creation, rotary, SDPA, and input
staging in the diagnostic capture. No trace-only divergence has been observed
for the residual retry. No thresholds are changed in this pass, and no
candidate is promoted solely because it missed a comparator by a small amount.

## TTNN capability audit

TTNN already supports automatic matmul program selection (`program_config=None`)
and selects normalization factories based on input sharding. The implementation
therefore delegates only the resource-conflict case to TTNN rather than
reimplementing core-grid or matmul selection. Shape-driven enumeration remains
the host-side feasibility layer; actual allocation and program construction
remain authoritative for hardware resource constraints.
