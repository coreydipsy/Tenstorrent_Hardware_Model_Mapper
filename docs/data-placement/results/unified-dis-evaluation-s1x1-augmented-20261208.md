# Unified Analytical D/I/S Cost Model — Frozen Evaluation & Joint Comparison

- Frozen `data-placement` commit: `1d3c8a8de73c48a875421c26e98af1da4a6525d6`
- `local_analytical.py` SHA-256: `80841836769dad22d186df471873f4e3d9f9bf29dfe4c238bc91198e946af0f6`
- **Unified (Unfitted) HW Constants**: `BW_DRAM_act=190.0 GB/s` (`tech_reports/LLMs/llms.md` §4.6.1), `BW_L1_NOC=512.0 GB/s` (`ttnn/core/operation.cpp` WH bisection), `tau_disp=3.00 us` ([0, 6] us traced op-to-op midpoint from `llms.md` §4.5.5); ZERO fitting to decoder timings.
- **Calibrated D/I Comparison Baseline**: `BW_DRAM_act=122.4 GB/s`, `BW_L1_NOC=1000.0 GB/s`, `tau_disp=2.62 us`.

## 1. Fixed-Mesh Replay Across 15 D/I Studies (Legacy vs Unified Unfitted vs Calibrated D/I)

| Split | Strategy | Exact Winners | Within Noise | Spearman | Delta MAE (ms) | Mean Regret | Imp vs Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| Calibration (7) | `Always-DDD` | - | - | - | - | 2.74% | 0.00% |
| Calibration (7) | `Always-IDI` | - | - | - | - | 0.29% | - |
| Calibration (7) | Previous Selector (`legacy`) | 0/7 | 4/7 | +0.116 | 0.306 | 2.74% | +0.00% |
| Calibration (7) | **Unified (`unfitted`)** | 3/7 | 7/7 | +0.769 | 0.191 | 0.45% | +2.21% |
| Calibration (7) | Calibrated D/I Baseline | 3/7 | 7/7 | +0.798 | 0.117 | 0.45% | +2.21% |
| Held-Out Complete (7) | `Always-DDD` | - | - | - | - | 2.82% | 0.00% |
| Held-Out Complete (7) | `Always-IDI` | - | - | - | - | 0.65% | - |
| Held-Out Complete (7) | Previous Selector (`legacy`) | 0/7 | 3/7 | +0.020 | 0.763 | 2.82% | +0.00% |
| Held-Out Complete (7) | **Unified (`unfitted`)** | 3/7 | 7/7 | +0.688 | 0.376 | 0.20% | +2.55% |
| Held-Out Complete (7) | Calibrated D/I Baseline | 5/7 | 7/7 | +0.762 | 0.249 | 0.07% | +2.68% |
| Held-Out w/ `llama31-1x4` (8) | `Always-DDD` | - | - | - | - | 2.82% | 0.00% |
| Held-Out w/ `llama31-1x4` (8) | `Always-IDI` | - | - | - | - | 0.61% | - |
| Held-Out w/ `llama31-1x4` (8) | Previous Selector (`legacy`) | 0/8 | 4/8 | +0.110 | 0.714 | 2.75% | +0.00% |
| Held-Out w/ `llama31-1x4` (8) | **Unified (`unfitted`)** | 3/8 | 8/8 | +0.698 | 0.367 | 0.21% | +2.47% |
| Held-Out w/ `llama31-1x4` (8) | Calibrated D/I Baseline | 5/8 | 8/8 | +0.756 | 0.252 | 0.09% | +2.59% |
| All D/I Studies (15) | `Always-DDD` | - | - | - | - | 2.78% | 0.00% |
| All D/I Studies (15) | `Always-IDI` | - | - | - | - | 0.46% | - |
| All D/I Studies (15) | Previous Selector (`legacy`) | 0/15 | 8/15 | +0.113 | 0.523 | 2.74% | +0.00% |
| All D/I Studies (15) | **Unified (`unfitted`)** | 6/15 | 15/15 | +0.731 | 0.285 | 0.32% | +2.35% |
| All D/I Studies (15) | Calibrated D/I Baseline | 8/15 | 15/15 | +0.776 | 0.189 | 0.26% | +2.41% |

### Per-Study Winner, Regret, Spearman, and Latency Improvement

| Study | Split | N | Legacy Pick | Unified Pick | Calib Pick | Meas Winner | Regret (`Leg / Unf / Cal / DDD / IDI`) | Spearman (`Leg / Unf / Cal`) | Imp vs Ref (`Unf / Oracle`) |
|---|---|---:|---|---|---|---|---|---|---|
| `qwen15-1x1` | calibration | 8 | `DDD` | `III` | `III` | `IDI` | 2.66% / **0.68%** / 0.68% / 2.66% / 0.00% | +0.401 / +0.857 / +0.833 | +1.93% / +2.59% |
| `qwen15-1x2` | calibration | 4 | `DDD` | `IDI` | `IDI` | `IDI` | 3.35% / **0.00%** / 0.00% / 3.35% / 0.00% | -0.632 / +0.800 / +1.000 | +3.24% / +3.24% |
| `qwen15-1x4` | calibration | 7 | `DDD` | `IDI` | `IDI` | `IDI` | 1.91% / **0.00%** / 0.00% / 1.91% / 0.00% | +0.694 / +0.893 / +0.679 | +1.88% / +1.88% |
| `llama32-1x1` | calibration | 8 | `DDD` | `III` | `III` | `IDI` | 4.11% / **0.88%** / 0.88% / 4.11% / 0.00% | +0.100 / +0.762 / +0.857 | +3.10% / +3.94% |
| `llama32-1x4` | calibration | 8 | `DDD` | `IDI` | `IDI` | `III` | 0.26% / **0.85%** / 0.85% / 0.26% / 0.85% | +0.300 / +0.357 / +0.333 | +-0.60% / +0.26% |
| `phi35-1x1` | calibration | 8 | `DDD` | `III` | `III` | `III` | 2.88% / **0.00%** / 0.00% / 2.88% / 0.44% | +0.050 / +0.929 / +1.000 | +2.80% / +2.80% |
| `phi35-1x4` | calibration | 8 | `DDD` | `IDI` | `IDI` | `III` | 4.00% / **0.75%** / 0.75% / 4.00% / 0.75% | -0.100 / +0.786 / +0.881 | +3.12% / +3.84% |
| `qwen15-2x2` | heldout | 8 | `DDD` | `III` | `III` | `IDI` | 2.75% / **0.35%** / 0.35% / 2.75% / 0.00% | +0.250 / +0.595 / +0.786 | +2.34% / +2.68% |
| `llama31-1x1` | heldout | 8 | `DDD` | `III` | `III` | `IDI` | 2.74% / **0.11%** / 0.11% / 2.74% / 0.00% | +0.200 / +0.905 / +0.952 | +2.56% / +2.66% |
| `qwen7-1x1` | heldout | 8 | `DDD` | `III` | `III` | `III` | 3.52% / **0.00%** / 0.00% / 3.52% / 0.60% | -0.200 / +0.905 / +0.929 | +3.40% / +3.40% |
| `qwen7-1x4` | heldout | 8 | `DDD` | `IDI` | `IDI` | `IDI` | 2.99% / **0.00%** / 0.00% / 2.99% / 0.00% | +0.126 / +0.575 / +0.623 | +2.91% / +2.91% |
| `qwen7-2x2` | heldout | 8 | `DDD` | `III` | `III` | `III` | 2.41% / **0.00%** / 0.00% / 2.41% / 3.02% | -0.100 / +0.381 / +0.357 | +2.35% / +2.35% |
| `gemma3-1x4` | heldout | 8 | `DDD` | `IDI` | `III` | `III` | 2.45% / **0.26%** / 0.00% / 2.45% / 0.26% | -0.100 / +0.810 / +0.833 | +2.14% / +2.40% |
| `gemma3-2x2` | heldout | 8 | `DDD` | `IDI` | `III` | `III` | 2.88% / **0.69%** / 0.00% / 2.88% / 0.69% | -0.036 / +0.643 / +0.857 | +2.13% / +2.80% |
| `llama31-1x4` | heldout_partial | 6 | `IDD` | `IDI` | `IDI` | `III` | 2.26% / **0.29%** / 0.29% / N/A / 0.29% | +0.741 / +0.771 / +0.714 | +1.93% / +2.21% |

## 2. Strict-Eligible `1x1` D/I + Residual-S Joint Check (All 5 Paper Models)

Uses exact strict-numerical-pass and selector-grid-matched observations (MLP-S and Attention-S remain excluded from eligible ranking per numerical gate separation):

| Model | N Eligible | Legacy Pick | Unified Pick | Calib Pick | Meas Winner | Regret (`Leg / Unf / Cal`) | Spearman (`Leg / Unf / Cal`) | Imp vs DDD (`Leg / Unf / Oracle`) |
|---|---:|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 8 | `DDD` | `III` | `III` | `IDI` | 2.66% / **0.68%** / 0.68% | +0.401 / +0.857 / +0.833 | +0.00% / +1.93% / +2.59% |
| Llama-3.2-1B | 12 | `DDD` | `III` | `III` | `IDI` | 4.11% / **0.88%** / 0.88% | +0.203 / +0.510 / +0.713 | +0.00% / +3.10% / +3.94% |
| Phi-3.5-mini-instruct | 8 | `DDD` | `III` | `III` | `III` | 2.88% / **0.00%** / 0.00% | +0.050 / +0.929 / +1.000 | +0.00% / +2.80% / +2.80% |
| Llama-3.1-8B | 12 | `DDD` | `III` | `III` | `IDI` | 2.74% / **0.11%** / 0.11% | +0.078 / +0.818 / +0.916 | +0.00% / +2.56% / +2.66% |
| Qwen2.5-7B | 8 | `DDD` | `III` | `III` | `III` | 3.52% / **0.00%** / 0.00% | -0.200 / +0.905 / +0.929 | +0.00% / +3.40% / +3.40% |

**5-Model Mean (`1x1` D/I + strict Residual-S)**: Legacy mean regret **3.18%** (Spearman +0.106), Unified unfitted mean regret **0.33%** (Spearman **+0.804**, mean improvement **+2.76%**), Calibrated D/I mean regret **0.33%** (Spearman +0.878).

## 3. Sensitivity Analysis for Unfitted Parameters (15 D/I Studies)

### Dispatch Latency Overhead (`BW_DRAM_act = 190 GB/s`, `BW_L1_NOC = 512 GB/s` fixed)

| `dispatch_seconds` (us) | Exact Winners | Mean Spearman | Mean Delta MAE (ms) | Mean Regret (%) |
|---:|---:|---:|---:|---:|
| 0.0 | 6/15 | +0.716 | 0.235 | 0.33% |
| 1.0 | 7/15 | +0.754 | 0.247 | 0.28% |
| 3.0 | 6/15 | +0.731 | 0.285 | 0.32% |
| 6.0 | 6/15 | +0.645 | 0.353 | 0.32% |

### L1/NoC Bandwidth (`BW_DRAM_act = 190 GB/s`, `dispatch_seconds = 3.0 us` fixed)

| `l1_noc_bytes_per_second` (GB/s) | Exact Winners | Mean Spearman | Mean Delta MAE (ms) | Mean Regret (%) |
|---:|---:|---:|---:|---:|
| 190 | 2/15 | +0.354 | 0.485 | 1.30% |
| 512 | 6/15 | +0.731 | 0.285 | 0.32% |
| 1000 | 7/15 | +0.753 | 0.231 | 0.28% |

## 4. Complete Multi-Mesh Joint Selection (Original vs Sequential vs Joint vs Oracle)

Across each model's hardware-measured `(mesh, attention_placement, mlp_placement, local_policy)` plans (`batch=1, dp=1` via `joint_selection.rank_complete_plans`):

| Model | Strategy | Selected Plan `(mesh, attn, mlp, local)` | Meas TPOT (ms) | Regret vs Oracle | Speedup vs Original |
|---|---|---|---:|---:|---:|
| Qwen2.5-1.5B | Original AutoShard (DRAM) | `1x1`, `(None, None)` / `(None, None)`, `DDD` | 17.345 | 11.62% | +0.00% |
| Qwen2.5-1.5B | Sequential (Original mesh -> Unified local) | `1x1`, `(None, None)` / `(None, None)`, `III` | 17.010 | 9.46% | +1.93% |
| Qwen2.5-1.5B | Joint (Previous / Legacy selector) | `1x1`, `(None, None)` / `(None, None)`, `DDD` | 17.345 | 11.62% | +0.00% |
| Qwen2.5-1.5B | Joint (Calibrated D/I baseline) | `1x1`, `(None, None)` / `(None, None)`, `III` | 17.010 | 9.46% | +1.93% |
| Qwen2.5-1.5B | Joint (Unified unfitted model) | `1x1`, `(None, None)` / `(None, None)`, `III` | 17.010 | 9.46% | +1.93% |
| Qwen2.5-1.5B | Measured Oracle | `1x2`, `(1, None)` / `(1, None)`, `IDI` | 15.540 | 0.00% | +10.41% |
| Qwen2.5-7B | Original AutoShard (DRAM) | `1x4`, `(1, None)` / `(1, None)`, `DDD` | 24.430 | 2.99% | +0.00% |
| Qwen2.5-7B | Sequential (Original mesh -> Unified local) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 23.720 | 0.00% | +2.91% |
| Qwen2.5-7B | Joint (Previous / Legacy selector) | `1x4`, `(1, None)` / `(1, None)`, `DDD` | 24.430 | 2.99% | +0.00% |
| Qwen2.5-7B | Joint (Calibrated D/I baseline) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 23.720 | 0.00% | +2.91% |
| Qwen2.5-7B | Joint (Unified unfitted model) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 23.720 | 0.00% | +2.91% |
| Qwen2.5-7B | Measured Oracle | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 23.720 | 0.00% | +2.91% |
| Llama-3.2-1B | Original AutoShard (DRAM) | `1x1`, `(None, None)` / `(None, None)`, `DDD` | 13.060 | 11.43% | +0.00% |
| Llama-3.2-1B | Sequential (Original mesh -> Unified local) | `1x1`, `(None, None)` / `(None, None)`, `III` | 12.655 | 7.98% | +3.10% |
| Llama-3.2-1B | Joint (Previous / Legacy selector) | `1x1`, `(None, None)` / `(None, None)`, `DDD` | 13.060 | 11.43% | +0.00% |
| Llama-3.2-1B | Joint (Calibrated D/I baseline) | `1x1`, `(None, None)` / `(None, None)`, `III` | 12.655 | 7.98% | +3.10% |
| Llama-3.2-1B | Joint (Unified unfitted model) | `1x1`, `(None, None)` / `(None, None)`, `III` | 12.655 | 7.98% | +3.10% |
| Llama-3.2-1B | Measured Oracle | `1x4`, `(1, None)` / `(1, None)`, `III` | 11.720 | 0.00% | +10.26% |
| Phi-3.5-mini-instruct | Original AutoShard (DRAM) | `1x4`, `(1, None)` / `(1, None)`, `DDD` | 20.810 | 4.00% | +0.00% |
| Phi-3.5-mini-instruct | Sequential (Original mesh -> Unified local) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 20.160 | 0.75% | +3.12% |
| Phi-3.5-mini-instruct | Joint (Previous / Legacy selector) | `1x4`, `(1, None)` / `(1, None)`, `DDD` | 20.810 | 4.00% | +0.00% |
| Phi-3.5-mini-instruct | Joint (Calibrated D/I baseline) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 20.160 | 0.75% | +3.12% |
| Phi-3.5-mini-instruct | Joint (Unified unfitted model) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 20.160 | 0.75% | +3.12% |
| Phi-3.5-mini-instruct | Measured Oracle | `1x4`, `(1, None)` / `(1, None)`, `III` | 20.010 | 0.00% | +3.84% |
| Llama-3.1-8B | Original AutoShard (DRAM) | `1x1`, `(None, None)` / `(None, None)`, `DDD` | 43.155 | 54.96% | +0.00% |
| Llama-3.1-8B | Sequential (Original mesh -> Unified local) | `1x1`, `(None, None)` / `(None, None)`, `III` | 42.050 | 50.99% | +2.56% |
| Llama-3.1-8B | Joint (Previous / Legacy selector) | `1x4`, `(1, None)` / `(1, None)`, `IDD` | 28.480 | 2.26% | +34.01% |
| Llama-3.1-8B | Joint (Calibrated D/I baseline) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 27.930 | 0.29% | +35.28% |
| Llama-3.1-8B | Joint (Unified unfitted model) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 27.930 | 0.29% | +35.28% |
| Llama-3.1-8B | Measured Oracle | `1x4`, `(1, None)` / `(1, None)`, `III` | 27.850 | 0.00% | +35.47% |
| Gemma-3-27B | Original AutoShard (DRAM) | `1x4`, `(1, None)` / `(1, None)`, `DDD` | 85.570 | 2.45% | +0.00% |
| Gemma-3-27B | Sequential (Original mesh -> Unified local) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 83.740 | 0.26% | +2.14% |
| Gemma-3-27B | Joint (Previous / Legacy selector) | `1x4`, `(1, None)` / `(1, None)`, `DDD` | 85.570 | 2.45% | +0.00% |
| Gemma-3-27B | Joint (Calibrated D/I baseline) | `1x4`, `(1, None)` / `(1, None)`, `III` | 83.520 | 0.00% | +2.40% |
| Gemma-3-27B | Joint (Unified unfitted model) | `1x4`, `(1, None)` / `(1, None)`, `IDI` | 83.740 | 0.26% | +2.14% |
| Gemma-3-27B | Measured Oracle | `1x4`, `(1, None)` / `(1, None)`, `III` | 83.520 | 0.00% | +2.40% |

### Aggregate Multi-Mesh Summary (6 Models)

| Strategy | Mean Global Regret vs Oracle | Mean Speedup vs Original AutoShard |
|---|---:|---:|
| Original AutoShard (DRAM) | 14.57% | +0.00% |
| Sequential (Original mesh -> Unified local) | 11.57% | +2.63% |
| Joint (Previous / Legacy selector) | 5.79% | +5.67% |
| Joint (Calibrated D/I baseline) | 3.08% | +8.12% |
| Joint (Unified unfitted model) | 3.12% | +8.08% |
| Measured Oracle | 0.00% | +10.88% |

### Measurement Coverage and Scope

The measured oracle is the fastest plan in the measured subset, not an exhaustive global optimum. The archived replay contains no multi-mesh S timing rows. These timing archives are not fully joined to per-plan numerical admission; numerical status remains a separate validation requirement. The augmented result adds 68 current, source-matched S measurements only for 1x1 plans with no attention/MLP weight split; other measured mesh cells remain D/I-only.

| Model | Measured complete plans | Predicted complete plans | Mesh/weight cells | 1x1 current S policies | Local policies measured |
|---|---:|---:|---:|---:|---|
| Qwen2.5-1.5B | 46 | 666 | 4 | 19 | r_auto__a_auto__m_auto, r_auto__a_auto__m_dram, r_auto__a_auto__m_l1, r_auto__a_dram__m_auto, r_auto__a_dram__m_dram, r_auto__a_dram__m_l1, r_auto__a_l1__m_auto, r_auto__a_l1__m_dram, r_auto__a_l1__m_l1, r_dram__a_auto__m_auto, r_dram__a_auto__m_dram, r_dram__a_auto__m_l1, r_dram__a_dram__m_auto, r_dram__a_dram__m_dram, r_dram__a_dram__m_l1, r_dram__a_l1__m_auto, r_dram__a_l1__m_dram, r_dram__a_l1__m_l1, r_l1__a_auto__m_auto, r_l1__a_auto__m_dram, r_l1__a_auto__m_l1, r_l1__a_dram__m_auto, r_l1__a_dram__m_dram, r_l1__a_dram__m_l1, r_l1__a_l1__m_auto, r_l1__a_l1__m_dram, r_l1__a_l1__m_l1 |
| Qwen2.5-7B | 24 | 549 | 3 | 0 | r_dram__a_dram__m_dram, r_dram__a_dram__m_l1, r_dram__a_l1__m_dram, r_dram__a_l1__m_l1, r_l1__a_dram__m_dram, r_l1__a_dram__m_l1, r_l1__a_l1__m_dram, r_l1__a_l1__m_l1 |
| Llama-3.2-1B | 31 | 135 | 2 | 15 | r_auto__a_auto__m_auto, r_auto__a_auto__m_dram, r_auto__a_auto__m_l1, r_auto__a_dram__m_auto, r_auto__a_l1__m_auto, r_dram__a_auto__m_auto, r_dram__a_auto__m_dram, r_dram__a_auto__m_l1, r_dram__a_dram__m_auto, r_dram__a_dram__m_dram, r_dram__a_dram__m_l1, r_dram__a_l1__m_auto, r_dram__a_l1__m_dram, r_dram__a_l1__m_l1, r_l1__a_auto__m_auto, r_l1__a_auto__m_dram, r_l1__a_auto__m_l1, r_l1__a_dram__m_auto, r_l1__a_dram__m_dram, r_l1__a_dram__m_l1, r_l1__a_l1__m_auto, r_l1__a_l1__m_dram, r_l1__a_l1__m_l1 |
| Phi-3.5-mini-instruct | 35 | 135 | 2 | 19 | r_auto__a_auto__m_auto, r_auto__a_auto__m_dram, r_auto__a_auto__m_l1, r_auto__a_dram__m_auto, r_auto__a_dram__m_dram, r_auto__a_dram__m_l1, r_auto__a_l1__m_auto, r_auto__a_l1__m_dram, r_auto__a_l1__m_l1, r_dram__a_auto__m_auto, r_dram__a_auto__m_dram, r_dram__a_auto__m_l1, r_dram__a_dram__m_auto, r_dram__a_dram__m_dram, r_dram__a_dram__m_l1, r_dram__a_l1__m_auto, r_dram__a_l1__m_dram, r_dram__a_l1__m_l1, r_l1__a_auto__m_auto, r_l1__a_auto__m_dram, r_l1__a_auto__m_l1, r_l1__a_dram__m_auto, r_l1__a_dram__m_dram, r_l1__a_dram__m_l1, r_l1__a_l1__m_auto, r_l1__a_l1__m_dram, r_l1__a_l1__m_l1 |
| Llama-3.1-8B | 29 | 135 | 2 | 15 | r_auto__a_auto__m_auto, r_auto__a_auto__m_dram, r_auto__a_auto__m_l1, r_auto__a_dram__m_auto, r_auto__a_l1__m_auto, r_dram__a_auto__m_auto, r_dram__a_auto__m_dram, r_dram__a_auto__m_l1, r_dram__a_dram__m_auto, r_dram__a_dram__m_dram, r_dram__a_dram__m_l1, r_dram__a_l1__m_auto, r_dram__a_l1__m_dram, r_dram__a_l1__m_l1, r_l1__a_auto__m_auto, r_l1__a_auto__m_dram, r_l1__a_auto__m_l1, r_l1__a_dram__m_auto, r_l1__a_dram__m_dram, r_l1__a_dram__m_l1, r_l1__a_l1__m_auto, r_l1__a_l1__m_dram, r_l1__a_l1__m_l1 |
| Gemma-3-27B | 16 | 252 | 2 | 0 | r_dram__a_dram__m_dram, r_dram__a_dram__m_l1, r_dram__a_l1__m_dram, r_dram__a_l1__m_l1, r_l1__a_dram__m_dram, r_l1__a_dram__m_l1, r_l1__a_l1__m_dram, r_l1__a_l1__m_l1 |
