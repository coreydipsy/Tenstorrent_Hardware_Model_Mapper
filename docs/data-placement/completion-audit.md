# General data-placement completion audit

This audit records the current state of the general-purpose data-placement
goal. It is intentionally conservative: execution-pass evidence is not
treated as numerical equivalence, and a host candidate test is not treated as
hardware validation.

| Requirement | Evidence | Status |
|---|---|---|
| Shape-driven residual, MLP, and attention candidate generation | `local_layout.py`, `mlp_local_layout.py`, `attention_local_layout.py`; shape-enumeration tests | Complete on host |
| All basic DRAM/L1 role combinations exposed to joint selection | Structural registry and model×mesh tests in `test_joint_selection.py` | Complete on host; hardware coverage is cell-by-cell |
| Requested residency and core layout actually execute | Mixed-role capability studies for the paper models; placement observations in linked reports | Partial: validated cells only, not every model×mesh combination |
| Eager/trace consistency | Capability-study admission artifacts | Complete for the recorded cells; prefill and larger batch remain outside scope |
| Direct-L1 QKV | Width-sharded QKV candidate executes in selected cells; independent quality evidence exists for Qwen | Experimental/partial; explicit quality opt-in remains required |
| Numerical correctness without DRAM as ground truth | Teacher-forced NLL and CPU/reference comparisons for selected Qwen cases | Partial; independent references are not yet available for every paper model |
| Joint mesh, TP/DP, weight sharding, and local placement | `joint_selection.py` and host tests; DRAM fallback works without profiles | Partial: local scope currently requires DP=1, batch=1, trace, host sampling |
| Multi-chip ranking quality | Single-chip Llama 3.2 and Phi pilots meet the 5% regret target | Incomplete: 2×2 ranking stopped at Ethernet topology discovery |
| Validated latency profiles | Existing source-matched profile infrastructure and strict held-out validation | Incomplete for the new shape-driven candidate set; exploratory timings are not promoted |
| Prefill, larger batch, and DP coverage | Explicit scope guards and capability-gap documentation | Unsupported scope, not declared hardware impossibility |

The machine-readable ranking evidence is in
[`results/ranking-summary.json`](results/ranking-summary.json), and the full
compatibility history remains in [`capability-matrix.md`](capability-matrix.md).
The next hardware-dependent milestone is a clean multi-chip ranking study after
Ethernet health is restored; the next software-dependent milestone is extending
validated scope beyond DP=1/batch-1 while preserving the same feasibility and
placement checks.
