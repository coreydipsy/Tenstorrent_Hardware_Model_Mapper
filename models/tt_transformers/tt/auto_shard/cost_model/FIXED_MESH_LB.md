# Fixed-mesh load-balancing baseline

`AUTO_SHARD_OBJECTIVE=fixed_mesh_lb` is a placement-only comparison for the
existing Auto-Shard execution backend. It uses the same legal placement and DRAM
filters as `analytical`, `memory_first`, and `max_tp`. On an already fixed mesh,
it first chooses the placement with the most **distinct weight shards**; chips
holding replicas do not count as additional splits. It then breaks ties by the
existing uncalibrated communication score: all-reduce and restoration all-gather
bytes divided by nominal cable-class link bandwidth. A deterministic axis order
breaks exact ties.

This rule has no fitted compute rates, collective latency, sampling cost, or
calibrated communication constants. Its communication score is a ranking rule,
not a measured latency. The reported times in the older memory-first and max-TP
experiments do not measure this new policy.

For a controlled hardware comparison, run the **same** Auto-Shard demo command
twice on the **same** fixed mesh and physical machine, changing only the
objective. Keep model weights, precision, prompt, batch, generation length,
backend, sampling, trace, and CCL settings identical. For example, on an N300
2x2, set the following before each invocation of your existing demo command:

```bash
export MESH_DEVICE=N300x2x2
export AUTO_DP=0
export AUTO_SHARD_OBJECTIVE=fixed_mesh_lb
# Run the existing Auto-Shard demo command and record actual timing/placement.
export AUTO_SHARD_OBJECTIVE=analytical
# Run the same command again and record actual timing/placement.
```

`MESH_DEVICE=AUTO` is also supported only when `FORCE_MESH=2x2` (or another
available fixed shape) and `AUTO_DP=0`; the selector refuses an unpinned mesh.
All objectives use the same `Sharding` descriptor and attention/MLP modules, so
this pair isolates placement policy within a mesh. Repeat runs in fresh
processes and alternate policy order before reporting medians. A selected
placement still needs a hardware run to establish fit, correctness, and speed.

The host-only policy tests run with:

```bash
python -m pytest -p pytest_timeout -p no:cacheprovider \
  -o addopts='--import-mode=importlib -q' \
  --confcutdir=models/tt_transformers/tt/auto_shard/cost_model/tests \
  models/tt_transformers/tt/auto_shard/cost_model/tests/test_fixed_mesh_lb.py
```
