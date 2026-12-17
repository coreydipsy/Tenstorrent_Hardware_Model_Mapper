# Workload sizing for longer-context runs

`simple_text_demo_auto_shard.py` prepares the selected pytest case's inputs before
opening the mesh. CLI overrides are applied first. The model's tokenizer and chat
template determine the prompt lengths, including clipping to leave generation
space. Execution reuses those prepared tokens.

Mesh selection and attention/MLP placement selection receive the same workload:

- An immutable `Workload` preserves each sequence's prompt length, padded prefill
  length, decode start position, repeat batch, and DP replica. The mean prompt
  length printed in logs is only a summary; costing retains the individual inputs.
- Decode steps are the requested `--max_generated_tokens` loop count. With EOS
  stopping enabled this is an upper bound; use `--stop_at_eos 0` for fixed runs.
- `--mode prefill` costs zero decode steps; `--mode decode` costs zero prefill.
- `--max_seq_len` sizes the KV-cache memory check independently of prompt work.
  The actual prompt plus generation must also fit the configured paged cache.

With `AUTO_DP=1`, each candidate is evaluated using the prompt schedule its DP
copies would serve. The selected factor determines the executed schedule. Do not
combine this with an explicit `--data_parallel`; use a fixed mesh for manual DP.
`--global_batch_size` keeps the total request count fixed across candidates, with
each candidate costed at its own micro batch. The selected micro batch and DP
factor are applied together, and default page allocation reserves `max_seq_len`
per request. Explicit page parameters must fit the selected allocation.
Cases that need different fabric descriptors must run in separate processes.

The logs report the minimum, maximum, and mean prepared prompt lengths and the
prefill/decode values used for ranking. Sample files named by context length can
produce different token counts across models. No manual edits to `params.py` are
needed for this demo.

## Context-dependent timing

`cost_models.py` retains the existing projection/MLP and communication estimates.
For attention, `context.py` adds estimated growth in SDPA and KV-cache work:

- Full causal prefill uses `S * (S + 1) / 2` query/key pairs. A sliding-window
  layer uses `sum(min(query_position + 1, window))` instead. Query heads determine
  arithmetic, and KV heads plus the configured KV dtype determine cache bytes.
- Each decode iteration reads context at `decode_start + step + 1`, including the
  token just written. Sliding layers cap this history at their window. The default
  estimate rounds effective history to 32-token blocks.
- Each attention phase uses `max(compute_time, KV_read_time)`, plus cache-write
  time and configurable launch overhead. KV/SDPA work shrinks only with head
  sharding; the model-axis split replicates it.
- Prefill padding follows `get_padded_prefill_len`. Chunk limits come from the
  existing device-name/model table and `MAX_PREFILL_CHUNK_SIZE`, without querying
  a device. The estimate counts executed chunks through the last prompt token,
  their collective launches, and configurable SDPA launch overhead.
- Layer windows and KV dtypes come from the host model's actual precision config.
  Attention placement minimizes the average over those layer types, and that
  common placement is used across each replica's attention stack. A replica gets
  its own input schedule and can select different placements from another replica.
- Whole-model costs are summed before taking the slowest replica for each repeat
  batch. Fixed-global-batch comparisons use that completion latency directly;
  the existing fixed-micro-batch objective divides it by the replica count.

**The added timing coefficients are uncalibrated.** `ContextCalibration` in
`context.py` explicitly seeds SDPA throughput at `5.213e13` FLOP/s and KV bandwidth
at `1e11` bytes/s. New launch overheads default to zero until measured. These are
model assumptions, not new measurements.

The existing fitted decode and prefill constants already absorb some attention
time. The default extension therefore adds nonnegative context growth relative
to an explicit 128-token reference. Prefill subtracts a linear per-token reference
contribution, while decode subtracts a reference cost per iteration. This keeps
the old fit as a baseline; it is not a new fit or an accuracy guarantee. After
refitting projection-only constants, setting both reference lengths to zero
switches the extension to absolute attention estimates.

Numeric/tuple callers without a `Workload` retain the legacy model. Calibration
must use separate prefill/decode measurements, multiple contexts and placements,
with held-out lengths/models for validation. CPU tests establish scaling and
plumbing only. Shared DP contention, batch-dependent output sampling, fused-op
overlap, exact SDPA tile execution and batched-prefill launch scheduling remain
approximations. Prefill launch costing currently assumes sequential per-user
execution; it does not claim exact timing for the generator's batched fast path.

## Example for a later hardware run

From this worktree in an activated Metalium environment, with `HF_MODEL` and the
runtime/build paths configured:

```bash
MESH_DEVICE=AUTO AUTO_DP=0 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest models/tt_transformers/demo/simple_text_demo_auto_shard.py \
  -k 'performance and long-context-16k and not ci' \
  --max_seq_len 32768 --max_generated_tokens 128 --repeat_batches 5 \
  --stop_at_eos 0 \
  --page_params '{"page_block_size":64,"page_max_num_blocks_per_dp":512}'
```

`repeat_batches` repeats requests in one process; independent experimental runs
require separate invocations. This example has not been run on hardware.

## CPU regression tests

These tests block hardware access and bypass the repository's device fixtures:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q --confcutdir=models/tt_transformers/tt/auto_shard \
  -o addopts= models/tt_transformers/tt/auto_shard/tests \
  models/tt_transformers/tt/auto_shard/cost_model/tests
```
