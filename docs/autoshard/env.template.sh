#!/usr/bin/env bash
# Environment configuration template for AutoShard / tt-metal-mapper.
# Copy to `env.local.sh`, adjust paths for your machine, and `source env.local.sh`.
# Do NOT commit secrets or Hugging Face tokens.

# Path to compiled TT-Metal runtime repository (commit 38cbce4d3b7f3808940100bf47e7360c35adcfda)
export TT_METAL_RUNTIME_ROOT="/path/to/tt-metal"
export PATH="${TT_METAL_RUNTIME_ROOT}/runtime/sfpi/compiler/bin:${PATH}"

# Writable TTNN / TT-Metal kernel cache directory
export TT_METAL_CACHE="${HOME}/.cache/ttnn"

# Mesh graph descriptor for 2-card / 4-chip Wormhole N300x1x4 setups
export TT_MESH_GRAPH_DESC_PATH="${TT_METAL_RUNTIME_ROOT}/tt_metal/fabric/mesh_graph_descriptors/n300_2x2_count2_mesh_graph_descriptor.textproto"

# Model checkpoint path (set HF_MODEL OR LLAMA_DIR, never both)
unset LLAMA_DIR
export HF_MODEL="/path/to/models/Llama-3.1-8B-Instruct"

# AutoShard control flags (defaults shown)
export MESH_DEVICE="AUTO"
export AUTO_SHARD_JOINT_SELECTION="1"
export AUTOSHARD_FORCE_ANALYTICAL="1"
