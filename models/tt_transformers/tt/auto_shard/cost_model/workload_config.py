# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read execution metadata from an already constructed host ModelArgs; never open devices."""

from copy import copy

from .workload import AttentionLayer


def attention_layers_from_config(configuration, num_layers=None):
    from .sharding import _BYTES_PER_ELEM
    from models.tt_transformers.tt.model_config import TensorGroup

    count = num_layers if num_layers is not None else getattr(configuration, "n_layers", 1)
    if count <= 0 or count > getattr(configuration, "n_layers", count):
        raise ValueError("num_layers must be positive and cannot exceed the checkpoint's layer count")
    layer_types = getattr(configuration, "layer_types", None)
    precision = getattr(configuration, "decoders_optimizations", None)
    layers = []
    for layer in range(count):
        window = (
            getattr(configuration, "sliding_window", None)
            if layer_types and layer_types[layer] == "sliding_attention"
            else None
        )
        dtype = precision.get_tensor_dtype(layer, TensorGroup.KV_CACHE) if precision is not None else "bfloat8_b"
        dtype = str(dtype or "bfloat16").rsplit(".", 1)[-1].lower()
        layers.append(AttentionLayer(window, _BYTES_PER_ELEM[dtype]))
    return tuple(layers)


def chunk_limits_from_config(configuration):
    # Reuse the actual ModelArgs table/env override through its device-free method.
    # These are the per-copy names used by determine_device_name on the supported meshes.
    resolver = getattr(type(configuration), "get_max_prefill_chunk_size", None)
    if resolver is None:
        return ()
    blackhole = "blackhole" in getattr(configuration, "arch_name", "wormhole_b0")
    names = {1: "P150", 2: "P300", 4: "P150x4"} if blackhole else {1: "N150", 2: "N300", 4: "N150x4"}
    limits = []
    for devices, name in names.items():
        # Preserve subclass identity: Gemma overrides this method and calls super().
        description = copy(configuration)
        description.device_name = name
        try:
            limit = resolver(description)
        except AssertionError:
            # Unsupported hardware/model combination: no valid chunked execution plan.
            continue
        limits.append((devices, limit))
    return tuple(limits)
