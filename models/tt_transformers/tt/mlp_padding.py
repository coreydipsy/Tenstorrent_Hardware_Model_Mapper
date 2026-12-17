# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-independent MLP padding, shared by ModelArgs and pre-open ranking."""

import os


def mlp_padding_cores(model_name):
    defaults = {
        "Qwen2.5-VL-72B": 32,
        "Qwen2.5-VL-32B": 16,
        "Qwen2.5-72B": 32,
        "Qwen2.5-32B": 16,
        "Qwen2.5-7B": 16,
        "QwQ-32B": 16,
    }
    if model_name in defaults:
        canonical = model_name
    else:
        normalized = str(model_name or "").replace("_", "-").lower().rsplit("/", 1)[-1]
        canonical = next(
            (name for name in defaults if name.lower() in normalized),
            model_name,
        )
    return int(os.environ.get("PAD_MLP_CORES", defaults.get(canonical, 0)))


def padded_mlp_width(hidden_dim, cores, devices, tile=32):
    if cores <= 0 or not devices:
        return hidden_dim
    quantum = cores * tile * devices
    return ((hidden_dim + quantum - 1) // quantum) * quantum
