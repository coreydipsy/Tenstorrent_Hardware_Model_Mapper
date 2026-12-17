# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Manual residency of selectable auto-shard decoder activations.

AUTO_SHARD_ACT_MEM=dram (default) or l1 supplies a shared fallback. Optional
AUTO_SHARD_RESIDUAL_MEM, AUTO_SHARD_ATTENTION_MEM and AUTO_SHARD_MLP_MEM override
individual roles. Explicit policies/mappings override environment settings.
L1 applies only to decode. Weights,
KV cache, prefill, mandatory attention staging and the final norm/LM head retain
their existing configurations. See docs/data-placement/short-term-plan.md.

Resolve once before constructing layers/capturing traces. Local residual layouts
are independent of tensor distribution across the device mesh. The shape-aware
helpers in local_layout.py apply core sharding; memory_config/output_kwargs here
provide interleaved staging configurations for existing compute/collectives.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import os
import re

ROLES = ("residual", "attention", "mlp")
_ROLE_ENV = {
    "residual": "AUTO_SHARD_RESIDUAL_MEM",
    "attention": "AUTO_SHARD_ATTENTION_MEM",
    "mlp": "AUTO_SHARD_MLP_MEM",
}


def execution_phase(mode):
    """Accept the common.Mode enum and the string defaults used by decoder APIs."""
    phase = getattr(mode, "value", mode)
    if phase not in ("decode", "prefill"):
        raise ValueError(f"Unknown auto-shard execution mode: {mode!r}")
    return phase


@dataclass(frozen=True)
class ActivationResidency:
    # Keep the positional shared-memory form. Role values inherit this fallback.
    memory: str = "dram"
    residual: str | None = None
    attention: str | None = None
    mlp: str | None = None
    mlp_layout: str = "interleaved"
    mlp_core_grid: tuple[int, int] | None = None
    mlp_l1_tensor_budget_bytes: int = 262144
    residual_layout: str = "interleaved"
    residual_core_grid: tuple[int, int] | None = None
    mlp_gate_block_w: int = 1
    mlp_down_block_w: int = 1
    mlp_out_subblock_w: int = 1
    attention_layout: str = "interleaved"
    attention_core_grid: tuple[int, int] | None = None
    attention_l1_tensor_budget_bytes: int = 262144
    attention_qkv_block_w: int = 1
    attention_output_block_w: int = 1
    attention_out_subblock_w: int = 1
    attention_qkv_dtype: str = "ccl"
    attention_qkv_memory: str = "attention"

    def __post_init__(self):
        if self.memory not in ("dram", "l1"):
            raise ValueError(f"Auto-shard activation memory must be dram or l1, got {self.memory!r}")
        for role in ROLES:
            value = getattr(self, role)
            value = self.memory if value is None else value
            if value not in ("dram", "l1"):
                raise ValueError(f"Auto-shard {role} memory must be dram or l1, got {value!r}")
            object.__setattr__(self, role, value)

        if self.residual_layout not in ("interleaved", "width_sharded", "height_sharded", "block_sharded"):
            raise ValueError(f"Unknown residual layout {self.residual_layout!r}")
        grid = self.residual_core_grid
        if isinstance(grid, str):
            if grid == "auto":
                grid = "auto"
            elif not re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", grid):
                raise ValueError("Residual core grid must be XxY, e.g. 4x1")
            else:
                grid = tuple(map(int, grid.split("x")))
        if grid is not None:
            if grid != "auto" and (not isinstance(grid, (tuple, list)) or len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid)):
                raise ValueError("Residual core grid must contain two positive integers")
            if grid != "auto":
                grid = tuple(grid)
        object.__setattr__(self, "residual_core_grid", grid)
        if self.residual_layout == "interleaved":
            if grid is not None:
                raise ValueError("An interleaved residual cannot specify a core grid")
        elif self.residual != "l1" or grid is None:
            raise ValueError("Core-sharded residuals require residual memory l1 and a core grid or auto selection")

        if self.mlp_layout not in ("interleaved", "width_sharded"):
            raise ValueError(f"Unknown MLP compute layout {self.mlp_layout!r}")
        grid = self.mlp_core_grid
        if isinstance(grid, str):
            if grid == "auto":
                grid = "auto"
            elif not re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", grid):
                raise ValueError("MLP core grid must be XxY, e.g. 8x1")
            else:
                grid = tuple(map(int, grid.split("x")))
        if grid is not None:
            if grid != "auto" and (not isinstance(grid, (tuple, list)) or len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid)):
                raise ValueError("MLP core grid must contain two positive integers")
            if grid != "auto":
                grid = tuple(grid)
        object.__setattr__(self, "mlp_core_grid", grid)
        if self.mlp_layout == "interleaved":
            if grid is not None:
                raise ValueError("An interleaved MLP cannot specify a core grid")
        elif self.mlp != "l1" or grid is None:
            raise ValueError("Core-sharded MLP requires MLP memory l1 and a core grid or auto selection")
        if type(self.mlp_l1_tensor_budget_bytes) is not int or self.mlp_l1_tensor_budget_bytes <= 0:
            raise ValueError("MLP L1 tensor budget must be a positive integer byte count")
        for name in ("mlp_gate_block_w", "mlp_down_block_w", "mlp_out_subblock_w"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            if self.mlp_layout == "interleaved" and value != 1:
                raise ValueError("Explicit MLP blocks require a core-sharded layout")
        if self.mlp_out_subblock_w > 8:
            raise ValueError("MLP output subblock exceeds eight tiles")
        if self.attention_layout not in ("interleaved", "width_sharded"):
            raise ValueError(f"Unknown attention projection layout {self.attention_layout!r}")
        grid = self.attention_core_grid
        if isinstance(grid, str):
            if grid == "auto":
                grid = "auto"
            elif not re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", grid):
                raise ValueError("Attention core grid must be XxY, e.g. 8x1")
            else:
                grid = tuple(map(int, grid.split("x")))
        if grid is not None:
            if grid != "auto" and (not isinstance(grid, (tuple, list)) or len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid)):
                raise ValueError("Attention core grid must contain two positive integers")
            if grid != "auto":
                grid = tuple(grid)
        object.__setattr__(self, "attention_core_grid", grid)
        if self.attention_layout == "interleaved":
            if grid is not None:
                raise ValueError("Interleaved attention cannot specify a core grid")
        elif self.attention != "l1" or grid is None:
            raise ValueError("Core-sharded attention requires attention memory l1 and a core grid or auto selection")
        if type(self.attention_l1_tensor_budget_bytes) is not int or self.attention_l1_tensor_budget_bytes <= 0:
            raise ValueError("Attention L1 tensor budget must be a positive integer byte count")
        for name in ("attention_qkv_block_w", "attention_output_block_w", "attention_out_subblock_w"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError("Attention program blocks must be positive integers")
            if self.attention_layout == "interleaved" and value != 1:
                raise ValueError("Explicit attention blocks require a core-sharded layout")
        if self.attention_out_subblock_w > 8:
            raise ValueError("Attention output subblock exceeds eight tiles")
        if self.attention_qkv_dtype not in ("ccl", "bfloat16"):
            raise ValueError("Attention QKV dtype must be ccl or bfloat16")
        if self.attention_qkv_memory not in ("attention", "dram"):
            raise ValueError("Attention QKV memory must be attention or dram")

    def memory_for(self, role):
        if role not in ROLES:
            raise ValueError(f"Unknown activation role {role!r}; expected one of {ROLES}")
        return getattr(self, role)

    def as_dict(self):
        return {role: self.memory_for(role) for role in ROLES}

    def describe(self):
        result = (
            self.residual
            if self.residual == self.attention == self.mlp
            else ",".join(f"{role}={self.memory_for(role)}" for role in ROLES)
        )
        for role in ("residual", "attention", "mlp"):
            layout = getattr(self, f"{role}_layout")
            if layout != "interleaved":
                result += f",{role}_layout={layout},{role}_core_grid={getattr(self, f'{role}_core_grid')}"
        if self.attention_layout != "interleaved":
            result += f",attention_l1_tensor_budget_bytes={self.attention_l1_tensor_budget_bytes}"
            result += f",attention_blocks=({self.attention_qkv_block_w},{self.attention_output_block_w},{self.attention_out_subblock_w})"
        if self.attention_qkv_dtype != "ccl":
            result += f",attention_qkv_dtype={self.attention_qkv_dtype}"
        if self.attention_qkv_memory != "attention":
            result += f",attention_qkv_memory={self.attention_qkv_memory}"
        if self.mlp_layout != "interleaved":
            result += f",mlp_l1_tensor_budget_bytes={self.mlp_l1_tensor_budget_bytes}"
            if (self.mlp_gate_block_w, self.mlp_down_block_w, self.mlp_out_subblock_w) != (1, 1, 1):
                result += f",mlp_blocks=({self.mlp_gate_block_w},{self.mlp_down_block_w},{self.mlp_out_subblock_w})"
        return result

    def memory_config(self, mode, role="residual"):
        """Interleaved staging config; local residual shards require tensor geometry."""
        memory = self.memory_for(role)
        phase = execution_phase(mode)
        import ttnn

        if phase == "decode" and memory == "l1":
            return ttnn.L1_MEMORY_CONFIG
        return ttnn.DRAM_MEMORY_CONFIG

    def output_kwargs(self, mode, role="residual"):
        """Override decode outputs only; preserve prefill operator defaults."""
        self.memory_for(role)
        if execution_phase(mode) == "decode":
            return {"memory_config": self.memory_config(mode, role)}
        return {}


def resolve_activation_residency(value=None):
    """Explicit policy/string/mapping wins over all environment settings.

    Otherwise role overrides inherit AUTO_SHARD_ACT_MEM (default DRAM). An
    explicit mapping inherits only its own memory field, never the environment.
    """
    if isinstance(value, ActivationResidency):
        return value
    if isinstance(value, Mapping):
        unknown = set(value) - set(ActivationResidency.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown activation policy fields: {sorted(map(str, unknown))}")
        return ActivationResidency(**dict(value))
    if value is not None:
        return ActivationResidency(value)
    if os.environ.get("AUTO_SHARD_MLP_LAYOUT", "interleaved") != "interleaved":
        if any(name in os.environ for name in ("MLP_FF13_CORES", "MLP_FF2_CORES")):
            raise ValueError("Use AUTO_SHARD_MLP_CORE_GRID instead of legacy MLP_FF13_CORES/MLP_FF2_CORES")
    if os.environ.get("AUTO_SHARD_ATTENTION_LAYOUT", "interleaved") != "interleaved":
        if any(name in os.environ for name in ("ATTN_QKV_CORES", "ATTN_WO_CORES")):
            raise ValueError("Use AUTO_SHARD_ATTENTION_CORE_GRID instead of legacy attention core settings")
    return ActivationResidency(
        os.environ.get("AUTO_SHARD_ACT_MEM", "dram"),
        **{role: os.environ.get(env) for role, env in _ROLE_ENV.items()},
        residual_layout=os.environ.get("AUTO_SHARD_RESIDUAL_LAYOUT", "interleaved"),
        residual_core_grid=os.environ.get("AUTO_SHARD_RESIDUAL_CORE_GRID"),
        mlp_layout=os.environ.get("AUTO_SHARD_MLP_LAYOUT", "interleaved"),
        mlp_core_grid=os.environ.get("AUTO_SHARD_MLP_CORE_GRID"),
        mlp_l1_tensor_budget_bytes=int(os.environ.get("AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES", "262144")),
        mlp_gate_block_w=int(os.environ.get("AUTO_SHARD_MLP_GATE_BLOCK_W", "1")),
        mlp_down_block_w=int(os.environ.get("AUTO_SHARD_MLP_DOWN_BLOCK_W", "1")),
        mlp_out_subblock_w=int(os.environ.get("AUTO_SHARD_MLP_OUT_SUBBLOCK_W", "1")),
        attention_layout=os.environ.get("AUTO_SHARD_ATTENTION_LAYOUT", "interleaved"),
        attention_core_grid=os.environ.get("AUTO_SHARD_ATTENTION_CORE_GRID"),
        attention_l1_tensor_budget_bytes=int(os.environ.get("AUTO_SHARD_ATTENTION_L1_TENSOR_BUDGET_BYTES", "262144")),
        attention_qkv_block_w=int(os.environ.get("AUTO_SHARD_ATTENTION_QKV_BLOCK_W", "1")),
        attention_output_block_w=int(os.environ.get("AUTO_SHARD_ATTENTION_OUTPUT_BLOCK_W", "1")),
        attention_out_subblock_w=int(os.environ.get("AUTO_SHARD_ATTENTION_OUT_SUBBLOCK_W", "1")),
        attention_qkv_dtype=os.environ.get("AUTO_SHARD_ATTENTION_QKV_DTYPE", "ccl"),
        attention_qkv_memory=os.environ.get("AUTO_SHARD_ATTENTION_QKV_MEMORY", "attention"),
    )


def residency_from_config(args):
    """Freeze selection on ModelArgs before any decoder layers are constructed."""
    policy = resolve_activation_residency(getattr(args, "auto_shard_residency", None))
    args.auto_shard_residency = policy
    return policy


def l1_activations():
    """Compatibility query; model execution uses its frozen policy instead."""
    policy = resolve_activation_residency()
    return all(policy.memory_for(role) == "l1" for role in ROLES)


def activation_memory_config(mode, policy=None, role="residual"):
    return resolve_activation_residency(policy).memory_config(mode, role)


def ensure_activation_residency(tensor, mode, policy, role="residual"):
    """Enforce a decode boundary even when its collective is skipped.

    Preserve dtype, mesh distribution and caller-owned aliases. Do not force-free
    the source: its owner may still need it (e.g. a residual). Prefill is untouched.
    """
    policy = resolve_activation_residency(policy)
    policy.memory_for(role)
    if execution_phase(mode) != "decode":
        return tensor
    import ttnn

    target = activation_memory_config(mode, policy, role)
    if tensor.memory_config() == target:
        return tensor
    return ttnn.to_memory_config(tensor, target)
