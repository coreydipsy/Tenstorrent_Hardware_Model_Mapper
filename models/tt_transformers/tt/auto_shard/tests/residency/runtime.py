# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Small recording runtime for control-flow tests, not numerical/kernel simulation."""

from contextlib import nullcontext
from enum import Enum
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

AUTO = Path(__file__).resolve().parents[2]
PREFIX = "models.tt_transformers.tt.auto_shard."


class Mode(Enum):
    DECODE = "decode"
    PREFILL = "prefill"


class Memory(str):
    def is_sharded(self):
        return "sharded" in self


DRAM = Memory("dram")
L1 = Memory("l1")
SHARDED = Memory("l1-sharded")


class Tensor:
    def __init__(self, memory=DRAM, shape=(1, 1, 32, 64), dtype="bf16"):
        self.memory = memory
        self.shape = shape
        self.dtype = dtype
        self.freed = False

    def memory_config(self):
        return self.memory

    def is_sharded(self):
        return self.memory.is_sharded()

    def deallocate(self, *args):
        self.freed = True


class Runtime(ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.Tensor = Tensor
        self.DRAM_MEMORY_CONFIG = DRAM
        self.L1_MEMORY_CONFIG = L1
        self.bfloat16 = "bf16"
        self.bfloat8_b = "bf8"
        self.TILE_SIZE = 32
        self.Topology = SimpleNamespace(Linear="linear", Ring="ring")
        self.calls = []
        self.experimental = SimpleNamespace(
            nlp_create_qkv_heads_decode=self.create_heads,
            nlp_concat_heads_decode=lambda x, **kw: self.output("concat_heads", x, memory_config=L1),
            paged_update_cache=lambda *a, **kw: None,
        )
        self.transformer = SimpleNamespace(
            scaled_dot_product_attention_decode=lambda x, *a, **kw: self.output("sdpa", x, **kw),
            paged_scaled_dot_product_attention_decode=lambda x, *a, **kw: self.output("sdpa", x, **kw),
        )

    def output(self, name, x, **kwargs):
        self.calls.append((name, x.memory_config(), kwargs.copy()))
        return Tensor(kwargs.get("memory_config", x.memory_config()), x.shape, kwargs.get("dtype") or x.dtype)

    def to_memory_config(self, x, memory_config, dtype=None):
        # Model the real early return that ignores dtype for a matching config.
        if x.memory_config() == memory_config:
            return x
        return self.output("move", x, memory_config=memory_config, dtype=dtype or x.dtype)

    def linear(self, x, weight, **kwargs):
        out = self.output("linear", x, **kwargs)
        out.shape = x.shape[:-1] + (weight.shape[-1],)
        return out

    def add(self, x, y, **kwargs):
        return self.output("add", x, **kwargs)

    def mul(self, x, y, **kwargs):
        return self.output("mul", x, **kwargs)

    def reshape(self, x, shape, *args):
        shape = tuple(x.shape[i] if n == -1 else n for i, n in enumerate(shape))
        return Tensor(x.memory_config(), shape, x.dtype)

    def slice(self, x, start, end):
        return Tensor(x.memory_config(), tuple(b-a for a, b in zip(start, end)), x.dtype)

    def deallocate(self, x):
        x.deallocate()

    def typecast(self, x, dtype):
        return self.output("cast", x, dtype=dtype)

    def create_heads(self, x, **kwargs):
        if x.dtype != self.bfloat16 or x.memory_config() != L1:
            raise AssertionError("QKV staging must retain L1 + bfloat16")
        return tuple(Tensor(SHARDED, dtype=x.dtype) for _ in range(3))

    def rms_norm(self, x, **kwargs):
        return self.output("norm", x, **kwargs)

    def rms_norm_pre_all_gather(self, x, **kwargs):
        return self.output("norm_stats", x, **kwargs)

    def rms_norm_post_all_gather(self, x, stats, **kwargs):
        return self.output("norm_post", x, **kwargs)

    def sharded_to_interleaved(self, x, memory):
        return self.to_memory_config(x, memory)

    def interleaved_to_sharded(self, x, memory):
        return self.to_memory_config(x, memory)


class FakeBase:
    def __init__(self, **kwargs):
        # This constructor stands in for the stock constructor building layers.
        self.args = kwargs["args"]
        self.policy_seen_by_base = self.args.auto_shard_residency
        self.mesh_device = kwargs["mesh_device"]
        self.layers = []
        self.prefetcher = None


def module(name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    return result


class ModuleLoader:
    def __init__(self):
        self.runtime = Runtime()
        self.loaded = {}
        dummy = lambda *a, **kw: None
        sharding = module(PREFIX + "cost_model.sharding", **{
            name: dummy for name in (
                "AttentionShapes", "MemoryParams", "MLPShapes", "batch_from_config",
                "cache_tag", "select_sharding", "workload_from_config", "context_workload_from_config",
            )
        })
        self.base_model = module("models.tt_transformers.tt.model", Transformer=FakeBase)
        self.model_patch = patch("models.tt_transformers.tt.model", self.base_model, create=True)
        self.patch = patch.dict(sys.modules, {
            "ttnn": self.runtime,
            "torch": module("torch"),
            "loguru": module("loguru", logger=SimpleNamespace(info=dummy)),
            "models.common.rmsnorm": module("models.common.rmsnorm", RMSNorm=object),
            "models.common.utility_functions": module("models.common.utility_functions", nearest_32=lambda n: n),
            "models.tt_transformers.tt.common": module("models.tt_transformers.tt.common", Mode=Mode, pad_to_size=dummy),
            "models.tt_transformers.tt.model_config": module("models.tt_transformers.tt.model_config",
                OpGroup=SimpleNamespace(), TensorGroup=SimpleNamespace(ACTIVATION="activation"), num_to_corerange=dummy),
            "models.tt_transformers.tt.inline_profile": module("models.tt_transformers.tt.inline_profile", section=lambda *a: nullcontext()),
            "models.tt_transformers.tt.model": self.base_model,
            PREFIX + "lm_head_auto_shard": module(PREFIX + "lm_head_auto_shard", LMHeadAutoShard=object),
            PREFIX + "cost_model.sharding": sharding,
        })

    def __enter__(self):
        self.patch.start()
        self.model_patch.start()
        for name in ("ccl_auto_shard", "rmsnorm_auto_shard", "attention_auto_shard", "attention_auto_shard_optimized",
                     "mlp_auto_shard", "mlp_auto_shard_optimized", "decoder_auto_shard", "decoder_gemma_auto_shard",
                     "model_auto_shard"):
            fullname = PREFIX + name
            spec = importlib.util.spec_from_file_location(fullname, AUTO / (name + ".py"))
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[fullname] = loaded
            spec.loader.exec_module(loaded)
            self.loaded[name] = loaded
        return self

    def __exit__(self, *exc):
        self.model_patch.stop()
        self.patch.stop()
