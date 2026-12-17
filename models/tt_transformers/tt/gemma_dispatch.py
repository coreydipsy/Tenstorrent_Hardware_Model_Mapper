# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Let simple_text_demo_auto_shard run Gemma-3, without touching any other model's path.

simple_text_demo_auto_shard builds its model through the shared create_tt_model (common.py:803),
which hard-imports the BASE ModelArgs. That class cannot describe Gemma: rms_norm_add_unit_offset
and embed_scale are set only by _set_model_specific_params in the subclass at
models/demos/multimodal/gemma3/tt/model_config.py, the base hook is a bare `return`, and neither
value is inferable from the HF config. A Gemma run on the base class therefore loads, runs, and
emits garbage rather than failing -- which is why Gemma has its own forked demo today.

Importing this module swaps in the Gemma ModelArgs and the Gemma decoder block, but ONLY when
HF_MODEL names a Gemma model. For Llama, Qwen and everything else nothing is rebound and the import
is a no-op, so those runs are unchanged.

The swap is a rebind of model_config.ModelArgs rather than an edit to create_tt_model because
create_tt_model imports that name INSIDE the function body (common.py:819), so it resolves at call
time and picks up whatever the module attribute currently holds.
"""

import os

import models.tt_transformers.tt.model_config as _model_config


def is_gemma():
    """True when HF_MODEL names a Gemma model. Nothing here activates otherwise."""
    return "gemma" in os.getenv("HF_MODEL", "").lower()


if is_gemma():
    import models.tt_transformers.tt.auto_shard.model_gemma_auto_shard  # noqa: F401  (rebinds the decoder block)
    from models.demos.multimodal.gemma3.tt.model_config import ModelArgs as _GemmaModelArgs
    from models.demos.multimodal.gemma3.tt.model_config import apply_paged_text_decode_tuning

    from models.tt_transformers.tt.common import Mode

    _BaseModelArgs = _model_config.ModelArgs  # capture before the rebind at the bottom of this file

    class ModelArgs(_GemmaModelArgs):
        """Gemma ModelArgs that tolerates the shared create_tt_model's extra keyword arguments.

        create_tt_model passes max_generated_tokens / prefetcher / use_hf_rope; the Gemma subclass
        declares none of them, so handing it those kwargs unadapted is a TypeError.

        max_generated_tokens is the auto-shard cost model's decode-step count and has to survive.
        It is only ever read after construction (sharding.py:333, attention_auto_shard.py:74 both
        getattr it off the configuration), so assigning it below super().__init__ is soon enough.

        The other two are asserted rather than forwarded. The auto-shard scope excludes the
        prefetcher (model_auto_shard.py:30-32), and use_hf_rope has to stay off so Gemma keeps the
        default rope path. Both already hold for this demo -- it disables the prefetcher for
        anything that is not Llama-8B, and leaves use_hf_rope at its default False -- so these are
        tripwires against a future caller, not conditions to work around.
        """

        def __init__(
            self,
            *args,
            max_generated_tokens=None,
            prefetcher=None,
            use_hf_rope=False,
            defer_kv_head_sharding=False,
            **kwargs,
        ):
            assert prefetcher is None, "auto-shard Gemma does not support the DRAM prefetcher"
            assert not use_hf_rope, "auto-shard Gemma requires the default (non-HF) rope path"
            super().__init__(*args, **kwargs)
            self.max_generated_tokens = max_generated_tokens
            # The shared auto-shard constructor passes this policy switch.  Gemma's
            # native ModelArgs does not expose it because its stock demo fixes KV
            # placement internally; auto-shard still owns the later head-sharding
            # decision, so consume the compatibility kwarg here rather than leaking
            # it into the native constructor.
            self.defer_kv_head_sharding = defer_kv_head_sharding
            # Match the text demo's precision. The shared create_tt_model has no hook for this and
            # every auto-shard demo config is paged text generation, so apply it unconditionally
            # here -- after super().__init__ for the ordering apply_paged_text_decode_tuning needs.
            apply_paged_text_decode_tuning(self)

        def get_attn_qkv_program_config(self, mode, seq_len=1, prefetcher=None, num_head_shards=None):
            """Restore the num_head_shards argument that the Gemma override drops.

            The Gemma ModelArgs overrides this method with the pre-auto-shard signature and forwards
            only (mode, seq_len, prefetcher), so attention_auto_shard's call raises TypeError. Its
            sole addition is a smaller MinimalMatmul block size for traced long prefill, which does
            not depend on num_head_shards -- so keep that branch and route everything else to the
            base implementation with the argument intact.
            """
            if getattr(self, "_enable_program_trace", False) and mode == Mode.PREFILL and seq_len > 128:
                return _GemmaModelArgs.get_attn_qkv_program_config(self, mode, seq_len, prefetcher)
            return _BaseModelArgs.get_attn_qkv_program_config(self, mode, seq_len, prefetcher, num_head_shards)

    _model_config.ModelArgs = ModelArgs
