# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import FrozenInstanceError
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.tt_transformers.tt.auto_shard.act_layout import (
    ActivationResidency,
    activation_memory_config,
    ensure_activation_residency,
    resolve_activation_residency,
    residency_from_config,
)
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import DRAM, L1, SHARDED, Mode, Runtime, Tensor


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.runtime = Runtime()
        runtime_patch = patch.dict("sys.modules", {"ttnn": self.runtime})
        runtime_patch.start()
        self.addCleanup(runtime_patch.stop)

    def test_default_and_explicit_precedence(self):
        self.assertEqual(resolve_activation_residency().memory, "dram")
        os.environ["AUTO_SHARD_ACT_MEM"] = "l1"
        self.assertEqual(resolve_activation_residency().memory, "l1")
        self.assertEqual(resolve_activation_residency("dram").memory, "dram")

    def test_invalid_input_fails_before_runtime(self):
        for bad in ("auto", "L1", "", "typo", False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_activation_residency(bad)
        os.environ["AUTO_SHARD_ACT_MEM"] = "typo"
        with self.assertRaises(ValueError):
            resolve_activation_residency()
        with self.assertRaises(ValueError):
            activation_memory_config("unknown", "dram")
        self.assertEqual(self.runtime.calls, [])

    def test_both_mode_forms_and_prefill_defaults(self):
        for memory, target in (("dram", DRAM), ("l1", L1)):
            policy = ActivationResidency(memory)
            for mode in ("decode", Mode.DECODE):
                self.assertEqual(activation_memory_config(mode, policy), target)
                self.assertEqual(policy.output_kwargs(mode), {"memory_config": target})
            for mode in ("prefill", Mode.PREFILL):
                self.assertEqual(activation_memory_config(mode, policy), DRAM)
                self.assertEqual(policy.output_kwargs(mode), {})

    def test_selection_is_frozen_and_shared_by_replicas(self):
        os.environ["AUTO_SHARD_ACT_MEM"] = "l1"
        policy = resolve_activation_residency()
        replicas = [SimpleNamespace(auto_shard_residency=policy) for _ in range(2)]
        os.environ["AUTO_SHARD_ACT_MEM"] = "dram"
        for args in replicas:
            self.assertIs(residency_from_config(args), policy)
        with self.assertRaises(FrozenInstanceError):
            policy.memory = "dram"

    def test_config_freezes_environment_once(self):
        args = SimpleNamespace()
        os.environ["AUTO_SHARD_ACT_MEM"] = "l1"
        policy = residency_from_config(args)
        os.environ["AUTO_SHARD_ACT_MEM"] = "invalid-after-construction"
        self.assertIs(residency_from_config(args), policy)

    def test_boundary_converts_core_layout_but_preserves_dtype_and_source(self):
        source = Tensor(SHARDED, dtype="bf8")
        output = ensure_activation_residency(source, "decode", ActivationResidency("dram"))
        self.assertEqual(output.memory_config(), DRAM)
        self.assertEqual(output.dtype, source.dtype)
        self.assertFalse(source.freed)

    def test_matching_boundary_and_prefill_do_not_allocate(self):
        source = Tensor(L1)
        self.assertIs(ensure_activation_residency(source, "decode", ActivationResidency("l1")), source)
        self.assertIs(ensure_activation_residency(source, "prefill", ActivationResidency("dram")), source)
        self.assertEqual(self.runtime.calls, [])

    def test_role_environment_overrides_and_shared_fallback(self):
        os.environ.update(AUTO_SHARD_ACT_MEM="l1", AUTO_SHARD_RESIDUAL_MEM="dram", AUTO_SHARD_MLP_MEM="dram")
        policy = resolve_activation_residency()
        self.assertEqual(policy.as_dict(), dict(residual="dram", attention="l1", mlp="dram"))
        self.assertEqual(policy.memory, "l1")
        self.assertEqual(policy.describe(), "residual=dram,attention=l1,mlp=dram")

    def test_explicit_inputs_ignore_all_role_environment(self):
        os.environ.update(AUTO_SHARD_ACT_MEM="invalid", AUTO_SHARD_MLP_MEM="invalid")
        self.assertEqual(
            resolve_activation_residency("l1").as_dict(), dict.fromkeys(("residual", "attention", "mlp"), "l1")
        )
        policy = resolve_activation_residency({"memory": "l1", "mlp": "dram"})
        self.assertEqual(policy.as_dict(), dict(residual="l1", attention="l1", mlp="dram"))
        self.assertEqual(
            resolve_activation_residency({"mlp": "l1"}).as_dict(), dict(residual="dram", attention="dram", mlp="l1")
        )
        self.assertIs(resolve_activation_residency(policy), policy)

    def test_invalid_role_fields_and_overrides_fail(self):
        for value in ({"other": "l1"}, {"attention": "L1"}, {"memory": "auto"}, {"mlp": ""}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_activation_residency(value)
        for role in ("residual", "attention", "mlp"):
            with self.assertRaises(ValueError):
                ActivationResidency(**{role: "invalid"})
        os.environ["AUTO_SHARD_ATTENTION_MEM"] = "invalid"
        with self.assertRaises(ValueError):
            resolve_activation_residency()
        with self.assertRaises(ValueError):
            ActivationResidency().memory_config("decode", "unknown")

    def test_all_eight_effective_policies(self):
        from itertools import product

        for residual, attention, mlp in product(("dram", "l1"), repeat=3):
            policy = ActivationResidency(residual=residual, attention=attention, mlp=mlp)
            for role, memory in policy.as_dict().items():
                target = L1 if memory == "l1" else DRAM
                self.assertEqual(policy.memory_config("decode", role), target)
                self.assertEqual(policy.memory_config("prefill", role), DRAM)
                self.assertEqual(policy.output_kwargs("prefill", role), {})

    def test_mixed_policy_freezes_roles_and_preserves_source_dtype(self):
        args = SimpleNamespace(auto_shard_residency={"attention": "l1", "mlp": "dram"})
        policy = residency_from_config(args)
        os.environ["AUTO_SHARD_ATTENTION_MEM"] = "dram"
        self.assertIs(residency_from_config(args), policy)
        with self.assertRaises(FrozenInstanceError):
            policy.attention = "dram"
        source = Tensor(DRAM, dtype="bf8")
        output = ensure_activation_residency(source, "decode", policy, "attention")
        self.assertEqual(output.memory_config(), L1)
        self.assertEqual(output.dtype, "bf8")
        self.assertFalse(source.freed)
        self.assertIs(ensure_activation_residency(output, "decode", policy, "attention"), output)

    def test_legacy_l1_query_requires_all_roles_l1(self):
        from models.tt_transformers.tt.auto_shard.act_layout import l1_activations

        os.environ["AUTO_SHARD_ACT_MEM"] = "l1"
        self.assertTrue(l1_activations())
        os.environ["AUTO_SHARD_MLP_MEM"] = "dram"
        self.assertFalse(l1_activations())
