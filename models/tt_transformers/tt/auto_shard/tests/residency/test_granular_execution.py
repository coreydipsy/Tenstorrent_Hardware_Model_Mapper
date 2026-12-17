# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from itertools import product
import os
import unittest

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
from models.tt_transformers.tt.auto_shard.tests.residency import test_execution as execution
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import DRAM, Mode, Tensor


class GranularExecutionTests(unittest.TestCase):
    setUp = execution.ExecutionTests.setUp
    args = execution.ExecutionTests.args
    norm = execution.ExecutionTests.norm
    make_block = execution.ExecutionTests.make_block

    def configure(self, policy, path="replicated", mesh=(1, 1), gemma=False, optional_norms=True):
        block = self.make_block("dram", path, mesh, gemma)
        block.residency = policy
        joins = []
        norms = []

        def role_norm(output_role, input_role):
            def run(x, **kwargs):
                self.assertEqual(x.memory_config(), policy.memory_config("decode", input_role))
                self.assertEqual(kwargs["memory_config"], policy.memory_config("decode", output_role))
                norms.append(output_role)
                return self.runtime.output("role_norm", x, **kwargs)

            return run

        def module_forward(role):
            def run(x, *args, **kwargs):
                expected = policy.memory_config("decode", role)
                self.assertEqual(x.memory_config(), expected)
                return Tensor(expected, x.shape, x.dtype)

            return run

        block.attention.forward = module_forward("attention")
        block.feed_forward.forward = module_forward("mlp")
        block.attention_norm = role_norm("attention", "residual")
        if gemma:
            pre, post = optional_norms if isinstance(optional_norms, tuple) else (optional_norms, optional_norms)
            block.ff_norm = role_norm("residual", "attention") if pre else role_norm("mlp", "residual")
            block.pre_ff_norm = role_norm("mlp", "residual") if pre else None
            block.post_ff_norm = role_norm("residual", "mlp") if post else None
        else:
            block.ff_norm = role_norm("mlp", "residual")

        original_add = self.runtime.add

        def join(x, y, **kwargs):
            expected = policy.memory_config("decode", "residual")
            self.assertEqual(x.memory_config(), expected)
            self.assertEqual(y.memory_config(), expected)
            self.assertEqual(kwargs["memory_config"], expected)
            joins.append(expected)
            return original_add(x, y, **kwargs)

        self.runtime.add = join
        self.addCleanup(setattr, self.runtime, "add", original_add)
        return block, joins, norms

    def test_all_policies_across_decoder_residual_paths(self):
        for values in product(("dram", "l1"), repeat=3):
            for path, mesh in (("replicated", (1, 1)), ("replicated", (2, 2)), ("fused", (1, 2)), ("stack", (1, 2))):
                with self.subTest(values=values, path=path, mesh=mesh):
                    policy = ActivationResidency(residual=values[0], attention=values[1], mlp=values[2])
                    # Prevent wrappers from one subcase wrapping the previous subcase.
                    self.runtime.add = type(self.runtime).add.__get__(self.runtime)
                    block, joins, norms = self.configure(policy, path, mesh)
                    os.environ["AUTO_SHARD_MLP_MEM"] = "invalid-after-construction"
                    output = block(Tensor(DRAM), None, mode=Mode.DECODE)
                    self.assertEqual(output.memory_config(), policy.memory_config("decode", "residual"))
                    self.assertEqual(len(joins), 2)
                    self.assertEqual(norms, ["attention", "mlp"])

    def test_gemma_all_policies_and_optional_norm_branches(self):
        for values in product(("dram", "l1"), repeat=3):
            for optional in product((False, True), repeat=2):
                with self.subTest(values=values, optional=optional):
                    self.runtime.add = type(self.runtime).add.__get__(self.runtime)
                    policy = ActivationResidency(residual=values[0], attention=values[1], mlp=values[2])
                    block, joins, norms = self.configure(policy, gemma=True, optional_norms=optional)
                    output = block(Tensor(DRAM), None)
                    self.assertEqual(output.memory_config(), policy.memory_config("decode", "residual"))
                    self.assertEqual(len(joins), 2)
                    expected = (
                        ["attention"]
                        + (["residual"] if optional[0] else [])
                        + ["mlp"]
                        + (["residual"] if optional[1] else [])
                    )
                    self.assertEqual(norms, expected)
