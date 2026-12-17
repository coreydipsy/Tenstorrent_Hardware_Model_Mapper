# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run exact host functions without importing the demo's device/pytest fixtures.

Only function definitions are loaded from the source AST. Their bodies execute
unchanged with recording dependencies, so these tests do not require model
checkpoints, torch or the compiled runtime.
"""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from models.tt_transformers.tt.auto_shard.act_layout import ActivationResidency
from models.tt_transformers.tt.auto_shard.tests.residency.runtime import ModuleLoader

ROOT = Path(__file__).resolve().parents[6]
DEMO = ROOT / "models/tt_transformers/demo/simple_text_demo_auto_shard.py"
COMMON = ROOT / "models/tt_transformers/tt/common.py"


def load_function(path, name, namespace):
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    code = compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec")
    exec(code, namespace)
    return namespace[name]


class HostPreparationTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        loader = ModuleLoader()
        self.addCleanup(loader.__exit__, None, None, None)
        self.loader = loader.__enter__()

    def test_preparation_rejects_invalid_policy_before_model_or_device_setup(self):
        import sys
        config = sys.modules["models.tt_transformers.tt.model_config"]
        config.ModelArgs = Mock(side_effect=AssertionError("Model setup should not start"))
        prepare = load_function(DEMO, "_prepare_auto_shard_run", {})
        os.environ["AUTO_SHARD_ACT_MEM"] = "invalid"
        with self.assertRaises(ValueError):
            prepare({})
        config.ModelArgs.assert_not_called()

    def test_auto_mesh_joint_is_default_with_explicit_escape_hatches(self):
        args, options = object(), {}
        joint = load_function(DEMO, "_joint_context", dict(os=os, _auto_mesh=lambda: True))
        self.assertEqual(joint(args, options, False), dict(host_args=args, options=options, manual=False))
        self.assertTrue(joint(args, options, True)["manual"])
        os.environ["AUTO_SHARD_JOINT_SELECTION"] = "0"
        self.assertIsNone(joint(args, options, False))
        del os.environ["AUTO_SHARD_JOINT_SELECTION"]
        os.environ["AUTO_SHARD_BLOCK_COST_MODEL"] = "/tmp/independent-profile.json"
        self.assertIsNone(joint(args, options, False))
        os.environ["AUTO_SHARD_JOINT_SELECTION"] = "1"
        self.assertIsNotNone(joint(args, options, False))
        fixed = load_function(DEMO, "_joint_context", dict(os=os, _auto_mesh=lambda: False))
        with self.assertRaisesRegex(ValueError, "requires MESH_DEVICE=AUTO"):
            fixed(args, options, False)

    def test_generator_passes_one_frozen_policy_to_all_replicas(self):
        policies = []

        def create_model(mesh, **kwargs):
            policies.append(kwargs["auto_shard_residency"])
            os.environ["AUTO_SHARD_ACT_MEM"] = "invalid-after-first-replica"
            return SimpleNamespace(tokenizer=None, processor=None), None, None, {}

        namespace = dict(
            ttnn=self.loader.runtime,
            create_submeshes=lambda *a: ["mesh0", "mesh1"],
            get_local_submesh_indices=lambda meshes: [0, 1],
            create_tt_model=create_model,
            create_tt_page_table=lambda **kw: None,
            Workload=type("Workload", (), {}),
        )
        prepare = load_function(DEMO, "prepare_generator_args", namespace)
        os.environ["AUTO_SHARD_ACT_MEM"] = "l1"
        os.environ["AUTO_SHARD_ATTENTION_MEM"] = "dram"
        prepare(2, 2, None, False, 2, None, 1024, {}, False, None, False, False)
        self.assertEqual(len(policies), 2)
        self.assertIs(policies[0], policies[1])
        self.assertEqual(policies[0].memory, "l1")
        self.assertEqual(policies[0].as_dict(), dict(residual="l1", attention="dram", mlp="l1"))

    def test_common_factory_sets_explicit_policy_before_constructing_transformer(self):
        import sys
        seen = []
        policy = ActivationResidency("l1")
        sys.modules["models.tt_transformers.tt.model_config"].ModelArgs = lambda *a, **kw: SimpleNamespace(
            weight_cache_path=lambda dtype: None,
        )
        sys.modules["models.tt_transformers.tt.model"].Transformer = lambda **kw: (
            seen.append(kw["args"].auto_shard_residency) or SimpleNamespace(layers=[])
        )
        prefetcher = SimpleNamespace(Prefetcher=Mock())
        with patch.dict(sys.modules, {"models.tt_transformers.tt.prefetcher": prefetcher}):
            create = load_function(COMMON, "create_tt_model", dict(
                ttnn=self.loader.runtime, PagedAttentionConfig=object,
            ))
            create(None, False, 1, None, 1024, state_dict={"loaded": True}, auto_shard_residency=policy)
        self.assertEqual(seen, [policy])

    def test_joint_plan_reaches_model_with_selected_local_policy(self):
        import sys

        observed = []
        policy = ActivationResidency("l1")
        plan = SimpleNamespace(local=SimpleNamespace(policy=policy), attention="attn", mlp="mlp")
        sys.modules["models.tt_transformers.tt.model_config"].ModelArgs = lambda *a, **kw: SimpleNamespace(
            weight_cache_path=lambda dtype: None,
        )
        sys.modules["models.tt_transformers.tt.model"].Transformer = lambda **kw: (
            observed.append((kw["args"].auto_shard_joint_plan, kw["args"].auto_shard_residency,
                             kw["args"].auto_shard_residency_explicit)) or SimpleNamespace(layers=[])
        )
        prefetcher = SimpleNamespace(Prefetcher=Mock())
        with patch.dict(sys.modules, {"models.tt_transformers.tt.prefetcher": prefetcher}):
            create = load_function(COMMON, "create_tt_model", dict(ttnn=self.loader.runtime,
                                                                    PagedAttentionConfig=object))
            create(None, False, 1, None, 1024, state_dict={"loaded": True},
                   auto_shard_residency=ActivationResidency(), auto_shard_residency_explicit=False,
                   auto_shard_joint_plan=plan)
        self.assertEqual(observed, [(plan, policy, False)])

    def test_host_rejects_invalid_role_override_before_setup(self):
        import sys
        config = sys.modules["models.tt_transformers.tt.model_config"]
        config.ModelArgs = Mock(side_effect=AssertionError("No model setup expected"))
        prepare = load_function(DEMO, "_prepare_auto_shard_run", {})
        os.environ["AUTO_SHARD_ATTENTION_MEM"] = "invalid"
        with self.assertRaises(ValueError):
            prepare({})
        config.ModelArgs.assert_not_called()
