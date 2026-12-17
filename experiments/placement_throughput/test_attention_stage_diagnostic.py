"""Keep stage diagnostics honest about inputs, alignment and numerical gates."""

import unittest

import torch

from experiments.placement_throughput.attention_stage_diagnostic import compare_stages


class AttentionStageComparisonTest(unittest.TestCase):
    def test_reports_first_divergence_without_discarding_later_evidence(self):
        x = torch.arange(32, dtype=torch.float32)
        baseline = {"input": x, "qkv": x, "output": x}
        actual = {"input": x.clone(), "qkv": x + 10, "output": x * 2}
        result = compare_stages(baseline, actual)
        self.assertEqual(result["first_failed_stage"]["stage"], "qkv")
        self.assertEqual(len(result["stages"]), 3)

    def test_rejects_mismatched_inputs_and_stage_sequences(self):
        x = torch.arange(32, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "inputs differ"):
            compare_stages({"input": x}, {"input": x + 1})
        with self.assertRaisesRegex(RuntimeError, "sequence"):
            compare_stages({"input": x}, {"other": x})
        with self.assertRaisesRegex(RuntimeError, "sequence"):
            compare_stages({}, {})

    def test_exact_stages_pass_and_nonfinite_stages_reject(self):
        x = torch.arange(32, dtype=torch.float32)
        self.assertIsNone(compare_stages({"input": x}, {"input": x.clone()})["first_failed_stage"])
        bad = x.clone()
        bad[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            compare_stages({"input": x, "output": x}, {"input": x, "output": bad})

    def test_batch1_decode_ignores_only_inactive_padded_rows(self):
        baseline = torch.zeros(1, 1, 32, 64)
        actual = baseline.clone()
        baseline[0, 0, 9, 7] = float("nan")
        actual[0, 0, 18, 13] = float("inf")
        result = compare_stages({"010/nlp_concat_heads_decode": baseline}, {"010/nlp_concat_heads_decode": actual})
        self.assertIsNone(result["first_failed_stage"])
        actual[0, 0, 0, 13] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            compare_stages({"010/nlp_concat_heads_decode": baseline}, {"010/nlp_concat_heads_decode": actual})

    def test_head_axis_of_size_32_is_not_batch_padding(self):
        baseline = torch.zeros(1, 1, 32, 128)
        actual = baseline.clone()
        actual[0, 0, 31, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            compare_stages({"004/nlp_create_qkv_heads_decode/0": baseline}, {"004/nlp_create_qkv_heads_decode/0": actual})


if __name__ == "__main__":
    unittest.main()
