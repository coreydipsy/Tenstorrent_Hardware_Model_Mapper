import math
import unittest

import torch

from experiments.placement_throughput.teacher_forced_nll import (
    NLLAccumulator,
    aggregate,
    compare,
    compare_many,
    evaluate_sequences,
    evaluate_steps,
)


class TeacherForcedNLLTests(unittest.TestCase):
    def test_streaming_nll_matches_reference(self):
        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        result = evaluate_steps([(logits[:1], 0), (logits[1:], 1)])
        expected = -math.log(math.exp(2.0) / (math.exp(2.0) + 1.0))
        self.assertAlmostEqual(result["average_nll"], expected)

    def test_optional_scalar_token_trajectory_and_multi_sequence_pooling(self):
        sequence = [(torch.tensor([[2.0, 0.0]]), 0), (torch.tensor([[0.0, 2.0]]), 1)]
        result = evaluate_sequences([sequence], record_token_nll=True)[0]
        self.assertEqual(len(result["token_nlls"]), 2)
        self.assertAlmostEqual(sum(result["token_nlls"]), result["nll_sum"])
        pooled = aggregate([result, result])
        self.assertEqual(pooled["sequence_count"], 2)
        self.assertEqual(pooled["token_count"], 4)
        compared = compare_many([result], [result])
        self.assertEqual(compared["pooled"]["perplexity_ratio"], 1.0)
        self.assertEqual(compared["pooled"]["token_nll_delta_max_abs"], 0.0)
        expected = -math.log(math.exp(2.0) / (math.exp(2.0) + 1.0))
        self.assertAlmostEqual(result["perplexity"], math.exp(expected))
        self.assertEqual(result["token_count"], 2)

    def test_rejects_bad_targets_and_batch_shapes(self):
        accumulator = NLLAccumulator()
        with self.assertRaises(ValueError):
            accumulator.update(torch.zeros(2, 4), [0])
        with self.assertRaises(ValueError):
            accumulator.update(torch.zeros(1, 4), [4])

    def test_comparison_reports_quality_delta(self):
        reference = dict(nll_sum=2.0, token_count=2, average_nll=1.0, perplexity=math.e)
        candidate = dict(nll_sum=2.4, token_count=2, average_nll=1.2, perplexity=math.exp(1.2))
        result = compare(reference, candidate)
        self.assertAlmostEqual(result["average_nll_delta"], 0.2)
        self.assertAlmostEqual(result["perplexity_ratio"], math.exp(0.2))


if __name__ == "__main__":
    unittest.main()
