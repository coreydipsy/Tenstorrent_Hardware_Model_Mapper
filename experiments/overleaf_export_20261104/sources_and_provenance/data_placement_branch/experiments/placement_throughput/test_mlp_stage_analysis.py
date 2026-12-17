import copy
import unittest

from experiments.placement_throughput.summarize_mlp_stages import timeline, union_length


class StageAnalysisTests(unittest.TestCase):
    def programs(self):
        return [
            dict(
                chip=0,
                runtime_id=operation,
                trace_id=1,
                trace_counter=replay,
                analyses={"DEVICE KERNEL DURATION [ns]": dict(start_cycle=start, end_cycle=start + 10, duration_ns=20)},
            )
            for replay in range(2)
            for operation, start in enumerate((30 * replay, 30 * replay + 8))
        ]

    def test_overlapping_kernels_are_not_double_counted(self):
        self.assertEqual(union_length([(0, 10), (8, 18), (30, 40)]), 28)
        result = timeline(self.programs(), 2, 2)
        self.assertAlmostEqual(result["kernel_union_us_per_replay"], 0.036)
        self.assertAlmostEqual(result["kernel_sum_us_per_replay"], 0.040)
        self.assertAlmostEqual(result["device_span_us_per_replay"], 0.048)
        self.assertEqual(result["inter_replay_gaps_us"], [0.024])

    def test_missing_program_and_missing_replay_fail_coverage(self):
        for programs in (self.programs()[:-1], self.programs()[:2]):
            with self.assertRaisesRegex(ValueError, "coverage"):
                timeline(programs, 2, 2)

    def test_duplicate_native_events_cannot_count_as_coverage(self):
        programs = self.programs()
        programs[-1] = copy.deepcopy(programs[-2])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            timeline(programs, 2, 2)

    def test_invalid_clock_scale_and_timestamps_are_rejected(self):
        programs = self.programs()
        programs[0]["analyses"]["DEVICE KERNEL DURATION [ns]"]["duration_ns"] = 40
        with self.assertRaisesRegex(ValueError, "clock"):
            timeline(programs, 2, 2)
        programs = self.programs()
        programs[0]["analyses"]["DEVICE KERNEL DURATION [ns]"]["start_cycle"] = 2**64 - 1
        with self.assertRaisesRegex(ValueError, "timestamp"):
            timeline(programs, 2, 2)


if __name__ == "__main__":
    unittest.main()
