import unittest

from benchmark_adaptive import cost_accounting


class CostAccountingTests(unittest.TestCase):
    def test_calibration_is_charged_once(self):
        row = cost_accounting(10.0, 1.0, 2.0, 5)
        self.assertEqual(row["adaptive_total_seconds_estimate"], 15.0)
        self.assertEqual(row["baseline_total_seconds_estimate"], 10.0)
        self.assertEqual(row["adaptive_seconds_per_request_with_calibration"], 3.0)
        self.assertAlmostEqual(row["speedup_including_calibration"], 2 / 3)

    def test_equal_total_is_not_strictly_faster(self):
        row = cost_accounting(10.0, 1.0, 2.0, 10)
        self.assertEqual(row["speedup_including_calibration"], 1.0)
        self.assertEqual(row["strict_break_even_requests_estimate"], 11)

    def test_slower_requests_never_amortize_to_a_win(self):
        row = cost_accounting(10.0, 2.0, 1.0, 1000)
        self.assertIsNone(row["strict_break_even_requests_estimate"])
        self.assertLess(row["speedup_including_calibration"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
