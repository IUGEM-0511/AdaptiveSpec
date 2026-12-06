import unittest

from benchmark_online_adaptive import effective_costs


class OnlineAccountingTests(unittest.TestCase):
    def setUp(self):
        self.times = {
            "hf_target": 1.0,
            "manual_target": 0.9,
            "spec_k1": 1.1,
            "external_adaptive": 0.8,
            "online_adaptive": 0.85,
        }

    def test_charge_external_only(self):
        row = effective_costs(self.times, 10.0, 5)
        self.assertAlmostEqual(row["seconds_per_request"]["external_adaptive"], 2.8)
        for name in ("hf_target", "manual_target", "spec_k1", "online_adaptive"):
            self.assertEqual(row["seconds_per_request"][name], self.times[name])
        self.assertAlmostEqual(row["estimated_total_seconds"]["external_adaptive"], 14.0)
        self.assertAlmostEqual(row["estimated_total_seconds"]["online_adaptive"], 4.25)

    def test_online_is_not_charged_again_at_different_counts(self):
        for count in (1, 5, 1000):
            row = effective_costs(self.times, 20.0, count)
            self.assertEqual(row["seconds_per_request"]["online_adaptive"], 0.85)
        self.assertEqual(self.times["external_adaptive"], 0.8)

    def test_zero_external_cost(self):
        row = effective_costs(self.times, 0.0, 1)
        self.assertEqual(row["seconds_per_request"], self.times)

    def test_invalid_inputs(self):
        for count in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                effective_costs(self.times, 1.0, count)
        for cost in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                effective_costs(self.times, cost, 1)
        with self.assertRaises(ValueError):
            effective_costs({"hf_target": 1.0}, 0.0, 1)
        with self.assertRaises(ValueError):
            effective_costs({**self.times, "online_adaptive": 0.0}, 0.0, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
