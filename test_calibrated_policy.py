import unittest

from adaptive_policy import AdaptiveDraftController


class CalibratedPolicyTests(unittest.TestCase):
    def test_prefill_does_not_contaminate_estimate(self):
        policy = AdaptiveDraftController(0.04, skip_initial_rounds=1)
        policy.observe(10.0, 1)
        self.assertIsNone(policy.estimated_speedup())
        self.assertEqual(policy.choose_draft_length(), 1)
        for _ in range(3):
            policy.observe(0.06, 2)
        self.assertAlmostEqual(policy.estimated_speedup(), 0.04 / 0.03)
        state = policy.snapshot()
        self.assertEqual(state["received_rounds"], 4)
        self.assertEqual(state["skipped_rounds"], 1)
        self.assertEqual(state["observed_rounds"], 3)
        self.assertEqual(policy.choose_draft_length(), 1)

    def test_three_decode_observations_are_required(self):
        policy = AdaptiveDraftController(0.04, skip_initial_rounds=1)
        policy.observe(1.0, 1)
        for _ in range(2):
            policy.observe(0.07, 1)
        self.assertEqual(policy.choose_draft_length(), 1)
        policy.observe(0.07, 1)
        self.assertEqual(policy.choose_draft_length(), 0)

    def test_invalid_skipped_sample_does_not_consume_skip(self):
        policy = AdaptiveDraftController(0.04, skip_initial_rounds=1)
        with self.assertRaises(ValueError):
            policy.observe(float("nan"), 1)
        self.assertEqual(policy.snapshot()["received_rounds"], 0)
        policy.observe(0.1, 1)
        self.assertEqual(policy.snapshot()["skipped_rounds"], 1)
        self.assertIsNone(policy.estimated_speedup())

    def test_invalid_skip_configuration(self):
        for value in (-1, 0.5, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AdaptiveDraftController(0.04, skip_initial_rounds=value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
