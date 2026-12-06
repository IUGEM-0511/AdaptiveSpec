import unittest

from diagnose_frozen_mismatch import first_difference, locate_emitting_round


class MismatchLocatorTests(unittest.TestCase):
    def test_discarded_bonus_is_not_an_emitted_token(self):
        # Round 1 verifies two positions but rejects its draft, emitting only one.
        trace = [
            {"prefix_length": 5, "drafted": 1, "accepted": 0,
             "emitted": 1, "emitted_token_ids": [10], "confirmed_length": 6},
            {"prefix_length": 6, "drafted": 1, "accepted": 0,
             "emitted": 1, "emitted_token_ids": [20], "confirmed_length": 7},
        ]
        self.assertEqual(locate_emitting_round(trace, 5, 2), 2)

    def test_accepted_bonus_belongs_to_current_round(self):
        trace = [{"prefix_length": 5, "emitted": 2,
                  "emitted_token_ids": [10, 20], "confirmed_length": 7}]
        self.assertEqual(locate_emitting_round(trace, 5, 1), 1)
        self.assertEqual(locate_emitting_round(trace, 5, 2), 1)

    def test_invalid_or_missing_positions_are_rejected(self):
        with self.assertRaises(ValueError):
            locate_emitting_round([], 5, 1)
        with self.assertRaises(ValueError):
            locate_emitting_round([], 5, 0)
        with self.assertRaises(ValueError):
            locate_emitting_round([{"prefix_length": 6, "emitted": 1,
                                   "emitted_token_ids": [10], "confirmed_length": 7}], 5, 1)

    def test_first_difference_handles_lengths(self):
        self.assertIsNone(first_difference([1, 2], [1, 2]))
        self.assertEqual(first_difference([1, 2], [1, 3]), 2)
        self.assertEqual(first_difference([1, 2], [1]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
