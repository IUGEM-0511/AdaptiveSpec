import copy
import unittest

from target_prefix_precision import compare_identity, reference_prefix


class PrefixPrecisionTests(unittest.TestCase):
    def test_prefix_excludes_token_being_predicted(self):
        self.assertEqual(reference_prefix([10, 11], [20, 21, 22], 3), [10, 11, 20, 21])
        self.assertEqual(reference_prefix([10, 11], [20], 1), [10, 11])

    def test_invalid_position_is_rejected(self):
        for position in (0, -1, 4, True):
            with self.assertRaises(ValueError):
                reference_prefix([10], [20, 21, 22], position)

    def test_matching_reports_are_accepted(self):
        a = {"dtype": "fp16", "complete": True, "comparison_identity": {"prefix_token_ids": [1, 2], "revision": "fixed"}}
        b = copy.deepcopy(a)
        b["dtype"] = "fp32"
        compare_identity(a, b)

    def test_changed_prefix_or_incomplete_run_is_rejected(self):
        a = {"dtype": "fp16", "complete": True, "comparison_identity": {"prefix_token_ids": [1, 2]}}
        b = {"dtype": "fp32", "complete": True, "comparison_identity": {"prefix_token_ids": [1, 3]}}
        with self.assertRaises(ValueError):
            compare_identity(a, b)
        b["comparison_identity"] = a["comparison_identity"]
        b["complete"] = False
        with self.assertRaises(ValueError):
            compare_identity(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
