import unittest

from audit_frozen_evaluation import classify_output, compare_tokens, summarize


class FrozenAuditTests(unittest.TestCase):
    def test_exact_match(self):
        row = classify_output([1, 2, 9], [1, 2, 9], 3, 8)
        self.assertEqual(row["status"], "exact_match")
        self.assertIsNone(row["first_difference_new_token_1based"])

    def test_token_difference_is_not_a_runtime_error(self):
        row = classify_output([1, 2, 9], [1, 3, 9], 3, 8)
        self.assertEqual(row["status"], "token_mismatch")
        self.assertEqual(row["first_difference_new_token_1based"], 2)
        self.assertEqual(row["reference_token_at_difference"], 2)
        self.assertEqual(row["actual_token_at_difference"], 3)

    def test_shorter_output(self):
        row = compare_tokens([1, 2, 9], [1, 2])
        self.assertEqual(row["difference_kind"], "length")
        self.assertEqual(row["first_difference_new_token_1based"], 3)
        self.assertIsNone(row["actual_token_at_difference"])

    def test_longer_output(self):
        row = compare_tokens([1, 2], [1, 2, 9])
        self.assertEqual(row["difference_kind"], "length")
        self.assertIsNone(row["reference_token_at_difference"])

    def test_accounting_error_takes_precedence(self):
        row = classify_output([1, 2], [1, 3], 7, 8)
        self.assertEqual(row["status"], "structural_error")
        self.assertFalse(row["accounting_match"])

    def test_budget_and_prompt_errors_are_fatal_categories(self):
        self.assertEqual(classify_output([1, 2], [1, 2], 2, 1)["status"], "structural_error")
        self.assertEqual(classify_output([1], [1], 1, 8, False)["status"], "structural_error")

    def test_mismatch_does_not_prevent_next_comparison(self):
        rows = [classify_output([1, 2], output, 2, 8) for output in ([1, 3], [1, 2])]
        self.assertEqual([r["status"] for r in rows], ["token_mismatch", "exact_match"])

    def test_partial_summary_preserves_errors_and_unexecuted(self):
        report = {
            "methods": ["hf_target", "manual_target", "spec_k1"], "expected_cases": 2,
            "cases": [{"methods": [
                {"name": "manual_target", "status": "exact_match"},
                {"name": "spec_k1", "status": "token_mismatch"},
            ]}, {"methods": [{"name": "manual_target", "status": "runtime_error"}]}],
        }
        counts = summarize(report)
        self.assertEqual(counts["attempted"], 3)
        self.assertEqual(counts["exact_match"], 1)
        self.assertEqual(counts["token_mismatch"], 1)
        self.assertEqual(counts["errors"], 1)
        self.assertEqual(counts["not_executed"], 1)
        self.assertEqual(counts["by_method"]["spec_k1"]["not_executed"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
