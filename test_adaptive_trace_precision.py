import copy
import unittest

from adaptive_trace_precision import validate_pair


def pair():
    common = dict(complete=True, prefix_matches_reference=True, experiment="fixed_trajectory_precision_v1",
        manifest_sha256="freeze", source_report_sha256="source", script_sha256="script", event_plan_sha256="plan",
        case_id="eval_06", method="online4", difference_new_token_1based=2, reference_token=20,
        recorded_actual_token=30, selected_event={"call": 1}, prompt_token_ids=[1, 2], reference_prefix_token_ids=[1, 2, 10],
        capture={"cache_before_length": 0}, environment={"float32_matmul_precision": "highest"},
        verified_calls=[dict(call=1, stage="speculative", round=1, first_new_token=1, expected=[10, 30], observed=[10, 30], match=True)])
    return dict(copy.deepcopy(common), dtype="fp16"), dict(copy.deepcopy(common), dtype="fp32")


class PrecisionPairTests(unittest.TestCase):
    def test_matching_pair(self):
        validate_pair(*pair())

    def test_prediction_drift_is_allowed(self):
        a, b = pair()
        b["verified_calls"][0].update(observed=[11, 40], match=False)
        validate_pair(a, b)

    def test_incomplete_or_wrong_prefix_rejected(self):
        for key in ("complete", "prefix_matches_reference"):
            a, b = pair()
            b[key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_pair(a, b)

    def test_different_conditions_rejected(self):
        for key in ("source_report_sha256", "manifest_sha256", "script_sha256", "event_plan_sha256", "reference_prefix_token_ids", "method"):
            a, b = pair()
            b[key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_pair(a, b)

    def test_wrong_precision_rejected(self):
        a, b = pair()
        b["dtype"] = "fp16"
        with self.assertRaises(ValueError):
            validate_pair(a, b)

    def test_changed_call_or_missing_call_rejected(self):
        a, b = pair()
        b["verified_calls"][0]["expected"] = [10, 99]
        with self.assertRaises(ValueError):
            validate_pair(a, b)
        a, b = pair()
        b["verified_calls"] = []
        with self.assertRaises(ValueError):
            validate_pair(a, b)


if __name__ == "__main__":
    unittest.main()
