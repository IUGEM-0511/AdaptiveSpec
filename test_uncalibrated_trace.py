import copy
import unittest

from adaptive_trace_precision import build_events, locate_event, normalize_diagnostics


def fixture():
    # First draft is rejected. Second is accepted, followed by a bonus.
    return {"trace": [
        dict(round=1, prefix_length=3, target_cache_start=0, target_cache_end=3,
            drafted=1, draft_token_ids=[99], emitted=1, emitted_token_ids=[10], confirmed_length=4),
        dict(round=2, prefix_length=4, target_cache_start=3, target_cache_end=5,
            drafted=1, draft_token_ids=[20], emitted=2, emitted_token_ids=[20, 30], confirmed_length=6),
    ]}


class UncalibratedTraceTests(unittest.TestCase):
    def test_no_extra_calibration_call(self):
        normalized = normalize_diagnostics(3, fixture(), "spec_k1")
        events = build_events(3, normalized, [10, 20, 30])
        self.assertEqual(len(events), 2)
        self.assertEqual(normalized["calibration_steps"], [])
        self.assertEqual(events[0]["cache_before"], 0)
        self.assertEqual(events[0]["stage"], "speculative")

    def test_rejected_unused_bonus_not_located(self):
        events = build_events(3, normalize_diagnostics(3, fixture(), "spec_k1"), [10, 20, 30])
        self.assertEqual(locate_event(events, 2)["call"], 2)
        self.assertEqual(locate_event(events, 3)["call"], 2)

    def test_nonempty_initial_cache_rejected(self):
        data = fixture()
        data["trace"][0]["target_cache_start"] = 1
        with self.assertRaises(ValueError):
            normalize_diagnostics(3, data, "spec_k1")

    def test_wrong_stage_length_and_round_rejected(self):
        for key, value in [("mode", "target_only"), ("drafted", 2), ("round", 5)]:
            data = fixture()
            data["trace"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                normalize_diagnostics(3, data, "spec_k1")

    def test_mixed_and_empty_schema_rejected(self):
        data = fixture()
        data["calibration_steps"] = []
        for item in [data, {"trace": []}, {}]:
            with self.assertRaises(ValueError):
                normalize_diagnostics(3, item, "spec_k1")

    def test_source_not_modified(self):
        data = fixture()
        original = copy.deepcopy(data)
        normalized = normalize_diagnostics(3, data, "spec_k1")
        normalized["continuation_trace"][0]["draft_token_ids"][0] = 123
        self.assertEqual(data, original)

    def test_adaptive_schema_preserved(self):
        data = dict(prompt_tokens=3, calibration_steps=[dict(step=1, token_id=10,
            cache_before=0, cache_after=3, confirmed_length=4)], calibration_token_ids=[10],
            calibration_generated_tokens=1, continuation_trace=[])
        normalized = normalize_diagnostics(3, data, "online4")
        self.assertEqual(normalized, data)
        self.assertEqual(build_events(3, normalized, [10])[0]["stage"], "calibration")

    def test_wrong_method_schema_rejected(self):
        with self.assertRaises(ValueError):
            normalize_diagnostics(3, fixture(), "online4")
        with self.assertRaises(ValueError):
            normalize_diagnostics(3, fixture(), "unknown")


if __name__ == "__main__":
    unittest.main()
