import copy
import unittest

from diagnose_adaptive_trace import build_events, first_difference, locate_event


def fixture():
    # Prompt=3. Cal emits 10. Spec rejects 99 and emits 20.
    # Next spec accepts 30 and emits bonus 40. Target-only then emits 50.
    rows = [
        dict(round=1, mode="speculative", prefix_length=4, target_cache_start=3, target_cache_end=4, drafted=1, draft_token_ids=[99], emitted=1, emitted_token_ids=[20], confirmed_length=5),
        dict(round=2, mode="speculative", prefix_length=5, target_cache_start=4, target_cache_end=6, drafted=1, draft_token_ids=[30], emitted=2, emitted_token_ids=[30, 40], confirmed_length=7),
        dict(round=3, mode="target_only", prefix_length=7, target_cache_start=6, target_cache_end=7, drafted=0, emitted=1, emitted_token_ids=[50], confirmed_length=8),
    ]
    data = dict(prompt_tokens=3, calibration_steps=[dict(step=1, token_id=10, cache_before=0, cache_after=3, confirmed_length=4)], calibration_generated_tokens=1, calibration_token_ids=[10], continuation_trace=rows)
    return data, [10, 20, 30, 40, 50]


class AdaptiveTraceDiagnosticTests(unittest.TestCase):
    def events(self):
        data, output = fixture()
        return build_events(3, data, output)

    def test_calibration_is_part_of_output(self):
        event = locate_event(self.events(), 1)
        self.assertEqual((event["stage"], event["call"]), ("calibration", 1))

    def test_discarded_bonus_does_not_capture_next_token(self):
        event = locate_event(self.events(), 3)
        self.assertEqual((event["round"], event["call"]), (2, 3))

    def test_accepted_bonus_belongs_to_same_call(self):
        self.assertEqual(locate_event(self.events(), 4)["call"], 3)

    def test_fallback_with_no_draft_ids(self):
        event = locate_event(self.events(), 5)
        self.assertEqual(event["stage"], "target_only")
        self.assertEqual(event["cache_before"], 6)

    def test_wrong_output_rejected(self):
        data, output = fixture()
        output[2] = 999
        with self.assertRaises(ValueError):
            build_events(3, data, output)

    def test_corrupt_cache_and_prefix_rejected(self):
        data, output = fixture()
        for field, value in [("target_cache_start", 0), ("target_cache_end", 99), ("prefix_length", 99), ("confirmed_length", 99), ("emitted", 2)]:
            with self.subTest(field=field):
                changed = copy.deepcopy(data)
                changed["continuation_trace"][0][field] = value
                with self.assertRaises(ValueError):
                    build_events(3, changed, output)

    def test_invalid_or_missing_position(self):
        for position in [0, -1, True, 1.5, 6]:
            with self.subTest(position=position), self.assertRaises(ValueError):
                locate_event(self.events(), position)

    def test_first_difference_including_lengths(self):
        self.assertIsNone(first_difference([1, 2], [1, 2]))
        self.assertEqual(first_difference([1, 2], [1, 3]), 2)
        self.assertEqual(first_difference([1], [1, 2]), 2)


if __name__ == "__main__":
    unittest.main()
