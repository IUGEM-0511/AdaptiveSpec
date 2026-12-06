import unittest
from unittest.mock import patch

import torch

import delayed_adaptive as delayed
import speculative_decode_cached as cached
from test_online_adaptive import RecordingModel, StepClock
from test_speculative_cached import ToyCache
from test_speculative_decode import BOS, EOS, draft_rule


class DelayedEntryTests(unittest.TestCase):
    def run_case(self, sequence, limit=32, threshold=8, gate=8, wrong=False):
        def rule(prefix):
            position = len(prefix) - 1
            if prefix != [BOS] + sequence[:position]:
                return 8
            return sequence[position] if position < len(sequence) else EOS

        draft = RecordingModel(draft_rule([8] * 40 if wrong else sequence))
        target = RecordingModel(rule)
        caches = []

        def make_cache(config=None):
            cache = ToyCache(config)
            caches.append(cache)
            return cache

        with patch.object(cached, "DynamicCache", side_effect=make_cache):
            with patch.object(delayed.time, "perf_counter", side_effect=StepClock()):
                ids, info = delayed.delayed_adaptive_greedy(
                    draft, target, torch.tensor([[BOS]]), {EOS},
                    max_new_tokens=limit, switch_after_tokens=threshold,
                    min_remaining_tokens=gate,
                )
        expected = [BOS] + sequence[:limit]
        self.assertEqual(ids[0].tolist(), expected)
        self.assertEqual(info["calibration_generated_tokens"] + sum(
            r["emitted"] for r in info["continuation_trace"]
        ), len(expected) - 1)
        for cache in caches:
            self.assertEqual(cache.tokens, expected[:len(cache.tokens)])
        if caches:
            self.assertEqual(caches[0].tokens, expected[:-1])
            self.assertTrue(all(obj is caches[0] for obj in target.cache_objects))
        return draft, target, caches, info

    def test_short_answer_never_starts_draft(self):
        draft, _, caches, info = self.run_case([1, 2, 3, 4, 5, 6, EOS])
        self.assertFalse(draft.calls)
        self.assertEqual(len(caches), 1)
        self.assertFalse(info["draft_started"])

    def test_eos_exactly_at_threshold(self):
        draft, _, _, info = self.run_case([1, 2, 3, EOS], threshold=4)
        self.assertFalse(draft.calls)
        self.assertEqual(info["entry_reason"], "ended_before_entry")

    def test_late_handoff_reuses_target_prefix(self):
        sequence = [1, 2, 3, 4, 5, 6, 7] * 2 + [EOS]
        draft, target, caches, info = self.run_case(sequence)
        self.assertEqual(len(caches), 2)
        self.assertEqual(draft.calls[0]["incoming"], [BOS] + sequence[:8])
        self.assertEqual(target.calls[8]["before"], [BOS] + sequence[:7])
        self.assertEqual(target.calls[8]["incoming"], sequence[7:9])
        self.assertEqual(info["cost_sample_positions"], [6, 7, 8])
        self.assertAlmostEqual(info["calibration_decode_seconds_per_token"], 0.04)

    def test_gate_finishes_with_same_cache_without_draft(self):
        sequence = [1, 2, 3, 4, 5, 6, 7, EOS]
        draft, target, caches, info = self.run_case(sequence, limit=8, threshold=4, gate=5)
        self.assertFalse(draft.calls)
        self.assertEqual(len(caches), 1)
        self.assertEqual(len(target.calls), 8)
        self.assertEqual(info["entry_reason"], "insufficient_remaining_budget")

    def test_equal_gate_allows_entry(self):
        _, _, _, info = self.run_case([1, 2, 3, 4, 5, 6, 7, EOS], limit=8, threshold=4, gate=4)
        self.assertTrue(info["draft_started"])

    def test_rejection_after_delayed_entry(self):
        sequence = [1, 2, 3, 4, 5, 6, 7] * 2 + [EOS]
        _, _, _, info = self.run_case(sequence, wrong=True)
        self.assertEqual(info["continuation_trace"][0]["accepted"], 0)
        self.assertEqual(info["continuation_trace"][0]["emitted_token_ids"], [2])

    def test_budget_ends_before_entry(self):
        draft, target, _, info = self.run_case([1, 2, 3, EOS], limit=2)
        self.assertEqual(len(target.calls), 2)
        self.assertFalse(draft.calls)
        self.assertEqual(info["stop_reason"], "length_limit")

    def test_zero_budget_and_invalid_thresholds(self):
        draft, target, caches, _ = self.run_case([1, EOS], limit=0)
        self.assertFalse(draft.calls or target.calls or caches)
        for threshold, gate in [(3, 8), (4, 0), (True, 8)]:
            with self.assertRaises(ValueError):
                delayed.delayed_adaptive_greedy(
                    None, None, torch.tensor([[BOS]]), {EOS},
                    switch_after_tokens=threshold, min_remaining_tokens=gate,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
