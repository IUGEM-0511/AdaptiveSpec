import unittest
from unittest.mock import patch

import torch

import online_adaptive as online
import speculative_decode_cached as cached
from test_speculative_cached import CachedToyModel, ToyCache
from test_speculative_decode import BOS, EOS, draft_rule, target_rule


class RecordingModel(CachedToyModel):
    def __init__(self, rule):
        super().__init__(rule)
        self.cache_objects = []

    def __call__(self, *args, **kwargs):
        self.cache_objects.append(kwargs.get("cache"))
        return super().__call__(*args, **kwargs)


class StepClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.04
        return self.now


class OnlineAdaptiveTests(unittest.TestCase):
    def run_case(self, sequence, limit=16, calibration=1, wrong_draft=False):
        draft = RecordingModel(draft_rule([8] * 20 if wrong_draft else sequence))
        target = RecordingModel(target_rule(sequence))
        caches = []

        def make_cache(config=None):
            result = ToyCache(config)
            caches.append(result)
            return result

        with patch.object(cached, "DynamicCache", side_effect=make_cache):
            with patch.object(online.time, "perf_counter", side_effect=StepClock()):
                result, info = online.online_adaptive_greedy(
                    draft, target, torch.tensor([[BOS]]), {EOS},
                    max_new_tokens=limit, calibration_decode_steps=calibration,
                    draft_length=1, verbose=False,
                )
        expected = [BOS] + sequence[:limit]
        self.assertEqual(result[0].tolist(), expected)
        for cache in caches:
            self.assertEqual(cache.tokens, expected[:len(cache.tokens)])
        if caches:
            self.assertEqual(caches[0].tokens, expected[:-1])
            self.assertTrue(all(obj is caches[0] for obj in target.cache_objects))
        self.assertEqual(
            info["calibration_generated_tokens"]
            + sum(r["emitted"] for r in info["continuation_trace"]),
            len(expected) - 1,
        )
        return draft, target, caches, info

    def test_handoff_reuses_same_cache_and_tokens(self):
        """同一目标缓存直接续算，首轮目标验证不重复处理提示。"""
        draft, target, caches, info = self.run_case([1, 2, 3, 4, 5, 6, 7, EOS])
        self.assertEqual(len(caches), 2)
        self.assertTrue(info["continuation_started"])
        self.assertEqual(info["calibration_token_ids"], [1, 2])
        self.assertAlmostEqual(info["calibration_decode_seconds_per_token"], 0.04)
        self.assertEqual(info["handoff_target_cache_length"], 2)
        self.assertEqual(target.calls[2]["before"], [BOS, 1])
        self.assertEqual(target.calls[2]["incoming"], [2, 3])
        self.assertEqual(target.calls[2]["logits_to_keep"], 0)
        self.assertEqual(draft.calls[0]["incoming"], [BOS, 1, 2])
        self.assertTrue(all(obj is caches[1] for obj in draft.cache_objects))
        self.assertEqual(info["controller_final"]["skipped_rounds"], 1)

    def test_rejection_after_handoff_cleans_cache(self):
        """交接后拒绝错误草稿，保持校准前缀并继续正确生成。"""
        _, _, caches, info = self.run_case(
            [1, 2, 3, 4, 5, 6, 7, EOS], wrong_draft=True
        )
        first = info["continuation_trace"][0]
        self.assertEqual(first["accepted"], 0)
        self.assertEqual(first["emitted_token_ids"], [3])
        self.assertEqual(caches[0].crops[0]["before"], [BOS, 1, 2, 8])
        self.assertEqual(caches[0].crops[0]["after"], [BOS, 1, 2])
        self.assertTrue(any(r["mode"] == "target_only" for r in info["continuation_trace"]))

    def test_first_token_eos_never_calls_draft(self):
        draft, target, caches, info = self.run_case([EOS])
        self.assertEqual(len(target.calls), 1)
        self.assertEqual(len(caches), 1)
        self.assertFalse(draft.calls)
        self.assertIsNone(info["calibration_decode_seconds_per_token"])
        self.assertFalse(info["continuation_started"])

    def test_eos_during_calibration(self):
        draft, target, _, info = self.run_case([1, EOS], calibration=3)
        self.assertEqual(len(target.calls), 2)
        self.assertFalse(draft.calls)
        self.assertEqual(info["stop_reason"], "eos")

    def test_budget_exhausted_during_calibration(self):
        draft, target, _, info = self.run_case([1, 2, 3, EOS], limit=2, calibration=3)
        self.assertEqual(len(target.calls), 2)
        self.assertFalse(draft.calls)
        self.assertEqual(info["stop_reason"], "length_limit")

    def test_remaining_budget_excludes_calibration_tokens(self):
        _, _, _, info = self.run_case([1, 2, 3, 4, EOS], limit=3)
        self.assertEqual(info["calibration_generated_tokens"], 2)
        self.assertEqual(sum(r["emitted"] for r in info["continuation_trace"]), 1)

    def test_zero_budget_calls_no_model(self):
        draft, target, caches, _ = self.run_case([1, EOS], limit=0)
        self.assertFalse(draft.calls)
        self.assertFalse(target.calls)
        self.assertFalse(caches)

    def test_wrong_cache_length_is_rejected(self):
        model = RecordingModel(target_rule([1, 2, EOS]))
        cache = ToyCache()
        cache.tokens = [BOS]
        with self.assertRaises(ValueError):
            cached.speculative_greedy_cached(
                model, model, torch.tensor([[BOS, 1, 2]]), {EOS},
                initial_target_cache=cache, verbose=False,
            )
        self.assertFalse(model.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
