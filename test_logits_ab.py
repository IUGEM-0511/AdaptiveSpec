import unittest
from unittest.mock import patch

import torch

import speculative_decode_cached as implementation
from test_speculative_cached import CachedToyModel, ToyCache
from test_speculative_decode import BOS, EOS, draft_rule, target_rule


class LogitsSwitchTests(unittest.TestCase):
    def compare_modes(self, draft_sequence):
        outputs = []
        traces = []
        for mode in (0, 1):
            with self.subTest(logits_to_keep=mode):
                draft = CachedToyModel(draft_rule(draft_sequence))
                target = CachedToyModel(target_rule([1, 2, 3, 4, 5, EOS]))
                caches = []

                def make_cache(config=None):
                    cache = ToyCache(config)
                    caches.append(cache)
                    return cache

                with patch.object(implementation, "DynamicCache", side_effect=make_cache):
                    ids, trace = implementation.speculative_greedy_cached(
                        draft,
                        target,
                        torch.tensor([[BOS]], dtype=torch.long),
                        {EOS},
                        max_new_tokens=6,
                        draft_length=2,
                        verbose=False,
                        profile=False,
                        draft_logits_to_keep=mode,
                    )

                result = ids[0].tolist()
                self.assertEqual(result, [BOS, 1, 2, 3, 4, 5, EOS])
                for call in draft.calls:
                    self.assertEqual(call["logits_to_keep"], mode)
                    self.assertEqual(
                        call["logits_positions"],
                        1 if mode == 1 else len(call["incoming"]),
                    )
                for call in target.calls:
                    self.assertEqual(call["logits_to_keep"], 0)
                    self.assertEqual(call["logits_positions"], len(call["incoming"]))
                for cache in caches:
                    self.assertEqual(cache.tokens, result[:cache.get_seq_length()])
                outputs.append(result)
                traces.append(trace)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(traces[0], traces[1])

    def test_all_accepted_modes_match(self):
        """全接受及 bonus 补算时，两种模式输出、轨迹和缓存一致。"""
        self.compare_modes([1, 2, 3, 4, 5, EOS])

    def test_rejected_modes_match(self):
        """拒绝错误草稿后，两种模式均清理缓存且目标验证保留多位置。"""
        self.compare_modes([1, 8, 8, 4, 5, EOS])


if __name__ == "__main__":
    unittest.main(verbosity=2)
