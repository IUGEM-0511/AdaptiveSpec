import unittest
from unittest.mock import patch

import torch

import speculative_decode_cached as implementation
from adaptive_policy import AdaptiveDraftController
from test_speculative_cached import CachedToyModel, ToyCache
from test_speculative_decode import BOS, EOS, draft_rule, target_rule


class SwitchAfterRounds:
    """测试专用：按轮数切换，避免依赖 CPU 实际运行速度。"""

    def __init__(self, rounds=1, length=2):
        self.rounds = rounds
        self.length = length
        self.observations = []

    def choose_draft_length(self):
        return self.length if len(self.observations) < self.rounds else 0

    def observe(self, seconds, emitted):
        self.observations.append((seconds, emitted))

    def snapshot(self):
        return {"selected_draft_length": self.choose_draft_length()}


class AdaptiveCacheTests(unittest.TestCase):
    def run_case(self, draft_sequence, controller, limit=6, sequence=None):
        if sequence is None:
            sequence = [1, 2, 3, 4, 5, EOS]
        draft = CachedToyModel(draft_rule(draft_sequence))
        target = CachedToyModel(target_rule(sequence))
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
                max_new_tokens=limit,
                draft_length=2,
                controller=controller,
                verbose=False,
            )

        final = ids[0].tolist()
        self.assertEqual(final, [BOS] + sequence[:limit])
        self.assertEqual(len(caches), 2)
        for cache in caches:
            self.assertEqual(cache.tokens, final[:len(cache.tokens)])
        if limit > 0:
            self.assertEqual(len(caches[1].tokens), len(final) - 1)
        for record in trace:
            self.assertEqual(record["target_cache_end"], record["confirmed_length"] - 1)
        return draft, target, caches, trace

    def test_target_only_from_start(self):
        """起始即 k=0，不调用小模型，目标缓存逐步增长。"""
        controller = SwitchAfterRounds(rounds=0)
        draft, target, caches, trace = self.run_case([8] * 6, controller)
        self.assertEqual(draft.calls, [])
        self.assertEqual(controller.observations, [])
        self.assertEqual(len(target.calls), 6)
        self.assertTrue(all(r["mode"] == "target_only" for r in trace))
        self.assertTrue(all(c["logits_to_keep"] == 1 for c in target.calls))
        self.assertEqual(target.calls[1]["incoming"], [1])

    def test_zero_acceptance_then_fallback(self):
        """首个草稿就被拒绝，回退时只补算纠正 token。"""
        controller = SwitchAfterRounds()
        draft, target, caches, trace = self.run_case([8] * 6, controller)
        self.assertEqual(trace[0]["accepted"], 0)
        self.assertEqual(trace[1]["mode"], "target_only")
        self.assertEqual(len(draft.calls), 2)
        self.assertEqual(target.calls[1]["before"], [BOS])
        self.assertEqual(target.calls[1]["incoming"], [1])
        self.assertEqual(caches[0].tokens, [BOS])
        self.assertEqual(len(controller.observations), 1)

    def test_partial_acceptance_then_fallback(self):
        """部分接受后，目标缓存不包含错误草稿 8。"""
        draft, target, caches, trace = self.run_case(
            [1, 8, 8, 4, 5, EOS], SwitchAfterRounds()
        )
        self.assertEqual(trace[0]["accepted"], 1)
        self.assertEqual(target.calls[1]["before"], [BOS, 1])
        self.assertEqual(target.calls[1]["incoming"], [2])
        self.assertEqual(len(draft.calls), 2)
        self.assertEqual(caches[0].tokens, [BOS, 1])

    def test_bonus_then_fallback(self):
        """bonus 后直接用目标缓存续算，小模型不再补算两个 token。"""
        draft, target, caches, trace = self.run_case(
            [1, 2, 3, 4, 5, EOS], SwitchAfterRounds()
        )
        self.assertEqual(trace[0]["extra_kind"], "bonus")
        self.assertEqual(trace[0]["emitted_token_ids"], [1, 2, 3])
        self.assertEqual(target.calls[1]["before"], [BOS, 1, 2])
        self.assertEqual(target.calls[1]["incoming"], [3])
        self.assertEqual(target.calls[0]["logits_to_keep"], 0)
        self.assertEqual(target.calls[1]["logits_to_keep"], 1)
        self.assertEqual(len(draft.calls), 2)
        self.assertEqual(caches[0].tokens, [BOS, 1])

    def test_accepted_eos_stops_before_fallback(self):
        """已接受 EOS 就结束，不额外执行回退步骤。"""
        draft, target, caches, trace = self.run_case(
            [1, EOS], SwitchAfterRounds(), sequence=[1, EOS]
        )
        self.assertEqual(len(trace), 1)
        self.assertEqual(len(target.calls), 1)

    def test_correction_eos_stops_before_fallback(self):
        """纠正 token 为 EOS 时也不继续生成。"""
        draft, target, caches, trace = self.run_case(
            [8] * 6, SwitchAfterRounds(), sequence=[EOS]
        )
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["extra_kind"], "correction")
        self.assertEqual(len(target.calls), 1)

    def test_budget_exhausted_before_fallback(self):
        """总预算已用完，即使控制器决定回退，也不额外输出。"""
        draft, target, caches, trace = self.run_case(
            [1, 2, 3], SwitchAfterRounds(), limit=2
        )
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["emitted"], 2)
        self.assertIsNone(trace[0]["extra_kind"])

    def test_zero_budget(self):
        """零输出预算不进行任何模型前向计算。"""
        controller = SwitchAfterRounds()
        draft, target, caches, trace = self.run_case([8], controller, limit=0)
        self.assertEqual(draft.calls, [])
        self.assertEqual(target.calls, [])
        self.assertEqual(trace, [])
        self.assertEqual(controller.observations, [])

    def test_real_controller_receives_round_cost(self):
        """注入确定耗时，检查真实控制器能驱动实际缓存回退。"""
        controller = AdaptiveDraftController(
            target_seconds_per_token=0.04,
            draft_length=2,
            min_probe_rounds=1,
        )
        with patch.object(implementation.time, "perf_counter", side_effect=[10.0, 10.07]):
            draft, target, caches, trace = self.run_case([8] * 6, controller)
        self.assertEqual(controller.choose_draft_length(), 0)
        self.assertAlmostEqual(trace[0]["adaptive_round_seconds"], 0.07)
        self.assertAlmostEqual(controller.estimated_speedup(), 0.04 / 0.07)
        self.assertEqual(len(draft.calls), 2)
        self.assertTrue(all(r["mode"] == "target_only" for r in trace[1:]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
