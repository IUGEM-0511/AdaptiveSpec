import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import speculative_decode_cached as cached_impl
from test_speculative_decode import (
    BOS,
    EOS,
    VOCAB_SIZE,
    target_rule,
    draft_rule,
)


class ToyCache:
    """用 token 列表模拟缓存，记录每次裁剪前后的实际内容。"""

    def __init__(self, config=None):
        self.tokens = []
        self.crops = []

    def get_seq_length(self):
        return len(self.tokens)

    def crop(self, amount):
        if amount > 0:
            raise ValueError("本版本 crop 只接受非正数")

        before = self.tokens.copy()

        if amount < 0:
            remove = -amount
            if remove > len(self.tokens):
                raise ValueError("删除数量超过缓存长度")
            self.tokens = self.tokens[:-remove]

        self.crops.append({
            "amount": amount,
            "before": before,
            "after": self.tokens.copy(),
        })


class CachedToyModel:
    """预测依赖于缓存历史和新输入，并记录每次调用。"""

    def __init__(self, rule):
        self.rule = rule
        self.config = SimpleNamespace()
        self.calls = []

    def __call__(
        self,
        input_ids,
        attention_mask=None,
        cache=None,
        use_cache=False,
    ):
        if not use_cache or cache is None:
            raise AssertionError("缓存版应传入缓存并开启 use_cache")
        if input_ids.shape[0] != 1:
            raise AssertionError("测试只支持 batch size 1")

        before = cache.tokens.copy()
        incoming = input_ids[0].tolist()
        full = before + incoming

        expected_shape = (1, len(full))
        if attention_mask is None:
            raise AssertionError("缺少 attention_mask")
        if tuple(attention_mask.shape) != expected_shape:
            raise AssertionError("attention_mask 未覆盖完整历史")
        if not torch.all(attention_mask == 1).item():
            raise AssertionError("这些测试没有 padding，mask 应全为 1")

        logits = torch.full(
            (1, len(incoming), VOCAB_SIZE),
            -1000.0,
        )

        # 本次只返回新输入位置的 logits。
        # 每个位置的预测，都使用缓存历史和截至该位置的新输入。
        for index in range(len(incoming)):
            prefix = full[:len(before) + index + 1]
            next_id = self.rule(prefix)
            logits[0, index, next_id] = 1000.0

        cache.tokens = full.copy()

        self.calls.append({
            "before": before,
            "incoming": incoming,
            "after": full.copy(),
        })

        return SimpleNamespace(logits=logits)


class CachedSpeculativeTests(unittest.TestCase):
    def run_case(
        self,
        target_sequence,
        draft_sequence,
        limit,
        gamma,
        expected,
    ):
        draft = CachedToyModel(draft_rule(draft_sequence))
        target = CachedToyModel(target_rule(target_sequence))
        created_caches = []

        def make_cache(config=None):
            cache = ToyCache(config)
            created_caches.append(cache)
            return cache

        prompt = torch.tensor([[BOS]], dtype=torch.long)

        # 只替换被测模块里的 DynamicCache 构造函数。
        with patch.object(
            cached_impl, "DynamicCache", side_effect=make_cache
        ):
            result, rounds = cached_impl.speculative_greedy_cached(
                draft,
                target,
                prompt,
                {EOS},
                max_new_tokens=limit,
                draft_length=gamma,
                verbose=False,
            )

        final_ids = result[0].tolist()
        self.assertEqual(final_ids, [BOS] + expected)
        self.assertLessEqual(len(expected), limit)

        self.assertEqual(len(created_caches), 2)
        draft_cache, target_cache = created_caches
        self.assertIsNot(draft_cache, target_cache)

        # 最终缓存必须是最终输出的正确前缀。
        for cache in created_caches:
            self.assertEqual(
                cache.tokens,
                final_ids[:cache.get_seq_length()],
            )
            self.assertLessEqual(
                cache.get_seq_length(), len(final_ids) - 1
            )

        self.assertEqual(
            target_cache.get_seq_length(), len(final_ids) - 1
        )
        self.assertEqual(len(target.calls), len(rounds))
        self.assertEqual(
            len(draft.calls), sum(r["drafted"] for r in rounds)
        )
        self.assertEqual(
            sum(r["emitted"] for r in rounds), len(expected)
        )

        for record in rounds:
            self.assertGreaterEqual(record["emitted"], 1)
            self.assertEqual(
                record["target_cache_end"],
                record["confirmed_length"] - 1,
            )
            self.assertLessEqual(
                record["draft_cache_end"],
                record["confirmed_length"] - 1,
            )

        return draft, target, draft_cache, target_cache, rounds

    def test_partial_rejection_cleans_both_caches(self):
        """接受 1，纠正为 2，两个缓存都应删除错误的 8。"""
        draft, target, dc, tc, rounds = self.run_case(
            target_sequence=[1, 2, 3, 4, 5, EOS],
            draft_sequence=[1, 8, 8, 4, 5],
            limit=5,
            gamma=3,
            expected=[1, 2, 3, 4, 5],
        )

        self.assertEqual(rounds[0]["accepted"], 1)
        self.assertEqual(rounds[0]["extra_kind"], "correction")

        # 小模型最后提出的 token 尚未进入它自己的缓存。
        self.assertEqual(dc.crops[0]["before"], [BOS, 1, 8])
        self.assertEqual(dc.crops[0]["after"], [BOS, 1])
        self.assertEqual(dc.crops[0]["amount"], -1)

        self.assertEqual(tc.crops[0]["before"], [BOS, 1, 8, 8])
        self.assertEqual(tc.crops[0]["after"], [BOS, 1])
        self.assertEqual(tc.crops[0]["amount"], -2)

        # 第一轮起草调用了三次；第四次是下一轮的开始。
        self.assertEqual(draft.calls[3]["before"], [BOS, 1])
        self.assertEqual(draft.calls[3]["incoming"], [2])

        # 目标模型下一轮也从干净前缀出发。
        self.assertEqual(target.calls[1]["before"], [BOS, 1])
        self.assertEqual(target.calls[1]["incoming"][0], 2)

    def test_zero_acceptance_replays_correction(self):
        """零接受后清理全部错误草稿，下轮补算纠正 token。"""
        draft, target, dc, tc, rounds = self.run_case(
            target_sequence=[1, 2, 3, 4, EOS],
            draft_sequence=[8] * 8,
            limit=4,
            gamma=3,
            expected=[1, 2, 3, 4],
        )

        self.assertEqual(rounds[0]["accepted"], 0)
        self.assertEqual(dc.crops[0]["after"], [BOS])
        self.assertEqual(tc.crops[0]["after"], [BOS])

        self.assertEqual(draft.calls[3]["before"], [BOS])
        self.assertEqual(draft.calls[3]["incoming"], [1])
        self.assertEqual(target.calls[1]["before"], [BOS])
        self.assertEqual(target.calls[1]["incoming"][0], 1)

    def test_bonus_replays_two_tokens_for_draft(self):
        """全接受加 bonus 后，小模型必须补算两个 token。"""
        draft, target, dc, tc, rounds = self.run_case(
            target_sequence=[1, 2, 3, 4, 5, EOS],
            draft_sequence=[1, 2, 3, 4, 5],
            limit=5,
            gamma=2,
            expected=[1, 2, 3, 4, 5],
        )

        first = rounds[0]
        self.assertEqual(first["accepted"], 2)
        self.assertEqual(first["extra_kind"], "bonus")
        self.assertEqual(first["confirmed_length"], 4)
        self.assertEqual(first["draft_cache_end"], 2)
        self.assertEqual(first["target_cache_end"], 3)

        # 第一轮确认 [BOS, 1, 2, 3]。
        # 小模型只缓存了 [BOS, 1]，下一轮要补算 [2, 3]。
        self.assertEqual(draft.calls[2]["before"], [BOS, 1])
        self.assertEqual(draft.calls[2]["incoming"], [2, 3])

        # 目标模型已缓存 [BOS, 1, 2]；
        # 下一轮处理 bonus 3 和新草稿 4、5。
        self.assertEqual(target.calls[1]["before"], [BOS, 1, 2])
        self.assertEqual(target.calls[1]["incoming"], [3, 4, 5])

    def test_accepted_eos_leaves_valid_prefix(self):
        """接受 EOS 后停止，两份缓存仍是正确输出的前缀。"""
        _, _, dc, tc, rounds = self.run_case(
            target_sequence=[1, EOS],
            draft_sequence=[1, EOS],
            limit=6,
            gamma=4,
            expected=[1, EOS],
        )

        self.assertEqual(len(rounds), 1)
        self.assertIsNone(rounds[0]["extra_kind"])
        self.assertEqual(dc.tokens, [BOS, 1])
        self.assertEqual(tc.tokens, [BOS, 1])

    def test_length_limit_does_not_add_bonus(self):
        """输出预算耗尽，不得额外输出 bonus。"""
        _, _, dc, tc, rounds = self.run_case(
            target_sequence=[1, 2, 3, EOS],
            draft_sequence=[1, 2, 3],
            limit=2,
            gamma=4,
            expected=[1, 2],
        )

        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0]["accepted"], 2)
        self.assertIsNone(rounds[0]["extra_kind"])
        self.assertEqual(dc.tokens, [BOS, 1])
        self.assertEqual(tc.tokens, [BOS, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)