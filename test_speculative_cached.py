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
    """用 token 列表模拟缓存，记录裁剪前后的内容。"""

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
    """完整更新缓存，并按参数选择返回的 logits 位置。"""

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
        logits_to_keep=0,
    ):
        if not use_cache or cache is None:
            raise AssertionError("应传入缓存并开启 use_cache")

        if input_ids.shape[0] != 1:
            raise AssertionError("测试只支持 batch size 1")

        if logits_to_keep not in (0, 1):
            raise AssertionError("仅支持保留全部或最后一个位置")

        before = cache.tokens.copy()
        incoming = input_ids[0].tolist()
        full = before + incoming

        if not incoming:
            raise AssertionError("本次输入不能为空")

        if attention_mask is None:
            raise AssertionError("缺少 attention_mask")

        if tuple(attention_mask.shape) != (1, len(full)):
            raise AssertionError("attention_mask 未覆盖完整历史")

        if not torch.all(attention_mask == 1).item():
            raise AssertionError("这些测试没有 padding，mask 应全为 1")

        if logits_to_keep == 1:
            positions = [len(incoming) - 1]
        else:
            positions = list(range(len(incoming)))

        logits = torch.full(
            (1, len(positions), VOCAB_SIZE),
            -1000.0,
            device=input_ids.device,
        )

        for output_index, input_position in enumerate(positions):
            prefix = full[:len(before) + input_position + 1]
            next_id = self.rule(prefix)
            logits[0, output_index, next_id] = 1000.0

        # 缓存所有新输入，不只缓存有 logits 的位置。
        cache.tokens = full.copy()

        self.calls.append({
            "before": before,
            "incoming": incoming,
            "after": full.copy(),
            "logits_to_keep": logits_to_keep,
            "logits_positions": len(positions),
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

        with patch.object(
            cached_impl,
            "DynamicCache",
            side_effect=make_cache,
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

        for cache in created_caches:
            self.assertEqual(
                cache.tokens,
                final_ids[:cache.get_seq_length()],
            )
            self.assertLessEqual(
                cache.get_seq_length(),
                len(final_ids) - 1,
            )

        self.assertEqual(
            target_cache.get_seq_length(),
            len(final_ids) - 1,
        )
        self.assertEqual(len(target.calls), len(rounds))
        self.assertEqual(
            len(draft.calls),
            sum(r["drafted"] for r in rounds),
        )
        self.assertEqual(
            sum(r["emitted"] for r in rounds),
            len(expected),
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

        # 起草只计算最后一个位置。
        for call in draft.calls:
            self.assertEqual(call["logits_to_keep"], 1)
            self.assertEqual(call["logits_positions"], 1)

        # 目标验证保留所有新输入位置。
        for call in target.calls:
            self.assertEqual(call["logits_to_keep"], 0)
            self.assertEqual(
                call["logits_positions"],
                len(call["incoming"]),
            )

        return draft, target, draft_cache, target_cache, rounds

    def test_partial_rejection_cleans_both_caches(self):
        """部分拒绝后，两份缓存均清除错误草稿。"""
        draft, target, dc, tc, rounds = self.run_case(
            target_sequence=[1, 2, 3, 4, 5, EOS],
            draft_sequence=[1, 8, 8, 4, 5],
            limit=5,
            gamma=3,
            expected=[1, 2, 3, 4, 5],
        )

        self.assertEqual(rounds[0]["accepted"], 1)
        self.assertEqual(rounds[0]["extra_kind"], "correction")

        self.assertEqual(dc.crops[0]["before"], [BOS, 1, 8])
        self.assertEqual(dc.crops[0]["after"], [BOS, 1])
        self.assertEqual(dc.crops[0]["amount"], -1)

        self.assertEqual(tc.crops[0]["before"], [BOS, 1, 8, 8])
        self.assertEqual(tc.crops[0]["after"], [BOS, 1])
        self.assertEqual(tc.crops[0]["amount"], -2)

        self.assertEqual(draft.calls[3]["before"], [BOS, 1])
        self.assertEqual(draft.calls[3]["incoming"], [2])

        self.assertEqual(target.calls[1]["before"], [BOS, 1])
        self.assertEqual(target.calls[1]["incoming"][0], 2)

    def test_zero_acceptance_replays_correction(self):
        """零接受后清理草稿，下轮补算纠正 token。"""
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
        """补算两个 token，但小模型只返回最后位置的 logits。"""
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

        self.assertEqual(draft.calls[2]["before"], [BOS, 1])
        self.assertEqual(draft.calls[2]["incoming"], [2, 3])
        self.assertEqual(
            draft.calls[2]["after"], [BOS, 1, 2, 3]
        )
        self.assertEqual(draft.calls[2]["logits_positions"], 1)

        self.assertEqual(
            target.calls[1]["before"], [BOS, 1, 2]
        )
        self.assertEqual(
            target.calls[1]["incoming"], [3, 4, 5]
        )
        self.assertEqual(
            target.calls[1]["logits_positions"], 3
        )

    def test_accepted_eos_leaves_valid_prefix(self):
        """接受 EOS 后停止，缓存保留有效前缀。"""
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
        """长度预算耗尽时，不再添加 bonus。"""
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