import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import speculative_decode as sd


BOS = 0
EOS = 9
VOCAB_SIZE = 10


class ToyModel:
    """根据给定规则返回 logits，模拟因果语言模型。"""

    def __init__(self, rule):
        self.rule = rule
        self.calls = 0

    def __call__(self, input_ids, attention_mask=None, use_cache=False):
        self.calls += 1

        batch_size, length = input_ids.shape
        if batch_size != 1:
            raise ValueError("模拟模型只支持单条输入")

        logits = torch.full(
            (1, length, VOCAB_SIZE),
            -1000.0,
            device=input_ids.device,
        )

        # 每个位置只能查看截至当前位置的前缀。
        # 该位置的 logits 用来预测下一个 token。
        for position in range(length):
            prefix = input_ids[0, :position + 1].tolist()
            next_id = self.rule(prefix)
            logits[0, position, next_id] = 1000.0

        return SimpleNamespace(logits=logits)


def target_rule(sequence):
    """让目标模型沿指定 token 链生成；错误前缀走另一条路径。"""
    transitions = dict(zip([BOS] + sequence[:-1], sequence))

    def rule(prefix):
        # 非法前缀返回 7，帮助暴露错误地保留被拒绝草稿的问题。
        return transitions.get(prefix[-1], 7)

    return rule


def draft_rule(sequence):
    """按当前位置提出预设草稿，不保证与目标一致。"""
    def rule(prefix):
        position = len(prefix) - 1
        return sequence[position] if position < len(sequence) else 8

    return rule


class SpeculativeBoundaryTests(unittest.TestCase):
    def check_case(
        self,
        target_sequence,
        draft_sequence,
        limit,
        gamma,
        expected,
        first_accepted,
        first_extra,
        expected_rounds,
    ):
        target = ToyModel(target_rule(target_sequence))
        draft = ToyModel(draft_rule(draft_sequence))
        prompt = torch.tensor([[BOS]], dtype=torch.long)

        # 临时替换生成上限和草稿长度，退出后自动恢复。
        with patch.object(sd, "MAX_NEW_TOKENS", limit):
            with patch.object(sd, "DRAFT_LENGTH", gamma):
                with contextlib.redirect_stdout(io.StringIO()):
                    actual, rounds = sd.speculative_greedy(
                        draft, target, prompt, {EOS}
                    )

                # 在调用参考实现前，保存推测解码的调用次数。
                target_calls = target.calls
                draft_calls = draft.calls

                reference = sd.target_greedy(target, prompt, {EOS})

        # 检查手工写定的正确答案，不只依赖另一个实现。
        self.assertEqual(actual[0].tolist(), [BOS] + expected)
        self.assertTrue(torch.equal(actual, reference))

        # 长度、EOS 和每轮进度约束。
        self.assertLessEqual(actual.shape[1] - prompt.shape[1], limit)
        if EOS in expected:
            self.assertEqual(expected.index(EOS), len(expected) - 1)

        self.assertEqual(len(rounds), expected_rounds)
        self.assertEqual(rounds[0]["accepted"], first_accepted)
        self.assertEqual(rounds[0]["extra_kind"], first_extra)

        for record in rounds:
            self.assertGreaterEqual(record["emitted"], 1)
            self.assertGreaterEqual(record["accepted"], 0)
            self.assertLessEqual(record["accepted"], record["drafted"])

        self.assertEqual(
            sum(record["emitted"] for record in rounds), len(expected)
        )

        # 每轮只调用一次目标模型进行验证。
        self.assertEqual(target_calls, len(rounds))
        self.assertEqual(
            draft_calls, sum(record["drafted"] for record in rounds)
        )

    def test_zero_acceptance(self):
        """每轮首个草稿都错，仍必须前进一个 token。"""
        self.check_case(
            target_sequence=[1, 2, 3, 4, 5, EOS],
            draft_sequence=[8] * 8,
            limit=5,
            gamma=3,
            expected=[1, 2, 3, 4, 5],
            first_accepted=0,
            first_extra="correction",
            expected_rounds=5,
        )

    def test_partial_acceptance_discards_suffix(self):
        """接受 1，纠正 8 为 2，丢弃错误前缀下的后续草稿。"""
        self.check_case(
            target_sequence=[1, 2, 3, 4, 5, EOS],
            draft_sequence=[1, 8, 3, 4, 5],
            limit=5,
            gamma=4,
            expected=[1, 2, 3, 4, 5],
            first_accepted=1,
            first_extra="correction",
            expected_rounds=2,
        )

    def test_all_accepted_with_bonus(self):
        """接受三个草稿，再添加目标模型的第四个 token。"""
        self.check_case(
            target_sequence=[1, 2, 3, 4, 5, EOS],
            draft_sequence=[1, 2, 3, 4, 5],
            limit=5,
            gamma=3,
            expected=[1, 2, 3, 4, 5],
            first_accepted=3,
            first_extra="bonus",
            expected_rounds=2,
        )

    def test_accepted_draft_eos(self):
        """草稿中的 EOS 被接受后，不能再添加 bonus。"""
        self.check_case(
            target_sequence=[1, EOS],
            draft_sequence=[1, EOS],
            limit=6,
            gamma=4,
            expected=[1, EOS],
            first_accepted=2,
            first_extra=None,
            expected_rounds=1,
        )

    def test_rejected_draft_eos(self):
        """小模型提出 EOS，不代表目标模型也应该停止。"""
        self.check_case(
            target_sequence=[1, 2, EOS],
            draft_sequence=[EOS, EOS, EOS],
            limit=6,
            gamma=4,
            expected=[1, 2, EOS],
            first_accepted=0,
            first_extra="correction",
            expected_rounds=3,
        )

    def test_correction_is_eos(self):
        """纠正 token 本身是 EOS 时，立即停止。"""
        self.check_case(
            target_sequence=[EOS],
            draft_sequence=[8, 8, 8],
            limit=6,
            gamma=3,
            expected=[EOS],
            first_accepted=0,
            first_extra="correction",
            expected_rounds=1,
        )

    def test_bonus_is_eos(self):
        """全部接受后，额外预测的 EOS 也必须触发停止。"""
        self.check_case(
            target_sequence=[1, 2, EOS],
            draft_sequence=[1, 2],
            limit=6,
            gamma=2,
            expected=[1, 2, EOS],
            first_accepted=2,
            first_extra="bonus",
            expected_rounds=1,
        )

    def test_length_limit_blocks_bonus(self):
        """剩余预算小于草稿长度，接受后不能超额添加 token。"""
        self.check_case(
            target_sequence=[1, 2, 3, 4, EOS],
            draft_sequence=[1, 2, 3, 4],
            limit=2,
            gamma=4,
            expected=[1, 2],
            first_accepted=2,
            first_extra=None,
            expected_rounds=1,
        )

    def test_length_limit_with_rejections(self):
        """连续拒绝时，也必须严格遵守总输出长度限制。"""
        self.check_case(
            target_sequence=[1, 2, 3, EOS],
            draft_sequence=[8, 8, 8],
            limit=2,
            gamma=4,
            expected=[1, 2],
            first_accepted=0,
            first_extra="correction",
            expected_rounds=2,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)