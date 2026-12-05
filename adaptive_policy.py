import math
from collections import deque


class AdaptiveDraftController:
    """
    在固定短草稿与目标模型独立生成之间选择。

    choose_draft_length() 返回：
    - draft_length：继续推测解码。
    - 0：回退目标模型。

    每个生成请求创建一个新实例。
    这是成本驱动的实验策略，不保证实际加速。
    """

    def __init__(
        self,
        target_seconds_per_token,
        draft_length=1,
        min_probe_rounds=3,
        window_size=6,
        min_speedup=1.05,
        skip_initial_rounds=0,
    ):
        if (
            not math.isfinite(target_seconds_per_token)
            or target_seconds_per_token <= 0
        ):
            raise ValueError("目标模型每 token 耗时必须为有限正数")

        if not isinstance(draft_length, int) or draft_length < 1:
            raise ValueError("草稿长度必须为正整数")

        if (
            not isinstance(min_probe_rounds, int)
            or min_probe_rounds < 1
        ):
            raise ValueError("最少探测轮数必须为正整数")

        if (
            not isinstance(window_size, int)
            or window_size < min_probe_rounds
        ):
            raise ValueError("窗口大小不能小于最少探测轮数")

        if not math.isfinite(min_speedup) or min_speedup < 1.0:
            raise ValueError("最低速度比必须为有限数且不小于 1")

        if type(skip_initial_rounds) is not int or skip_initial_rounds < 0:
            raise ValueError("跳过轮数必须为非负整数")

        self.skip_initial_rounds = skip_initial_rounds
        self._received_rounds = 0
        self.target_seconds_per_token = float(
            target_seconds_per_token
        )
        self.draft_length = draft_length
        self.min_probe_rounds = min_probe_rounds
        self.min_speedup = float(min_speedup)

        self._samples = deque(maxlen=window_size)
        self._observed_rounds = 0
        self._fallback = False

    def observe(self, round_seconds, emitted_tokens):
        """
        记录一轮完整推测解码的耗时和实际输出量。

        round_seconds 应包含：
        - 小模型起草
        - 目标模型验证
        - 接受判断和缓存处理

        emitted_tokens 包含实际输出的 correction、bonus 或 EOS，
        不包含被丢弃的草稿。
        """
        if self._fallback:
            raise RuntimeError("已经回退，不能再记录推测解码轮次")

        if not math.isfinite(round_seconds) or round_seconds <= 0:
            raise ValueError("轮次耗时必须为有限正数")

        if (
            not isinstance(emitted_tokens, int)
            or emitted_tokens < 1
        ):
            raise ValueError("实际输出 token 数必须为正整数")

        self._received_rounds += 1
        # 首轮仍属于实际生成耗时，只是不用于后续解码成本估计。
        if self._received_rounds <= self.skip_initial_rounds:
            return

        self._samples.append(
            (float(round_seconds), emitted_tokens)
        )
        self._observed_rounds += 1

        if self._observed_rounds < self.min_probe_rounds:
            return

        # 小于要求的收益时，永久回退至目标模型。
        # 该决定仅对当前请求生效。
        if self.estimated_speedup() < self.min_speedup:
            self._fallback = True

    def estimated_speedup(self):
        """
        根据当前窗口估计相对目标模型的速度比。

        大于 1 表示推测路径每个输出 token 的成本更低。
        没有观测数据时返回 None。
        """
        if not self._samples:
            return None

        total_seconds = sum(
            seconds for seconds, _ in self._samples
        )
        total_tokens = sum(
            tokens for _, tokens in self._samples
        )

        speculative_seconds_per_token = (
            total_seconds / total_tokens
        )

        return (
            self.target_seconds_per_token
            / speculative_seconds_per_token
        )

    def choose_draft_length(self):
        if self._fallback:
            return 0
        return self.draft_length

    def snapshot(self):
        """返回可保存到 JSON 的控制器状态。"""
        if self._fallback:
            reason = "insufficient_estimated_speedup"
        elif self._received_rounds < self.skip_initial_rounds:
            reason = "waiting_for_initial_rounds"
        elif self._observed_rounds < self.min_probe_rounds:
            reason = "probing"
        else:
            reason = "estimated_speedup_sufficient"

        return {
            "selected_draft_length": self.choose_draft_length(),
            "fallback": self._fallback,
            "reason": reason,
            "received_rounds": self._received_rounds,
            "skipped_rounds": min(self._received_rounds, self.skip_initial_rounds),
            "skip_initial_rounds": self.skip_initial_rounds,
            "observed_rounds": self._observed_rounds,
            "window_rounds": len(self._samples),
            "estimated_speedup": self.estimated_speedup(),
            "target_seconds_per_token": (
                self.target_seconds_per_token
            ),
            "min_speedup": self.min_speedup,
        }
