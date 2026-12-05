import unittest

from adaptive_policy import AdaptiveDraftController


class AdaptivePolicyTests(unittest.TestCase):
    def make_controller(self, **kwargs):
        return AdaptiveDraftController(
            target_seconds_per_token=0.04,
            **kwargs,
        )

    def test_probe_before_deciding(self):
        """不足三轮时，即使慢，也先完成规定的探测。"""
        controller = self.make_controller()

        self.assertEqual(controller.choose_draft_length(), 1)
        self.assertIsNone(controller.estimated_speedup())

        controller.observe(0.10, 1)
        controller.observe(0.10, 1)

        self.assertEqual(controller.choose_draft_length(), 1)
        self.assertEqual(
            controller.snapshot()["reason"],
            "probing",
        )

    def test_slow_speculation_falls_back(self):
        """推测每 token 成本高于目标模型时回退。"""
        controller = self.make_controller()

        for _ in range(3):
            controller.observe(0.07, 1)

        self.assertEqual(controller.choose_draft_length(), 0)
        self.assertTrue(controller.snapshot()["fallback"])
        self.assertAlmostEqual(
            controller.estimated_speedup(),
            0.04 / 0.07,
        )

    def test_profitable_speculation_continues(self):
        """每轮花 0.06 秒输出两个 token，优于基准。"""
        controller = self.make_controller()

        for _ in range(3):
            controller.observe(0.06, 2)

        self.assertEqual(controller.choose_draft_length(), 1)
        self.assertAlmostEqual(
            controller.estimated_speedup(),
            0.04 / 0.03,
        )

    def test_small_gain_below_margin_falls_back(self):
        """略快但不足 5% 时，仍然回退。"""
        controller = self.make_controller()

        for _ in range(3):
            controller.observe(0.039, 1)

        self.assertGreater(controller.estimated_speedup(), 1.0)
        self.assertLess(controller.estimated_speedup(), 1.05)
        self.assertEqual(controller.choose_draft_length(), 0)

    def test_cost_is_weighted_by_output_tokens(self):
        """用总耗时和总输出量计算，不平均各轮速度。"""
        controller = self.make_controller()

        controller.observe(0.03, 1)
        controller.observe(0.06, 2)
        controller.observe(0.03, 1)

        # 总耗时 0.12 秒，总输出 4 token。
        self.assertAlmostEqual(
            controller.estimated_speedup(),
            0.04 / (0.12 / 4),
        )
        self.assertEqual(controller.choose_draft_length(), 1)

    def test_recent_slow_rounds_trigger_fallback(self):
        """早期表现好，不代表以后一直继续起草。"""
        controller = self.make_controller(window_size=3)

        for _ in range(3):
            controller.observe(0.04, 2)

        self.assertEqual(controller.choose_draft_length(), 1)

        # 最近窗口变为：
        # 0.04 秒/2 token，0.04 秒/2 token，0.20 秒/1 token。
        controller.observe(0.20, 1)

        self.assertEqual(controller.choose_draft_length(), 0)
        self.assertAlmostEqual(
            controller.estimated_speedup(),
            0.04 / (0.28 / 5),
        )

    def test_fallback_is_sticky(self):
        """回退后不会继续探测，避免反复支付起草成本。"""
        controller = self.make_controller()

        for _ in range(3):
            controller.observe(0.07, 1)

        self.assertEqual(controller.choose_draft_length(), 0)

        with self.assertRaises(RuntimeError):
            controller.observe(0.01, 2)

    def test_invalid_measurements_are_rejected(self):
        controller = self.make_controller()

        for seconds in (0, -1, float("nan"), float("inf")):
            with self.subTest(seconds=seconds):
                with self.assertRaises(ValueError):
                    controller.observe(seconds, 1)

        for tokens in (0, -1, 1.5):
            with self.subTest(tokens=tokens):
                with self.assertRaises(ValueError):
                    controller.observe(0.05, tokens)

        self.assertEqual(
            controller.snapshot()["observed_rounds"],
            0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)