import copy
import unittest

from benchmark_frozen import case_summary, order_for, outcome, validate_coverage
from summarize_frozen_benchmark import combine, geometric_mean, validate_runs


def fixture(run=1):
    methods = ["manual_target", "online4"]
    records = []
    for phase, n in [("warmup", 1), ("measurement", 2)]:
        for r in range(n):
            for method in order_for(methods, 0, r, run):
                records.append(dict(phase=phase, round=r, method=method,
                    seconds=2.0 if method == "manual_target" else 1.0,
                    output_tokens=1, output_token_ids=[10] if method == "manual_target" else [11],
                    output_match=method == "manual_target", ended_with_eos=False, cap_without_eos=True))
    case = dict(id="test", task="code", response_intent="short", language="en", prompt="test",
        input_tokens=3, max_new_tokens=1, reference_token_ids=[10], records=records)
    return dict(run_index=run, experiment="frozen_generation_wall_v1", complete=True,
        manifest_sha256="freeze", script_sha256="script", source_audit_sha256="audit", environment={}, models={},
        methods=methods, timing_protocol=dict(warmup_rounds_per_method_case=1, measurement_rounds_per_method_case=2),
        gpu="gpu", cuda_runtime="cuda", attention_implementation="sdpa", draft_attention_implementation="sdpa",
        float32_matmul_precision="highest", expected_cases=1, cases=[case])


class FrozenBenchmarkTests(unittest.TestCase):
    def test_rotation_balances_each_slot(self):
        methods = list("ABCDEFG")
        orders = [order_for(methods, 4, r, 2) for r in range(7)]
        for slot in range(7):
            self.assertEqual({o[slot] for o in orders}, set(methods))

    def test_token_mismatch_is_retained(self):
        result = outcome([1, 2], [1, 3], 2, 3, True, {99})
        self.assertFalse(result["output_match"])
        self.assertEqual(result["first_difference_new_token_1based"], 2)

    def test_length_mismatch_and_eos_cap(self):
        result = outcome([1, 2], [1, 2, 99], 3, 3, True, {99})
        self.assertEqual(result["first_difference_new_token_1based"], 3)
        self.assertTrue(result["ended_with_eos"])
        self.assertTrue(result["reached_token_cap"])
        self.assertFalse(result["cap_without_eos"])

    def test_structure_errors_stop(self):
        for output, count, budget, prefix in [([1], 2, 2, True), ([1, 2], 2, 1, True), ([1], 1, 2, False), ([99, 1], 2, 2, True), ([], 0, 2, True)]:
            with self.subTest(output=output), self.assertRaises(ValueError):
                outcome([1], output, count, budget, prefix, {99})

    def test_warmup_excluded_from_latency(self):
        report = fixture()
        for row in report["cases"][0]["records"]:
            if row["phase"] == "warmup":
                row["seconds"] = 1000
        result = case_summary(report["cases"][0], report["methods"])
        self.assertEqual(result["manual_target"]["median_seconds"], 2)
        self.assertEqual(result["online4"]["samples"], 2)

    def test_mismatches_not_filtered_from_ratio(self):
        report = fixture()
        result = case_summary(report["cases"][0], report["methods"])["online4"]
        self.assertEqual(result["median_paired_latency_ratio_vs_manual"], 2)
        self.assertEqual(result["match_paired_manual_samples"], 0)

    def test_missing_duplicate_and_invalid_timing_rejected(self):
        for mode in ("missing", "duplicate", "nan"):
            report = fixture()
            records = report["cases"][0]["records"]
            if mode == "missing":
                records.pop()
            elif mode == "duplicate":
                records.append(copy.deepcopy(records[0]))
            else:
                records[0]["seconds"] = float("nan")
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                validate_coverage(report)

    def test_three_runs_summary_keeps_mismatches(self):
        result = combine([fixture(1), fixture(2), fixture(3)])
        values = result["groups"]["all"]["online4"]
        self.assertEqual(values["samples"], 6)
        self.assertEqual(values["match_saved_hf_samples"], 0)
        self.assertAlmostEqual(values["geometric_mean_descriptive_latency_ratio"], 2)

    def test_partial_duplicate_and_changed_runs_rejected(self):
        for mode in ("partial", "duplicate", "changed"):
            reports = [fixture(1), fixture(2), fixture(3)]
            if mode == "partial":
                reports[2]["complete"] = False
            elif mode == "duplicate":
                reports[2]["run_index"] = 2
            else:
                reports[2]["script_sha256"] = "other"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                validate_runs(reports)

    def test_equal_prompt_geometric_mean(self):
        self.assertAlmostEqual(geometric_mean([2.0, 0.5]), 1.0)
        with self.assertRaises(ValueError):
            geometric_mean([0.0, 1.0])

    def test_wrong_round_order_rejected(self):
        report = fixture()
        records = report["cases"][0]["records"]
        records[0], records[1] = records[1], records[0]
        with self.assertRaises(ValueError):
            validate_coverage(report)


if __name__ == "__main__":
    unittest.main()
