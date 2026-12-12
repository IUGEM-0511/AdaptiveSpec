import copy
import unittest

from compare_pre_divergence_paths import analyze, prefix_signature
from test_path_outcomes import fixture


def set_rounds(record, rounds, calibration=0):
    policy = record["policy"]
    policy["calibration_generated_tokens"] = calibration
    policy["rounds"] = rounds
    policy["drafted_tokens"] = sum(row[1] for row in rounds)
    policy["accepted_draft_tokens"] = sum(row[2] for row in rounds)
    policy["target_only_steps"] = sum(
        row[0] == "target_only" for row in rounds
    )
    policy["draft_started"] = policy["drafted_tokens"] > 0


class PreDivergenceTests(unittest.TestCase):
    def test_same_history_can_have_mixed_cutoff_tokens(self):
        audit, report = fixture()
        result = analyze([report], audit, {1: "run.json"})
        comparison = result["comparisons"][0]
        self.assertEqual(comparison["position_1based"], 2)
        self.assertEqual(comparison["eligible_records"], 2)
        self.assertEqual(comparison["mixed_pre_path_groups"], 1)
        path = comparison["paths"][0]
        self.assertEqual(path["completed_through_token"], 1)
        self.assertEqual(path["within_run_mixed"], [1])

    def test_emitting_round_counts_do_not_enter_signature(self):
        _, report = fixture()
        first, second = report["cases"][0]["records"]
        second = copy.deepcopy(second)
        second["policy"]["rounds"][0][2] = 1
        second["policy"]["accepted_draft_tokens"] = 1
        self.assertEqual(
            prefix_signature(first, 2),
            prefix_signature(second, 2),
        )

    def test_completed_round_counts_remain_in_signature(self):
        _, report = fixture()
        first = copy.deepcopy(report["cases"][0]["records"][0])
        second = copy.deepcopy(first)
        set_rounds(first, [
            ["speculative", 1, 0, 1, 0.1],
            ["target_only", 0, 0, 1, None],
        ])
        set_rounds(second, [
            ["speculative", 1, 1, 1, 0.1],
            ["target_only", 0, 0, 1, None],
        ])
        self.assertNotEqual(
            prefix_signature(first, 2)[0],
            prefix_signature(second, 2)[0],
        )

    def test_crossing_block_is_excluded_entirely(self):
        _, report = fixture()
        record = copy.deepcopy(report["cases"][0]["records"][0])
        set_rounds(record, [["speculative", 1, 1, 2, 0.1]])
        _, completed = prefix_signature(record, 2)
        self.assertEqual(completed, [])

    def test_later_history_does_not_enter_signature(self):
        _, report = fixture()
        first = copy.deepcopy(report["cases"][0]["records"][0])
        first.update(output_token_ids=[1, 2, 3], output_tokens=3)
        set_rounds(first, [
            ["target_only", 0, 0, 1, None],
            ["target_only", 0, 0, 1, None],
        ], calibration=1)

        second = copy.deepcopy(first)
        set_rounds(second, [
            ["target_only", 0, 0, 1, None],
            ["speculative", 1, 0, 1, 0.1],
        ], calibration=1)

        self.assertEqual(
            prefix_signature(first, 2),
            prefix_signature(second, 2),
        )

    def test_earlier_divergence_excluded_from_later_cutoff(self):
        audit, report = fixture()
        extra = copy.deepcopy(report["cases"][0]["records"][1])
        extra.update(
            round=2,
            output_token_ids=[9, 2],
            first_difference_new_token_1based=1,
        )
        report["cases"][0]["records"].append(extra)
        report.update(
            completed_measured_requests=3,
            measured_token_mismatches_vs_saved_hf=2,
        )

        result = analyze([report], audit, {1: "run.json"})
        comparison = next(
            item for item in result["comparisons"]
            if item["position_1based"] == 2
        )
        self.assertEqual(comparison["eligible_records"], 2)
        self.assertEqual(
            comparison["exclusions"]["earlier_prefix_mismatch"], 1
        )

    def test_length_mismatch_is_reported_separately(self):
        audit, report = fixture()
        record = report["cases"][0]["records"][1]
        record.update(output_token_ids=[1], output_tokens=1)
        set_rounds(record, [], calibration=1)
        result = analyze([report], audit, {1: "run.json"})
        self.assertEqual(result["comparisons"], [])
        self.assertEqual(
            result["summary"]["skipped_length_mismatch_records"], 1
        )

    def test_warmup_does_not_create_cutoff(self):
        audit, report = fixture()
        report["cases"][0]["records"][1]["phase"] = "warmup"
        report.update(
            completed_measured_requests=1,
            measured_token_mismatches_vs_saved_hf=0,
        )
        result = analyze([report], audit, {1: "run.json"})
        self.assertEqual(result["comparisons"], [])

    def test_methods_are_not_pooled(self):
        audit, report = fixture()
        audit["methods"].append("delay4_gate")
        report["methods"].append("delay4_gate")
        audit["cases"][0]["methods"].append({
            "name": "delay4_gate",
            "status": "exact_match",
            "output_token_ids": [1, 2],
        })
        report["cases"][0]["records"][0]["method"] = "delay4_gate"
        result = analyze([report], audit, {1: "run.json"})
        comparison = result["comparisons"][0]
        self.assertEqual(comparison["method"], "online4")
        self.assertEqual(comparison["eligible_records"], 1)
        self.assertEqual(comparison["mixed_pre_path_groups"], 0)

    def test_invalid_position_is_rejected(self):
        _, report = fixture()
        record = report["cases"][0]["records"][0]
        for position in (0, -1, 3):
            with self.assertRaises(ValueError):
                prefix_signature(record, position)


if __name__ == "__main__":
    unittest.main()