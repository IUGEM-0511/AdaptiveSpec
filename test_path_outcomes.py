import copy
import unittest

from compare_path_outcomes import compare


def fixture():
    def row(output, round_index):
        match = output == [1, 2]
        return dict(method="online4", phase="measurement", round=round_index, slot=0, order=["online4"], seconds=1.0,
            output_token_ids=output, output_tokens=2, output_match=match,
            first_difference_new_token_1based=None if match else 2, ended_with_eos=False, cap_without_eos=True,
            policy=dict(calibration_generated_tokens=1, drafted_tokens=1, accepted_draft_tokens=0,
                target_only_steps=0, draft_started=True, round_columns=["mode", "drafted", "accepted", "emitted", "adaptive_round_seconds"],
                rounds=[["speculative", 1, 0, 1, 0.1]]))
    case = dict(id="case", prompt="hello", input_tokens=3, max_new_tokens=2, task="code", response_intent="short", language="en", reference_token_ids=[1, 2])
    audit = dict(complete=True, manifest_sha256="frozen", methods=["online4"], cases=[dict(case, methods=[dict(name="online4", status="exact_match", output_token_ids=[1, 2])])])
    report = dict(run_index=1, manifest_sha256="frozen", methods=["online4"], measured_token_mismatches_vs_saved_hf=1,
        completed_measured_requests=2, cases=[dict(case, records=[row([1, 2], 0), row([1, 3], 1)])])
    return audit, report


class PathOutcomeTests(unittest.TestCase):
    def test_same_path_mixed_outcomes(self):
        audit, report = fixture()
        result = compare([report], audit, {1: "run.json"})
        bucket = result["groups"][0]["paths"][0]
        self.assertTrue(bucket["mixed_outcomes"])
        self.assertEqual(bucket["output_variants"], 2)
        self.assertEqual(bucket["within_run_mixed"], [1])
        self.assertEqual(bucket["first_mismatch"]["round_1based"], 2)

    def test_timing_not_used_for_grouping(self):
        audit, report = fixture()
        report["cases"][0]["records"][1]["policy"]["rounds"][0][-1] = 10
        result = compare([report], audit, {1: "run.json"})
        self.assertEqual(result["groups"][0]["distinct_paths"], 1)

    def test_acceptance_count_changes_signature(self):
        audit, report = fixture()
        policy = report["cases"][0]["records"][1]["policy"]
        policy["rounds"][0][2] = 1
        policy["accepted_draft_tokens"] = 1
        group = compare([report], audit, {1: "run.json"})["groups"][0]
        self.assertEqual(group["distinct_paths"], 2)
        self.assertEqual(group["mixed_path_groups"], 0)

    def test_warmup_not_pooled(self):
        audit, report = fixture()
        report["cases"][0]["records"][1]["phase"] = "warmup"
        report.update(measured_token_mismatches_vs_saved_hf=0, completed_measured_requests=1)
        result = compare([report], audit, {1: "run.json"})
        self.assertEqual(result["summary"]["measured_samples"], 1)
        self.assertEqual(result["summary"]["mixed_path_groups"], 0)

    def test_cases_not_merged(self):
        audit, report = fixture()
        another = copy.deepcopy(report["cases"][0])
        another["id"] = "case2"
        report["cases"].append(another)
        audit_case = copy.deepcopy(audit["cases"][0])
        audit_case["id"] = "case2"
        audit["cases"].append(audit_case)
        report.update(measured_token_mismatches_vs_saved_hf=2, completed_measured_requests=4)
        self.assertEqual(compare([report], audit, {1: "run.json"})["summary"]["case_method_groups"], 2)

    def test_mismatching_only_can_have_different_outputs(self):
        audit, report = fixture()
        first = report["cases"][0]["records"][0]
        first.update(output_token_ids=[1, 4], output_match=False, first_difference_new_token_1based=2)
        report["measured_token_mismatches_vs_saved_hf"] = 2
        bucket = compare([report], audit, {1: "run.json"})["groups"][0]["paths"][0]
        self.assertFalse(bucket["mixed_outcomes"])
        self.assertEqual(bucket["output_variants"], 2)

    def test_methods_not_merged(self):
        audit, report = fixture()
        report["methods"].append("delay4_gate")
        audit["methods"].append("delay4_gate")
        audit["cases"][0]["methods"].append(dict(name="delay4_gate", status="exact_match", output_token_ids=[1, 2]))
        report["cases"][0]["records"][1]["method"] = "delay4_gate"
        result = compare([report], audit, {1: "run.json"})
        self.assertEqual(result["summary"]["case_method_groups"], 2)
        self.assertEqual(result["summary"]["mixed_path_groups"], 0)

    def test_cross_run_mixed_is_not_within_run_mixed(self):
        audit, report = fixture()
        second = copy.deepcopy(report)
        report["cases"][0]["records"] = report["cases"][0]["records"][:1]
        report.update(completed_measured_requests=1, measured_token_mismatches_vs_saved_hf=0)
        second["cases"][0]["records"] = second["cases"][0]["records"][1:]
        second.update(run_index=2, completed_measured_requests=1)
        bucket = compare([report, second], audit, {1: "run1.json", 2: "run2.json"})["groups"][0]["paths"][0]
        self.assertTrue(bucket["mixed_outcomes"])
        self.assertEqual(bucket["within_run_mixed"], [])


if __name__ == "__main__":
    unittest.main()
