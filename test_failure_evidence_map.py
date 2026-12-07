import copy
import json
import tempfile
import unittest
from pathlib import Path

from map_failure_evidence import attach, failures_from_audit, finalize, inventory


def audit_fixture():
    return dict(complete=True, manifest_sha256="frozen", expected_comparisons=2, expected_cases=1,
        cases=[dict(id="eval_03", prompt="example", max_new_tokens=2, input_tokens=3,
            reference_token_ids=[10, 20], methods=[
                dict(name=name, status="token_mismatch", output_token_ids=[10, 30], first_difference_new_token_1based=2, structural_errors=[])
                for name in ["spec_k1", "online4"]])])


def evidence(kind="direct_replay", method="spec_k1"):
    return dict(file="evidence.json", sha256="hash", kind=kind, method=method,
        case_id="eval_03", position=2, reference_token=20, actual_token=30,
        reference_prefix=[10], dependencies={}, scope="test")


class EvidenceMapTests(unittest.TestCase):
    def test_other_method_is_related_not_direct(self):
        rows, _ = failures_from_audit(audit_fixture())
        attach(rows, evidence())
        self.assertEqual(finalize(rows)["direct_replay_groups"], 1)
        self.assertTrue(rows[1]["related_other_methods"])
        self.assertFalse(rows[1]["direct_replay"])

    def test_prefix_precision_does_not_fill_method_coverage(self):
        rows, _ = failures_from_audit(audit_fixture())
        attach(rows, evidence("reference_prefix_precision", None))
        summary = finalize(rows)
        self.assertEqual(summary["reference_prefix_precision_groups"], 2)
        self.assertEqual(summary["direct_replay_groups"], 0)
        self.assertEqual(summary["fixed_trajectory_precision_groups"], 0)

    def test_fixed_precision_does_not_imply_free_replay(self):
        rows, _ = failures_from_audit(audit_fixture())
        attach(rows, evidence("fixed_trajectory_precision"))
        self.assertEqual(finalize(rows)["fixed_trajectory_precision_groups"], 1)
        self.assertFalse(rows[0]["direct_replay_covered"])

    def test_duplicate_runs_do_not_inflate_groups(self):
        rows, _ = failures_from_audit(audit_fixture())
        attach(rows, evidence())
        item = evidence()
        item["file"] = "repeat.json"
        attach(rows, item)
        self.assertEqual(finalize(rows)["direct_replay_groups"], 1)

    def test_wrong_location_or_prefix_rejected(self):
        for key, value in [("case_id", "other"), ("position", 1), ("actual_token", 99), ("reference_token", 99), ("reference_prefix", [99])]:
            rows, _ = failures_from_audit(audit_fixture())
            item = evidence()
            item[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                attach(rows, item)

    def test_incomplete_and_duplicate_audit_rejected(self):
        data = audit_fixture()
        data["complete"] = False
        with self.assertRaises(ValueError):
            failures_from_audit(data)
        data = audit_fixture()
        data["cases"][0]["methods"][1] = copy.deepcopy(data["cases"][0]["methods"][0])
        with self.assertRaises(ValueError):
            failures_from_audit(data)

    def test_legacy_adapter_and_failed_report_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit = audit_fixture()
            (root / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
            good = dict(complete=True, diagnostic_revision=2, manifest_sha256="frozen",
                source_report="audit.json", case_id="eval_03", difference_new_token_1based=2,
                reference_token=20, previous_spec_token=30, actual_first_difference=2,
                replay_token_ids=[10, 30], reproduced_entire_previous_spec_output=True,
                captured_argmax_matches_emitted=True, capture={"prefix_matches_reference": True})
            (root / "frozen_mismatch_diagnostic_good.json").write_text(json.dumps(good), encoding="utf-8")
            bad = dict(good, complete=False)
            (root / "frozen_mismatch_diagnostic_failed.json").write_text(json.dumps(bad), encoding="utf-8")
            result = inventory(root / "audit.json", root, 2)
            self.assertEqual(result["summary"]["direct_replay_groups"], 1)
            self.assertEqual(len(result["excluded_evidence"]), 1)
            self.assertEqual(result["audit_exact_matches"], 0)

    def test_changed_legacy_source_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit = audit_fixture()
            (root / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
            source = copy.deepcopy(audit)
            source["cases"][0]["reference_token_ids"] = [11, 20]
            (root / "source.json").write_text(json.dumps(source), encoding="utf-8")
            item = dict(complete=True, diagnostic_revision=2, manifest_sha256="frozen",
                source_report="source.json", case_id="eval_03", reproduced_entire_previous_spec_output=True,
                captured_argmax_matches_emitted=True, capture={"prefix_matches_reference": True})
            (root / "frozen_mismatch_diagnostic_changed.json").write_text(json.dumps(item), encoding="utf-8")
            result = inventory(root / "audit.json", root, 2)
            self.assertEqual(result["summary"]["direct_replay_groups"], 0)
            self.assertEqual(len(result["excluded_evidence"]), 1)


if __name__ == "__main__":
    unittest.main()
