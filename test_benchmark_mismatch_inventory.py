import copy
import unittest

from inventory_benchmark_mismatches import collect, difference, locate, path_summary, strategy_path


def record():
    # Two calibration tokens; reject one draft; accept one + bonus; target-only.
    return dict(method="online4", phase="measurement", round=0, slot=0, order=["online4"], seconds=1.0,
        output_token_ids=[1, 2, 3, 4, 5, 6], output_tokens=6, output_match=False,
        first_difference_new_token_1based=4, ended_with_eos=False, cap_without_eos=True,
        policy=dict(calibration_generated_tokens=2, drafted_tokens=2, accepted_draft_tokens=1,
            target_only_steps=1, draft_started=True, round_columns=["mode", "drafted", "accepted", "emitted", "adaptive_round_seconds"],
            rounds=[["speculative", 1, 0, 1, 0.1], ["speculative", 1, 1, 2, 0.1], ["target_only", 0, 0, 1, None]]))


def fixture():
    case = dict(id="case", prompt="hello", input_tokens=3, max_new_tokens=6,
        task="code", response_intent="short", language="en", reference_token_ids=[1, 2, 3, 99, 5, 6])
    audit_case = dict(case, methods=[dict(name="online4", status="exact_match", output_token_ids=case["reference_token_ids"])])
    audit = dict(complete=True, manifest_sha256="frozen", methods=["online4"], cases=[audit_case])
    run = dict(run_index=1, manifest_sha256="frozen", methods=["online4"], cases=[dict(case, records=[record()])],
        measured_token_mismatches_vs_saved_hf=1, completed_measured_requests=1)
    return audit, run


class BenchmarkMismatchInventoryTests(unittest.TestCase):
    def test_first_difference_and_length(self):
        self.assertIsNone(difference([1, 2], [1, 2]))
        self.assertEqual(difference([1, 2], [1, 3])["position_1based"], 2)
        self.assertEqual(difference([1, 2], [1])["kind"], "length")

    def test_calibration_boundary(self):
        nodes = strategy_path(record())
        self.assertEqual(locate(nodes, 2)["stage"], "calibration")
        self.assertEqual(locate(nodes, 3)["stage"], "speculative")
        self.assertEqual(locate(nodes, 3)["target_call_1based"], 3)

    def test_discarded_bonus_is_not_next_output(self):
        node = locate(strategy_path(record()), 4)
        self.assertEqual(node["continuation_round_1based"], 2)
        self.assertEqual(node["target_call_1based"], 4)

    def test_accepted_bonus_same_round(self):
        node = locate(strategy_path(record()), 5)
        self.assertEqual(node["continuation_round_1based"], 2)
        self.assertEqual(node["offset_in_emission_1based"], 2)

    def test_fallback_and_ended_output(self):
        nodes = strategy_path(record())
        self.assertEqual(locate(nodes, 6)["stage"], "target_only")
        self.assertEqual(path_summary(nodes)["first_fallback_new_token"], 6)
        self.assertEqual(locate(nodes, 7)["stage"], "actual_output_ended")

    def test_bad_accounting_and_columns_rejected(self):
        row = record()
        row["policy"]["target_only_steps"] = 2
        with self.assertRaises(ValueError):
            strategy_path(row)
        row = record()
        row["policy"]["round_columns"][0] = "wrong"
        with self.assertRaises(ValueError):
            strategy_path(row)

    def test_signature_excludes_timing_not_routing(self):
        a = strategy_path(record())
        b = copy.deepcopy(a)
        b[2]["adaptive_round_seconds"] = 50.0
        self.assertEqual(path_summary(a)["compact_path_sha256"], path_summary(b)["compact_path_sha256"])
        b[2]["accepted"] = 1
        self.assertNotEqual(path_summary(a)["compact_path_sha256"], path_summary(b)["compact_path_sha256"])

    def test_new_group_and_one_based_round(self):
        audit, run = fixture()
        result = collect([run], audit, {1: "run.json"})
        self.assertEqual(result["summary"]["new_measured_mismatch_groups"], 1)
        self.assertEqual(result["occurrences"][0]["round_1based"], 1)
        self.assertEqual(result["occurrences"][0]["emitter"]["target_call_1based"], 4)

    def test_original_group_not_counted_new(self):
        audit, run = fixture()
        audit["cases"][0]["methods"][0].update(status="token_mismatch", output_token_ids=record()["output_token_ids"])
        result = collect([run], audit, {1: "run.json"})
        self.assertEqual(result["summary"]["new_measured_mismatch_groups"], 0)

    def test_warmup_is_separate(self):
        audit, run = fixture()
        run["cases"][0]["records"][0]["phase"] = "warmup"
        run.update(measured_token_mismatches_vs_saved_hf=0, completed_measured_requests=0)
        result = collect([run], audit, {1: "run.json"})
        self.assertEqual(result["summary"]["warmup_mismatches"], 1)
        self.assertEqual(result["summary"]["new_measured_mismatch_groups"], 0)

    def test_saved_first_difference_is_checked(self):
        audit, run = fixture()
        run["cases"][0]["records"][0]["first_difference_new_token_1based"] = 3
        with self.assertRaises(ValueError):
            collect([run], audit, {1: "run.json"})


if __name__ == "__main__":
    unittest.main()
