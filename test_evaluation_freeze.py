import copy
import json
import tempfile
import unittest
from pathlib import Path

from freeze_evaluation import digest, text_hash, validate_suite, verify_bundle


class EvaluationFreezeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "frozen"
        (self.bundle / "source").mkdir(parents=True)
        self.suite = json.loads(Path(__file__).with_name("eval_suite_v1.json").read_text(encoding="utf-8-sig"))
        (self.root / "example.py").write_bytes(b"x = 1\n")
        (self.bundle / "source" / "example.py").write_bytes(b"x = 1\n")
        self.manifest = {
            "source_sha256": {"example.py": text_hash(self.root / "example.py")},
            "suite_sha256": digest(self.suite), "policy": {"draft_length": 1},
        }
        self.manifest["manifest_sha256"] = digest(self.manifest)
        self.write("manifest.json", self.manifest)
        self.write("dataset.json", self.suite)

    def write(self, name, value):
        (self.bundle / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def check(self):
        return verify_bundle(self.root, self.bundle, check_environment=False)

    def test_valid_bundle_and_line_ending_normalization(self):
        self.check()
        (self.root / "example.py").write_bytes(b"\xef\xbb\xbfx = 1\r\n")
        self.check()

    def test_changed_policy_is_detected(self):
        self.manifest["policy"]["draft_length"] = 2
        self.write("manifest.json", self.manifest)
        with self.assertRaises(ValueError):
            self.check()

    def test_changed_prompt_is_detected(self):
        self.suite["cases"][0]["prompt"] += "新增要求。"
        self.write("dataset.json", self.suite)
        with self.assertRaises(ValueError):
            self.check()

    def test_changed_source_is_detected(self):
        (self.root / "example.py").write_text("x = 2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.check()

    def test_duplicate_case_is_rejected(self):
        suite = copy.deepcopy(self.suite)
        suite["cases"][1] = copy.deepcopy(suite["cases"][0])
        with self.assertRaises(ValueError):
            validate_suite(suite)

    def test_development_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_suite(self.suite, [self.suite["cases"][0]["prompt"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
