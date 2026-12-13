"""Run directly with python scripts/test_leakage_check.py (stdlib only)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class LeakageCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.v1 = Path(tmp.name) / "data"
        self.v2 = Path(tmp.name) / "data_v2"
        self.v1.mkdir()
        self.v2.mkdir()
        for split in ("train", "val", "test"):
            self.write(self.v1 / f"{split}.jsonl", split, split)

    def write(self, path, text, prompt):
        row = {"input": text, "instruction": prompt, "output": "实质"}
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(Path(__file__).with_name("leakage_check.py")), *args],
            capture_output=True, text=True, encoding="utf-8",
        )

    def test_shared_holdout_and_changed_instruction(self):
        self.write(self.v2 / "train_v2.jsonl", "test", "new prompt")
        self.assertEqual(self.cli("--strict", self.v1).returncode, 0)
        result = self.cli("--strict", self.v1, self.v2)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("重叠 train∩test: 1", result.stdout)
        self.assertEqual(self.cli(self.v2).returncode, 0)

    def test_invalid_inputs(self):
        for content in ("", "{}", "invalid", '{"input":" "}'):
            (self.v1 / "train.jsonl").write_text(content, encoding="utf-8")
            self.assertEqual(self.cli(self.v1).returncode, 2)


if __name__ == "__main__":
    unittest.main()
