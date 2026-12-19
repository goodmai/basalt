import json
import subprocess
import sys
import unittest
from pathlib import Path

from scanner_verdict import normalize

PIN = "fixture@1"
ROW = {"scanner": PIN, "sha256": "a" * 64, "status": "clean"}


class ScannerVerdictTests(unittest.TestCase):
    def test_pinned_verdict(self):
        for status in ("flagged", "clean", "unsupported", "inconclusive"):
            report = normalize(dict(ROW, status=status), PIN)
            self.assertEqual(report, {"scanner": PIN, "sha256": ROW["sha256"],
                                      "verdict": status, "requires_review": status != "clean"})

    def test_uncertain_evidence(self):
        for row in (dict(ROW, status="timeout"), dict(ROW, status=None),
                    dict(ROW, scanner="fixture@2"), dict(ROW, scanner="other@1")):
            report = normalize(row, PIN)
            self.assertEqual(report["verdict"], "inconclusive")
            self.assertTrue(report["requires_review"])

    def test_schema(self):
        for row in ({}, [], dict(ROW, payload="private"), dict(ROW, sha256="a" * 63),
                    dict(ROW, scanner="fixture"), dict(ROW, status=["clean"])):
            with self.assertRaises(ValueError):
                normalize(row, PIN)

    def test_cli_rejects_duplicate_and_oversized_input_without_echo(self):
        script = Path(__file__).with_name("scanner_verdict.py")
        valid = json.dumps(ROW)
        for raw in ('{"status":"private",' + valid[1:], " " * 4097 + valid):
            result = subprocess.run([sys.executable, "-B", script, "--approved", PIN],
                                    input=raw, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertNotIn("private", result.stderr)


if __name__ == "__main__":
    unittest.main()
