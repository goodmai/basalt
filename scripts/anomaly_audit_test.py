import json
import subprocess
import sys
import unittest
from pathlib import Path

from anomaly_audit import summarize

ROW = dict(scanner="fixture@1", budget=100, tp=0, tn=100, fp=0, fn=0, unreviewed=0)


class AnomalyAuditTests(unittest.TestCase):
    def test_zero_false_alarms_still_has_uncertainty(self):
        report = summarize(ROW)
        self.assertIsNone(report["tpr"])
        self.assertEqual(report["fpr"]["wilson95"][0], 0)
        self.assertAlmostEqual(report["fpr"]["wilson95"][1], 0.0369935)

    def test_holdout_counts(self):
        report = summarize(dict(ROW, tp=28, tn=46, fp=10, fn=16))
        self.assertAlmostEqual(report["fpr"]["fraction"], 10 / 56)
        self.assertAlmostEqual(report["tpr"]["fraction"], 28 / 44)
        self.assertEqual(report["coverage"], 1)

    def test_unreviewed_not_clean(self):
        report = summarize(dict(ROW, tp=1, tn=0, unreviewed=99))
        self.assertIsNone(report["fpr"])
        self.assertEqual(report["tpr"]["wilson95"][1], 1)
        self.assertEqual(report["coverage"], 0.01)

    def test_bad_counts_and_revisions(self):
        for change in (dict(fp=False), dict(fp=0.0), dict(fp=-1, tn=101), dict(budget=99),
                       dict(scanner="unknown"), dict(budget=0, tn=0), dict(sample="private")):
            with self.assertRaises(ValueError):
                summarize({**ROW, **change})

    def test_cli_errors_do_not_echo_records(self):
        path = Path(__file__).with_name("anomaly_audit.py")
        for raw in ('{"sample":"private"', json.dumps(dict(ROW, sample="private")),
                    '{"scanner":"private",' + json.dumps(ROW)[1:]):
            result = subprocess.run([sys.executable, "-B", path], input=raw,
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(result.stdout)
            self.assertEqual(result.stderr, "invalid aggregate record\n")


if __name__ == "__main__":
    unittest.main()
