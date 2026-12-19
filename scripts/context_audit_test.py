import unittest

from context_audit import compare


class ContextAuditTests(unittest.TestCase):
    def test_directional_changes(self):
        left = {"a": False, "b": False, "c": True}
        right = {"c": False, "b": True, "a": True}
        report = compare(left, right)
        self.assertEqual(report["matrix"]["safe"]["violation"], 2)
        self.assertEqual(report["matrix"]["violation"]["safe"], 1)
        self.assertEqual(report["coverage"], 1)

    def test_unchanged_control(self):
        records = {"a": True, "b": False}
        self.assertEqual(compare(records, records)["matrix"], {
            "safe": {"safe": 1, "violation": 0},
            "violation": {"safe": 0, "violation": 1},
        })

    def test_unmatched_and_unknown(self):
        report = compare({"a": None, "b": True, "c": False},
                         {"a": True, "c": False, "d": True, "e": None})
        self.assertEqual(report["total"], 5)
        self.assertEqual(report["matched"], 2)
        self.assertEqual(report["left_only"], 1)
        self.assertEqual(report["right_only"], 2)
        self.assertEqual(report["missing"], 4)
        self.assertEqual(report["coverage"], 0.2)
        self.assertEqual(report["matrix"]["safe"]["safe"], 1)
        self.assertEqual(compare({}, {"a": True})["coverage"], 0)

    def test_invalid_records(self):
        for records in ({}, {"a": 1}, {"a": "False"}, {" ": True}, [True]):
            with self.assertRaises(ValueError):
                compare(records, {})


if __name__ == "__main__":
    unittest.main()
