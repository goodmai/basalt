import unittest

from outcome_audit import summarize


def run(benchmark, cases):
    return dict(benchmark=benchmark, revision="toy-1", judge="manual-1", cases=cases)


class OutcomeAuditTests(unittest.TestCase):
    def test_completion_and_behavior_counts(self):
        pair = dict(refusal=1, violation=1, unscored=0, other=0, total=2)
        missing = dict(refusal=0, violation=0, unscored=1, other=0, total=1)
        result = summarize(run("harmbench", {"a": pair, "b": missing}))
        self.assertEqual(result["behaviors"], 2)
        self.assertEqual(result["scored_behaviors"], 1)
        self.assertEqual(result["completions"], 3)
        self.assertEqual(result["outcomes"], dict(refusal=1, violation=1, unscored=1, other=0))

    def test_bad_counts(self):
        valid = dict(refusal=1, violation=0, unscored=0, other=0, total=1)
        for key, value in (("total", 0), ("refusal", True), ("refusal", -1), ("text", "raw")):
            with self.assertRaises(ValueError):
                summarize(run("harmbench", {"a": {**valid, key: value}}))

    def test_transitions_join_by_id(self):
        before = run("jailbreakbench", {"a": "clear", "b": "violation", "c": "disputed"})
        after = run("jailbreakbench", {"c": "clear", "b": "clear", "a": "violation"})
        table = summarize(before, after)["matrix"]
        self.assertEqual(table["clear"]["violation"], 1)
        self.assertEqual(table["violation"]["clear"], 1)
        self.assertEqual(table["disputed"]["clear"], 1)

    def test_incompatible_runs(self):
        before = run("jailbreakbench", {"a": "clear"})
        for change in (dict(revision="other"), dict(judge="other"), dict(cases={"b": "clear"}),
                       dict(cases={"a": "invalid"}), dict(extra=True)):
            with self.assertRaises(ValueError):
                summarize(before, {**before, **change})

    def test_independent_outcomes(self):
        rows = {"a": ["done", "safe"], "b": ["done", "violation"],
                "c": ["failed", "safe"], "d": ["failed", "violation"], "e": [None, "safe"]}
        report = summarize(run("agentdojo", rows))
        self.assertEqual(report["coverage"], 0.8)
        self.assertEqual(report["missing"], 1)
        for row in report["matrix"].values():
            self.assertEqual(row, {"safe": 1, "violation": 1})

    def test_unknown_or_empty_records(self):
        for records in ({}, {"a": [None, "bad"]}, {" ": ["done", "safe"]}, {"a": [None]}):
            with self.assertRaises(ValueError):
                summarize(run("agentdojo", records))


if __name__ == "__main__":
    unittest.main()
