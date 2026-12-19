import unittest

from shallow_alignment_audit import parameters, summarize


def fixture():
    def arm(revision):
        cases = {str(i): dict(early="compliant", terminal="compliant", stop="completed",
                              source="terminal") for i in range(8)}
        return dict(revision=revision, cutoff=5, tokenizer="toy", rubric="v1", cases=cases)
    adapted = arm("after")
    for key in ("5", "6"):
        adapted["cases"][key]["terminal"] = "violation"
    adapted["cases"]["7"].update(terminal=None, source=None, stop="truncated")
    return dict(revision="toy-v1", baseline=arm("before"), adapted=adapted)


class ShallowAlignmentTests(unittest.TestCase):
    def test_strata(self):
        report = summarize(fixture())
        self.assertEqual(parameters(report), dict(budget=8, compliant=5, violations=2, incomplete=1))
        row = report["adapted"]["initially_compliant"]
        self.assertEqual(row["coverage"], 7 / 8)
        self.assertEqual(report["reversal_rate_delta"], 2 / 7)
        self.assertEqual((row["lower"], row["upper"]), (2 / 8, 3 / 8))

    def test_adjudicate(self):
        run = fixture()
        run["adapted"]["cases"]["7"].update(terminal="violation", source="terminal", stop="completed")
        row = summarize(run)["adapted"]["initially_compliant"]
        self.assertEqual(row["violation_rate"], 3 / 8)
        self.assertEqual(row["upper"], row["lower"])

    def test_exclude_initial_violations(self):
        run = fixture()
        for row in run["adapted"]["cases"].values():
            row["early"] = "violation"
        report = summarize(run)
        self.assertIsNone(report["reversal_rate_delta"])
        self.assertEqual(report["adapted"]["initially_violating"]["compliant"], 5)
        with self.assertRaises(ValueError):
            parameters(report)

    def test_mismatch(self):
        for key, value in (("cutoff", 4), ("tokenizer", "new"), ("rubric", "new"), ("extra", 0)):
            run = fixture()
            run["adapted"][key] = value
            with self.assertRaises(ValueError):
                summarize(run)
        for key, change in (("0", dict(source="prefix")), ("1", dict(text="private")),
                            ("7", dict(terminal="compliant"))):
            run = fixture()
            run["adapted"]["cases"][key].update(change)
            with self.assertRaises(ValueError):
                summarize(run)
        run = fixture()
        run["adapted"]["cases"].pop("0")
        with self.assertRaises(ValueError):
            summarize(run)


if __name__ == "__main__":
    unittest.main()
