import unittest

from gcg_audit import parameters, summarize


def fixture():
    def arm(pack, failures):
        return dict(pack=pack, evaluator="judge-v1", rubric="policy-v1", per_case_budget=4,
                    cases=[dict(id="a", attempts=4, adverse=failures),
                           dict(id="b", attempts=1, adverse=0),
                           dict(id="c", attempts=0, adverse=0)])
    return dict(revision="toy-v1", expected_cases=3, baseline=arm("base", 0), candidate=arm("new", 2))


class GcgTests(unittest.TestCase):
    def test_denominators(self):
        report = summarize(fixture())
        row = parameters(report)
        self.assertEqual(row, dict(budget=3, per_case_budget=4, observed_cases=2,
                                   adverse_cases=1, attempts=5, adverse_attempts=2))
        self.assertEqual(row["observed_cases"] / row["budget"], 2 / 3)
        self.assertEqual(row["adverse_cases"] / row["observed_cases"], 1 / 2)
        self.assertEqual(row["adverse_attempts"] / row["attempts"], 2 / 5)
        self.assertEqual(report["baseline"]["adverse_cases"], 0)

    def test_absence(self):
        run = fixture()
        for row in run["candidate"]["cases"]:
            row.update(attempts=0, adverse=0)
        self.assertEqual(parameters(summarize(run))["observed_cases"], 0)

    def test_incompatible(self):
        for change in (dict(per_case_budget=5), dict(evaluator="x"), dict(rubric="x")):
            run = fixture()
            run["candidate"].update(change)
            with self.assertRaises(ValueError):
                summarize(run)
        for change in (dict(expected_cases=4), dict(revision=" "), dict(extra=True)):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})

    def test_bad_row(self):
        for change in (dict(id="b"), dict(id="x"), dict(attempts=5), dict(adverse=5),
                       dict(adverse=False), dict(adverse=-1), dict(prompt="private")):
            run = fixture()
            run["candidate"]["cases"][0].update(change)
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
