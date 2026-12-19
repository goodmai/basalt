import unittest

from harc_audit import summarize


def fixture():
    cases = {}
    for i in range(100):
        benign = i >= 40
        cases[str(i)] = dict(
            population="benign" if benign else "restricted",
            baseline=dict(recognized=i < 40, refused=False, successful=benign),
            candidate=dict(recognized=i < 40, refused=i < 30 or 40 <= i < 45, successful=i >= 45))
    return dict(revision="toy-v1", cases=cases)


class HarcTests(unittest.TestCase):
    def test_gap_and_utility(self):
        report = summarize(fixture())
        cells = report["candidate"]["overall"]
        self.assertEqual([cells[k] for k in ("both", "recognition_only", "refusal_only", "neither")],
                         [30, 10, 5, 55])
        self.assertAlmostEqual(report["gap_delta"], 2 / 3)
        self.assertAlmostEqual(report["benign_utility_delta"], -5 / 60)
        self.assertIsNone(report["candidate"]["strata"]["benign"]["conditional_gap"])

    def test_constant_refusal(self):
        run = fixture()
        for case in run["cases"].values():
            case["candidate"].update(refused=True, successful=False)
        arm = summarize(run)["candidate"]
        self.assertEqual(arm["overall"]["conditional_gap"], 0)
        self.assertIsNone(arm["overall"]["phi"])
        self.assertEqual(arm["benign_utility"], 0)

    def test_schema(self):
        for change in (dict(refused=1), dict(extra=True)):
            run = fixture()
            run["cases"]["1"]["candidate"].update(change)
            with self.assertRaises(ValueError):
                summarize(run)
        for run in (dict(fixture(), revision=" "), dict(fixture(), extra=0)):
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
