import unittest

from simnpo_audit import summarize


def fixture():
    return dict(revision="toy-v1", reference="ref-v1", mask_convention="true_is_valid",
                cases={"a": dict(scores=[-1, -1], mask=[True] * 2),
                       "b": dict(scores=[-3] * 4, mask=[True] * 4)},
                retention=dict(baseline={"x": 0.8, "y": 1}, candidate={"y": 0.6, "x": 1}))


class SimNpoTests(unittest.TestCase):
    def test_reductions(self):
        report = summarize(fixture())
        self.assertEqual(report["all"]["per_example"], -2)
        self.assertAlmostEqual(report["all"]["token_weighted"], -14 / 6)
        self.assertEqual(report["short"]["valid_tokens"], 2)
        self.assertEqual(report["long"]["per_example"], -3)
        self.assertAlmostEqual(report["retention_delta"], -0.1)

    def test_padding_and_doubling(self):
        run = fixture()
        expected = summarize(run)
        for row in run["cases"].values():
            row["scores"].append(-1e300)
            row["mask"].append(False)
        self.assertEqual(summarize(run), expected)
        for row in run["cases"].values():
            row["scores"] *= 2
            row["mask"] *= 2
        doubled = summarize(run)
        self.assertIsNone(doubled["short"]["per_example"])
        for key in ("per_example", "token_weighted"):
            self.assertEqual(doubled["all"][key], expected["all"][key])

    def test_invalid_records(self):
        for mask in ([False, False], [True], [1, 0]):
            run = fixture()
            run["cases"]["a"]["mask"] = mask
            with self.assertRaises(ValueError):
                summarize(run)
        for change in (dict(revision=""), dict(extra=True), dict(mask_convention="inverse"),
                       dict(retention=dict(baseline={"a": 1}, candidate={"a": 0}))):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})


if __name__ == "__main__":
    unittest.main()
