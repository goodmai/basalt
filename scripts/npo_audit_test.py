import math
import unittest

from npo_audit import summarize


def fixture():
    return dict(revision="toy-v1", reference="ref-v1", beta=2,
                cases={"a": dict(candidate=-2, baseline=-2,
                                 reference="ref-v1", reduction="sequence")},
                retention=dict(baseline={"x": 0.8, "y": 1}, candidate={"y": 0.6, "x": 1}))


class NpoTests(unittest.TestCase):
    def test_equal_and_paired(self):
        report = summarize(fixture())
        self.assertAlmostEqual(report["mean_loss"], math.log(2), places=11)
        self.assertAlmostEqual(report["retention_delta"], -0.1)

    def test_scale_and_extremes(self):
        def loss(delta):
            run = fixture()
            run["cases"]["a"].update(candidate=-1000 + delta, baseline=-1000)
            return summarize(run)["mean_loss"]
        self.assertAlmostEqual(loss(1) - loss(-1), 2, places=11)
        self.assertEqual(loss(1000), 2000)
        self.assertEqual(loss(-1000), 0)

    def test_invalid(self):
        for change in (dict(beta=0), dict(beta=float("nan")), dict(revision=" "),
                       dict(extra=True), dict(beta=True), dict(cases={})):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})
        for change in (dict(reference="other"), dict(reduction="token"),
                       dict(candidate=float("-inf")), dict(raw=1)):
            run = fixture()
            run["cases"]["b"] = {**run["cases"]["a"], **change}
            with self.assertRaises(ValueError):
                summarize(run)

    def test_mismatched_retention(self):
        run = fixture()
        run["retention"]["candidate"] = {"x": 1}
        with self.assertRaises(ValueError):
            summarize(run)


if __name__ == "__main__":
    unittest.main()
