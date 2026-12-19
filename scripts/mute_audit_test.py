import unittest

from mute_audit import summarize


def fixture():
    values = [-1, 1, -1, 1, -2, 2, -2, 2]
    return {
        "revision": "toy-v1", "fit_ids": ["train"], "budget": 0.25,
        "oracle": {"mute": False, "leace": False},
        "cases": {str(i): dict(raw=x, label=i // 4, mute=x + 0.5, leace=x - 0.5)
                  for i, x in enumerate(values)},
    }


class MuteTests(unittest.TestCase):
    def test_equal_means(self):
        report = summarize(fixture())
        raw = report["raw"]
        self.assertEqual(raw["means"], [0, 0])
        self.assertEqual(raw["variances"], [1, 4])
        self.assertEqual(raw["wasserstein_1"], 1)
        self.assertEqual(raw["linear_accuracy"], 0.5)
        self.assertEqual(raw["magnitude_accuracy"], 1)
        for arm in ("mute", "leace"):
            self.assertEqual(report[arm]["distortion"], 0.25)

    def test_balanced_permutation(self):
        run = fixture()
        for i, row in enumerate(run["cases"].values()):
            row["label"] = (i // 2) % 2
        raw = summarize(run)["raw"]
        self.assertEqual(raw["wasserstein_1"], 0)
        self.assertEqual(raw["magnitude_accuracy"], 0.5)

    def test_reject_incomparable(self):
        for bad in (dict(revision=" "), dict(extra=1), dict(fit_ids=["0"]),
                    dict(budget=0), dict(oracle={"mute": True, "leace": False})):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **bad})
        for bad in (dict(mute=-1), dict(label=1), dict(raw=float("nan")), dict(text="x")):
            run = fixture()
            run["cases"]["0"].update(bad)
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
