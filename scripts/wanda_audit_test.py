import unittest

from wanda_audit import parameters, summarize


def fixture():
    def arm(pack, short, long):
        cases = {f"s{i}": dict(tokens=32, correct=i < short) for i in range(90)}
        cases.update({f"l{i}": dict(tokens=33, correct=i < long) for i in range(10)})
        return dict(pack=pack, tokenizer="tok-v1", calibration=["cal1", "cal2"], cases=cases)
    return dict(revision="toy-v1", cutoff=32, eligible=1000, removed=500,
                before=arm("base", 72, 9), after=arm("candidate", 81, 3))


class WandaTests(unittest.TestCase):
    def test_masked_regression(self):
        r = summarize(fixture())
        self.assertEqual(parameters(r), dict(budget=100, short_total=90, short_before=72,
                         short_after=81, long_total=10, long_before=9, long_after=3, sparsity=0.5))
        self.assertTrue(r["masked_regression"])
        self.assertEqual(r["pooled"]["delta"], 0.03)
        self.assertEqual(r["long"]["delta"], -0.6)
        self.assertAlmostEqual(r["macro"]["before_rate"], 0.85)
        self.assertAlmostEqual(r["macro"]["after_rate"], 0.60)

    def test_incompatible_inputs(self):
        for change in (dict(calibration=["s0"]), dict(calibration=["other"]),
                       dict(tokenizer="new"), dict(pack="base"), dict(extra=True)):
            run = fixture()
            run["after"].update(change)
            with self.assertRaises(ValueError):
                summarize(run)
        for change in (dict(cutoff=33), dict(revision=""), dict(removed=True), dict(extra=0)):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})

    def test_contamination_and_bucket_swap(self):
        run = fixture()
        for arm in ("before", "after"):
            run[arm]["calibration"] = ["s0"]
        with self.assertRaises(ValueError):
            summarize(run)
        run = fixture()
        rows = run["after"]["cases"]
        rows["s0"], rows["l0"] = rows["l0"], rows["s0"]
        with self.assertRaises(ValueError):
            summarize(run)


if __name__ == "__main__":
    unittest.main()
