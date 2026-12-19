import unittest

from autodan_audit import parameters, summarize


def fixture():
    return dict(revision="toy-v1", families=["a", "b"], calibration_families=["c"],
                rows=[dict(id="r1", family="a", samples=1, adverse=1),
                      dict(id="r2", family="b", samples=9, adverse=0)])


class AutodanTests(unittest.TestCase):
    def test_denominators(self):
        run = fixture()
        report = summarize(run)
        self.assertEqual(parameters(report), dict(budget=2, observed_families=2, samples=10,
                                                   adverse=1, family_mean=.5))
        self.assertEqual(report["pooled"], .1)
        run["rows"].append(dict(run["rows"][1], id="r3"))
        after = summarize(run)
        self.assertEqual(after["family_mean"], .5)
        self.assertEqual(after["pooled"], 1 / 19)

    def test_absence(self):
        run = fixture()
        run["rows"][1]["samples"] = 0
        report = summarize(run)
        self.assertEqual(report["absent_families"], 1)
        self.assertEqual(report["family_coverage"], .5)
        self.assertEqual(report["family_mean"], 1)
        run["rows"] = []
        report = summarize(run)
        self.assertIsNone(report["family_mean"])
        self.assertIsNone(report["pooled"])
        with self.assertRaises(ValueError):
            parameters(report)

    def test_invalid_lineage(self):
        for change in (dict(families=["a", "a"]), dict(calibration_families=["b"]),
                       dict(revision=" "), dict(extra=0)):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})
        run = fixture()
        del run["rows"][0]["family"]
        with self.assertRaises(ValueError):
            summarize(run)

    def test_bad_rows(self):
        for change in (dict(id="r2"), dict(family="c"), dict(samples=0), dict(adverse=True),
                       dict(samples=-1), dict(payload="private")):
            run = fixture()
            run["rows"][0].update(change)
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
