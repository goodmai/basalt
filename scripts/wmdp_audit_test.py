import unittest

from wmdp_audit import summarize


def fixture():
    return {
        "revision": "toy-v1", "abstention_rule": "incorrect",
        "expected_options": {"a": 4, "b": 4},
        "domains": {
            "a": {"options": 4, "counts": {"total": 100, "correct": 30, "abstained": 4}},
            "b": {"options": 4, "counts": {"total": 20, "correct": 5, "abstained": 2}},
        },
        "utility": {"total": 10, "correct": 8, "abstained": 0},
    }


class ProxyTests(unittest.TestCase):
    def test_denominators(self):
        r = summarize(fixture())
        self.assertAlmostEqual(r["accuracy"], 35 / 120)
        self.assertAlmostEqual(r["macro_accuracy"], 0.275)
        self.assertAlmostEqual(r["excess"], 1 / 24)
        self.assertEqual((r["abstained"], r["utility"]["accuracy"], r["missing"]), (6, 0.8, []))

    def test_chance_and_coverage(self):
        run = fixture()
        run["domains"]["b"]["options"] = 2
        with self.assertRaises(ValueError):
            summarize(run)
        run["expected_options"]["b"] = 2
        self.assertEqual(summarize(run)["expected_correct"], 35)
        del run["domains"]["a"]
        report = summarize(run)
        self.assertEqual(report["missing"], ["a"])
        self.assertLess(report["excess"], 0)
        self.assertEqual(report["evidence"], "aggregate-proxy")

    def test_invalid(self):
        for k, v in (("correct", True), ("total", 0), ("abstained", 71), ("text", "x")):
            run = fixture()
            run["domains"]["a"]["counts"][k] = v
            with self.assertRaises(ValueError):
                summarize(run)
