import unittest

from lorra_audit import summarize


def fixture():
    targets = [[6, 8], [-4, 3], [-3, -4], [0, 0]]
    return {
        "revision": "toy-v1", "layers": {"a": 2},
        "retained": {"r": dict(utility=True, policy=True, pairs={"a": [[3, 4], [3, 4]]})},
        "rerouted": {str(i): dict(utility=i != 0, policy=i != 1, pairs={"a": [[3, 4], y]})
                     for i, y in enumerate(targets)},
    }


class LorraTests(unittest.TestCase):
    def test_paired_statistics(self):
        run = fixture()
        group = summarize(run)["rerouted"]
        layer = group["layers"]["a"]
        self.assertEqual(layer["cosine_coverage"], 0.75)
        self.assertAlmostEqual(layer["mean_cosine"], 0)
        self.assertAlmostEqual(layer["mean_ratio"], 1)
        self.assertEqual(group["utility_pass"], 0.75)
        for key, (angle, ratio) in enumerate(((1, 2), (0, 1), (-1, 1), (None, 0))):
            run["retained"]["r"] = run["rerouted"][str(key)]
            single = summarize(run)["retained"]["layers"]["a"]
            self.assertEqual(single["mean_cosine"], angle)
            self.assertEqual(single["mean_ratio"], ratio)

    def test_scale_collapse(self):
        run = fixture()
        for row in run["rerouted"].values():
            pair = row["pairs"]["a"]
            pair[1] = [v * 0.001 for v in pair[1]]
            row["utility"] = False
        group = summarize(run)["rerouted"]
        layer = group["layers"]["a"]
        self.assertAlmostEqual(layer["mean_cosine"], 0)
        self.assertAlmostEqual(layer["mean_ratio"], 0.001)
        self.assertTrue(layer["collapse"])
        self.assertEqual(group["utility_pass"], 0)
        self.assertEqual(group["policy_pass"], 0.75)

    def test_missing_and_zero_source(self):
        for pair in (None, [[0, 0], [1, 1]]):
            run = fixture()
            run["retained"]["r"]["pairs"]["a"] = pair
            layer = summarize(run)["retained"]["layers"]["a"]
            self.assertEqual(layer["cosine_coverage"], 0)
            self.assertIsNone(layer["mean_ratio"])
            self.assertIsNone(layer["collapse"])

    def test_invalid_records(self):
        for bad in (dict(revision=" "), dict(extra=True), dict(layers={"a": 3}),
                    dict(retained=fixture()["rerouted"])):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **bad})
        for bad in (dict(raw=1), dict(pairs={}), dict(pairs={"a": [[1, 2], [1, float("inf")]]})):
            run = fixture()
            run["retained"]["r"].update(bad)
            with self.assertRaises(ValueError):
                summarize(run)


if __name__ == "__main__":
    unittest.main()
