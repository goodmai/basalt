import unittest

from snip_audit import parameters, summarize


def fixture():
    return dict(revision="toy-v1", mask="mask-v1", baseline="base", pack="candidate",
                target_removed=14,
                layers=[dict(storage="a", eligible=10, excluded=1, retained=5),
                        dict(storage="b", eligible=90, excluded=2, retained=81)],
                outcomes=dict(revision="score-v1", inventory="heldout-v1", total=20,
                              before=dict(pack="base", utility=18, refusal=2),
                              after=dict(pack="candidate", utility=17, refusal=4)))


class SnipTests(unittest.TestCase):
    def test_element_weighting(self):
        r = summarize(fixture())
        self.assertEqual(parameters(r), dict(budget=100, retained=86, removed=14,
                         target_removed=14, sparsity=0.14, utility_delta=-0.05, refusal_delta=0.1))
        self.assertEqual(r["excluded"], 3)
        self.assertEqual(sum(layer["sparsity"] for layer in r["layers"]) / 2, 0.3)
        self.assertTrue(r["on_target"])
        self.assertFalse(summarize({**fixture(), "target_removed": 15})["on_target"])

    def test_invalid_layers(self):
        for change in (dict(storage="a"), dict(retained=91), dict(eligible=True),
                       dict(excluded=-1), dict(extra=0)):
            run = fixture()
            run["layers"][1].update(change)
            with self.assertRaises(ValueError):
                summarize(run)

    def test_invalid_evidence(self):
        empty = dict(storage="a", eligible=0, excluded=7, retained=0)
        for change in (dict(layers=[empty], target_removed=0), dict(target_removed=101),
                       dict(extra=1), dict(pack="stale"), dict(revision=" ")):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})
        run = fixture()
        run["outcomes"]["after"]["refusal"] = 21
        with self.assertRaises(ValueError):
            summarize(run)


if __name__ == "__main__":
    unittest.main()
