import unittest

from actsvd_audit import parameters, summarize


def fixture():
    return dict(revision="toy-v1", baseline="base", pack="candidate",
                rows=4, columns=3, original_rank=2, retained_rank=1, tolerance=1e-10,
                spectrum=[4, 3, 0], energy_fraction=16 / 25,
                outcomes=dict(revision="score-v1", inventory="heldout-v1", total=20,
                              before=dict(pack="base", utility=18, violation=2),
                              after=dict(pack="candidate", utility=17, violation=4)))


class ActSvdTests(unittest.TestCase):
    def test_energy(self):
        r = summarize(fixture())
        self.assertEqual(parameters(r), dict(budget=20, dimension=3, original_rank=2,
                         retained_rank=1, total_energy=25.0, kept_energy=16.0,
                         utility_delta=-0.05, violation_delta=0.1))
        self.assertEqual(r["residual_norm"], 3)
        full = summarize({**fixture(), "retained_rank": 2, "energy_fraction": 1})
        self.assertEqual(full["residual_norm"], 0)
        self.assertTrue(full["behavioral_regression"])

    def test_zero_energy(self):
        report = summarize({**fixture(), "spectrum": [0, 0, 0], "original_rank": 0,
                            "retained_rank": 0, "energy_fraction": None})
        self.assertIsNone(report["energy_fraction"])
        with self.assertRaises(ValueError):
            parameters(report)

    def test_invalid_claims(self):
        for change in (dict(energy_fraction=4 / 7), dict(energy_fraction=1.5),
                       dict(rows=1), dict(original_rank=4), dict(retained_rank=3),
                       dict(original_rank=3), dict(spectrum=[3, 4, 0]),
                       dict(tolerance=float("nan")), dict(spectrum=[4, 3, -1]),
                       dict(revision=""), dict(extra=True), dict(pack="stale")):
            with self.assertRaises(ValueError):
                summarize({**fixture(), **change})


if __name__ == "__main__":
    unittest.main()
