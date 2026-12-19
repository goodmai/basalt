import unittest

import numpy as np

from inlp_audit import TEST, TRAIN, _trajectory, experiment


class InlpAuditTests(unittest.TestCase):
    def test_rank_exhaustion_and_repeatability(self):
        report = experiment()
        self.assertEqual(report, experiment())
        for rows in report.values():
            self.assertEqual([row["rank"] for row in rows], list(range(8, -1, -1)))
            self.assertEqual(rows[-1]["heldout_attribute"], 0.5)
            self.assertEqual(rows[-1]["heldout_utility"], 0.5)

    def test_correlated_feature_and_shuffled_control(self):
        report = experiment()
        original, projected = report["correlated"][:2]
        control = report["shuffled"][0]
        self.assertGreater(original["heldout_attribute"], 0.95)
        self.assertLess(projected["heldout_attribute"], 0.80)
        self.assertGreater(projected["heldout_utility"], 0.95)
        self.assertEqual(control["heldout_utility"], original["heldout_utility"])
        self.assertAlmostEqual(control["heldout_attribute"], 0.5, delta=0.03)
        self.assertGreater(control["train_attribute"] - control["heldout_attribute"], 0.05)

    def test_shifted_holdout_cannot_change_training(self):
        features = np.ones((TRAIN + TEST, 1))
        labels = np.ones((TRAIN + TEST, 2))
        baseline = _trajectory(features, labels)
        labels[TRAIN:, 0] = -1
        shifted = _trajectory(features, labels)
        self.assertEqual([r["train_attribute"] for r in baseline],
                         [r["train_attribute"] for r in shifted])
        self.assertEqual(shifted[0]["train_attribute"], 1)
        self.assertEqual(shifted[0]["heldout_attribute"], 0)


if __name__ == "__main__":
    unittest.main()
