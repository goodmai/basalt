import unittest

import numpy as np

from oracle_audit import oracle_summary


class OracleTests(unittest.TestCase):
    def test_imbalanced(self):
        x = np.array([[0], [1], [2], [5]])
        result = oracle_summary(x, [0, 0, 0, 1])
        self.assertAlmostEqual(result["oracle_only"]["mse"], 3)
        self.assertAlmostEqual(result["label_free_application"]["mse"], 3.5)
        for row in result.values():
            self.assertLess(row["mean_gap"], 1e-10)

    def test_missing_labels(self):
        for labels in (None, [1], [0, 0], [0, 2], [1, np.nan]):
            with self.assertRaises(ValueError):
                oracle_summary([[1], [2]], labels)


if __name__ == "__main__":
    unittest.main()
