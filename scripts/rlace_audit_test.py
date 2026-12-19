import unittest

import numpy as np

from rlace_audit import _retain, _simplex, report, trial


class RlaceAuditTests(unittest.TestCase):
    def test_project_and_round(self):
        matrix = np.diag([0.9, 0.3, 0.1, -0.5])
        removed = _simplex(matrix)
        np.testing.assert_allclose(removed, np.diag([0.8, 0.2, 0, 0]), atol=1e-12)
        retained = _retain(np.array([1., 2., -3., 1.]))
        np.testing.assert_allclose(retained.T, retained, atol=1e-12)
        np.testing.assert_allclose(retained @ retained, retained, atol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(retained), 3)

    def test_matched_seed_controls(self):
        summary = report()
        runs = summary["runs"]
        self.assertEqual(runs[0], trial(0))
        self.assertFalse(summary["short_run"]["converged"])
        self.assertEqual(len(runs), 5)
        self.assertGreater(summary["accuracy_std"]["rlace"], 0)
        for run in runs:
            self.assertLessEqual(run["checkpoint"], run["steps"])
            self.assertLess(run["accuracy"]["rlace"], run["accuracy"]["baseline"])
        for control in ("inlp", "random"):
            self.assertLess(sum(r["accuracy"]["rlace"] for r in runs),
                            sum(r["accuracy"][control] for r in runs))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            trial(0, 0)


if __name__ == "__main__":
    unittest.main()
