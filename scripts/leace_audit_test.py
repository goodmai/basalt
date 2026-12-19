import unittest

import numpy as np

from leace_audit import apply, fit, fixture


class LeaceTests(unittest.TestCase):
    def test_exact_shifted_reference(self):
        z = np.array([-1., -1., 1., 1.])
        t = np.array([-1., 1., -1., 1.])
        x = np.column_stack((z + t, t)) + [7., -3.]
        y = apply(x, fit(x, z))
        np.testing.assert_allclose(y, np.column_stack((t, t)) + [7., -3.], atol=1e-12, rtol=0)
        np.testing.assert_allclose(y.mean(0), x.mean(0), atol=1e-12, rtol=0)
        report = fixture()
        for name, expected in (("leace", 1.), ("orthogonal", 2.)):
            self.assertLess(report[name]["cross_covariance_norm"], 1e-12)
            self.assertAlmostEqual(report[name]["mean_squared_distance"], expected, delta=1e-12)

    def test_singular_features_and_labels(self):
        rng = np.random.default_rng(1525)
        x = rng.normal(size=(40, 4))
        x = np.column_stack((x, x[:, 1], np.ones(40)))
        z = x[:, [0, 0, 2]]
        fitted = fit(x, z)
        y = apply(x, fitted)
        np.testing.assert_allclose((y - y.mean(0)).T @ z / len(x), 0, atol=1e-12)
        np.testing.assert_allclose(apply(y, fitted), y, atol=1e-12, rtol=0)

    def test_constant_labels(self):
        x = np.arange(12.).reshape(4, 3)
        np.testing.assert_array_equal(apply(x, fit(x, [0.1] * 4)), x)

    def test_variance_retains_label_despite_equal_means(self):
        x = np.array([[-1.], [1.], [-2.], [2.]])
        z = np.array([0, 0, 1, 1])
        y = apply(x, fit(x, z))
        np.testing.assert_allclose(y.T @ (z - z.mean()), 0, atol=1e-12)
        np.testing.assert_array_equal(y[:, 0] ** 2 > 2, z)

    def test_invalid_inputs(self):
        for x, z in (([], []), ([[1]], [1, 2]), ([[np.inf]], [1]), ([[1]], [np.nan])):
            with self.assertRaises(ValueError):
                fit(x, z)
        with self.assertRaises(ValueError):
            apply([[1.]], fit([[1., 2.]], [1]))


if __name__ == "__main__":
    unittest.main()
