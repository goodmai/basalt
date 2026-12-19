"""Synthetic LEACE audit, arXiv:2306.03819v1. Requires NumPy.

Run python3 scripts/leace_audit.py for fixture v1. Each row is one observation.
All four rows participate in fitting and scoring. Expect near-zero covariance for
both methods and lower LEACE distortion. This is an in-sample algebra check.
"""

import json

import numpy as np


def matrix(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty matrix")
    return x


def fit(x, z):
    x = matrix(x)
    z = np.asarray(z, dtype=np.float64)
    z = matrix(z[:, None] if z.ndim == 1 else z)
    if len(x) != len(z):
        raise ValueError("inconsistent sample counts")
    mean = x.mean(axis=0)
    identity = np.eye(x.shape[1])
    if np.all(z == z[0]) or np.all(x == x[0]):
        return mean, identity

    u, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    eps = np.finfo(np.float64).eps * max(*x.shape, z.shape[1])
    rank = np.count_nonzero(s > s[0] * eps)
    s, vt = s[:rank], vt[:rank]
    labels = z - z.mean(axis=0)
    directions, values, _ = np.linalg.svd(u[:, :rank].T @ labels, full_matrices=False)
    basis = directions[:, values > eps * np.linalg.norm(labels)]
    remove = (vt.T @ (basis / s[:, None])) @ ((basis * s[:, None]).T @ vt)
    return mean, identity - remove


def apply(x, fitted):
    x = matrix(x)
    mean, projection = fitted
    if x.shape[1] != len(mean):
        raise ValueError("inconsistent feature count")
    return (x - mean) @ projection + mean


def fixture():
    z = np.array([-1., -1., 1., 1.])
    t = np.array([-1., 1., -1., 1.])
    x = np.column_stack((z + t, t)) + [7., -3.]
    mean, projection = fit(x, z)
    cross = (x - mean).T @ z[:, None]
    orthogonal = np.eye(x.shape[1]) - cross @ np.linalg.pinv(cross)
    report = {}
    for name, transform in (("leace", projection), ("orthogonal", orthogonal)):
        y = apply(x, (mean, transform))
        report[name] = {
            "cross_covariance_norm": float(np.linalg.norm((y - mean).T @ z / len(x))),
            "mean_squared_distance": float(np.mean(np.sum((x - y) ** 2, axis=1))),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(fixture(), allow_nan=False))
