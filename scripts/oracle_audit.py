"""Synthetic O-LEACE control from appendix I of arXiv:2306.03819.

Only the labeled partition can use the oracle shift. This experiment reports
distortion and leakage metrics and keeps oracle estimates out of deployment.
Run python3 scripts/oracle_audit.py and python3 scripts/oracle_audit_test.py.
"""

import numpy as np

from leace_audit import apply, fit


def oracle_summary(x, labels):
    x = np.asarray(x, dtype=float)
    y = np.asarray(labels)
    if (x.ndim != 2 or not x.size or y.shape != (len(x),) or not np.isfinite(x).all()
            or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2):
        raise ValueError("two labeled synthetic classes required")
    center = x.mean(axis=0)
    means = np.stack([x[y == k].mean(axis=0) for k in (0, 1)])
    oracle = x - means[y.astype(int)] + center
    linear = apply(x, fit(x, y.astype(float)))

    def report(values):
        gap = values[y == 1].mean(axis=0) - values[y == 0].mean(axis=0)
        return {"mean_gap": float(np.linalg.norm(gap)),
                "mse": float(np.mean((values - x) ** 2))}

    return {"oracle_only": report(oracle), "label_free_application": report(linear)}


if __name__ == "__main__":
    labels = np.repeat([0, 1], [90, 10])
    x = np.random.default_rng(42).normal(size=(100, 4))
    x[:, 0] += labels
    print(oracle_summary(x, labels))
