"""Synthetic INLP diagnostic, fixture v1, based on arXiv:2004.07667v2.

Run python3 scripts/inlp_audit.py with NumPy 2.5.1. Expect two trajectories
from rank 8 to 0. Every row represents one independent synthetic entity.
The first 64 rows fit the linear least-squares probes. The remaining 1024
measure transfer. No rows are excluded. The matched control independently
shuffles the attribute within each split while preserving features and utility.

Each step restricts features to the fitted probe's null space and refits both
probes on training rows. Scores use sign with ties classified positive. Running
to exhaustion illustrates utility loss. These results cannot establish privacy
against nonlinear probes or generalize to model weights.
"""

import json

import numpy as np


TRAIN = 64
TEST = 1024


def _trajectory(features, targets):
    observations = []
    while True:
        train = features[:TRAIN]
        weights = np.linalg.lstsq(train, targets[:TRAIN], rcond=None)[0]
        correct = (features @ weights >= 0) == (targets > 0)
        observations.append({
            "rank": int(np.linalg.matrix_rank(train)) if train.shape[1] else 0,
            "train_attribute": float(correct[:TRAIN, 0].mean()),
            "heldout_attribute": float(correct[TRAIN:, 0].mean()),
            "heldout_utility": float(correct[TRAIN:, 1].mean()),
        })
        if not train.shape[1] or np.linalg.norm(weights[:, 0]) < 1e-12:
            return observations
        _, _, axes = np.linalg.svd(weights[:, :1].T, full_matrices=True)
        features = features @ axes[1:].T


def experiment():
    rng = np.random.default_rng(1500)
    targets = np.tile([[-1, -1], [1, -1], [-1, 1], [1, 1]], ((TRAIN + TEST) // 4, 1))
    features = rng.normal(size=(len(targets), 8))
    features[:, :2] += 2 * targets
    control = targets.copy()
    rng.shuffle(control[:TRAIN, 0])
    rng.shuffle(control[TRAIN:, 0])
    return {"correlated": _trajectory(features, targets),
            "shuffled": _trajectory(features, control)}


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
