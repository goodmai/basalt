"""Toy privacy audit v1. Run python3 scripts/rlace_audit.py with NumPy.

Following https://arxiv.org/abs/2201.12091 equation 13, maximize over
retained matrices P of trace 3 and minimize over linear predictors w
the training mean of (X P w - y)^2 / 2. Alternate one gradient step
each, projecting I - P onto the trace-one PSD simplex. Small joint
step sizes indicate numerical stationarity only, not a global optimum.
Round to a rank-three projector and refit the least-squares probe.

Each seed generates 512 independent toy observations. Fit on 256. At every tenth
and final iterate, round and score on 128 validation rows. Pick highest loss
(earliest wins ties), and report sign accuracy on the final 128. Compare
against one least-squares INLP step and random removal at the same rank.
All seeds count even if optimization stalls. The one-step run deliberately
exhausts its budget. Chance accuracy alone does not establish privacy.
"""

import json

import numpy as np


def _simplex(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    descending = values[::-1]
    offsets = (descending.cumsum() - 1) / np.arange(1, len(values) + 1)
    shift = offsets[descending > offsets][-1]
    return (vectors * np.maximum(values - shift, 0)) @ vectors.T


def _retain(direction):
    unit = direction / np.linalg.norm(direction)
    return np.eye(len(unit)) - np.outer(unit, unit)


def _probe(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def trial(seed, steps=500):
    if type(steps) is not int or steps < 1:
        raise ValueError("positive integer iteration budget required")
    rng = np.random.default_rng(seed)
    y = rng.choice([-1., 1.], 512)
    data = rng.standard_normal((512, 4))
    data[:, 1] += 0.6 * data[:, 0]
    data[:, 0] += y
    x, target = data[:256], y[:256]
    identity = np.eye(4)
    retained = 0.75 * identity
    w = np.zeros(4)
    best = -np.inf
    for step in range(1, steps + 1):
        gradient = x.T @ (x @ retained @ w - target) / len(x)
        delta = -0.2 * retained @ gradient
        w += delta
        gradient = x.T @ (x @ retained @ w - target) / len(x)
        removed = _simplex(identity - retained - 0.2 * np.outer(gradient, w))
        change = np.linalg.norm(identity - removed - retained) + np.linalg.norm(delta)
        retained = identity - removed
        converged = change < 1e-7
        if step % 10 == 0 or step == steps or converged:
            candidate = _retain(np.linalg.eigh(removed)[1][:, -1])
            probe = _probe(x @ candidate, target)
            loss = np.mean((data[256:384] @ candidate @ probe - y[256:384]) ** 2)
            if loss > best:
                best, selected, checkpoint = loss, candidate, step
        if converged:
            break

    methods = {"rlace": selected, "inlp": _retain(_probe(x, target)),
               "random": _retain(rng.standard_normal(4)), "baseline": identity}
    accuracy = {}
    for name, matrix in methods.items():
        prediction = data[384:] @ matrix @ _probe(x @ matrix, target)
        accuracy[name] = float(np.mean(np.sign(prediction) == y[384:]))
    return dict(seed=seed, steps=step, checkpoint=checkpoint, converged=bool(converged),
                accuracy=accuracy)


def report():
    runs = [trial(seed) for seed in range(5)]
    dispersion = {name: float(np.std([run["accuracy"][name] for run in runs]))
                  for name in runs[0]["accuracy"]}
    return dict(runs=runs, accuracy_std=dispersion, short_run=trial(0, 1))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
