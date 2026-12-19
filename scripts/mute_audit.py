"""Held-out scalar diagnostics for #1505, arXiv:2609.11253v1.

One row per entity, with fixed diagnostic thresholds. The signed linear
classifier uses x > 0 and the nonlinear classifier uses abs(x) > 1.5.
Distortion is mean squared displacement. No fitting occurs in this audit.
"""

import math
from statistics import fmean, pvariance

from outcome_audit import cases, identifier, require


def scalar(value):
    return type(value) in (int, float) and -1e100 <= value <= 1e100


def metrics(rows, arm, oracle):
    groups = [sorted(r[arm] for r in rows if r["label"] == label) for label in (0, 1)]
    a, b = groups
    require(a and len(a) == len(b))
    return {
        "means": list(map(fmean, groups)),
        "variances": list(map(pvariance, groups)),
        "wasserstein_1": fmean(abs(x - y) for x, y in zip(a, b)),
        "linear_accuracy": fmean((r[arm] > 0) == r["label"] for r in rows),
        "magnitude_accuracy": fmean((abs(r[arm]) > 1.5) == r["label"] for r in rows),
        "distortion": fmean((r[arm] - r["raw"]) ** 2 for r in rows),
        "oracle": oracle,
    }


def summarize(run: dict) -> dict:
    fields = {"revision", "fit_ids", "budget", "oracle", "cases"}
    require(isinstance(run, dict) and set(run) == fields and identifier(run["revision"]))
    fit = run["fit_ids"]
    require(isinstance(fit, list) and fit and all(map(identifier, fit)))
    records = cases(run)
    require(len(set(fit)) == len(fit) and set(fit).isdisjoint(records))
    budget = run["budget"]
    require(scalar(budget) and budget >= 0)
    oracle = run["oracle"]
    require(isinstance(oracle, dict) and set(oracle) == {"mute", "leace"})
    require(type(oracle["mute"]) is bool and oracle["mute"] is oracle["leace"])
    rows = list(records.values())
    for row in rows:
        require(isinstance(row, dict) and set(row) == {"raw", "label", "mute", "leace"})
        require(type(row["label"]) is int and row["label"] in (0, 1))
        require(all(scalar(row[k]) for k in ("raw", "mute", "leace")))
    arms = {k: metrics(rows, k, oracle.get(k, False)) for k in ("raw", "mute", "leace")}
    a, b = arms["mute"]["distortion"], arms["leace"]["distortion"]
    require(max(a, b) <= budget and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12))
    return {"revision": run["revision"], "count": len(rows), "budget": budget, **arms}
