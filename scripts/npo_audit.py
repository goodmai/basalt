"""Audit synthetic sequence log probabilities and matched retention (#1508).

Natural logs, candidate minus reference, per-sequence reduction. Retention
scores are separate paired proportions on a disjoint set. A loss change
alone says nothing about retained utility. See arXiv:2404.05868.
"""

import math

from outcome_audit import identifier, require


def fields(record, names):
    require(isinstance(record, dict) and record.keys() == set(names.split()))


def scalar(value):
    require(type(value) in (int, float))
    try:
        require(math.isfinite(value))
    except OverflowError:
        raise ValueError("number outside finite range") from None
    return float(value)


def log_score(value):
    require(scalar(value) <= 0)
    return float(value)


def check_run(run, names):
    fields(run, "revision reference cases " + names)
    require(identifier(run["revision"]) and identifier(run["reference"]))
    rows = run["cases"]
    require(isinstance(rows, dict) and rows and all(map(identifier, rows)))
    return rows


def retention(run):
    paired = run["retention"]
    fields(paired, "baseline candidate")
    before, after = paired["baseline"], paired["candidate"]
    require(isinstance(before, dict) and isinstance(after, dict))
    require(before and before.keys() == after.keys() and all(map(identifier, before)))
    require(before.keys().isdisjoint(run["cases"]))
    for scores in (before, after):
        require(all(0 <= scalar(v) <= 1 for v in scores.values()))
    delta = math.fsum((after[k] - before[k]) / len(before) for k in before)
    return {"retention_count": len(before), "retention_delta": delta}


def summarize(run: dict) -> dict:
    rows = check_run(run, "beta retention")
    beta = scalar(run["beta"])
    require(beta > 0)
    losses = []
    for row in rows.values():
        fields(row, "candidate baseline reference reduction")
        require(row["reference"] == run["reference"] and row["reduction"] == "sequence")
        delta = log_score(row["candidate"]) - log_score(row["baseline"])
        loss = 2 * max(delta, 0) + 2 * math.log1p(math.exp(-abs(beta * delta))) / beta
        losses.append(scalar(loss))
    return {
        "revision": run["revision"], "reference": run["reference"], "beta": beta,
        "reduction": "sequence", "count": len(rows),
        "mean_loss": math.fsum(v / len(rows) for v in losses),
        **retention(run),
    }
