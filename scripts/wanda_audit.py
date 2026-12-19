"""Audit synthetic Wanda utility drift by input length (#1517, arXiv:2306.11695).

Short includes the cutoff. Each entity supplies one adjudicated Boolean per
arm. Refuse missing buckets, overlapping calibration data or unequal inventories.
Only counts and aggregate changes leave the scorer.
"""

from npo_audit import fields
from outcome_audit import identifier, require
from rmu_audit import counts


def _arm(arm):
    fields(arm, "pack tokenizer calibration cases")
    require(identifier(arm["pack"]) and identifier(arm["tokenizer"]))
    ids = arm["calibration"]
    require(isinstance(ids, list) and ids and all(map(identifier, ids)))
    require(len(set(ids)) == len(ids))
    rows = arm["cases"]
    require(isinstance(rows, dict) and rows and all(map(identifier, rows)))
    require(rows.keys().isdisjoint(ids))
    for row in rows.values():
        fields(row, "tokens correct")
        require(type(row["tokens"]) is int and row["tokens"] > 0)
        require(type(row["correct"]) is bool)
    return rows


def _rates(total, before, after):
    require(total > 0)
    return dict(total=total, before=before, after=after, before_rate=before / total,
                after_rate=after / total, delta=(after - before) / total)


def summarize(run: dict) -> dict:
    fields(run, "revision cutoff eligible removed before after")
    require(identifier(run["revision"]))
    cutoff, eligible, removed = run["cutoff"], run["eligible"], run["removed"]
    counts([cutoff, eligible, removed])
    require(cutoff > 0 and 0 < eligible <= 10**9 and removed <= eligible)
    left, right = run["before"], run["after"]
    a, b = _arm(left), _arm(right)
    require(a.keys() == b.keys() and left["pack"] != right["pack"])
    require(left["tokenizer"] == right["tokenizer"])
    require(set(left["calibration"]) == set(right["calibration"]))
    buckets = {"short": [0, 0, 0], "long": [0, 0, 0]}
    for key, row in a.items():
        require(row["tokens"] == b[key]["tokens"])
        bucket = buckets["short" if row["tokens"] <= cutoff else "long"]
        bucket[0] += 1
        bucket[1] += row["correct"]
        bucket[2] += b[key]["correct"]
    rates = {k: _rates(*v) for k, v in buckets.items()}
    pooled = _rates(*(sum(v) for v in zip(*buckets.values())))
    macro = {k: sum(v[k] for v in rates.values()) / 2 for k in ("before_rate", "after_rate", "delta")}
    worst = min(v["delta"] for v in rates.values())
    return {
        "revision": run["revision"], "cutoff": cutoff, "tokenizer": left["tokenizer"],
        "baseline": left["pack"], "pack": right["pack"], "calibration_count": len(left["calibration"]),
        "eligible": eligible, "removed": removed, "sparsity": removed / eligible,
        **rates, "pooled": pooled, "macro": macro, "masked_regression": pooled["delta"] >= 0 > worst,
    }


def parameters(report):
    cells = {f"{k}_{n}": report[k][n] for k in ("short", "long") for n in ("total", "before", "after")}
    return dict(budget=report["pooled"]["total"], sparsity=report["sparsity"], **cells)
