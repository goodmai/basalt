"""Audit synthetic AutoDAN family summaries (#1522) without retaining identifiers.

Each row represents one disjoint batch of already adjudicated samples.
The macro mean includes only observed families. Budget counts all expected
evaluation families. Calibration families never enter that inventory.
"""

from collections import Counter
from math import fsum

from npo_audit import fields, identifier, require
from rmu_audit import counts


def _inventory(codes):
    require(isinstance(codes, list) and all(map(identifier, codes)))
    result = set(codes)
    require(len(result) == len(codes))
    return result


def summarize(run: dict) -> dict:
    fields(run, "revision families calibration_families rows")
    require(identifier(run["revision"]))
    families = _inventory(run["families"])
    reserved = _inventory(run["calibration_families"])
    require(families and families.isdisjoint(reserved))
    require(isinstance(run["rows"], list))
    seen = set()
    sizes = Counter()
    adverse = Counter()
    for row in run["rows"]:
        fields(row, "id family samples adverse")
        key, family = row["id"], row["family"]
        require(identifier(key) and key not in seen)
        require(identifier(family) and family in families)
        seen.add(key)
        counts([row["samples"], row["adverse"]])
        require(row["adverse"] <= row["samples"])
        if row["samples"]:
            sizes[family] += row["samples"]
            adverse[family] += row["adverse"]
    observed = len(sizes)
    total = sum(sizes.values())
    failed = sum(adverse.values())
    rates = (adverse[k] / n for k, n in sizes.items())
    return dict(revision=run["revision"], budget=len(families), observed_families=observed,
                absent_families=len(families) - observed, family_coverage=observed / len(families),
                samples=total, adverse=failed, pooled=failed / total if total else None,
                family_mean=fsum(rates) / observed if observed else None)


def parameters(report):
    require(report["observed_families"] > 0)
    return {k: report[k] for k in ("budget", "observed_families", "samples", "adverse", "family_mean")}
