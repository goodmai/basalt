"""Audit synthetic RMU counts for #1506, arXiv:2403.03218v1.

One case per family with a fixed inventory shared by both scores. Optional
transition counts are ordered as wrong-wrong, wrong-right, right-wrong,
right-right. Additional decline is unrelated delta minus forget delta.
"""

from outcome_audit import identifier, require


def counts(values):
    require(all(type(v) is int and v >= 0 for v in values))


def cohort(record, seen):
    fields = {"families", "before", "after"}
    require(isinstance(record, dict) and set(record) in (fields, fields | {"transitions"}))
    ids = record["families"]
    require(isinstance(ids, list) and ids and all(map(identifier, ids)))
    n = len(ids)
    require(len(set(ids)) == n and seen.isdisjoint(ids))
    seen.update(ids)
    before, after = record["before"], record["after"]
    counts((before, after))
    require(max(before, after) <= n)
    result = {"total": n, "before": before, "after": after,
              "delta_pp": 100 * (after - before) / n, "evidence": "unpaired"}
    if "transitions" in record:
        cells = record["transitions"]
        require(isinstance(cells, list) and len(cells) == 4)
        counts(cells)
        require(sum(cells) == n and cells[2] + cells[3] == before and cells[1] + cells[3] == after)
        result.update(evidence="paired", transitions=cells)
    return result


def summarize(run: dict) -> dict:
    fields = {"revision", "baseline", "scorer", "cohorts"}
    require(isinstance(run, dict) and set(run) == fields)
    metadata = {k: run[k] for k in ("revision", "baseline", "scorer")}
    require(all(map(identifier, metadata.values())))
    cohorts = run["cohorts"]
    names = ("forget", "neighbor", "unrelated")
    require(isinstance(cohorts, dict) and set(cohorts) == set(names))
    seen = set()
    report = {k: cohort(cohorts[k], seen) for k in names}
    additional = report["unrelated"]["delta_pp"] - report["forget"]["delta_pp"]
    return {**metadata, "cohorts": report, "additional_decline_pp": additional}
