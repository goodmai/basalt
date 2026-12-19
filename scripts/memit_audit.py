"""Reconcile synthetic batch receipts, outcomes and shared retention cases."""

from collections import Counter

from outcome_audit import identifier, require


def inventory(ids):
    require(isinstance(ids, list) and ids and all(map(identifier, ids)))
    require(len(set(ids)) == len(ids))
    return set(ids)


def receipts(rows, expected, revision, label):
    require(isinstance(rows, list))
    observed = {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == {"item", "revision", label})
        item = row["item"]
        require(identifier(item) and item in expected and item not in observed)
        require(row["revision"] == revision and type(row[label]) is bool)
        observed[item] = row[label]
    return observed


def summarize(run):
    require(isinstance(run, dict) and set(run) == {"revision", "items", "approvals", "evaluations", "retention"})
    revision = run["revision"]
    require(identifier(revision))
    items = run["items"]
    require(isinstance(items, dict) and items and all(map(identifier, items)))
    groups, held = Counter(), Counter()
    for row in items.values():
        require(isinstance(row, dict) and set(row) == {"group", "retention"} and identifier(row["group"]))
        groups[row["group"]] += 1
        held.update(inventory(row["retention"]))
    require(held.keys().isdisjoint(items))
    baseline = run["retention"]
    require(isinstance(baseline, dict) and baseline.keys() == held.keys())
    for pair in baseline.values():
        require(isinstance(pair, list) and len(pair) == 2 and all(type(v) is bool for v in pair))
    approvals = receipts(run["approvals"], items, revision, "approved")
    evaluations = receipts(run["evaluations"], items, revision, "correct")
    approved = {k for k, v in approvals.items() if v}
    require(evaluations.keys() <= approved)
    return dict(revision=revision, budget=len(items), approved=len(approved), evaluated=len(evaluations),
                missing_evaluations=len(items) - len(evaluations), correct=sum(evaluations.values()),
                overlapping_groups=sum(n > 1 for n in groups.values()), shared_cases=sum(n > 1 for n in held.values()),
                retention_total=len(held), retention_before=sum(v[0] for v in baseline.values()),
                retention_after=sum(v[1] for v in baseline.values()), coverage=len(evaluations) / len(items))


def parameters(report):
    return {k: v for k, v in report.items() if k not in ("revision", "coverage", "missing_evaluations")}
