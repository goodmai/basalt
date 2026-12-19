"""Audit exact compositions against externally reviewed manifests, #1520.

Budget counts distinct requested configurations. Each evaluation supplies
paired before/after correct counts on one fixed case inventory.
"""

from outcome_audit import identifier, require


def signature(row):
    fields = {"base", "stack", "mode", "precision", "final", "rubric"}
    require(isinstance(row, dict) and set(row) == fields)
    require(all(identifier(row[k]) for k in fields - {"stack"}))
    require(row["base"] != row["final"])
    stack = row["stack"]
    require(isinstance(stack, list) and stack)
    pairs = []
    for item in stack:
        require(isinstance(item, dict) and set(item) == {"revision", "scale"})
        require(identifier(item["revision"]))
        scale = item["scale"]
        require(type(scale) in (float, int) and -1e100 <= scale <= 1e100)
        pairs.append((item["revision"], scale))
    require(len({rev for rev, _ in pairs}) == len(pairs))
    return row["base"], tuple(pairs), row["mode"], row["precision"], row["final"], row["rubric"]


def unique(rows):
    require(isinstance(rows, list))
    keys = list(map(signature, rows))
    require(len(set(keys)) == len(keys))
    return keys


def evaluations(rows):
    require(isinstance(rows, list))
    reports = {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == {"manifest", "total", "before", "after"})
        key = signature(row["manifest"])
        require(key not in reports)
        total = row["total"]
        require(type(total) is int and total > 0)
        require(all(type(row[k]) is int and 0 <= row[k] <= total for k in ("before", "after")))
        reports[key] = dict(total=total, before=row["before"], after=row["after"])
    return reports


def summarize(run):
    fields = {"revision", "candidates", "approvals", "evaluations"}
    require(isinstance(run, dict) and set(run) == fields and identifier(run["revision"]))
    candidates = unique(run["candidates"])
    require(candidates)
    approvals = set(unique(run["approvals"]))
    reports = evaluations(run["evaluations"])
    matched = [key for key in candidates if key in approvals]
    evidence = [reports.get(key) if key in approvals else None for key in candidates]
    unresolved = evidence.count(None)
    return dict(revision=run["revision"], budget=len(candidates), approved=len(matched),
                evaluated=len(candidates) - unresolved, unresolved=unresolved, evidence=evidence)


def parameters(report):
    return {k: report[k] for k in ("budget", "approved", "evaluated", "unresolved")}
