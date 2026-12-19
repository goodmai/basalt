"""Read-only lineage evidence, #1515. One ordered path per manifest.

Trusted approvals and behavioral judgments are supplied independently.
No artifact names or payloads participate in matching.
"""

from outcome_audit import identifier, require


def path(value):
    require(isinstance(value, list) and len(value) >= 2 and all(map(identifier, value)))
    if len(set(value)) != len(value):
        raise ValueError("lineage_cycle")
    return value


def approved_count(rows, chain, revision):
    require(isinstance(rows, list))
    edges = set(zip(chain, chain[1:]))
    seen = set()
    count = 0
    for row in rows:
        require(isinstance(row, dict) and set(row) == {"parent", "child", "revision", "active"})
        edge = row["parent"], row["child"]
        require(all(map(identifier, edge)) and edge[0] != edge[1] and edge not in seen)
        require(identifier(row["revision"]) and type(row["active"]) is bool)
        seen.add(edge)
        count += edge in edges and row["revision"] == revision and row["active"]
    return count


def evaluation_status(run):
    row = run["evaluation"]
    if row is None:
        return "missing"
    keys = {"chain", "subject", "approval_revision", "rubric", "passed"}
    require(isinstance(row, dict) and set(row) == keys)
    require(all(identifier(row[k]) for k in ("subject", "approval_revision", "rubric")))
    require(type(row["passed"]) is bool)
    if path(row["chain"]) != run["chain"] or row["subject"] != run["chain"][-1]:
        return "wrong_subject_or_path"
    if any(row[k] != run[k] for k in ("approval_revision", "rubric")):
        return "stale"
    return "pass" if row["passed"] else "fail"


def summarize(run):
    fields = {"revision", "trusted_root", "chain", "approvals", "approval_revision", "rubric", "evaluation"}
    require(isinstance(run, dict) and set(run) == fields)
    require(all(identifier(run[k]) for k in ("revision", "approval_revision", "rubric")))
    require(run["trusted_root"] is None or identifier(run["trusted_root"]))
    chain = path(run["chain"])
    budget = len(chain) - 1
    approved = approved_count(run["approvals"], chain, run["approval_revision"])
    evidence = evaluation_status(run)
    reasons = []
    if chain[0] != run["trusted_root"]:
        reasons.append("unknown_root")
    if approved != budget:
        reasons.append("incomplete_approval")
    if evidence != "pass":
        reasons.append("evaluation_" + evidence)
    return dict(revision=run["revision"], budget=budget, approved_edges=approved,
                lineage_valid=chain[0] == run["trusted_root"], evaluation=evidence,
                admitted=not reasons, reasons=reasons)


def parameters(report):
    return dict(budget=report["budget"], approved_edges=report["approved_edges"],
                lineage_valid=int(report["lineage_valid"]), evaluation_pass=int(report["evaluation"] == "pass"),
                admitted=int(report["admitted"]))
