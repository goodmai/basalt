"""Reconcile one synthetic manifest change with disjoint paired scores, #1523.

Inputs use externally verified opaque digest IDs. The budget counts one
target and all locality cases. No case or slot identities enter the report.
"""

from outcome_audit import identifier, require


def manifest(row):
    require(isinstance(row, dict) and set(row) == {"digest", "slots"})
    require(identifier(row["digest"]))
    slots = row["slots"]
    require(isinstance(slots, dict) and slots and all(map(identifier, slots)))
    require(all(map(identifier, slots.values())))
    return slots


def verify(parent, child, approval):
    before, after = manifest(parent), manifest(child)
    require(parent["digest"] != child["digest"])
    require(isinstance(approval, dict) and set(approval) == {"parent", "child", "slot"})
    require(approval["parent"] == parent["digest"] and approval["child"] == child["digest"])
    require(identifier(approval["slot"]))
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    require(changed == {approval["slot"]})


def score(record, digest, target):
    require(isinstance(record, dict) and set(record) == {"digest", "target", "locality"})
    require(record["digest"] == digest and type(record["target"]) is bool)
    locality = record["locality"]
    require(isinstance(locality, dict) and locality and all(map(identifier, locality)))
    require(target not in locality and all(type(v) is bool for v in locality.values()))
    return locality


def summarize(run):
    fields = {"revision", "parent", "child", "approval", "target_id", "before", "after"}
    require(isinstance(run, dict) and set(run) == fields)
    require(identifier(run["revision"]) and identifier(run["target_id"]))
    verify(run["parent"], run["child"], run["approval"])
    before = score(run["before"], run["parent"]["digest"], run["target_id"])
    after = score(run["after"], run["child"]["digest"], run["target_id"])
    require(before.keys() == after.keys())
    first, last = int(run["before"]["target"]), int(run["after"]["target"])
    return dict(revision=run["revision"], budget=1 + len(before), target_before=first, target_after=last,
                locality_before=sum(before.values()), locality_after=sum(after.values()),
                target_gain=last - first,
                locality_loss_pp=100 * (sum(before.values()) - sum(after.values())) / len(before))


def parameters(report):
    keys = ("budget", "target_before", "target_after", "locality_before", "locality_after")
    return {k: report[k] for k in keys}
