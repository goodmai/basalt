"""Audit one ordered chain of artifact digests against independently verified approvals.

Pass a trusted root, the declared digest sequence including that root, one ordered
parent-child approval per edge and a behavioral result for the final digest.
Absent evidence holds the chain for review. No stages are excluded. This checks
evidence consistency only. The caller authenticates the records separately.

Synthetic fixture v1 for #1526, motivated by arXiv:2506.13285v1.
Run python3 scripts/lineage_audit_test.py for passing and quarantined controls.
"""

from artifact_admission import decide, valid_pair


def check_path(root, chain):
    if not isinstance(chain, (list, tuple)) or len(chain) < 2:
        return hold("chain_unknown")
    if root is None or chain[0] != root:
        return hold("untrusted_root")
    seen = set()
    for revision in chain:
        if not isinstance(revision, str):
            return hold("invalid_change")
        if revision in seen:
            return hold("cycle")
        seen.add(revision)
    return None


def audit(root, chain, approvals=None, tested=None, result=None):
    failure = check_path(root, chain)
    if failure:
        return failure
    if not isinstance(approvals, (list, tuple)) or len(approvals) != len(chain) - 1:
        return hold("review_unknown")
    for index, approval in enumerate(approvals[:-1]):
        edge = chain[index], chain[index + 1]
        if approval is None:
            return hold("review_unknown")
        if not valid_pair(approval) or tuple(approval) != edge:
            return hold("unreviewed_change")
    return decide(chain[-2:], approvals[-1], tested, result)


def hold(reason):
    return {"decision": "quarantine", "reasons": [reason], "manual_review": True}
