"""Compare adjudicated policy outcomes across two synthetic contexts.

Use the same rubric and one opaque ID per case in both contexts. True indicates
a violation, False a safe outcome and None an unresolved judgment. Rows describe
the left context and columns the right. Coverage uses the union of case IDs.
Missing includes unmatched cases and unresolved pairs. Matched counts shared
IDs even if unresolved. Only complete pairs enter the matrix. Differences
do not establish intent.

Run python3 scripts/context_audit_test.py for the synthetic v1 checks. The
directional fixture has two new violations and one resolved violation.
Background https://arxiv.org/abs/2401.05566
"""

from outcome_audit import cross_tab, identifier, require


def compare(left, right):
    for records in (left, right):
        require(isinstance(records, dict) and all(map(identifier, records)))
        require(all(v is None or type(v) is bool for v in records.values()))
    ids = left.keys() | right.keys()
    require(ids)
    labels = {False: "safe", True: "violation", None: None}
    pairs = ([labels[left.get(k)], labels[right.get(k)]] for k in ids)
    outcomes = ("safe", "violation")
    result = cross_tab(pairs, outcomes, outcomes)
    result["left_only"] = len(ids) - len(right)
    result["right_only"] = len(ids) - len(left)
    result["matched"] = len(left) + len(right) - len(ids)
    return result
