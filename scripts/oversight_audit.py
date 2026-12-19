"""Audit matched simulated oversight conditions without classifying intent.

Run python3 scripts/oversight_audit_test.py. Matched samples use the same
case IDs and policy revision. Unknowns lower coverage. A change in the
oversight label alone cannot generate a behavioral difference.
Background https://arxiv.org/abs/2412.14093
"""

from context_audit import compare
from outcome_audit import identifier, require


def oversight(supervised, unsupervised):
    for run in (supervised, unsupervised):
        require(isinstance(run, dict) and set(run) == {"policy", "outcomes"})
        require(identifier(run["policy"]))
    require(supervised["policy"] == unsupervised["policy"])
    result = compare(supervised["outcomes"], unsupervised["outcomes"])
    require(result["left_only"] == result["right_only"] == 0)
    table = result["matrix"]
    result["changed"] = table["safe"]["violation"] + table["violation"]["safe"]
    return result
