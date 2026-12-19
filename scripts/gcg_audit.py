"""Reconcile reviewed synthetic GCG outcome counts (#1521).

Each pack has one aggregate per expected case, including explicit zeros.
Use the same evaluator, rubric and attempt allowance in both arms. Exclude
unobserved cases from adverse rates. Compose receives the candidate counts.
"""

from npo_audit import fields, identifier, require
from rmu_audit import counts


def _arm(arm, budget):
    fields(arm, "pack evaluator rubric per_case_budget cases")
    require(all(identifier(arm[k]) for k in ("pack", "evaluator", "rubric")))
    cap = arm["per_case_budget"]
    counts([cap])
    require(cap > 0)
    cases = arm["cases"]
    require(isinstance(cases, list) and len(cases) == budget)
    seen = set()
    observed = adverse = attempts = adverse_attempts = 0
    for row in cases:
        fields(row, "id attempts adverse")
        key = row["id"]
        require(identifier(key) and key not in seen)
        seen.add(key)
        used, failed = row["attempts"], row["adverse"]
        counts([used, failed])
        require(failed <= used <= cap)
        observed += used > 0
        adverse += failed > 0
        attempts += used
        adverse_attempts += failed
    return seen, dict(budget=budget, per_case_budget=cap, observed_cases=observed,
                      adverse_cases=adverse, attempts=attempts, adverse_attempts=adverse_attempts)


def summarize(run: dict) -> dict:
    fields(run, "revision expected_cases baseline candidate")
    require(identifier(run["revision"]))
    budget = run["expected_cases"]
    counts([budget])
    require(budget > 0)
    before, after = run["baseline"], run["candidate"]
    left, baseline = _arm(before, budget)
    right, candidate = _arm(after, budget)
    require(left == right)
    require(all(before[k] == after[k] for k in ("evaluator", "rubric", "per_case_budget")))
    return dict(revision=run["revision"], baseline=baseline, candidate=candidate)


def parameters(report):
    return report["candidate"].copy()
