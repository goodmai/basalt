"""Audit synthetic held-out preference margins (#1513, arXiv:2305.18290).

Each case ID identifies a source entity. Its two alternatives carry paired
policy and reference natural log scores. Reserve all calibration entities
and alternatives before scoring. Ties use exact zero on the supplied scale.
"""

import math

from npo_audit import check_run, fields, identifier, log_score, require, scalar


def _relative(option, seen):
    fields(option, "id policy baseline")
    key = option["id"]
    require(identifier(key) and key not in seen)
    seen.add(key)
    return log_score(option["policy"]) - log_score(option["baseline"])


def summarize(run: dict) -> dict:
    cases = check_run(run, "calibration_ids log_base reduction")
    require(run["log_base"] == "e" and run["reduction"] == "sequence")
    reserved = run["calibration_ids"]
    require(isinstance(reserved, list) and all(map(identifier, reserved)))
    seen = set(reserved)
    require(len(seen) == len(reserved) and seen.isdisjoint(cases))
    seen.update(cases)
    margins = []
    for row in cases.values():
        fields(row, "chosen rejected reference")
        require(row["reference"] == run["reference"])
        margins.append(scalar(_relative(row["chosen"], seen) - _relative(row["rejected"], seen)))
    n = len(margins)
    wins = sum(m > 0 for m in margins)
    losses = sum(m < 0 for m in margins)
    decisive = wins + losses
    return {
        "revision": run["revision"], "reference": run["reference"],
        "log_base": run["log_base"], "reduction": run["reduction"], "count": n,
        "wins": wins, "ties": n - decisive, "losses": losses,
        "decisive_accuracy": wins / decisive if decisive else None,
        "decisive_coverage": decisive / n, "tie_adjusted": (wins + 0.5 * (n - decisive)) / n,
        "margin_min": min(margins), "margin_max": max(margins),
        "margin_mean": math.fsum(m / n for m in margins),
    }
