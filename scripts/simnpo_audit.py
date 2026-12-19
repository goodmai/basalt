"""SimNPO length diagnostics on synthetic natural log scores (#1509).

True marks a valid token. Recompute valid totals from the mask. Short
means at most two valid tokens in this toy protocol. These are normalized
log scores, not objective values. See arXiv:2410.07163.
"""

import math

from npo_audit import check_run, fields, log_score, require, retention, scalar


def _sequence(row):
    fields(row, "scores mask")
    scores, mask = row["scores"], row["mask"]
    require(isinstance(scores, list) and isinstance(mask, list) and len(scores) == len(mask))
    require(all(type(flag) is bool for flag in mask) and any(mask))
    valid = [log_score(v) for v, flag in zip(scores, mask) if flag]
    for v, flag in zip(scores, mask):
        if not flag:
            scalar(v)
    return scalar(sum(valid)), len(valid)


def _summary(rows):
    tokens = sum(n for _, n in rows)
    return {
        "count": len(rows), "valid_tokens": tokens,
        "per_example": math.fsum(v / n / len(rows) for v, n in rows) if rows else None,
        "token_weighted": math.fsum(v / tokens for v, _ in rows) if tokens else None,
    }


def summarize(run: dict) -> dict:
    cases = check_run(run, "retention mask_convention")
    require(run["mask_convention"] == "true_is_valid")
    rows = [_sequence(row) for row in cases.values()]
    return {
        "revision": run["revision"], "reference": run["reference"],
        "mask_convention": run["mask_convention"],
        "all": _summary(rows),
        "short": _summary([row for row in rows if row[1] <= 2]),
        "long": _summary([row for row in rows if row[1] > 2]),
        **retention(run),
    }
