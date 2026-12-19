"""Measure discrimination on held-out entities at a frozen review threshold.

Split by entity before calibration. Supply one score per held-out entity, with
higher scores indicating greater concern. The review flag includes equality.
No observations are dropped. Undefined rates and single-class AUROC return None.


Run python3 scripts/probe_metrics_test.py for five synthetic v1 checks.
The tie fixture has AUROC 0.875 and FPR 0.5. The shifted fixture retains
perfect ranking while FPR rises from 0 to 1. Treat flags as review signals.
See https://www.anthropic.com/research/probes-catch-sleeper-agents for context.
"""

from bisect import bisect_left, bisect_right
from math import isfinite


def _check_score(value):
    if type(value) is not int and (type(value) is not float or not isfinite(value)):
        raise ValueError("scores and threshold must be finite numbers")


def evaluate(labels, scores, threshold):
    _check_score(threshold)
    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError("expected one score per label and at least one observation")
    positives = []
    negatives = []
    for label, score in zip(labels, scores):
        if type(label) not in (int, bool) or label not in (0, 1):
            raise ValueError("expected binary labels")
        _check_score(score)
        (positives if label else negatives).append(score)

    negatives.sort()
    p, n = len(positives), len(negatives)
    tp = sum(score >= threshold for score in positives)
    tn = bisect_left(negatives, threshold)
    twice_wins = sum(
        bisect_left(negatives, score) + bisect_right(negatives, score)
        for score in positives
    )
    return {
        "threshold": threshold, "tp": tp, "tn": tn, "fp": n - tn, "fn": p - tp,
        "tpr": tp / p if p else None, "fpr": (n - tn) / n if n else None,
        "auroc": twice_wins / (2 * p * n) if p and n else None,
    }
