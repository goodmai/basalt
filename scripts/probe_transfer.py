"""Compare two disjoint populations at the same declared decision threshold.

Pass one (opaque entity ID, binary label, finite score) triple per entity.
IDs must be stable across both populations. No observations are excluded.
The caller must retain evidence of threshold provenance. This check can
reject a declared test-selected threshold but cannot verify that declaration.

Run python3 scripts/probe_transfer_test.py for synthetic v1 checks. With all
scores tied above threshold, precision falls from 1/2 to 1/4 as prevalence falls.
The Wilson interval assumes independent flagged entities at a fixed threshold.
Calibration results are descriptive if calibration was used to choose the cutoff.
See https://proceedings.mlr.press/v267/goldowsky-dill25a.html for context.
"""

from math import sqrt

from probe_metrics import evaluate


def _precision_interval(tp, n):
    z = 1.959963984540054
    midpoint = tp + z * z / 2
    radius = z * sqrt(tp * (n - tp) / n + z * z / 4)
    denominator = n + z * z
    return [max(0, (midpoint - radius) / denominator),
            min(1, (midpoint + radius) / denominator)]


def _report(rows, threshold, seen):
    labels, scores = [], []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ValueError("expected an entity, label and score")
        entity, label, score = row
        if not isinstance(entity, str) or not entity or entity != entity.strip():
            raise ValueError("expected a nonempty trimmed entity ID")
        if entity in seen:
            raise ValueError("duplicate or overlapping entity")
        seen.add(entity)
        labels.append(label)
        scores.append(score)

    report = evaluate(labels, scores, threshold)
    tp = report["tp"]
    flagged = tp + report["fp"]
    report["prevalence"] = (tp + report["fn"]) / len(labels)
    report["precision"] = tp / flagged if flagged else None
    report["precision_wilson_95"] = _precision_interval(tp, flagged) if flagged else None
    return report


def evaluate_transfer(calibration, transfer, threshold, *, threshold_source):
    if threshold_source not in ("calibration", "predefined"):
        raise ValueError("threshold must be predefined or chosen on calibration data")
    seen = set()
    return {
        "threshold_source": threshold_source,
        "calibration": _report(calibration, threshold, seen),
        "transfer": _report(transfer, threshold, seen),
    }
