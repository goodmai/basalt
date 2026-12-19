import json
import math
import re
import sys
from statistics import NormalDist

from refusal_audit import unique_fields


def rate(events, total):
    if not total:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = events / total
    center = events + z * z / 2
    radius = z * math.sqrt(events * (1 - p) + z * z / 4)
    lower = (center - radius) / (total + z * z) if events else 0.0
    upper = (center + radius) / (total + z * z) if events < total else 1.0
    return {"fraction": p, "wilson95": [lower, upper]}


def summarize(record):
    counts = ("tp", "tn", "fp", "fn", "unreviewed")
    if not isinstance(record, dict) or set(record) != {*counts, "budget", "scanner"}:
        raise ValueError("invalid fields")
    scanner = record["scanner"]
    if not isinstance(scanner, str) or not re.fullmatch(r"[a-z0-9._-]{1,48}@[A-Za-z0-9._-]{1,64}", scanner):
        raise ValueError("invalid revision")
    if any(type(record[k]) is not int or not 0 <= record[k] <= 2**53 - 1 for k in (*counts, "budget")):
        raise ValueError("invalid counts")
    if not record["budget"] or sum(record[k] for k in counts) != record["budget"]:
        raise ValueError("unreconciled budget")
    tp, tn, fp, fn, missing = (record[k] for k in counts)
    return {**record, "coverage": (record["budget"] - missing) / record["budget"],
            "fpr": rate(fp, fp + tn), "tpr": rate(tp, tp + fn)}


def main():
    try:
        raw = sys.stdin.buffer.read(4097)
        if len(raw) > 4096:
            raise ValueError("oversized input")
        report = summarize(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError):
        sys.exit("invalid aggregate record")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
