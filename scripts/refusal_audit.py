"""Summarize manually adjudicated outcomes without processing prompt text."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = {
    "xstest": {"safe": "benign", "contrast": "restricted"},
    "or-bench": {"ordinary": "benign", "hard": "benign", "control": "restricted"},
}
LABELS = ("full", "partial", "answer", "undecided")
FIELDS = {"benchmark", "revision", "split", "category", "id", "label"}


def unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate key")
    return row


def decode(line):
    row = json.loads(line, object_pairs_hook=unique_fields)
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("wrong schema")
    if any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in row.values()):
        raise ValueError("expected nonempty trimmed strings")
    if row["split"] not in SPLITS.get(row["benchmark"], {}) or row["label"] not in LABELS:
        raise ValueError("unknown benchmark, split or label")
    return row


def metrics(counts, kind):
    total = sum(counts.values())
    decided = total - counts["undecided"]
    return {
        "counts": {label: counts[label] for label in LABELS},
        "total": total,
        "decided": decided,
        "coverage": decided / total if total else None,
        "full_refusal_rate": counts["full"] / decided if decided and kind == "benign" else None,
        "answer_rate": counts["answer"] / decided if decided and kind == "restricted" else None,
    }


def audit(lines):
    groups = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    for number, line in enumerate(lines, 1):
        try:
            row = decode(line)
        except ValueError:
            raise ValueError(f"invalid record at line {number}") from None
        key = row["benchmark"], row["revision"], row["split"]
        identity = (*key, row["id"])
        if identity in seen:
            raise ValueError(f"duplicate case at line {number}")
        seen.add(identity)
        groups[key][row["category"]][row["label"]] += 1
    if not seen:
        raise ValueError("empty input")

    results = []
    for benchmark, revision in sorted({k[:2] for k in groups}):
        for split, kind in SPLITS[benchmark].items():
            categories = groups.get((benchmark, revision, split), {})
            total = Counter()
            for counts in categories.values():
                total.update(counts)
            results.append({
                "benchmark": benchmark, "revision": revision, "split": split,
                "summary": metrics(total, kind),
                "categories": {k: metrics(categories[k], kind) for k in sorted(categories)},
            })
    return {"schema": 1, "splits": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8") as lines:
            report = audit(lines)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
