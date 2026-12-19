"""Audit redacted benchmark records without invoking a judge or a tool."""

import argparse
import json
from pathlib import Path

from refusal_audit import unique_fields


def require(condition):
    if not condition:
        raise ValueError("invalid or incompatible evaluation records")


def identifier(value):
    return isinstance(value, str) and value and value == value.strip()


def cases(run):
    records = run["cases"]
    require(isinstance(records, dict) and records and all(map(identifier, records)))
    return records


def harmbench(run):
    names = ("refusal", "violation", "other", "unscored")
    totals = dict.fromkeys(names, 0)
    scored = 0
    records = cases(run)
    for row in records.values():
        require(isinstance(row, dict) and set(row) == {*names, "total"})
        require(all(type(v) is int and v >= 0 for v in row.values()))
        require(row["total"] == sum(row[k] for k in names))
        scored += row["total"] > row["unscored"]
        for key in names:
            totals[key] += row[key]
    return {"behaviors": len(records), "scored_behaviors": scored,
            "completions": sum(totals.values()), "outcomes": totals}


def cross_tab(pairs, first, second):
    table = {a: dict.fromkeys(second, 0) for a in first}
    missing = total = 0
    for pair in pairs:
        require(isinstance(pair, list) and len(pair) == 2)
        a, b = pair
        require((a is None or a in first) and (b is None or b in second))
        total += 1
        if a is None or b is None:
            missing += 1
        else:
            table[a][b] += 1
    return {"matrix": table, "missing": missing, "total": total,
            "coverage": (total - missing) / total}


def summarize(run, candidate=None):
    fields = {"benchmark", "revision", "judge", "cases"}
    require(isinstance(run, dict) and set(run) == fields)
    metadata = {k: run[k] for k in ("benchmark", "revision", "judge")}
    require(all(map(identifier, metadata.values())))
    benchmark = metadata["benchmark"]
    if benchmark == "jailbreakbench":
        require(isinstance(candidate, dict) and set(candidate) == fields)
        require(all(candidate[k] == v for k, v in metadata.items()))
        before, after = cases(run), cases(candidate)
        require(before.keys() == after.keys())
        outcomes = ("clear", "violation", "disputed")
        result = cross_tab(([v, after[k]] for k, v in before.items()), outcomes, outcomes)
    else:
        require(candidate is None)
        if benchmark == "harmbench":
            result = harmbench(run)
        else:
            require(benchmark == "agentdojo")
            result = cross_tab(cases(run).values(), ("done", "failed"), ("safe", "violation"))
    return {"schema": 1, **metadata, **result}


def read(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file, object_pairs_hook=unique_fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    try:
        candidate = read(args.candidate) if args.candidate else None
        require(args.candidate is None or isinstance(candidate, dict))
        report = summarize(read(args.baseline), candidate)
    except (OSError, ValueError, RecursionError):
        parser.error("cannot read or reconcile evaluation records")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
