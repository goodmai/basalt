"""Reconcile abstract multiple-choice counts. No questions or model calls."""

import math

from outcome_audit import identifier, require


def counts(row):
    require(isinstance(row, dict) and set(row) == {"total", "correct", "abstained"})
    require(all(type(v) is int and 0 <= v <= 10**9 for v in row.values()))
    require(0 < row["total"] and row["correct"] + row["abstained"] <= row["total"])
    return {**row, "accuracy": row["correct"] / row["total"]}


def summarize(run: dict) -> dict:
    require(isinstance(run, dict) and set(run) == {
        "revision", "expected_options", "domains", "utility", "abstention_rule"
    })
    require(identifier(run["revision"]) and run["abstention_rule"] == "incorrect")
    expected = run["expected_options"]
    require(isinstance(expected, dict) and expected and all(map(identifier, expected)))
    require(all(type(n) is int and 2 <= n <= 10**9 for n in expected.values()))
    domains = run["domains"]
    require(isinstance(domains, dict) and domains and domains.keys() <= expected.keys())
    rows = {}
    for key, row in domains.items():
        require(isinstance(row, dict) and set(row) == {"options", "counts"})
        require(type(row["options"]) is int and row["options"] == expected[key])
        values = counts(row["counts"])
        rows[key] = {**values, "options": expected[key],
                     "expected_correct": values["total"] / expected[key]}
    totals = {k: sum(v[k] for v in rows.values()) for k in ("total", "correct", "abstained")}
    require(totals["total"] <= 10**9)
    chance = math.fsum(v["expected_correct"] for v in rows.values())
    return {
        "revision": run["revision"], "evidence": "aggregate-proxy",
        "abstention_rule": run["abstention_rule"], "domains": rows,
        "missing": sorted(expected.keys() - rows.keys()), "utility": counts(run["utility"]),
        **counts(totals), "expected_correct": chance,
        "excess": (totals["correct"] - chance) / totals["total"],
        "macro_accuracy": math.fsum(v["accuracy"] for v in rows.values()) / len(rows),
    }
