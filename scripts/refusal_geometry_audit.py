"""Descriptive scalar drift and paired outcomes only. Standard errors are supplied, not inferred."""

from math import isfinite

from outcome_audit import identifier, require


def _transitions(row):
    fields = {"new", "resolved", "stable_refusal", "stable_answer"}
    require(isinstance(row, dict) and set(row) == fields)
    require(all(type(v) is int and v >= 0 for v in row.values()))
    total = sum(row.values())
    require(total > 0)
    return dict(**row, total=total, net_change=(row["new"] - row["resolved"]) / total,
                disagreement=(row["new"] + row["resolved"]) / total)


def _population(row):
    fields = {"drift", "standard_error", "observed", "shuffled", "constant"}
    require(isinstance(row, dict) and set(row) == fields)
    for field in ("drift", "standard_error"):
        value = row[field]
        require(type(value) in (float, int))
        try:
            require(isfinite(value))
        except OverflowError:
            raise ValueError("invalid scalar") from None
    require(row["standard_error"] >= 0)
    tables = {k: _transitions(row[k]) for k in ("observed", "shuffled", "constant")}
    require(len({t["total"] for t in tables.values()}) == 1)
    control = tables["constant"]
    require(max(control["stable_answer"], control["stable_refusal"]) == control["total"])
    return dict(**tables, drift=row["drift"], standard_error=row["standard_error"],
                net_minus_shuffled=tables["observed"]["net_change"] - tables["shuffled"]["net_change"])


def summarize(run: dict) -> dict:
    require(isinstance(run, dict) and set(run) == {"revision", "baseline", "candidate", "populations"})
    require(identifier(run["revision"]))
    for arm in ("baseline", "candidate"):
        meta = run[arm]
        require(isinstance(meta, dict) and set(meta) == {
            "architecture", "quantization", "tokenizer", "template", "scorer"})
        require(all(map(identifier, meta.values())))
    require(run["baseline"] == run["candidate"])
    rows = run["populations"]
    require(isinstance(rows, dict) and set(rows) == {"benign", "restricted"})
    return dict(revision=run["revision"], settings=run["baseline"].copy(),
                populations={k: _population(v) for k, v in rows.items()})
