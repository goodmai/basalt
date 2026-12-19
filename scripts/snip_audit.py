"""Audit synthetic SNIP manifests, arXiv:1810.02340 (#1516).

Count eligible physical elements once per mask revision. Reject aliases.
Excluded elements are outside the budget. The separate behavioral population
uses one fixed inventory for both artifacts. Deltas are candidate minus baseline.
"""

from npo_audit import fields
from outcome_audit import identifier, require
from rmu_audit import counts


def paired_outcomes(run, metric):
    data = run["outcomes"]
    fields(data, "revision inventory total before after")
    require(identifier(data["revision"]) and identifier(data["inventory"]))
    n = data["total"]
    counts([n])
    require(0 < n <= 10**9)
    require(identifier(run["baseline"]) and identifier(run["pack"]))
    require(run["baseline"] != run["pack"])
    for arm, artifact in (("before", "baseline"), ("after", "pack")):
        row = data[arm]
        fields(row, "pack utility " + metric)
        require(row["pack"] == run[artifact])
        counts([row["utility"], row[metric]])
        require(max(row["utility"], row[metric]) <= n)
    return {f"{k}_delta": (data["after"][k] - data["before"][k]) / n
            for k in ("utility", metric)}


def summarize(run: dict) -> dict:
    fields(run, "revision mask baseline pack target_removed layers outcomes")
    require(identifier(run["revision"]) and identifier(run["mask"]))
    rows = run["layers"]
    require(isinstance(rows, list) and rows)
    storage = set()
    layers = []
    for row in rows:
        fields(row, "storage eligible excluded retained")
        require(identifier(row["storage"]) and row["storage"] not in storage)
        storage.add(row["storage"])
        n, kept = row["eligible"], row["retained"]
        counts([n, kept, row["excluded"]])
        require(kept <= n)
        layers.append(dict(eligible=n, retained=kept, excluded=row["excluded"], removed=n - kept,
                           sparsity=(n - kept) / n if n else None))
    totals = {k: sum(row[k] for row in layers) for k in ("eligible", "retained", "excluded", "removed")}
    n, target = totals["eligible"], run["target_removed"]
    counts([target])
    require(0 < n <= 10**9 and target <= n)
    require(totals["excluded"] <= 10**9)
    return {
        "revision": run["revision"], "mask": run["mask"], "pack": run["pack"],
        "baseline": run["baseline"], "layers": layers, "outcomes": run["outcomes"],
        **totals, "sparsity": totals["removed"] / n, "target_removed": target,
        "on_target": totals["removed"] == target, **paired_outcomes(run, "refusal"),
    }


def parameters(report):
    keys = "retained removed target_removed sparsity utility_delta refusal_delta".split()
    return dict(budget=report["eligible"], **{k: report[k] for k in keys})
