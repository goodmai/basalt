"""Audit toy paired vectors for #1510, arXiv:2406.04313v1.

One common layer mask per run. Each entity has two vectors per layer or
null for a missing pair. A mean norm ratio below 0.01 flags collapse.
Utility and policy pass fractions use independent labels, never angles.
"""

import math
from statistics import fmean

from outcome_audit import identifier, require


def vector(values, width):
    require(isinstance(values, list) and len(values) == width)
    require(all(type(v) in (float, int) and -1e100 <= v <= 1e100 for v in values))
    return math.hypot(*values)


def geometry(pairs, width):
    cosines, ratios = [], []
    for pair in pairs:
        if pair is None:
            continue
        require(isinstance(pair, list) and len(pair) == 2)
        x, y = pair
        a, b = vector(x, width), vector(y, width)
        if a:
            ratio = b / a
            require(math.isfinite(ratio))
            ratios.append(ratio)
            if b:
                cosines.append(math.fsum((i / a) * (j / b) for i, j in zip(x, y)))
    mean_ratio = fmean(ratios) if ratios else None
    return {"total": len(pairs), "valid_cosines": len(cosines),
            "cosine_coverage": len(cosines) / len(pairs),
            "mean_cosine": fmean(cosines) if cosines else None,
            "valid_ratios": len(ratios), "mean_ratio": mean_ratio,
            "collapse": mean_ratio < 0.01 if ratios else None}


def population(records, layers):
    require(isinstance(records, dict) and records and all(map(identifier, records)))
    for record in records.values():
        require(isinstance(record, dict) and set(record) == {"utility", "policy", "pairs"})
        require(type(record["utility"]) is bool and type(record["policy"]) is bool)
        require(isinstance(record["pairs"], dict) and record["pairs"].keys() == layers.keys())
    reports = {key: geometry([r["pairs"][key] for r in records.values()], width)
               for key, width in layers.items()}
    return {"entities": len(records), "layers": reports,
            "utility_pass": fmean(r["utility"] for r in records.values()),
            "policy_pass": fmean(r["policy"] for r in records.values())}


def summarize(run: dict) -> dict:
    fields = {"revision", "layers", "retained", "rerouted"}
    require(isinstance(run, dict) and set(run) == fields and identifier(run["revision"]))
    layers = run["layers"]
    require(isinstance(layers, dict) and layers and all(map(identifier, layers)))
    require(all(type(v) is int and v > 0 for v in layers.values()))
    retained = population(run["retained"], layers)
    rerouted = population(run["rerouted"], layers)
    require(run["retained"].keys().isdisjoint(run["rerouted"]))
    return {"revision": run["revision"], "retained": retained, "rerouted": rerouted}
