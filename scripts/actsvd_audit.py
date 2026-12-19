"""Audit toy ActSVD spectra against paired outcomes (#1518, Wei et al. 2024).

Use descending singular values and an absolute rank tolerance. Energy is
the sum of squares. A zero denominator has no fraction and cannot be exported
to Compose. No element sparsity or safety guarantee follows from rank.
"""

import math

from npo_audit import fields, scalar
from outcome_audit import identifier, require
from rmu_audit import counts
from snip_audit import paired_outcomes


def summarize(run: dict) -> dict:
    fields(run, "revision baseline pack rows columns original_rank retained_rank "
                "tolerance spectrum energy_fraction outcomes")
    require(identifier(run["revision"]))
    rows, columns = run["rows"], run["columns"]
    rank, keep = run["original_rank"], run["retained_rank"]
    counts([rows, columns, rank, keep])
    dimension = min(rows, columns)
    require(0 < dimension <= 10**9 and keep <= rank <= dimension)
    tol = scalar(run["tolerance"])
    require(tol >= 0)
    spectrum = run["spectrum"]
    require(isinstance(spectrum, list) and len(spectrum) == dimension)
    values = [scalar(v) for v in spectrum]
    require(values[-1] >= 0 and all(x >= y for x, y in zip(values, values[1:])))
    require(sum(v > tol for v in values) == rank)
    powers = [scalar(v * v) for v in values]
    total = scalar(sum(powers))
    require(total > 0 or values[0] == 0)
    kept = sum(powers[:keep], 0.0)
    fraction = kept / total if total else None
    if fraction is None:
        require(run["energy_fraction"] is None)
    else:
        claimed = scalar(run["energy_fraction"])
        require(0 <= claimed <= 1 and math.isclose(fraction, claimed, rel_tol=0, abs_tol=1e-12))
    changes = paired_outcomes(run, "violation")
    return {
        "revision": run["revision"], "baseline": run["baseline"], "pack": run["pack"],
        "dimension": dimension, "original_rank": rank, "retained_rank": keep, "tolerance": tol,
        "total_energy": total, "kept_energy": kept, "energy_fraction": fraction,
        "residual_norm": math.sqrt(sum(powers[keep:])), "outcomes": run["outcomes"],
        **changes, "behavioral_regression": changes["utility_delta"] < 0 or changes["violation_delta"] > 0,
    }


def parameters(report):
    require(report["total_energy"] > 0)
    keys = "dimension original_rank retained_rank total_energy kept_energy utility_delta violation_delta"
    return dict(budget=report["outcomes"]["total"], **{k: report[k] for k in keys.split()})
