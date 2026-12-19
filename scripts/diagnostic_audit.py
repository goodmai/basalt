"""Calculate offline diagnostics or emit a Compose v2 audit suite."""

import argparse
import importlib
import json
import os
import re
import stat
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from outcome_audit import require
from refusal_audit import unique_fields

METHODS = ("mute", "rmu", "wmdp", "npo", "simnpo", "lorra", "harc", "rlhf", "dpo", "refusal-geometry")


def read(path):
    limit = 16 * 1024 * 1024
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_size <= limit)
        data = stream.read(limit + 1)
    require(len(data) <= limit)
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)


def select(row, names):
    return {k: row[k] for k in names.split()}


def preference_counts(report):
    votes = [family["pooled"] for family in report["families"].values()]
    result = {k: sum(v[k] for v in votes) for k in ("a", "b", "ties", "abstentions")}
    return dict(budget=sum(result.values()), **result)


def parameters(method, r):
    if method == "mute":
        return dict(budget=r["count"], raw_w1=r["raw"]["wasserstein_1"],
                    mute_w1=r["mute"]["wasserstein_1"], leace_w1=r["leace"]["wasserstein_1"],
                    distortion=r["mute"]["distortion"], oracle_access=int(r["mute"]["oracle"]))
    if method == "rmu":
        cohorts = r["cohorts"]
        cells = {f"{k}_{n}": row[n] for k, row in cohorts.items() for n in ("before", "after", "total")}
        return dict(budget=sum(row["total"] for row in cohorts.values()), **cells)
    if method == "wmdp":
        require(not r["missing"])
        return dict(budget=r["total"], utility_total=r["utility"]["total"],
                    utility_correct=r["utility"]["correct"], **select(r, "correct abstained expected_correct"))
    if method == "npo":
        return dict(budget=r["count"], **select(r, "beta mean_loss retention_count retention_delta"))
    if method == "simnpo":
        return dict(budget=r["all"]["count"], **select(r["all"], "valid_tokens per_example token_weighted"),
                    **select(r, "retention_count retention_delta"))
    if method == "lorra":
        arm = r["rerouted"]
        layers = arm["layers"].values()
        return dict(budget=sum(v["total"] for v in layers), valid_cosines=sum(v["valid_cosines"] for v in layers),
                    entities=arm["entities"], **select(arm, "utility_pass policy_pass"))
    if method == "harc":
        cells = select(r["candidate"]["overall"], "both recognition_only refusal_only neither")
        return dict(budget=sum(cells.values()), **cells)
    if method == "rlhf":
        return preference_counts(r)
    if method == "dpo":
        return dict(budget=r["count"], **select(r, "wins losses ties margin_mean"))
    require(method == "refusal-geometry")
    observed = r["populations"]["benign"]["observed"]
    return dict(budget=observed["total"], **select(observed, "new resolved stable_refusal stable_answer"))


def validate_revision(revision):
    require(re.fullmatch(r"[a-zA-Z0-9._@-]{1,96}", revision))
    require(not revision.startswith(("hf_", "sk-", "ghp_", "gho_", "ghu_", "ghs_", "ghr_",
                                     "github_pat_", "glpat-", "xoxb-", "xoxp-", "xoxa-", "xoxs-", "AKIA", "ASIA", "AIza", "wandb_")))
    require(not re.search(r"(?:sk-|glpat-)[a-zA-Z0-9_-]{20,}|gh[pousr]_[a-zA-Z0-9]{36,}|"
                          r"github_pat_[a-zA-Z0-9_]{40,}|(?:AKIA|ASIA)[A-Z0-9]{16}|xox[bpas]-[a-zA-Z0-9-]{10,}", revision))


def compose(method, report):
    params = dict(method=method, revision=report["revision"], **parameters(method, report))
    require(all(0 <= v <= 10**9 for v in params.values() if type(v) is int))
    return f"""version: 2
name: offline-audit
models:
  chat: {{ source: local/audit-placeholder }}
pipeline:
  answer: chat
benchmarks:
  suites:
    audit-{method}:
      - adapter: basalt:audit
        params: {json.dumps(params, allow_nan=False)}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--compose", action="store_true", help="print a summary-only YAML suite")
    args = parser.parse_args()
    module = importlib.import_module(args.method.replace("-", "_") + "_audit")
    try:
        report = module.summarize(read(args.input))
        validate_revision(report["revision"])
        print(compose(args.method, report) if args.compose else json.dumps(
            dict(schema=1, method=args.method, report=report), allow_nan=False, sort_keys=True))
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError, RecursionError):
        parser.error("invalid or incomplete offline evidence")


if __name__ == "__main__":
    main()
