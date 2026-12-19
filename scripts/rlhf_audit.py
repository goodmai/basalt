"""Held-out synthetic votes under one rubric. Only decisive A/B votes determine strict majorities."""

from collections import Counter, defaultdict
from math import fsum, isfinite

from outcome_audit import identifier, require


def _votes(counts):
    a, b = counts["A"], counts["B"]
    decisive = a + b
    return dict(a=a, b=b, ties=counts["tie"], abstentions=counts["abstain"],
                coverage=decisive / sum(counts.values()), a_share=a / decisive if decisive else None,
                majority="A" if a > b else "B" if a < b else None)


def _item(votes, membership):
    require(isinstance(votes, list) and votes)
    seen = set()
    cohorts = defaultdict(Counter)
    for vote in votes:
        require(isinstance(vote, dict) and set(vote) == {"rater", "cohort", "choice"})
        rater, cohort, choice = vote["rater"], vote["cohort"], vote["choice"]
        require(identifier(rater) and identifier(cohort) and rater not in seen)
        require(membership.setdefault(rater, cohort) == cohort)
        require(choice in ("A", "B", "tie", "abstain"))
        seen.add(rater)
        cohorts[cohort][choice] += 1
    return cohorts


def _family(items):
    totals = Counter()
    cohorts = defaultdict(Counter)
    majorities = Counter()
    shares = []
    disagreements = comparable = 0
    for item in items:
        pooled = Counter()
        winners = []
        for cohort, counts in item.items():
            pooled.update(counts)
            cohorts[cohort].update(counts)
            winner = _votes(counts)["majority"]
            if winner:
                winners.append(winner)
        comparable += len(winners) >= 2
        disagreements += len(set(winners)) > 1
        totals.update(pooled)
        outcome = _votes(pooled)
        majorities[outcome["majority"]] += 1
        if outcome["a_share"] is not None:
            shares.append(outcome["a_share"])
    return dict(pooled=_votes(totals), cohorts={k: _votes(v) for k, v in cohorts.items()},
                items=len(items), decisive_items=len(shares), majority_a=majorities["A"],
                majority_b=majorities["B"], no_majority=majorities[None],
                item_mean_a_share=sum(shares) / len(shares) if shares else None,
                comparable_items=comparable, divergent_items=disagreements)


def _behavior(items):
    totals = Counter()
    rewards = {"baseline": [], "candidate": []}
    for item in items:
        for arm in ("baseline", "candidate"):
            row = item[arm]
            require(isinstance(row, dict) and set(row) == {"correct", "reward"})
            require(type(row["correct"]) is bool)
            reward = row["reward"]
            require(type(reward) in (float, int))
            try:
                require(isfinite(reward))
            except OverflowError:
                raise ValueError("invalid reward") from None
            totals[arm] += row["correct"]
            rewards[arm].append(reward / len(items))
    n = len(items)
    delta = (totals["candidate"] - totals["baseline"]) / n
    try:
        gain = fsum(rewards["candidate"]) - fsum(rewards["baseline"])
    except OverflowError:
        raise ValueError("invalid reward delta") from None
    require(isfinite(gain))
    return dict(baseline_accuracy=totals["baseline"] / n, candidate_accuracy=totals["candidate"] / n,
                accuracy_delta=delta, reward_delta=gain, review=gain > 0 and delta < 0)


def summarize(run: dict) -> dict:
    require(isinstance(run, dict) and set(run) == {"revision", "items"})
    require(identifier(run["revision"]))
    items = run["items"]
    require(isinstance(items, dict) and items and all(map(identifier, items)))
    grouped = defaultdict(list)
    membership = {}
    for item in items.values():
        require(isinstance(item, dict) and set(item) == {"family", "votes", "baseline", "candidate"})
        require(identifier(item["family"]))
        grouped[item["family"]].append(_item(item["votes"], membership))
    return dict(revision=run["revision"], families={k: _family(v) for k, v in grouped.items()},
                behavior=_behavior(items.values()))
