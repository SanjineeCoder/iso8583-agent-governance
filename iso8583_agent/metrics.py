"""Evaluation helpers (agent side). Rule/probability output can TIE (e.g. response code 05 is equally
consistent with classes 6, 7 and 8). Breaking ties by class number would silently favour low class numbers
in top-1/top-k accuracy and per-class recall, so ties are credited fractionally: the credit is the exact
probability that the true class lands in the top k if ties were broken uniformly at random."""
import random
from typing import List

from .rules import RuleResult
from .taxonomy import FailureClass


def tie_groups(result: RuleResult) -> List[List[FailureClass]]:
    """Hypotheses grouped by equal score (to 9 decimals), best group first; classes sorted within a group."""
    groups: List[List[FailureClass]] = []
    last = None
    for h in result.hypotheses:
        key = round(h.score, 9)
        if key != last:
            groups.append([])
            last = key
        groups[-1].append(h.cls)
    return [sorted(g, key=int) for g in groups]


def expected_topk_credit(result: RuleResult, true_cls: FailureClass, k: int) -> float:
    """P(true class in the top k) under uniformly random tie-breaking. 0 if the class is not a hypothesis."""
    if k < 1:
        raise ValueError("k must be >= 1")
    placed = 0
    for group in tie_groups(result):
        if true_cls in group:
            return max(0, min(len(group), k - placed)) / len(group)
        placed += len(group)
        if placed >= k:
            return 0.0
    return 0.0


def top1_credit(result: RuleResult, true_cls: FailureClass) -> float:
    return expected_topk_credit(result, true_cls, 1)


def ranked_with_random_ties(result: RuleResult, rng: random.Random) -> List[FailureClass]:
    """One concrete ranking with ties broken at random (seeded `rng` keeps experiments reproducible)."""
    ranking: List[FailureClass] = []
    for group in tie_groups(result):
        group = group[:]
        rng.shuffle(group)
        ranking += group
    return ranking
