"""Calibration of the confidence and novelty thresholds (step 4.1; agent side).

The proposal asks for thresholds that are measured, not guessed. This module holds only the METHOD: it takes
evidence from outside (cases generated from the DEV world) and returns the numbers. It never imports the simulator,
so the agent cannot see how the cases were made. `tests/calibrate.py` feeds it and records the result in
tests/golden/calibration.json; the three constants it chooses live in bayes.py and rules.py.

Policy (every number is an assumption for the user to confirm; see PROGRESS.md):
  * confident = the answer is right at least TARGET_PRECISION of the time, LOCALLY. A cumulative precision would
    let a few very sure cases hide a weak region, so every window of MIN_SUPPORT consecutive cases above the bar
    must reach the target. Ties are never split: a bar applies to a value, not to a position in the sort.
  * novelty = an observed value no class explains at probability `eps`. Choose eps so at most MAX_FALSE_NOVELTY of
    ordinary failures look novel and at least MIN_DETECTION of injected novelties are caught; take the log-midpoint
    of the feasible range so neither error rate sits on its limit.
"""
import math
from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Sequence, Tuple

from .bayes import NaiveBayes
from .diagnosis import diagnose
from .metrics import top1_credit
from .taxonomy import FailureClass
from .trace import Trace

TARGET_PRECISION = 0.90
MAX_FALSE_NOVELTY = 0.01
MIN_DETECTION = 0.99
MIN_SUPPORT = 30
TOL = 1e-9
# Geometric grid of candidate novelty bars, 0.0005 up to about 0.996 (258 points).
EPS_GRID: Tuple[float, ...] = tuple(0.0005 * (0.996 / 0.0005) ** (i / 257) for i in range(258))


@dataclass(frozen=True)
class Outcome:
    """What the agent did on one case, with no reference to any threshold."""
    label: Optional[FailureClass]       # None = an injected novelty
    top_correct: float                  # naive Bayes top-1 credit (Posterior.topk_credit: a fraction when the top is an exact tie)
    top_prob: float
    rule_correct: float                 # rule engine top-1 credit (tie-aware)
    rule_score: float
    least_explained: float              # best-class probability of the worst-explained observed pair (1.0 if none)


def evaluate(cases: Sequence[Tuple[Optional[FailureClass], Sequence[Trace], date]], model: NaiveBayes) -> List[Outcome]:
    out: List[Outcome] = []
    for label, traces, today in cases:
        d = diagnose(traces, model, today)
        worst = model.least_explained(d.features)
        hyps = d.rules.hypotheses
        out.append(Outcome(
            label,
            d.posterior.topk_credit(label) if label is not None else 0.0,
            d.posterior.top_prob,
            top1_credit(d.rules, label) if label is not None else 0.0,
            hyps[0].score if hyps else 0.0,
            worst[2] if worst else 1.0))
    return out


def accuracy(outcomes: Sequence[Outcome]) -> float:
    known = [o for o in outcomes if o.label is not None]
    return sum(o.top_correct for o in known) / len(known)


# ---------------------------------------------------------------------------------------------- confidence bars
def _passes(pairs_ascending: Sequence[Tuple[float, float]], bar: float, window: int, target: float) -> bool:
    kept = [credit for score, credit in pairs_ascending if round(score, 9) >= bar - TOL]
    if len(kept) < window:
        return False
    run = sum(kept[:window])
    if run < target * window - TOL:
        return False
    for i in range(window, len(kept)):
        run += kept[i] - kept[i - window]
        if run < target * window - TOL:
            return False
    return True


def reliability_table(pairs: Sequence[Tuple[float, float]], step: float = 0.1) -> List[Tuple[float, int, float]]:
    """(lower edge of the score band, cases in it, mean credit) for reading by eye; not used to choose a bar."""
    rows = []
    for k in range(int(round(1 / step))):
        lo, hi = k * step, (k + 1) * step
        band = [c for s, c in pairs if lo - TOL <= s < hi - TOL or (k == int(round(1 / step)) - 1 and s >= lo - TOL)]
        if band:
            rows.append((round(lo, 6), len(band), sum(band) / len(band)))
    return rows


def choose_threshold(pairs: Sequence[Tuple[float, float]], target: float = TARGET_PRECISION, window: int = MIN_SUPPORT) -> float:
    """The lowest bar, in steps of 0.01, such that every `window` consecutive cases at or above it (ordered by score)
    are right at least `target` of the time. Raises ValueError if even the top of the range cannot do that."""
    if not 0 < target <= 1 or window < 1:
        raise ValueError("target must be in (0, 1] and window at least 1")
    # Ties are never split and never lucky: equal scores are ordered worst case first, so a bar cannot pass by the
    # accident of where a cluster of equal scores happened to be sorted.
    ordered = sorted(((round(sc, 9), cr) for sc, cr in pairs), key=lambda p: (p[0], p[1]))
    for k in range(1, 101):
        bar = k / 100
        if _passes(ordered, bar, window, target):
            return bar
    raise ValueError(f"no bar gives {target:.0%} precision over every window of {window} cases")


def choose_confident_posterior(outcomes: Sequence[Outcome], **kw: float) -> float:
    return choose_threshold([(o.top_prob, o.top_correct) for o in outcomes if o.label is not None], **kw)  # type: ignore[arg-type]


def choose_rule_confident_score(outcomes: Sequence[Outcome], **kw: float) -> float:
    return choose_threshold([(o.rule_score, o.rule_correct) for o in outcomes if o.label is not None], **kw)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------- novelty bar
def novelty_rates(known: Sequence[Outcome], novel: Sequence[Outcome], eps: float) -> Tuple[float, float]:
    """(false novelty on ordinary failures, detection of injected novelties) when a pair below `eps` is surprising."""
    if not known or not novel:
        raise ValueError("need both ordinary and novel outcomes")
    false = sum(round(o.least_explained, 9) < eps for o in known) / len(known)
    found = sum(round(o.least_explained, 9) < eps for o in novel) / len(novel)
    return false, found


def choose_explained_min(known: Sequence[Outcome], novel: Sequence[Outcome], max_false: float = MAX_FALSE_NOVELTY,
                         min_detect: float = MIN_DETECTION) -> float:
    ok = []
    for eps in EPS_GRID:
        false, found = novelty_rates(known, novel, eps)
        if false <= max_false + TOL and found >= min_detect - TOL:
            ok.append(eps)
    if not ok:
        raise ValueError("no novelty bar meets both the false-novelty limit and the detection target")
    return float(f"{math.sqrt(ok[0] * ok[-1]):.3g}")
