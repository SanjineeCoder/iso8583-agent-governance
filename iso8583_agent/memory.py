"""Case memory (step 5; agent side): resolved cases as derived features and outcomes, and a prior from similar past cases.

What is stored. Only what the agent derived and what happened: the feature values it saw BEFORE probing (the closed
vocabulary in features.py, never a raw message, PAN, PIN block, MAC or amount), the class the outcome confirmed, and how
many steps the case took. The feature vocabulary is the privacy barrier: `Case` refuses anything outside it. The two
probe features (`echo`, `retry`) are dropped on the way in, because the memory is consulted before any probe is run.

How it is used. For a new case the memory finds the most similar stored cases: they must show the same visible symptom (the
`response` feature, the one thing every case has and the first thing a person would compare), and among those the order is
Jaccard similarity over the observed (feature, value) pairs. Without the gate, similarity is dominated by the many features
that read "nothing wrong" in nearly every case, and a funds decline would look like a timeout. The neighbours' classes and become a smoothed distribution. That distribution is MIXED into
the naive Bayes posterior, not multiplied into it:

    final = (1 - w) * posterior + w * neighbours,       w = S / (S + PRIOR_CASES)

where S is the summed similarity of the neighbours. Multiplying would count the same evidence twice (the neighbours were
selected because they look like this case, and the likelihoods already read how it looks). With at most K neighbours the
memory never carries more than K / (K + PRIOR_CASES) = 50% of the final belief, and with few or weak neighbours it
carries little or nothing. Fewer than MIN_NEIGHBOURS neighbours means no opinion at all.

All numbers below are designer constants, never tuned on the TEST world."""
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from .bayes import CLASSES, Posterior
from .features import FEATURES, Features, validate_features
from .taxonomy import FailureClass

GATE_FEATURE = "response"                       # a stored case is only a neighbour if it shows the same response
PROBE_FEATURES = frozenset({"echo", "retry"})   # produced by probes, so unknown when the memory is consulted
CAPACITY = 500                                  # oldest cases are forgotten first
NEIGHBOURS = 10                                 # K: most similar cases consulted
MIN_SIMILARITY = 0.5                            # a stored case this unlike the new one is not a neighbour
MIN_NEIGHBOURS = 3                              # fewer than this and the memory has no opinion
PRIOR_CASES = 10.0                              # how much similarity-mass equals the model's own belief
SMOOTHING = 0.1                                 # added per class so the neighbours never rule a class out

Pairs = Tuple[Tuple[str, str], ...]


def _pairs(features: Mapping[str, Optional[str]]) -> Pairs:
    """The observed, non-probe (feature, value) pairs, sorted: the only thing memory looks at."""
    validate_features(dict(features))
    return tuple(sorted((f, v) for f, v in features.items() if v is not None and f not in PROBE_FEATURES))


@dataclass(frozen=True)
class Case:
    features: Pairs               # derived, closed-vocabulary evidence seen before any probe
    cls: FailureClass             # the class the outcome confirmed
    steps: int                    # actions the agent took on this case (what a faster second time is measured against)

    def __post_init__(self) -> None:
        if not isinstance(self.cls, FailureClass):
            raise TypeError("a stored case needs a FailureClass")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 0:
            raise ValueError("steps must be a non-negative integer")
        for f, v in self.features:
            if f not in FEATURES or f in PROBE_FEATURES or v not in FEATURES[f]:
                raise ValueError(f"({f!r}, {v!r}) is not storable evidence")
        if tuple(sorted(self.features)) != self.features:
            raise ValueError("features must be sorted pairs")


def similarity(a: Pairs, b: Pairs) -> float:
    """Jaccard similarity of two sets of (feature, value) pairs: 1 = identical, 0 = nothing in common."""
    sa, sb = set(a), set(b)
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


class CaseMemory:
    def __init__(self, capacity: int = CAPACITY, k: int = NEIGHBOURS, min_similarity: float = MIN_SIMILARITY,
                 min_neighbours: int = MIN_NEIGHBOURS, prior_cases: float = PRIOR_CASES, smoothing: float = SMOOTHING):
        if capacity < 1 or k < 1 or min_neighbours < 1:
            raise ValueError("capacity, k and min_neighbours must be at least 1")
        if not 0.0 < min_similarity <= 1.0:
            raise ValueError("min_similarity must be in (0, 1]")
        if not prior_cases > 0 or not smoothing > 0:
            raise ValueError("prior_cases and smoothing must be positive")
        self.capacity, self.k, self.min_similarity = capacity, k, min_similarity
        self.min_neighbours, self.prior_cases, self.smoothing = min_neighbours, prior_cases, smoothing
        self._cases: List[Case] = []                          # oldest first

    def __len__(self) -> int:
        return len(self._cases)

    @property
    def cases(self) -> Tuple[Case, ...]:
        return tuple(self._cases)

    def class_counts(self) -> Dict[FailureClass, int]:
        counts = {c: 0 for c in CLASSES}
        for case in self._cases:
            counts[case.cls] += 1
        return counts

    def add(self, features: Features, cls: FailureClass, steps: int) -> Case:
        """Remember a resolved case. `features` are those seen before probing; probe features are dropped."""
        case = Case(_pairs(features), cls, steps)
        self._cases.append(case)
        if len(self._cases) > self.capacity:
            del self._cases[0]
        return case

    def neighbours(self, features: Features) -> List[Tuple[float, Case]]:
        """The most similar stored cases with the same response, best first (equal similarity: the newer case first), at most
        K, each at least MIN_SIMILARITY similar."""
        query = _pairs(features)
        symptom = dict(query).get(GATE_FEATURE)
        scored = [(similarity(query, c.features), i, c) for i, c in enumerate(self._cases)
                  if symptom is None or dict(c.features).get(GATE_FEATURE) == symptom]
        scored = [t for t in scored if t[0] >= self.min_similarity]
        scored.sort(key=lambda t: (-t[0], -t[1]))
        return [(s, c) for s, _, c in scored[:self.k]]

    def distribution(self, features: Features) -> Optional[Tuple[Dict[FailureClass, float], float]]:
        """(class distribution of the neighbours, their summed similarity), or None when there are too few neighbours."""
        near = self.neighbours(features)
        if len(near) < self.min_neighbours:
            return None
        mass = sum(s for s, _ in near)
        raw = {c: self.smoothing for c in CLASSES}
        for s, case in near:
            raw[case.cls] += s
        total = sum(raw.values())
        return {c: v / total for c, v in raw.items()}, mass

    def weight(self, mass: float) -> float:
        """Share of the final belief the neighbours carry."""
        return mass / (mass + self.prior_cases)

    def blend(self, post: Posterior, features: Features) -> Posterior:
        """The model's posterior with the memory's opinion mixed in (see the module docstring). Unchanged without one."""
        opinion = self.distribution(features)
        if opinion is None:
            return post
        dist, mass = opinion
        w = self.weight(mass)
        mixed = {c: (1.0 - w) * post.probs[c] + w * dist[c] for c in CLASSES}
        return Posterior.from_logw({c: math.log(p) for c, p in mixed.items()})

    def copy(self) -> "CaseMemory":
        c = CaseMemory(self.capacity, self.k, self.min_similarity, self.min_neighbours, self.prior_cases, self.smoothing)
        c._cases = list(self._cases)
        return c

