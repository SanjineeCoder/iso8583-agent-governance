"""Reasoning engine, step 4: naive Bayes over the ten failure classes (agent side).

    P(class | evidence)  is proportional to  P(class) * product over observed features f of P(f = v | class)

  * Evidence is the closed set of discrete features in features.py. Unobserved features (None) are skipped.
  * The tables are Dirichlet-style pseudo-counts. They start from EXPERT beliefs (the agent's knowledge base plus
    the profiles below), so a frozen agent is the expert model and a learning agent is the same model after
    update_* calls. Every number in the profiles is a provisional assumption tuned on the DEV world only.
  * Smoothing (ALPHA) keeps every probability above zero: a value no class has produced yet can never rule a class
    out, it just makes the observation surprising (see `surprising`).
  * Posteriors are computed in log space (no underflow) and can be updated one feature at a time, so the posterior
    after an echo probe is the posterior before it times the probe's likelihoods.

Naive Bayes always returns probabilities that sum to 1, even for evidence nothing explains. So novelty is judged by
`surprising` (an observed value that NO class makes plausible), not by the posterior alone.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from .features import FEATURES, Features, validate_features
from .knowledgebase import RESPONSE_CODES
from .taxonomy import FailureClass as F

CLASSES: Tuple[F, ...] = tuple(F)
STRENGTH = 20.0            # pseudo-observations behind each expert (class, feature) distribution
ALPHA = 0.05               # smoothing pseudo-count added to every value
EXPLAINED_MIN = 0.0397     # an observed value is "explained" if some class gives it at least this probability
CONFIDENT_POSTERIOR = 0.49  # top posterior at or above this counts as confident (calibrated on DEV: make calibrate)


# ------------------------------------------------------------------------------------------------ expert beliefs
# How likely is each class to leave NO response at all (the request may simply be dropped)?
_P_SILENT = {F.MALFORMED_FIELD: .25, F.MISSING_MANDATORY_FIELD: .25, F.SECURITY_MAC_FAILURE: .25, F.TIMEOUT: .85,
             F.ISSUER_UNAVAILABLE: .55, F.INSUFFICIENT_FUNDS: .02, F.INVALID_PIN: .02,
             F.EXPIRED_OR_RESTRICTED_CARD: .02, F.REVERSAL_PROBLEM: .10, F.ROUTING_FAILURE: .20}
_SILENT_SPLIT = {"SILENT_TIMEOUT": .6, "SILENT_UNKNOWN_WAIT": .3, "SILENT_EARLY": .1}


def _response_profile(cls: F) -> Dict[str, float]:
    """Silence (split by wait) with probability _P_SILENT; otherwise one of the codes the KB associates with the class."""
    p = {v: _P_SILENT[cls] * s for v, s in _SILENT_SPLIT.items()}
    rest = 1.0 - _P_SILENT[cls]
    other = {"CODE_UNKNOWN": .01, "UNREADABLE": .10 if cls == F.ISSUER_UNAVAILABLE else .01}
    if cls == F.TIMEOUT:
        other["CODE_00"] = .05                      # a late approval
    for v, w in other.items():
        p[v] = rest * w
    codes = [f"CODE_{c}" for c, info in sorted(RESPONSE_CODES.items()) if cls in info.classes]
    share = rest * (1.0 - sum(other.values())) / len(codes)
    for v in codes:
        p[v] = p.get(v, 0.0) + share
    return p


# feature -> {class or None (the default for every class not listed): relative weights over the feature's values}
_PROFILES: Dict[str, Dict[Optional[F], Dict[str, float]]] = {
    "structure": {
        None: {"OK": .94, "FIELD_ERROR": .02, "MISALIGNED": .02, "MISSING_FIELD": .01, "UNSUPPORTED_MTI": .01},
        F.MALFORMED_FIELD: {"FIELD_ERROR": .50, "MISALIGNED": .40, "OK": .08, "MISSING_FIELD": .01, "UNSUPPORTED_MTI": .01},
        F.MISSING_MANDATORY_FIELD: {"MISSING_FIELD": .90, "OK": .04, "FIELD_ERROR": .02, "MISALIGNED": .03, "UNSUPPORTED_MTI": .01},
        F.SECURITY_MAC_FAILURE: {"OK": .85, "MISSING_FIELD": .05, "FIELD_ERROR": .03, "MISALIGNED": .06, "UNSUPPORTED_MTI": .01},
        F.ROUTING_FAILURE: {"OK": .50, "UNSUPPORTED_MTI": .45, "FIELD_ERROR": .02, "MISALIGNED": .02, "MISSING_FIELD": .01},
    },
    "security": {None: {"OK": .97, "SECURITY_DATA_MISSING": .03},
                 F.SECURITY_MAC_FAILURE: {"SECURITY_DATA_MISSING": .60, "OK": .40},   # a wrong MAC leaves the data present
                 F.MISSING_MANDATORY_FIELD: {"OK": .90, "SECURITY_DATA_MISSING": .10}},
    "card": {None: {"OK": .97, "EXPIRED": .03}, F.EXPIRED_OR_RESTRICTED_CARD: {"EXPIRED": .45, "OK": .55}},
    "bin": {None: {"KNOWN": .96, "UNKNOWN": .04}, F.ROUTING_FAILURE: {"UNKNOWN": .50, "KNOWN": .50}},
    "reversal": {None: {"CONSISTENT": .97, "INCONSISTENT": .03}, F.REVERSAL_PROBLEM: {"INCONSISTENT": .60, "CONSISTENT": .40}},
    "anomaly": {None: {"NONE": .95, "MISMATCH_REVERSAL": .01, "MISMATCH_OTHER": .04},
                F.REVERSAL_PROBLEM: {"NONE": .60, "MISMATCH_REVERSAL": .35, "MISMATCH_OTHER": .05}},
    "late": {None: {"ON_TIME": .97, "LATE": .03}, F.TIMEOUT: {"ON_TIME": .70, "LATE": .30}},
    "echo": {None: {"OK": .90, "FAILED": .10}, F.TIMEOUT: {"OK": .75, "FAILED": .25}, F.ISSUER_UNAVAILABLE: {"OK": .40, "FAILED": .60}},
    # no failure class produces a field the knowledge base cannot parse, so any occurrence is surprising (novelty)
    "fields": {None: {"KNOWN": .995, "UNKNOWN_FIELD": .005}},
    # what a retry means depends on the action before it (step 5), so the expert table says nothing: uniform for every class
    "retry": {None: {"APPROVED": .5, "FAILED": .5}},
}


def _profile(feature: str, cls: F) -> Dict[str, float]:
    if feature == "response":
        raw = _response_profile(cls)
    else:
        table = _PROFILES[feature]
        raw = table.get(cls, table[None])
    total = sum(raw.values())
    return {v: raw.get(v, 0.0) / total for v in FEATURES[feature]}


# ------------------------------------------------------------------------------------------------ posterior
def _logsumexp(values) -> float:
    values = list(values)
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


@dataclass(frozen=True)
class Posterior:
    logw: Dict[F, float]          # unnormalised log posterior (what sequential updates add to)
    probs: Dict[F, float]         # normalised

    @classmethod
    def from_logw(cls, logw: Mapping[F, float]) -> "Posterior":
        z = _logsumexp(logw.values())
        return cls(dict(logw), {c: math.exp(v - z) for c, v in logw.items()})

    @property
    def ranking(self) -> List[Tuple[F, float]]:
        """Classes best first; exact ties (rare) by class number."""
        return sorted(self.probs.items(), key=lambda kv: (-kv[1], int(kv[0])))

    def tie_groups(self) -> List[List[F]]:
        """Classes grouped by equal probability (to 9 decimals), best group first; classes sorted within a group."""
        groups: List[List[F]] = []
        last = None
        for c, p in self.ranking:
            key = round(p, 9)
            if key != last:
                groups.append([])
                last = key
            groups[-1].append(c)
        return [sorted(g, key=int) for g in groups]

    def topk_credit(self, true_cls: F, k: int = 1) -> float:
        """P(true class in the top k) if exact ties were broken uniformly at random (what metrics.py does for rules):
        ranking by class number would favour low class numbers whenever the evidence cannot tell classes apart."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if true_cls not in self.probs:
            raise ValueError(f"{true_cls!r} is not a class of this posterior")
        groups = self.tie_groups()
        at = next(i for i, g in enumerate(groups) if true_cls in g)
        placed = sum(len(g) for g in groups[:at])               # classes certain to rank above the tied group
        return max(0, min(len(groups[at]), k - placed)) / len(groups[at])

    @property
    def top(self) -> F:
        return self.ranking[0][0]

    @property
    def top_prob(self) -> float:
        return self.ranking[0][1]

    @property
    def margin(self) -> float:
        r = self.ranking
        return r[0][1] - r[1][1]

    @property
    def entropy(self) -> float:
        """Shannon entropy in bits (0 = certain, log2(10) = no idea)."""
        return -sum(p * math.log2(p) for p in self.probs.values() if p > 0)

    @property
    def confident(self) -> bool:
        return round(self.top_prob, 9) >= CONFIDENT_POSTERIOR


# ------------------------------------------------------------------------------------------------ the model
class NaiveBayes:
    def __init__(self, counts: Mapping[F, Mapping[str, Mapping[str, float]]], prior_counts: Mapping[F, float]):
        self.counts: Dict[F, Dict[str, Dict[str, float]]] = {c: {f: dict(vs) for f, vs in fs.items()} for c, fs in counts.items()}
        self.prior_counts: Dict[F, float] = dict(prior_counts)
        if set(self.counts) != set(CLASSES) or set(self.prior_counts) != set(CLASSES):
            raise ValueError("the model must cover exactly the ten failure classes")
        for c in CLASSES:
            if self.prior_counts[c] <= 0:
                raise ValueError("prior counts must be positive")
            if set(self.counts[c]) != set(FEATURES):
                raise ValueError(f"{c.name}: counts must cover exactly the known features")
            for f, vs in self.counts[c].items():
                if set(vs) != set(FEATURES[f]) or any(x <= 0 for x in vs.values()):
                    raise ValueError(f"{c.name}.{f}: counts must be positive and cover the whole vocabulary")

    def copy(self) -> "NaiveBayes":
        return NaiveBayes(self.counts, self.prior_counts)

    # ---- probabilities
    def prior(self) -> Dict[F, float]:
        total = sum(self.prior_counts.values())
        return {c: self.prior_counts[c] / total for c in CLASSES}

    def likelihood(self, cls: F, feature: str, value: str) -> float:
        row = self.counts[cls][feature]
        return row[value] / sum(row.values())

    def log_likelihood(self, cls: F, features: Features) -> float:
        return sum(math.log(self.likelihood(cls, f, v)) for f, v in features.items() if v is not None)

    # ---- inference
    def posterior(self, features: Features, prior: Optional[Mapping[F, float]] = None) -> Posterior:
        validate_features(features)
        prior = prior or self.prior()
        return Posterior.from_logw({c: math.log(prior[c]) + self.log_likelihood(c, features) for c in CLASSES})

    def update_posterior(self, post: Posterior, features: Features) -> Posterior:
        """Fold NEW evidence into an existing posterior (the same result as recomputing from all the evidence)."""
        validate_features(features)
        return Posterior.from_logw({c: post.logw[c] + self.log_likelihood(c, features) for c in CLASSES})

    def llr_by_feature(self, features: Features, a: F, b: F) -> Dict[str, float]:
        """log P(v|a) - log P(v|b) per observed feature: which evidence favours class a over class b, and by how much."""
        validate_features(features)
        return {f: math.log(self.likelihood(a, f, v)) - math.log(self.likelihood(b, f, v))
                for f, v in features.items() if v is not None}

    # ---- novelty
    def best_explanation(self, feature: str, value: str) -> float:
        """The highest probability any class gives this value: how well the model can explain it at all."""
        return max(self.likelihood(c, feature, value) for c in CLASSES)

    def explained(self, feature: str, value: str, eps: float = EXPLAINED_MIN) -> bool:
        return round(self.best_explanation(feature, value), 9) >= eps

    def surprising(self, features: Features, eps: float = EXPLAINED_MIN) -> List[Tuple[str, str]]:
        """Observed (feature, value) pairs that NO class makes plausible: evidence the model cannot explain."""
        validate_features(features)
        return [(f, v) for f, v in sorted(features.items()) if v is not None and not self.explained(f, v, eps)]

    def least_explained(self, features: Features) -> Optional[Tuple[str, str, float]]:
        """The observed pair the model explains worst, with its best-class probability (None if nothing observed).
        Calibration uses it: a pair is surprising at threshold eps exactly when this probability is below eps."""
        validate_features(features)
        pairs = [(self.best_explanation(f, v), f, v) for f, v in sorted(features.items()) if v is not None]
        if not pairs:
            return None
        p, f, v = min(pairs)
        return f, v, p

    # ---- value of a probe
    def predictive(self, post: Posterior, feature: str) -> Dict[str, float]:
        """P(feature = v) under the current posterior: what the next observation will probably be."""
        return {v: sum(post.probs[c] * self.likelihood(c, feature, v) for c in CLASSES) for v in FEATURES[feature]}

    def expected_information_gain(self, post: Posterior, feature: str) -> float:
        """Expected drop in posterior entropy (bits) from observing `feature`. >= 0; 0 for an uninformative feature."""
        h_after = 0.0
        for v, pv in self.predictive(post, feature).items():
            h_after += pv * self.update_posterior(post, {feature: v}).entropy
        return max(0.0, post.entropy - h_after)

    # ---- learning (counts; copy() first to keep a frozen baseline)
    def update_labeled(self, features: Features, cls: F, weight: float = 1.0, count_prior: bool = True) -> None:
        """Count one observation of `cls`. count_prior=False updates only what the features look like for that class,
        not how common the class is (used when no new CASE of the class was seen)."""
        validate_features(features)
        if weight <= 0:
            raise ValueError("weight must be positive")
        if count_prior:
            self.prior_counts[cls] += weight
        for f, v in features.items():
            if v is not None:
                self.counts[cls][f][v] += weight

    def update_soft(self, features: Features, class_weights: Mapping[F, float], weight: float = 1.0, count_prior: bool = True) -> None:
        """Spread one observation over classes in proportion to `class_weights` (no label needed)."""
        total = sum(class_weights.values())
        if total <= 0 or any(w < 0 for w in class_weights.values()):
            raise ValueError("class_weights must be non-negative with a positive sum")
        for c, w in class_weights.items():
            if w > 0:
                self.update_labeled(features, c, weight * w / total, count_prior)

    def reinforce(self, features: Features, cls: F, posterior: Posterior, confirmed: bool, weight: float = 1.0) -> None:
        """Learn from an action's outcome (proposal 5.4), with no human label.
        confirmed (e.g. a retry after the repair succeeded): the diagnosis was right, so count it for `cls`.
        refuted (the same failure came back): count the observation for the OTHER classes in proportion to the
        posterior without `cls`; the belief that `cls` explains this evidence is thereby weakened. Only the likelihood
        tables move, in BOTH cases, and the class priors never do. A refuted action is not a new case of another class
        (fifty failed retries would otherwise inflate the runner-up's prior by fifty cases), and confirmed outcomes are a
        biased sample of classes: only classes with a fix can ever be verified, so counting them would drive the priors of
        funds, PIN, card and outage failures towards zero (measured: 0.003 each after 600 TEST cases)."""
        if confirmed:
            self.update_labeled(features, cls, weight, count_prior=False)
            return
        others = {c: p for c, p in posterior.probs.items() if c != cls}
        if sum(others.values()) > 1e-12:
            self.update_soft(features, others, weight, count_prior=False)


def expert_model(strength: float = STRENGTH, alpha: float = ALPHA) -> NaiveBayes:
    """The agent's starting beliefs: expert profiles as pseudo-counts, a uniform class prior."""
    counts = {c: {f: {v: strength * p + alpha for v, p in _profile(f, c).items()} for f in FEATURES} for c in CLASSES}
    return NaiveBayes(counts, {c: 1.0 for c in CLASSES})
