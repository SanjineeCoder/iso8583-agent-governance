"""One call from traces to a diagnosis (step 4; agent side): rules -> features -> naive Bayes posterior.

The rule engine contributes its closed fact base (derivations, novelty signals, repair target) and keeps ranking
hypotheses on its own as Baseline B. The Bayesian layer turns the same evidence into cause-level features and a
posterior. Both are returned so every diagnosis can be explained and compared."""
from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Sequence, Tuple

from .bayes import NaiveBayes, Posterior
from .features import Features, extract_features
from .knowledgebase import TIMEOUT_THRESHOLD_MS
from .rules import RuleResult, run_rules_on_episode
from .taxonomy import FailureClass
from .trace import Trace


@dataclass(frozen=True)
class Diagnosis:
    features: Features
    posterior: Posterior
    rules: RuleResult
    surprising: Tuple[Tuple[str, str], ...]     # observed (feature, value) pairs that no class makes plausible

    @property
    def no_failure(self) -> bool:
        """The traces show an ordinary approval and nothing the rules object to. The posterior is still computed (it is
        a distribution over failure classes and always sums to 1), so a caller MUST check this first: an approved
        transaction has nothing to diagnose, probe or fix."""
        return self.rules.no_failure

    @property
    def top(self) -> FailureClass:
        return self.posterior.top

    @property
    def confident(self) -> bool:
        return self.posterior.confident

    def is_novel(self, probes_exhausted: bool = False) -> bool:
        """Proposal 5.4: an unknown failure is one nothing explains (a surprising observation), or one that is
        still not confidently explained once there is nothing left to probe. Plain ambiguity before probing
        (code 05: funds, PIN or card?) is NOT novelty."""
        if self.no_failure:
            return False
        return bool(self.surprising) or (probes_exhausted and not self.confident)

    def evidence_for(self, model: NaiveBayes, cls: FailureClass, versus: Optional[FailureClass] = None) -> List[Tuple[str, str, float]]:
        """Observed features ranked by how strongly they favour `cls` over `versus` (default: the runner-up)."""
        if versus is None:
            versus = next(c for c, _ in self.posterior.ranking if c != cls)
        llr = model.llr_by_feature(self.features, cls, versus)
        return sorted(((f, str(self.features[f]), v) for f, v in llr.items()), key=lambda t: (-abs(t[2]), t[0]))


def diagnose(traces: Sequence[Trace], model: NaiveBayes, today: Optional[date] = None,
             timeout_ms: int = TIMEOUT_THRESHOLD_MS) -> Diagnosis:
    traces = list(traces)
    rules = run_rules_on_episode(traces, today=today, timeout_ms=timeout_ms)
    features = extract_features(traces, rules, today)
    return Diagnosis(features, model.posterior(features), rules, tuple(model.surprising(features)))
