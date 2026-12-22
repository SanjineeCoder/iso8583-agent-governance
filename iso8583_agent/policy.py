"""Which probe to run next (step 5; agent side): expected information gain per cost, refined by an epsilon-greedy bandit.

Proposal 5.3. The agent has two probes that produce new diagnostic evidence:

  ECHO_TEST  a network-management message; shows whether the link and switch answer at all  -> feature "echo"
  RETRY      the original transaction sent again, unchanged; shows whether the failure persists -> feature "retry"

Everything else the agent can do either fixes something (repair, key exchange) or hands over (escalate), so it is not
a probe and is not chosen here.

Value of a probe = (expected drop in posterior entropy, in bits, from seeing its feature) / (its cost).
  * The expected drop comes from the naive Bayes model, so it is high exactly when the probe can separate the classes
    that are still plausible. It is zero once the probe's feature is already known.
  * Costs are DESIGNER decisions, fixed a priori and never tuned on the TEST world: an echo is a cheap management
    message (1.0); a retry re-submits a customer transaction, which is intrusive and, if the first attempt had in
    fact been processed, risks a duplicate (2.0).
  * The bandit makes the model's belief about a probe's usefulness answerable to experience. For each (current best
    class, probe) it keeps the mean REALISED gain per cost, measured as the entropy the agent actually lost. The value
    used to choose is a shrinkage blend, (n0 * model_value + n * realised_mean) / (n0 + n): with no experience the
    model decides; with a lot, what really happened does. With probability epsilon a random eligible probe is tried
    instead, so a probe the model wrongly thinks useless can still be discovered.

The policy stops (returns None) when the posterior is already confident, when no probe is left, or when the best value
is below MIN_VALUE: a probe that cannot be expected to teach anything is not worth its cost.

`FixedOrderPolicy` is the proposal's baseline C: the same stopping rule, but probes always in the same order and
nothing learned."""
import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Protocol, Tuple

from .bayes import NaiveBayes, Posterior
from .features import FEATURES, Features
from .knowledgebase import ACTION_RISK, ECHO_TEST, RETRY, Risk
from .taxonomy import FailureClass

EPSILON = 0.1               # chance of trying a random eligible probe instead of the best one
PRIOR_STRENGTH = 5.0        # n0: how many realised outcomes weigh as much as the model's own estimate
MIN_VALUE = 0.01            # bits per unit of cost below which a probe is not worth running


@dataclass(frozen=True)
class Probe:
    action: str             # the action name the environment executes
    feature: str            # the evidence feature it produces
    cost: float             # designer's cost, > 0

    def __post_init__(self) -> None:
        if ACTION_RISK.get(self.action) is not Risk.LOW:
            raise ValueError(f"a probe must be a known low-risk action, not {self.action!r}")
        if self.feature not in FEATURES:
            raise ValueError(f"unknown feature {self.feature!r}")
        if not self.cost > 0:
            raise ValueError("a probe must have a positive cost")


PROBES: Tuple[Probe, ...] = (Probe(ECHO_TEST, "echo", 1.0), Probe(RETRY, "retry", 2.0))


@dataclass(frozen=True)
class Choice:
    probe: Probe
    value: float            # what the choice was based on: bits per cost, after blending in experience
    gain: float             # the model's expected gain in bits (before dividing by the cost)
    explored: bool          # True when picked at random rather than as the best


class ProbePolicy(Protocol):
    def choose(self, model: NaiveBayes, post: Posterior, features: Features, tried: Iterable[str] = ()) -> Optional[Choice]: ...
    def learn(self, context: FailureClass, action: str, gain: float) -> None: ...


def realised_gain(before: Posterior, after: Posterior) -> float:
    """Bits of uncertainty actually removed by what a probe showed. Negative when the evidence was a surprise."""
    return before.entropy - after.entropy


def eligible(probes: Iterable[Probe], features: Features, tried: Iterable[str]) -> List[Probe]:
    """Probes whose evidence is still missing and that have not been run yet in this episode."""
    done: FrozenSet[str] = frozenset(tried)
    return [p for p in probes if features.get(p.feature) is None and p.action not in done]


def model_value(model: NaiveBayes, post: Posterior, probe: Probe) -> float:
    """The model's expected information gain per unit of cost, in bits."""
    return model.expected_information_gain(post, probe.feature) / probe.cost


class FixedOrderPolicy:
    """Baseline C: probe in the listed order until confident or out of probes. Never learns."""

    def __init__(self, probes: Tuple[Probe, ...] = PROBES):
        self.probes = tuple(probes)

    def choose(self, model: NaiveBayes, post: Posterior, features: Features, tried: Iterable[str] = ()) -> Optional[Choice]:
        if post.confident:
            return None
        todo = eligible(self.probes, features, tried)
        if not todo:
            return None
        p = todo[0]
        return Choice(p, model_value(model, post, p), model.expected_information_gain(post, p.feature), False)

    def learn(self, context: FailureClass, action: str, gain: float) -> None:
        return None

    def copy(self) -> "FixedOrderPolicy":
        return FixedOrderPolicy(self.probes)


class InfoGainPolicy:
    """Expected information gain per cost, with an epsilon-greedy bandit that learns the realised gain per cost."""

    def __init__(self, rng: Optional[random.Random] = None, epsilon: float = EPSILON, prior_strength: float = PRIOR_STRENGTH,
                 min_value: float = MIN_VALUE, probes: Tuple[Probe, ...] = PROBES):
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if not prior_strength > 0:
            raise ValueError("prior_strength must be > 0")
        if min_value < 0:
            raise ValueError("min_value must be >= 0")
        self.rng = rng if rng is not None else random.Random(0)
        self.epsilon, self.prior_strength, self.min_value = epsilon, prior_strength, min_value
        self.probes = tuple(probes)
        self.n: Dict[Tuple[FailureClass, str], int] = {}
        self.total: Dict[Tuple[FailureClass, str], float] = {}

    def experience(self, context: FailureClass, action: str) -> Tuple[int, float]:
        """(number of outcomes seen, mean realised gain per cost) for this probe when the best class was `context`."""
        k = (context, action)
        n = self.n.get(k, 0)
        return n, (self.total[k] / n if n else 0.0)

    def value(self, model: NaiveBayes, post: Posterior, probe: Probe) -> float:
        n, mean = self.experience(post.top, probe.action)
        return (self.prior_strength * model_value(model, post, probe) + n * mean) / (self.prior_strength + n)

    def choose(self, model: NaiveBayes, post: Posterior, features: Features, tried: Iterable[str] = ()) -> Optional[Choice]:
        if post.confident:
            return None
        todo = eligible(self.probes, features, tried)
        if not todo:
            return None
        if self.rng.random() < self.epsilon:
            p = self.rng.choice(todo)
            return Choice(p, self.value(model, post, p), model.expected_information_gain(post, p.feature), True)
        best = max(todo, key=lambda q: self.value(model, post, q))       # ties: the earlier probe in the list
        v = self.value(model, post, best)
        if v < self.min_value:
            return None
        return Choice(best, v, model.expected_information_gain(post, best.feature), False)

    def learn(self, context: FailureClass, action: str, gain: float) -> None:
        """Record what a probe really delivered, `gain` in bits (see `realised_gain`), when the best class was `context`.
        The policy divides by the probe's cost itself, so every value it compares is in bits per cost."""
        cost = next((p.cost for p in self.probes if p.action == action), None)
        if cost is None:
            raise ValueError(f"{action!r} is not one of this policy's probes")
        k = (context, action)
        self.n[k] = self.n.get(k, 0) + 1
        self.total[k] = self.total.get(k, 0.0) + gain / cost

    def copy(self) -> "InfoGainPolicy":
        """An independent copy (own random stream, same experience): freeze one to get a no-learning baseline."""
        c = InfoGainPolicy(random.Random(), self.epsilon, self.prior_strength, self.min_value, self.probes)
        c.rng.setstate(self.rng.getstate())
        c.n, c.total = dict(self.n), dict(self.total)
        return c
