"""The agent loop (step 5; agent side): perceive, reason, act, observe, learn, report. One failed transaction per call.

    perceive  parse and validate the original trace, extract features, run the rules and naive Bayes         (diagnosis)
    reason    mix in what similar past cases say (memory), then probe while the policy says a probe is worth its cost
    decide    confident class -> its plan from the knowledge base; surprising or still unexplained -> hand over
    act       every action goes through `Environment.execute`, which asks the approval gate; a refused action is not run
    learn     only from VERIFIED outcomes: a corrective send that the switch approved confirms the class, one that the
              switch rejected refutes it; a hand-over carries no outcome and teaches nothing
    report    a `Report` that says what was diagnosed, why, what was done, what was blocked and what was learned

Rules this module is built around (each has a test):
  * Evidence enters the diagnosis only from probes the policy chose (echo test, retry of the unchanged original). The
    resend that follows a repair is an OUTCOME, never evidence: reading it as a `retry` observation would make a fixed
    format error look like a transient timeout.
  * Plans come from the knowledge base (`plan_for`); the agent only supplies what the knowledge base cannot know: which
    fields to repair or add, read from the validator's findings on the original request.
  * A decline (funds, PIN, card) is never retried: re-submitting could be processed twice, and nothing the agent can do
    changes the issuer's answer.
  * An action that needs approval is never run without it; when approval is missing the agent says so and hands over.
  * Anything the agent cannot fix ends in ESCALATE, so no case is left silently unresolved.
  * Learning from outcomes needs unambiguous outcomes. A fix to shared configuration (reversal, routing) on a request that
    got no reply at all is not verified by a successful retry, because a transient timeout clears by itself.
  * Learning is error-driven. Most confirmations are of cases the agent was already confident about; counting them adds no
    information and sharpens only the classes that have a fix (an outage or a decline can never be verified), which in
    measurement turned outages into timeouts. A confirmation is learned only when the agent was NOT confident before it
    acted, or when it was a trial on a new code; a refutation is always learned.
  * Unknown response codes. Evidence that nothing explains normally means "hand over". But an agent that can never act on
    a new code can never learn it, so a LEARNING agent makes one bounded trial: when the evidence it does understand
    (everything except the surprising values) names a class confidently, and every action in that class's plan is low
    risk, it runs that plan and learns the code from the outcome. A success confirms the class; a failure teaches
    nothing. A frozen agent (`learn=False`) never trials: it hands over, which is the proposal's baseline C."""
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Tuple

from .actions import Action, plan_for
from .bayes import NaiveBayes, Posterior
from .diagnosis import Diagnosis, diagnose
from .environment import Environment, StepResult
from .knowledgebase import (ADD_FIELD, ECHO_TEST, ESCALATE, FLAG_CONFIGURATION, KEY_EXCHANGE, PROPOSE_REVERSAL_FIX,
                            REPAIR_FIELD, RESEND, RETRY, TIMEOUT_THRESHOLD_MS, Autonomy, autonomy_of)
from .memory import CaseMemory
from .policy import InfoGainPolicy, ProbePolicy, realised_gain
from .taxonomy import FailureClass as F
from .trace import Trace
from .validator import FindingKind as K, Side, validate

MAX_RETRIES = 3                 # unchanged retries for a timeout or an outage before handing over (designer constant)
MAC_FIELD = 64                  # the field added when a request that needs a MAC has none

# Classes whose plan ends in a send that tells us whether the diagnosis was right.
VERIFIABLE = frozenset({F.MALFORMED_FIELD, F.MISSING_MANDATORY_FIELD, F.SECURITY_MAC_FAILURE, F.TIMEOUT,
                        F.REVERSAL_PROBLEM, F.ROUTING_FAILURE})

# Fixes to shared configuration: a retry only verifies them when the original got a reply.
ADMIN_FIXES = frozenset({F.REVERSAL_PROBLEM, F.ROUTING_FAILURE})

RESOLVED, ESCALATED, NO_FAILURE = "resolved", "escalated", "no_failure"


@dataclass(frozen=True)
class Report:
    outcome: str                            # RESOLVED, ESCALATED or NO_FAILURE
    cls: Optional[F]                        # the diagnosis the agent acted on; None when it called the case novel or no failure
    novel: bool                             # nothing explained it, or it stayed unexplained after every probe
    trial: bool                             # a learning agent acted on a novel case using only the evidence it understands
    posterior: Posterior                    # the final belief over the ten classes (what accuracy is scored on)
    probes: Tuple[str, ...]                 # probe actions run, in order
    actions: Tuple[Tuple[str, bool], ...]   # every action tried, with whether it actually ran
    blocked: Tuple[str, ...]                # actions the approval gate refused
    steps: int                              # actions that actually ran
    learned: str                            # "confirmed", "refuted" or "nothing"
    notes: Tuple[str, ...] = field(default_factory=tuple)
    features: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)   # the derived evidence the diagnosis rested on (no raw data)

    @property
    def ranking(self) -> Tuple[Tuple[F, float], ...]:
        """The three most probable classes."""
        return tuple(self.posterior.ranking[:3])

    @property
    def resolved(self) -> bool:
        return self.outcome == RESOLVED


class Agent:
    def __init__(self, model: NaiveBayes, memory: Optional[CaseMemory] = None, policy: Optional[ProbePolicy] = None,
                 learn: bool = True, today: Optional[date] = None, timeout_ms: int = TIMEOUT_THRESHOLD_MS,
                 trial_novel: Optional[bool] = None):
        self.model = model
        self.trial_novel = learn if trial_novel is None else trial_novel
        self.memory = memory
        self.policy: ProbePolicy = policy if policy is not None else InfoGainPolicy()
        self.learn, self.today, self.timeout_ms = learn, today, timeout_ms

    # ------------------------------------------------------------------------------------------------ one case
    def handle(self, env: Environment) -> Report:
        traces: List[Trace] = [env.original]
        d = diagnose(traces, self.model, self.today, self.timeout_ms)
        if d.no_failure:
            return Report(NO_FAILURE, None, False, False, d.posterior, (), (), (), 0, "nothing", ("the original transaction was approved",))

        before_probing = d.features
        post = self.memory.blend(d.posterior, d.features) if self.memory is not None else d.posterior
        notes: List[str] = []
        probes: List[str] = []
        approved_by_probe = False

        # ---- reason: probe while a probe is worth its cost
        while True:
            choice = self.policy.choose(self.model, post, d.features, probes)
            if choice is None or choice.probe.action in probes:         # a probe is never run twice, whatever the policy says
                break
            result = env.execute(Action(choice.probe.action))
            probes.append(choice.probe.action)
            if not (result.executed and result.diagnostic and result.trace is not None):
                continue
            traces.append(result.trace)
            d = diagnose(traces, self.model, self.today, self.timeout_ms)
            value = d.features.get(choice.probe.feature)
            if value is not None:
                new = self.model.update_posterior(post, {choice.probe.feature: value})
                if self.learn:
                    self.policy.learn(post.top, choice.probe.action, realised_gain(post, new))
                post = new
            if result.transaction_approved:
                approved_by_probe = True
                break

        confident_before = post.confident
        novel = False if approved_by_probe else self._novel(d, post)
        cls: Optional[F] = None if novel else post.top
        trial = False
        if novel:
            notes.append("nothing in the knowledge base explains this" if d.surprising else "still unexplained after every probe")
            guess = self._trial_class(d) if (self.trial_novel and d.surprising) else None
            if guess is not None:
                cls, post, trial = guess[0], guess[1], True
                notes.append(f"trial: the evidence the knowledge base understands points to {cls.name}")

        # ---- act
        verified: Optional[bool] = None
        resolved = approved_by_probe
        if approved_by_probe:
            verified = True
            notes.append("the retry was approved")
        elif cls is not None:
            resolved, verified = self._execute_plan(env, cls, d, notes)
        verified = self._checked(cls, env.original, verified, trial, notes)
        if not resolved and not env.escalated:
            env.execute(Action(ESCALATE))

        # ---- learn (only from a verified outcome)
        learned = "nothing"
        if self.learn and cls is not None and verified is not None:
            if verified:
                if trial or not confident_before:
                    self.model.reinforce(d.features, cls, post, confirmed=True)
                    learned = "confirmed"
                if self.memory is not None:
                    self.memory.add(before_probing, cls, env.steps)
            else:
                self.model.reinforce(d.features, cls, post, confirmed=False)
                learned = "refuted"

        blocked = tuple(r.action.name for r in env.history if not r.executed and not r.decision.permitted)
        return Report(RESOLVED if resolved else ESCALATED, cls, novel, trial, post, tuple(probes),
                      tuple((r.action.name, r.executed) for r in env.history), blocked, env.steps, learned, tuple(notes),
                      tuple(sorted((k, v) for k, v in d.features.items() if v is not None)))

    def learn_from_engineer(self, report: Report, truth: F) -> bool:
        """An engineer closes a handed-over case and says what it really was. This is the one label the agent never gets from
        its own actions, and it is unbiased in the way verified outcomes are not: declines and outages arrive too. Error-driven
        like the rest of learning: nothing is learned when the agent already named `truth` confidently. Only the likelihood
        tables move; the class priors never do (the handed-over cases are themselves a biased sample). Returns whether it learned."""
        if not self.learn or report.outcome != ESCALATED or not report.features:
            return False
        if report.posterior.top is truth and report.posterior.confident:
            return False
        self.model.reinforce(dict(report.features), truth, report.posterior, confirmed=True)
        return True

    # ------------------------------------------------------------------------------------------------ deciding
    @staticmethod
    def _novel(d: Diagnosis, post: Posterior) -> bool:
        """Surprising evidence, or a case that is still not confidently explained once no probe is left."""
        return bool(d.surprising) or not post.confident

    @staticmethod
    def _checked(cls: Optional[F], original: Trace, verified: Optional[bool], trial: bool, notes: List[str]) -> Optional[bool]:
        """Whether an outcome may be learned from. A configuration fix on a request that got no reply is not verified by a
        successful retry (a transient timeout clears by itself), and a failed trial teaches nothing."""
        if verified is not None and cls in ADMIN_FIXES and original.response is None:
            notes.append("no reply to the original, so the outcome does not show whether the configuration fix mattered")
            return None
        if trial and verified is False:
            return None
        return verified

    def _trial_class(self, d: Diagnosis) -> Optional[Tuple[F, Posterior]]:
        """The class a learning agent may try despite surprising evidence: the one the REST of the evidence names confidently,
        provided its whole plan is low risk and ends in a send that verifies it."""
        known = {f: v for f, v in d.features.items() if (f, v) not in set(d.surprising)}
        rest = self.model.posterior(known)
        if not rest.confident or autonomy_of(rest.top) is not Autonomy.AUTONOMOUS or rest.top not in VERIFIABLE:
            return None
        return rest.top, rest

    # ------------------------------------------------------------------------------------------------ acting
    def _execute_plan(self, env: Environment, cls: F, d: Diagnosis, notes: List[str]) -> Tuple[bool, Optional[bool]]:
        """Run the knowledge base's plan for `cls`. Returns (resolved, verified): `verified` is True when the switch
        approved a corrective send, False when it rejected one, None when nothing was sent that could tell."""
        repairs, additions = self._targets(env)
        plan = plan_for(cls)
        tried_fix = False
        resolved_by: Optional[StepResult] = None

        for name in plan:
            if name == REPAIR_FIELD:
                for n in repairs:
                    tried_fix |= env.execute(Action(REPAIR_FIELD, n)).executed
            elif name == ADD_FIELD:
                for n in additions:
                    tried_fix |= env.execute(Action(ADD_FIELD, n)).executed
            elif name == KEY_EXCHANGE:
                tried_fix |= env.execute(Action(KEY_EXCHANGE)).executed
                for n in additions:                                      # a stripped MAC or PIN control field is added back too
                    tried_fix |= env.execute(Action(ADD_FIELD, n)).executed
            elif name == RESEND:
                if not tried_fix:
                    notes.append("nothing could be repaired, so nothing was resent")
                    return False, None
                resolved_by = env.execute(Action(RESEND))
            elif name == ECHO_TEST:
                if not any(r.action.name == ECHO_TEST and r.executed for r in env.history):
                    env.execute(Action(ECHO_TEST))
            elif name == RETRY:
                resolved_by = self._retry(env, MAX_RETRIES)
            elif name in (PROPOSE_REVERSAL_FIX, FLAG_CONFIGURATION):
                step = env.execute(Action(name))
                if not step.executed:
                    notes.append(f"{name} needs a human's approval and did not get it")
                    return False, None
                resolved_by = env.execute(Action(RETRY))                 # does the original go through now?
            else:                                                        # ESCALATE: a hand-over carries no outcome
                env.execute(Action(ESCALATE))
                return False, None
            if resolved_by is not None and resolved_by.transaction_approved:
                notes.append(f"{name} was followed by an approved transaction")
                return True, (cls in VERIFIABLE) or None
        notes.append("the corrective send was not approved")            # every plan ends in a send or in ESCALATE
        return False, (False if cls in VERIFIABLE else None)

    @staticmethod
    def _retry(env: Environment, attempts: int) -> StepResult:
        last = env.execute(Action(RETRY))
        for _ in range(attempts - 1):
            if last.transaction_approved:
                break
            last = env.execute(Action(RETRY))
        return last

    def _targets(self, env: Environment) -> Tuple[List[int], List[int]]:
        """Which fields to repair and which to add, read from the validator's findings on the ORIGINAL request."""
        repairs: List[int] = []
        additions: List[int] = []
        for f in validate(env.original, self.timeout_ms, self.today):
            if f.side is not Side.REQUEST:
                continue
            if f.kind in (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION, K.EXPIRY_INVALID) and f.field is not None:
                repairs.append(f.field)
            elif f.kind is K.MISSING_MANDATORY_FIELD and f.field is not None:
                additions.append(f.field)
            elif f.kind is K.DEPENDENCY_VIOLATED and f.value is not None and f.value.isdigit():
                additions.append(int(f.value))
            elif f.kind is K.MAC_ABSENT:
                additions.append(MAC_FIELD)
        return list(dict.fromkeys(repairs)), list(dict.fromkeys(additions))   # each field once, in the order found

