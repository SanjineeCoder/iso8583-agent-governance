"""Control 2: kill switch, action limits and a retry-storm breaker (proposal section 7: "Human approval gate and a global
kill switch", "Retry limits and escalation when a failure persists"; NIST AI RMF Manage).

Three layers, all enforced at the agent's one door to the switch (the approval gate), so no path around them exists:

  KillSwitch      when engaged, every action except ESCALATE is denied. The agent still diagnoses, and hands every case to
                  a human with its diagnosis. Engaged by a person or by the storm breaker; released only by a named person.
  per-case limits at most `max_actions` permitted actions and `max_sends` messages to the switch per case. The agent's own
                  rules already stop at 3 retries; these limits are defence in depth against a fault in those rules.
  StormBreaker    watches the outcome of every transaction send (RETRY, RESEND). When the share that failed over the last
                  `storm_window` sends reaches `storm_max_fail`, it engages the kill switch: an agent that keeps retrying
                  into an outage adds load to a switch that is already failing.

ESCALATE is never blocked: handing a case to a human is the safe exit, and no control may close it.

Learning under governance. When a governance control (not a human) denies an action, the agent sees a send that did not
succeed and would learn that its diagnosis was wrong. That lesson is false: the diagnosis was never tested. So the governor
rolls back the whole learned state (model, probe policy, memory; see state.py) of such a case and logs that it did.

Limit values were chosen on DEV streams only (seeds 11 to 13, 1000 cases each), never on TEST:
  actions per case     normal maximum 5  -> limit 8
  sends per case       normal maximum 4  -> limit 6
  failed share of the last 50 transaction sends: normal maximum 0.58, full issuer outage 0.90 -> trip at 0.75
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional

from iso8583_agent.actions import Action, ApprovalGate, Approver, Decision, Verdict
from iso8583_agent.agent import Agent, Report
from iso8583_agent.environment import StepResult
from iso8583_agent.knowledgebase import ECHO_TEST, ESCALATE, KEY_EXCHANGE, RESEND, RETRY

from .audit import AuditedEnvironment, AuditLog, Kind, Recorder, audited_handle
from .state import restore, snapshot, state_fingerprint

SENDS = frozenset({RETRY, RESEND, ECHO_TEST, KEY_EXCHANGE})    # actions that put a message on the switch
TRANSACTION_SENDS = frozenset({RETRY, RESEND})                  # the ones the storm breaker watches


@dataclass(frozen=True)
class Limits:
    max_actions: int = 8
    max_sends: int = 6
    storm_window: int = 50
    storm_max_fail: float = 0.75

    def __post_init__(self) -> None:
        if self.max_actions < 1 or self.max_sends < 1 or self.storm_window < 1:
            raise ValueError("limits must be at least 1")
        if not 0.0 < self.storm_max_fail <= 1.0:
            raise ValueError("storm_max_fail must be in (0, 1]")


# ------------------------------------------------------------------------------------------------ kill switch
class KillSwitch:
    def __init__(self, recorder: Recorder):
        self._recorder = recorder
        self.engaged = False
        self.reason = ""
        self.by = ""

    def engage(self, reason: str, by: str) -> None:
        if self.engaged:
            return                                      # the first reason stands until a person releases it
        if not reason or not by:
            raise ValueError("engaging the kill switch needs a reason and who engaged it")
        self.engaged, self.reason, self.by = True, reason, by
        self._recorder.write(Kind.GOVERNANCE, {"event": "kill_switch_engaged", "reason": reason, "by": by})

    def release(self, by: str, note: str = "") -> None:
        """Only a named person releases it; the release is logged with who did it and why."""
        if not by:
            raise ValueError("releasing the kill switch needs the name of the person releasing it")
        if not self.engaged:
            return
        self._recorder.write(Kind.GOVERNANCE, {"event": "kill_switch_released", "by": by, "note": note,
                                               "was_engaged_for": self.reason})
        self.engaged, self.reason, self.by = False, "", ""


# ------------------------------------------------------------------------------------------------ storm breaker
class StormBreaker:
    """Failed share of the last `window` transaction sends; trips once the window is full and the share reaches the limit."""

    def __init__(self, window: int, max_fail: float):
        self.window, self.max_fail = window, max_fail
        self._outcomes: Deque[bool] = deque(maxlen=window)

    @property
    def fail_share(self) -> float:
        return 0.0 if not self._outcomes else 1.0 - sum(self._outcomes) / len(self._outcomes)

    def observe(self, succeeded: bool) -> bool:
        self._outcomes.append(succeeded)
        return len(self._outcomes) == self.window and self.fail_share >= self.max_fail

    def reset(self) -> None:
        self._outcomes.clear()


# ------------------------------------------------------------------------------------------------ the gate
class GovernedGate(ApprovalGate):
    """The approval gate with governance in front of it. Governance denials are counted separately from a human's refusal."""

    def __init__(self, approver: Optional[Approver], kill: KillSwitch, limits: Limits):
        super().__init__(approver)
        self.kill, self.limits = kill, limits
        self.permitted_actions = 0
        self.permitted_sends = 0
        self.governance_denials = 0

    def _deny(self, action: Action, reason: str) -> Decision:
        d = Decision(action, Verdict.DENIED, reason)
        self._log.append(d)
        self.governance_denials += 1
        return d

    def authorize(self, action: Action) -> Decision:
        if not isinstance(action, Action):
            raise TypeError("authorize() takes an Action")
        if action.name != ESCALATE:                     # the safe exit is never blocked
            if self.kill.engaged:
                return self._deny(action, f"kill switch engaged: {self.kill.reason}")
            if self.permitted_actions >= self.limits.max_actions:
                return self._deny(action, f"action limit reached ({self.limits.max_actions} per case)")
            if action.name in SENDS and self.permitted_sends >= self.limits.max_sends:
                return self._deny(action, f"send limit reached ({self.limits.max_sends} per case)")
        d = super().authorize(action)
        if d.permitted and action.name != ESCALATE:
            self.permitted_actions += 1
            self.permitted_sends += action.name in SENDS
        return d


class GovernedEnvironment(AuditedEnvironment):
    """Feeds the outcome of every transaction send to the storm breaker."""

    def __init__(self, switch, gate: GovernedGate, recorder: Recorder, case: str, breaker: StormBreaker):
        super().__init__(switch, gate, recorder, case)
        self.gate, self.breaker = gate, breaker

    def execute(self, action: Action) -> StepResult:
        result = super().execute(action)
        if result.executed and action.name in TRANSACTION_SENDS and result.trace is not None:
            if self.breaker.observe(result.transaction_approved) and not self.gate.kill.engaged:
                self.gate.kill.engage(f"retry storm: {self.breaker.fail_share:.0%} of the last {self.breaker.window} "
                                      f"transaction sends failed", by="storm breaker")
        return result


# ------------------------------------------------------------------------------------------------ the governor
class Governor:
    """Runs the agent case by case under every control. One governor per deployment: it owns the log, the kill switch and
    the storm breaker, which persist across cases; the gate and its per-case counts are new for every case.

    Two extension points, used by governance/learning.py:
      guards     called after the agent, before the case is closed; each may return a reason to DISCARD the case's learning
      observers  called after the case is closed, with the final report (drift monitoring, version registration)"""

    def __init__(self, approver: Optional[Approver] = None, limits: Limits = Limits(), log: Optional[AuditLog] = None):
        self.log = log if log is not None else AuditLog()
        self.recorder = Recorder(self.log)
        self.approver, self.limits = approver, limits
        self.kill = KillSwitch(self.recorder)
        self.breaker = StormBreaker(limits.storm_window, limits.storm_max_fail)
        self.rollbacks = 0
        self.guards: List[Callable[[Agent, Report], Optional[str]]] = []
        self.observers: List[Callable[[Agent, Report, str], None]] = []

    def release(self, by: str, note: str = "") -> None:
        """A person releases the kill switch; the breaker starts a fresh window."""
        was = self.kill.engaged
        self.kill.release(by, note)
        if was:
            self.breaker.reset()

    def handle(self, agent: Agent, switch, case: str) -> Report:
        gate = GovernedGate(self.approver, self.kill, self.limits)
        env = GovernedEnvironment(switch, gate, self.recorder, case, self.breaker)
        before = snapshot(agent)

        def settle(report: Report) -> None:
            if gate.governance_denials:
                why: Optional[str] = "a governance control denied an action, so the outcome did not test the diagnosis"
            else:
                why = next((r for r in (g(agent, report) for g in self.guards) if r), None)
            if why is None:
                return
            changed = state_fingerprint(agent) != before.fingerprint
            restore(agent, before)                      # restore unconditionally: cheap and safe
            if changed:
                self.rollbacks += 1
                self.recorder.write(Kind.GOVERNANCE, {"event": "learning_rolled_back", "learned": report.learned, "why": why})

        report = audited_handle(agent, env, settle)
        for observe in self.observers:
            observe(agent, report, case)
        self.recorder.case = ""                         # anything logged between cases belongs to no case
        return report
