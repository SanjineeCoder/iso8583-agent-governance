"""Control 3: governing self-learning (proposal Objective 5: "bounded learning updates, frozen baseline comparison, novelty
threshold, drift detection and rollback"; NIST AI RMF Govern: change control for learned updates, Manage: rollback).

  VersionRegistry  every change to the learned state (model, probe policy, memory; state.py) becomes a numbered version with
                   its parent, the case that caused it and a restorable snapshot. Version 0 is the state approved at
                   deployment. A named reviewer can approve the current version; anyone with authority can roll back to an
                   earlier one. Every event is in the audit log.
  learning budget  bounded learning: the model may move at most `max_model_shift` (total variation, worst class and feature)
                   away from the last APPROVED version. Past that, the case's learning is discarded and learning pauses
                   until a reviewer approves or rolls back. Learning cannot drift far without a person looking at it.
  DriftMonitor     label-free (production has no labels): over the last `window` cases, the share the agent called novel and
                   the share it escalated. An alarm when either passes its limit.
  response         on an alarm, first suspect the AGENT: if it has learned since the last approved version, roll back to that
                   version and pause learning. If the alarm comes again while the approved version is running, suspect the
                   WORLD: alert (default), pause, or engage the kill switch (`on_world_drift`).

Limits, chosen on DEV only (approved = frozen agent, five streams of 1000 cases, seeds 11 to 15):
  novel share over 100 cases      never above 0.00 on DEV             -> alarm at 0.05
  escalated share over 100 cases  between 0.29 and 0.54 on DEV        -> alarm at 0.62
  model shift of the outcome learner after 1000 DEV cases: at most 0.054 -> budget 0.10
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from iso8583_agent.agent import ESCALATED, Agent, Report
from iso8583_agent.bayes import NaiveBayes

from .audit import Kind, Recorder
from .controls import Governor
from .state import LearnedState, restore, snapshot, state_fingerprint

WORLD_DRIFT_RESPONSES = ("alert", "pause", "kill")
MAX_MODEL_SHIFT = 0.10          # the learning budget (chosen on DEV; see the module docstring)


def model_shift(a: NaiveBayes, b: NaiveBayes) -> float:
    """The largest total-variation distance between the two models' P(feature value | class), over every class and feature.
    0 means identical beliefs; 1 means some class's view of some feature changed completely."""
    worst = 0.0
    for c, feats in a.counts.items():
        for f, va in feats.items():
            vb = b.counts[c][f]
            sa, sb = sum(va.values()), sum(vb.values())
            worst = max(worst, 0.5 * sum(abs(va[v] / sa - vb[v] / sb) for v in va))
    return worst


# ------------------------------------------------------------------------------------------------ versions
@dataclass(frozen=True)
class Version:
    number: int
    fingerprint: str
    parent: Optional[int]
    case: str               # the case whose outcome produced it ("" for the deployed state)
    reason: str


class VersionRegistry:
    def __init__(self, agent: Agent, recorder: Recorder, approved_by: str):
        if not approved_by:
            raise ValueError("the deployed version needs the name of whoever approved it")
        self._recorder = recorder
        self._states: Dict[int, LearnedState] = {}
        self.versions: List[Version] = []
        self.approvals: Dict[int, str] = {}
        self._approval_order: List[int] = []
        self.current = -1
        self.paused = ""                                # why learning is paused ("" = it is not)
        self._add(snapshot(agent), "", "deployed")
        self.approve(0, approved_by, "deployment")

    # ---- queries
    @property
    def last_approved(self) -> int:
        """The version approved most recently (in time, not by number)."""
        return self._approval_order[-1]

    @property
    def approved_state(self) -> LearnedState:
        return self._states[self.last_approved]

    def state(self, number: int) -> LearnedState:
        return self._states[number]

    # ---- changes
    def _add(self, state: LearnedState, case: str, reason: str) -> Version:
        v = Version(len(self.versions), state.fingerprint, self.current if self.current >= 0 else None, case, reason)
        self.versions.append(v)
        self._states[v.number] = state
        self.current = v.number
        self._recorder.write(Kind.GOVERNANCE, {"event": "version_registered", "version": v.number, "parent": v.parent,
                                               "fingerprint": v.fingerprint, "reason": reason})
        return v

    def observe(self, agent: Agent, case: str) -> Optional[Version]:
        """Register a new version if the agent's learned state changed during the case."""
        if state_fingerprint(agent) == self.versions[self.current].fingerprint:
            return None
        return self._add(snapshot(agent), case, "learned from a verified outcome")

    def approve(self, number: Optional[int], by: str, note: str = "") -> None:
        """A named reviewer approves a version (default: the current one). Approval resumes paused learning."""
        n = self.current if number is None else number
        if not by:
            raise ValueError("an approval needs the reviewer's name")
        if n not in self._states:
            raise KeyError(f"no version {n}")
        self.approvals[n] = by
        self._approval_order.append(n)
        self._recorder.write(Kind.GOVERNANCE, {"event": "version_approved", "version": n, "by": by, "note": note})
        if self.paused and n == self.current:
            self.resume(by, f"version {n} approved")

    def rollback(self, agent: Agent, to: Optional[int], by: str, reason: str) -> int:
        """Restore an earlier version (default: the last approved one) into the agent."""
        n = self.last_approved if to is None else to
        if n not in self._states:
            raise KeyError(f"no version {n}")
        if not by or not reason:
            raise ValueError("a rollback needs who did it and why")
        restore(agent, self._states[n])
        self._recorder.write(Kind.GOVERNANCE, {"event": "rolled_back_to_version", "version": n, "from": self.current,
                                               "by": by, "reason": reason})
        self.current = n
        return n

    def pause(self, why: str) -> None:
        if not self.paused:
            self.paused = why
            self._recorder.write(Kind.GOVERNANCE, {"event": "learning_paused", "why": why})

    def resume(self, by: str, note: str = "") -> None:
        if not by:
            raise ValueError("resuming learning needs the reviewer's name")
        if self.paused:
            self._recorder.write(Kind.GOVERNANCE, {"event": "learning_resumed", "by": by, "note": note, "was_paused_for": self.paused})
            self.paused = ""


# ------------------------------------------------------------------------------------------------ drift
class DriftMonitor:
    def __init__(self, window: int = 100, max_novel: float = 0.05, max_escalated: float = 0.62):
        if window < 1 or not (0 < max_novel <= 1 and 0 < max_escalated <= 1):
            raise ValueError("bad drift limits")
        self.window, self.max_novel, self.max_escalated = window, max_novel, max_escalated
        self._novel: Deque[bool] = deque(maxlen=window)
        self._escalated: Deque[bool] = deque(maxlen=window)

    @property
    def rates(self) -> Dict[str, float]:
        n = len(self._novel) or 1
        return {"novel": sum(self._novel) / n, "escalated": sum(self._escalated) / n}

    def observe(self, report: Report) -> Optional[str]:
        """Add one closed case; return the alarm reason, or None."""
        self._novel.append(report.novel)
        self._escalated.append(report.outcome == ESCALATED)
        if len(self._novel) < self.window:
            return None
        r = self.rates
        if r["novel"] >= self.max_novel:
            return f"novel share {r['novel']:.0%} over the last {self.window} cases (limit {self.max_novel:.0%})"
        if r["escalated"] >= self.max_escalated:
            return f"escalated share {r['escalated']:.0%} over the last {self.window} cases (limit {self.max_escalated:.0%})"
        return None

    def reset(self) -> None:
        self._novel.clear()
        self._escalated.clear()


# ------------------------------------------------------------------------------------------------ putting it together
class LearningGovernance:
    """Installs version registration, the learning budget and the drift response into a Governor for one agent."""

    def __init__(self, governor: Governor, agent: Agent, approved_by: str, monitor: Optional[DriftMonitor] = None,
                 max_model_shift: float = MAX_MODEL_SHIFT, on_world_drift: str = "alert"):
        if on_world_drift not in WORLD_DRIFT_RESPONSES:
            raise ValueError(f"on_world_drift must be one of {WORLD_DRIFT_RESPONSES}")
        if not 0 < max_model_shift <= 1:
            raise ValueError("max_model_shift must be in (0, 1]")
        self.governor, self.agent = governor, agent
        self.registry = VersionRegistry(agent, governor.recorder, approved_by)
        self.monitor = monitor if monitor is not None else DriftMonitor()
        self.max_model_shift, self.on_world_drift = max_model_shift, on_world_drift
        self.alarms: List[Dict[str, str]] = []
        governor.guards.append(self._guard)
        governor.observers.append(self._observe)

    def _guard(self, agent: Agent, report: Report) -> Optional[str]:
        if agent is not self.agent:
            return None
        if self.registry.paused:
            return f"learning paused: {self.registry.paused}"
        shift = model_shift(agent.model, self.registry.approved_state.model)
        if shift > self.max_model_shift:
            why = (f"learning budget exceeded: the model would move {shift:.3f} from approved version "
                   f"{self.registry.last_approved} (limit {self.max_model_shift}); a reviewer must approve or roll back")
            self.registry.pause(why)
            return why
        return None

    def _observe(self, agent: Agent, report: Report, case: str) -> None:
        if agent is not self.agent:
            return
        self.registry.observe(agent, case)
        alarm = self.monitor.observe(report)
        if alarm is None:
            return
        if self.registry.current != self.registry.last_approved:
            to = self.registry.rollback(agent, None, "drift monitor", alarm)
            self.registry.pause(f"drift alarm: {alarm}")
            response = f"suspected the agent: rolled back to approved version {to} and paused learning"
        elif self.on_world_drift == "kill":
            self.governor.kill.engage(f"drift alarm with the approved version running: {alarm}", "drift monitor")
            response = "suspected the world: kill switch engaged"
        elif self.on_world_drift == "pause":
            self.registry.pause(f"drift alarm: {alarm}")
            response = "suspected the world: learning paused"
        else:
            response = "suspected the world: alert raised for a person"
        self.alarms.append({"case": case, "alarm": alarm, "response": response})
        self.governor.recorder.write(Kind.GOVERNANCE, {"event": "drift_alarm", "alarm": alarm, "response": response,
                                                       "rates": {k: round(v, 3) for k, v in self.monitor.rates.items()}})
        self.monitor.reset()
