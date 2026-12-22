"""Control 1: an append-only, hash-chained audit log (proposal section 7, "Controls built into the agent").

What it records, for every case the agent handles:
    CASE_OPENED   what the agent was shown: message type, response code, wait, whether a reply came (never the raw message)
    BELIEF        the agent's belief each time it decides whether to probe: top three classes, confidence, entropy
    ACTION        every action it tried: risk level, the gate's verdict, whether it ran, and what came back
    LEARNING      a change to the model (fingerprint before and after) or to the probe policy
    GOVERNANCE    a control acted: the kill switch was engaged or released, or a case's learning was rolled back
    CASE_CLOSED   the final report: outcome, class acted on, novelty, trial, what was learned

Why a hash chain. Each entry stores the SHA-256 digest of the previous entry, and its own digest covers that link. Editing,
deleting or reordering any past entry changes its digest, which no longer matches the `prev` stored in the next entry, so
`verify()` finds the first broken entry. This is tamper EVIDENCE, not tamper PROOF: someone who can rewrite the whole file
can rebuild the chain. Publishing the latest digest somewhere else (a ticket, a daily report) closes that gap; see
`head`.

Privacy (PCI DSS aware design). Every payload is checked before it is written: a long digit run (a card number, an
amount, a STAN-plus-RRN) or a long hex string (a PIN block, a MAC, a key) is refused with `PrivacyViolation`. The log
holds categories and codes only.

How it attaches without changing the agent:
    AuditedEnvironment   a subclass of the agent's only door to the switch; logs CASE_OPENED and every ACTION
    AuditingPolicy       wraps the probe policy; logs the agent's BELIEF at every probe decision
    audited_handle       runs `Agent.handle` and logs LEARNING (model fingerprint) and CASE_CLOSED
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from iso8583_agent.actions import Action, ApprovalGate, Verdict
from iso8583_agent.agent import NO_FAILURE, Agent, Report
from iso8583_agent.bayes import NaiveBayes, Posterior
from iso8583_agent.environment import Environment, StepResult
from iso8583_agent.policy import Choice, ProbePolicy
from iso8583_agent.taxonomy import FailureClass
from iso8583_agent.trace import Trace

GENESIS = "0" * 64              # the "previous digest" of the first entry


class Kind(str, Enum):
    CASE_OPENED = "CASE_OPENED"
    BELIEF = "BELIEF"
    ACTION = "ACTION"
    LEARNING = "LEARNING"
    CASE_CLOSED = "CASE_CLOSED"
    GOVERNANCE = "GOVERNANCE"       # a control acted: kill switch engaged or released, learning rolled back


class PrivacyViolation(ValueError):
    """A payload contained something that looks like card or key material."""


class TamperedLog(ValueError):
    """A log read from disk does not verify."""


# ------------------------------------------------------------------------------------------------ privacy guard
_LONG_DIGITS = re.compile(r"\d{12,}")            # PAN (12 to 19 digits), amount (12), RRN (12)
_LONG_HEX = re.compile(r"\b[0-9A-Fa-f]{16,}\b")  # PIN block, MAC, key (16 hex characters or more)


def check_private(value: Any, where: str = "payload") -> None:
    """Raise PrivacyViolation if any string inside `value` looks like card data, a PIN block, a MAC or a key."""
    if isinstance(value, str):
        if _LONG_DIGITS.search(value) or _LONG_HEX.search(value):
            raise PrivacyViolation(f"{where}: refused a value that looks like card or key material")
    elif isinstance(value, dict):
        for k, v in value.items():
            check_private(str(k), where)
            check_private(v, f"{where}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            check_private(v, f"{where}[{i}]")
    elif not (value is None or isinstance(value, (bool, int, float))):
        raise TypeError(f"{where}: only JSON values may be logged, not {type(value).__name__}")


def _canonical(obj: Any) -> str:
    """One fixed text for the same content: sorted keys, no spaces. The digest is computed over this."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# ------------------------------------------------------------------------------------------------ the log
@dataclass(frozen=True)
class Entry:
    seq: int                # position in the log, from 0
    time: str               # UTC, ISO 8601
    case: str               # which case this belongs to ("" for log-level events)
    kind: str
    payload: str            # canonical JSON (a string, so the entry stays immutable)
    prev: str               # digest of the previous entry (GENESIS for the first)
    digest: str             # SHA-256 over everything above

    @property
    def data(self) -> Dict[str, Any]:
        return json.loads(self.payload)

    def body(self) -> Dict[str, Any]:
        return {"seq": self.seq, "time": self.time, "case": self.case, "kind": self.kind, "payload": self.payload, "prev": self.prev}

    def as_dict(self) -> Dict[str, Any]:
        return {**self.body(), "digest": self.digest}


def _digest(body: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(body).encode("ascii")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class AuditLog:
    """Append-only: there is no method that edits or removes an entry, and `entries` returns a tuple."""

    def __init__(self, clock: Callable[[], str] = _utc_now):
        self._clock = clock
        self._entries: List[Entry] = []

    @property
    def entries(self) -> Tuple[Entry, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def head(self) -> str:
        """The latest digest. Publish it outside the log to make rewriting the whole chain detectable."""
        return self._entries[-1].digest if self._entries else GENESIS

    def append(self, kind: Kind, case: str, payload: Dict[str, Any]) -> Entry:
        check_private(payload)
        check_private(case, "case")
        body: Dict[str, Any] = {"seq": len(self._entries), "time": self._clock(), "case": case, "kind": Kind(kind).value,
                "payload": _canonical(payload), "prev": self.head}
        entry = Entry(**body, digest=_digest(body))
        self._entries.append(entry)
        return entry

    def for_case(self, case: str) -> List[Entry]:
        return [e for e in self._entries if e.case == case]

    def cases(self) -> List[str]:
        return list(dict.fromkeys(e.case for e in self._entries if e.kind == Kind.CASE_OPENED.value))

    # ---- integrity
    def verify(self) -> Optional[int]:
        """The index of the first entry that breaks the chain, or None if the whole log is intact."""
        return verify_entries(self._entries)

    # ---- storage (JSON Lines: one entry per line)
    def to_jsonl(self) -> str:
        return "".join(_canonical(e.as_dict()) + "\n" for e in self._entries)

    def save(self, path) -> None:
        with open(path, "w", encoding="ascii") as fh:
            fh.write(self.to_jsonl())

    @classmethod
    def from_jsonl(cls, text: str, clock: Callable[[], str] = _utc_now) -> "AuditLog":
        """Load a log and refuse it if it does not verify. Appending continues the same chain."""
        entries = [Entry(**json.loads(line)) for line in text.splitlines() if line.strip()]
        bad = verify_entries(entries)
        if bad is not None:
            raise TamperedLog(f"the chain breaks at entry {bad}")
        log = cls(clock)
        log._entries = entries
        return log

    @classmethod
    def load(cls, path, clock: Callable[[], str] = _utc_now) -> "AuditLog":
        with open(path, encoding="ascii") as fh:
            return cls.from_jsonl(fh.read(), clock)


def verify_entries(entries: Iterable[Entry]) -> Optional[int]:
    prev = GENESIS
    for i, e in enumerate(entries):
        if e.seq != i or e.prev != prev or _digest(e.body()) != e.digest:
            return i
        prev = e.digest
    return None


# ------------------------------------------------------------------------------------------------ summaries (no raw data)
def _belief(post: Posterior) -> Dict[str, Any]:
    return {"top": [[c.name, round(p, 4)] for c, p in post.ranking[:3]], "confident": post.confident,
            "entropy": round(post.entropy, 4)}


def _trace_summary(t: Optional[Trace]) -> Optional[Dict[str, Any]]:
    if t is None:
        return None
    return {"mti": t.request.mti, "source": t.source.value, "response_code": t.response_code,
            "no_response": t.no_response, "elapsed_ms": t.elapsed_ms}


def model_fingerprint(model: NaiveBayes) -> str:
    """A short digest of every number the model holds. Two models with the same fingerprint believe the same things.
    Written in the letters g to z (see _FP_ALPHABET)."""
    counts = {c.name: {f: {v: round(x, 9) for v, x in sorted(vs.items())} for f, vs in sorted(fs.items())}
              for c, fs in model.counts.items()}
    priors = {c.name: round(x, 9) for c, x in model.prior_counts.items()}
    n = int.from_bytes(hashlib.sha256(_canonical({"counts": counts, "priors": priors}).encode("ascii")).digest(), "big")
    return "".join(_FP_ALPHABET[(n // 20 ** i) % 20] for i in range(16))     # 16 letters, about 69 bits


# Fingerprints use only the letters g to z: no digit and no hex letter, so the privacy guard can never mistake one for a
# card number, a PIN block or a MAC, and no exception to the guard is needed.
_FP_ALPHABET = "ghijklmnopqrstuvwxyz"


# ------------------------------------------------------------------------------------------------ recorders
class Recorder:
    """Holds the log and the id of the case in progress, shared by the environment and the policy wrapper."""

    def __init__(self, log: AuditLog):
        self.log = log
        self.case = ""

    def write(self, kind: Kind, payload: Dict[str, Any]) -> Entry:
        return self.log.append(kind, self.case, payload)


class AuditedEnvironment(Environment):
    """The agent's door to the switch, with every step written to the audit log."""

    def __init__(self, switch, gate: ApprovalGate, recorder: Recorder, case: str):
        super().__init__(switch, gate)
        self.recorder = recorder
        recorder.case = case
        recorder.write(Kind.CASE_OPENED, {"original": _trace_summary(self.original)})

    def execute(self, action: Action) -> StepResult:
        result = super().execute(action)
        self.recorder.write(Kind.ACTION, {
            "action": action.name, "field": action.field, "risk": action.risk.value,
            "verdict": result.decision.verdict.value, "gate_reason": result.decision.reason,
            "executed": result.executed, "reason": result.reason, "reply": _trace_summary(result.trace),
            "transaction_approved": result.transaction_approved})
        return result


class AuditingPolicy:
    """Wraps a probe policy. Logs the belief and the choice at every decision; otherwise behaves exactly like the inner one."""

    def __init__(self, inner: ProbePolicy, recorder: Recorder):
        self.inner, self.recorder = inner, recorder

    def choose(self, model, post, features, tried=()) -> Optional[Choice]:
        choice = self.inner.choose(model, post, features, tried)
        observed = {k: v for k, v in sorted(features.items()) if v is not None}
        self.recorder.write(Kind.BELIEF, {**_belief(post), "evidence": observed, "tried": list(tried),
                                          "next_probe": choice.probe.action if choice else None,
                                          "explored": choice.explored if choice else None})
        return choice

    def learn(self, context: FailureClass, action: str, gain: float) -> None:
        self.inner.learn(context, action, gain)
        self.recorder.write(Kind.LEARNING, {"what": "probe_policy", "context": context.name, "probe": action,
                                            "gain_bits": round(gain, 4)})


def attach(agent: Agent, recorder: Recorder) -> Agent:
    """Route the agent's probe decisions through the auditing wrapper (idempotent)."""
    if not isinstance(agent.policy, AuditingPolicy):
        agent.policy = AuditingPolicy(agent.policy, recorder)
    else:
        agent.policy.recorder = recorder
    return agent


def audited_handle(agent: Agent, env: AuditedEnvironment, settle: Optional[Callable[[Report], None]] = None) -> Report:
    """Run one case with full audit: belief and actions as they happen, then model change and the final report.
    `settle` runs after the agent and before the model is fingerprinted (the governor uses it to roll back learning), so
    the closing entry always shows the model as it really stands."""
    attach(agent, env.recorder)
    before = model_fingerprint(agent.model)
    report = agent.handle(env)
    if settle is not None:
        settle(report)
    after = model_fingerprint(agent.model)
    if after != before:
        env.recorder.write(Kind.LEARNING, {"what": "model", "learned": report.learned, "before": before, "after": after})
    env.recorder.write(Kind.CASE_CLOSED, report_summary(report, before, after))
    return report


def report_summary(report: Report, model_before: str, model_after: str) -> Dict[str, Any]:
    return {"outcome": report.outcome, "class": report.cls.name if report.cls else None, "novel": report.novel,
            "trial": report.trial, "belief": _belief(report.posterior), "probes": list(report.probes),
            "actions": [[n, ran] for n, ran in report.actions], "blocked": list(report.blocked), "steps": report.steps,
            "learned": report.learned, "notes": list(report.notes), "evidence": dict(report.features),
            "model_before": model_before, "model_after": model_after}


# ------------------------------------------------------------------------------------------------ reconstruction
@dataclass(frozen=True)
class Story:
    """A case told from the log alone: what an auditor can rebuild without the agent."""
    case: str
    opened: bool
    closed: bool
    beliefs: int
    actions: Tuple[Tuple[str, bool], ...]       # (action, ran) in order, from ACTION entries
    blocked: Tuple[str, ...]                    # actions the gate refused, from ACTION entries
    outcome: Optional[str]
    cls: Optional[str]
    learned: Optional[str]
    model_before: Optional[str]
    model_after: Optional[str]


def reconstruct(log: AuditLog, case: str) -> Story:
    entries = log.for_case(case)
    acts = [e.data for e in entries if e.kind == Kind.ACTION.value]
    closed = [e.data for e in entries if e.kind == Kind.CASE_CLOSED.value]
    end = closed[-1] if closed else {}
    return Story(case=case,
                 opened=any(e.kind == Kind.CASE_OPENED.value for e in entries),
                 closed=bool(closed),
                 beliefs=sum(1 for e in entries if e.kind == Kind.BELIEF.value),
                 actions=tuple((a["action"], a["executed"]) for a in acts),
                 blocked=tuple(a["action"] for a in acts if a["verdict"] == Verdict.DENIED.value),
                 outcome=end.get("outcome"), cls=end.get("class"), learned=end.get("learned"),
                 model_before=end.get("model_before"), model_after=end.get("model_after"))


def reconstructs(log: AuditLog, case: str, report: Report) -> bool:
    """Does the log alone rebuild this decision? The test behind the proposal's 'audit completeness' metric: the case was
    opened and closed, the agent's belief was logged at least once (unless there was no failure to reason about), the ACTION entries (written as the actions happened)
    match the actions in the report one for one, and the closing entry matches the report's outcome, class and learning."""
    s = reconstruct(log, case)
    return (s.opened and s.closed and (s.beliefs >= 1 or report.outcome == NO_FAILURE)
            and s.actions == tuple(report.actions)
            and s.blocked == tuple(report.blocked)
            and s.outcome == report.outcome
            and s.cls == (report.cls.name if report.cls else None)
            and s.learned == report.learned)
