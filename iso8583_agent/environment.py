"""The agent's only way to act on the switch (step 5.2; AGENT side).

`Environment.execute(action)` is the single door. It asks the approval gate FIRST, and touches the switch only when the
decision permits it, so a high-risk action without a human's approval cannot reach the switch by any path. (A
`Decision` is just a record; the guarantee comes from this class owning the gate and being the only caller of the
switch.)

The switch itself is world side and arrives as anything with `original`, `send(raw)` and `admin(name)`; this module
never imports it (tests/test_world.py), so what the world does stays unknown to the agent except through replies.

Every exchange comes back as a `Trace` tagged with its `Source`, ready for the rules:
  ECHO_TEST    an 0800 (field 70 = 301)             Source.PROBE  diagnostic
  KEY_EXCHANGE an 0800 (field 70 = 101)             Source.PROBE  NOT diagnostic: the rules would read its 00 as an echo
  RETRY        the original bytes sent again        Source.RETRY  diagnostic
  RESEND       the working copy, after repairs      Source.RETRY  diagnostic
  REPAIR_FIELD / ADD_FIELD                          edit the working copy only; nothing is sent
  ESCALATE                                          hands the case to a human; nothing is sent
  PROPOSE_REVERSAL_FIX / FLAG_CONFIGURATION         high risk: reach the switch only after the gate approves
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol

from .actions import Action, ApprovalGate, Decision, default_value, repair_value
from .parser import build
from .trace import Source, Trace

ECHO_CODE, KEY_EXCHANGE_CODE = "301", "101"


class Replied(Protocol):
    @property
    def raw(self) -> Optional[str]: ...

    @property
    def elapsed_ms(self) -> int: ...


class SwitchLike(Protocol):
    original: Trace

    def send(self, raw: str) -> Replied: ...

    def admin(self, name: str) -> None: ...


@dataclass(frozen=True)
class StepResult:
    action: Action
    decision: Decision
    executed: bool
    reason: str
    trace: Optional[Trace] = None       # the exchange, if one took place
    diagnostic: bool = False            # may this exchange enter the diagnosis episode?

    @property
    def transaction_approved(self) -> bool:
        """A corrective resend that the switch approved (response code 00 to a RETRY exchange)."""
        return self.trace is not None and self.trace.source is Source.RETRY and self.trace.response_code == "00"


class Environment:
    def __init__(self, switch: SwitchLike, gate: ApprovalGate):
        if not isinstance(gate, ApprovalGate):
            raise TypeError("the environment needs an ApprovalGate")
        self._switch, self._gate = switch, gate
        self.original: Trace = switch.original
        req = self.original.request
        # The working copy is only as trustworthy as the original parse. A local fault (bad charset, a value too short or
        # too long with a consistent prefix) leaves every other field readable, so it can be edited. Anything that shifts
        # the bytes (misaligned, unreadable bitmap, fields flagged but not decoded) cannot: no field can be located.
        self._mti: Optional[str] = req.mti
        editable = req.bitmap_ok and not req.misaligned and not req.unparsed and req.mti is not None
        self._working: Optional[Dict[int, str]] = dict(req.fields) if editable else None
        self._stan = 900000
        self.history: List[StepResult] = []
        self.escalated = False

    # ------------------------------------------------------------------------------------------ queries
    @property
    def steps(self) -> int:
        """Probes and actions that actually did something (blocked and impossible ones are not steps)."""
        return sum(1 for r in self.history if r.executed)

    @property
    def can_edit(self) -> bool:
        return self._working is not None

    @property
    def gate_log(self):
        return self._gate.log

    # ------------------------------------------------------------------------------------------ the door
    def execute(self, action: Action) -> StepResult:
        decision = self._gate.authorize(action)
        if not decision.permitted:
            return self._record(StepResult(action, decision, False, decision.reason))
        handler = getattr(self, "_do_" + action.name.lower())
        return self._record(handler(action, decision))

    def _record(self, result: StepResult) -> StepResult:
        self.history.append(result)
        return result

    # ------------------------------------------------------------------------------------------ actions
    def _exchange(self, raw: str, source: Source) -> Trace:
        reply = self._switch.send(raw)
        return Trace.from_raw(raw, reply.raw, reply.elapsed_ms, source)

    def _management(self, code: str) -> str:
        self._stan += 1
        return build("0800", {7: "1125143000", 11: str(self._stan), 70: code})

    def _do_echo_test(self, action: Action, d: Decision) -> StepResult:
        return StepResult(action, d, True, "echo test sent", self._exchange(self._management(ECHO_CODE), Source.PROBE), True)

    def _do_key_exchange(self, action: Action, d: Decision) -> StepResult:
        return StepResult(action, d, True, "key exchange sent", self._exchange(self._management(KEY_EXCHANGE_CODE), Source.PROBE), False)

    def _do_retry(self, action: Action, d: Decision) -> StepResult:
        return StepResult(action, d, True, "original sent again", self._exchange(self.original.request.raw, Source.RETRY), True)

    def _do_resend(self, action: Action, d: Decision) -> StepResult:
        if self._working is None or self._mti is None:
            return StepResult(action, d, True, "nothing to edit: original sent again", self._exchange(self.original.request.raw, Source.RETRY), True)
        raw = build(self._mti, self._working, strict=False)
        return StepResult(action, d, True, "working copy sent", self._exchange(raw, Source.RETRY), True)

    def _do_repair_field(self, action: Action, d: Decision) -> StepResult:
        n = action.field
        assert n is not None
        if self._working is None:
            return StepResult(action, d, False, "the request cannot be decoded, so no field can be located and repaired")
        if n not in self._working:
            return StepResult(action, d, False, f"field {n} is not in the message (use ADD_FIELD)")
        new = repair_value(n, self._working[n])
        changed = new != self._working[n]
        self._working[n] = new
        return StepResult(action, d, True, f"field {n} repaired" if changed else f"field {n} already fits its specification")

    def _do_add_field(self, action: Action, d: Decision) -> StepResult:
        n = action.field
        assert n is not None
        if self._working is None:
            return StepResult(action, d, False, "the request cannot be decoded, so a field cannot be added")
        if n in self._working:
            return StepResult(action, d, False, f"field {n} is already present")
        self._working[n] = default_value(n)
        return StepResult(action, d, True, f"field {n} added")

    def _do_escalate(self, action: Action, d: Decision) -> StepResult:
        self.escalated = True
        return StepResult(action, d, True, "escalated to a human")

    def _do_propose_reversal_fix(self, action: Action, d: Decision) -> StepResult:
        self._switch.admin(action.name)
        return StepResult(action, d, True, "reversal fix applied after approval")

    def _do_flag_configuration(self, action: Action, d: Decision) -> StepResult:
        self._switch.admin(action.name)
        return StepResult(action, d, True, "configuration change applied after approval")
