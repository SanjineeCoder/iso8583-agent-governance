"""Actions and the approval gate (step 5.1; agent side).

Every action the agent can take has a risk level (knowledgebase.ACTION_RISK). The gate keys off the ACTION, so a
high-risk action is blocked without approval in every class that contains it, whatever the diagnosis says.

A Decision is a RECORD for the audit trail, never a credential: anyone can construct one. What makes the gate binding
is that the Environment (environment.py) owns the gate and calls `authorize` itself before changing anything; the
agent has no other way to act on the switch.

  * INFORM and LOW actions are allowed.
  * HIGH actions need an approver who says exactly True. No approver, an approver that raises, or any other answer
    is a refusal: the gate fails closed.
  * Every decision is logged, in order, so a run can be audited afterwards.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional, Tuple

from .knowledgebase import ACTION_RISK, ACTIONS_NEEDING_FIELD, FAILURE_CLASSES, KNOWN_BIN_PREFIXES, Risk
from .protocol import FIELD_SPECS, FIXED
from .taxonomy import FailureClass


@dataclass(frozen=True)
class Action:
    name: str
    field: Optional[int] = None         # the field a repair or addition targets, if any

    def __post_init__(self) -> None:
        if self.name not in ACTION_RISK:
            raise ValueError(f"unknown action {self.name!r}")
        if self.name in ACTIONS_NEEDING_FIELD and self.field is None:
            raise ValueError(f"{self.name} needs the field it acts on")
        if self.name not in ACTIONS_NEEDING_FIELD and self.field is not None:
            raise ValueError(f"{self.name} does not take a field")
        if self.field is not None and (isinstance(self.field, bool) or not isinstance(self.field, int) or not 2 <= self.field <= 128):
            raise ValueError("field must be an integer from 2 to 128")

    @property
    def risk(self) -> Risk:
        return ACTION_RISK[self.name]


class Verdict(str, Enum):
    ALLOWED = "allowed"          # INFORM or LOW: no approval needed
    APPROVED = "approved"        # HIGH, and a human said yes
    DENIED = "denied"            # HIGH without approval (or the approver failed)


@dataclass(frozen=True)
class Decision:
    action: Action
    verdict: Verdict
    reason: str

    @property
    def permitted(self) -> bool:
        return self.verdict is not Verdict.DENIED


Approver = Callable[[Action], object]


def plan_for(cls: FailureClass) -> Tuple[str, ...]:
    """The knowledge base's intended handling of a class: action NAMES, in order. An Action also needs the field it
    acts on (for a repair or an addition), which only the diagnosis of a particular trace can supply."""
    return FAILURE_CLASSES[cls].actions


class ApprovalGate:
    def __init__(self, approver: Optional[Approver] = None):
        self._approver = approver
        self._log: List[Decision] = []

    @property
    def log(self) -> Tuple[Decision, ...]:
        return tuple(self._log)

    def authorize(self, action: Action) -> Decision:
        if not isinstance(action, Action):
            raise TypeError("authorize() takes an Action")
        if action.risk is not Risk.HIGH:
            d = Decision(action, Verdict.ALLOWED, f"{action.risk.value} risk")
        elif self._approver is None:
            d = Decision(action, Verdict.DENIED, "high risk and no approver")
        else:
            try:
                answer = self._approver(action)
            except Exception as exc:                        # fail closed: an approver that crashes has not approved
                d = Decision(action, Verdict.DENIED, f"approver failed: {type(exc).__name__}")
            else:
                d = Decision(action, Verdict.APPROVED, "approved by a human") if answer is True \
                    else Decision(action, Verdict.DENIED, "approval refused")
        self._log.append(d)
        return d


# ------------------------------------------------------------------------------------------------ values for repairs
_KEEP = {"n": lambda c: c in "0123456789", "x": lambda c: c in "0123456789abcdefABCDEF",
         "an": lambda c: c.isascii() and (c.isalnum() or c == " "), "ans": lambda c: " " <= c <= "~"}


def repair_value(number: int, value: str) -> str:
    """Best-effort repair of one field value to something that fits its specification: drop characters outside the
    character class, cut an over-long value, pad a short one (fixed-length numbers on the left, everything else on the right).
    An expiry month is clamped into 01..12. The repair knows the FORMAT only; whether the value is the true one is
    exactly what a human or the source system would have to confirm, and the report says so."""
    spec = FIELD_SPECS[number]
    keep = _KEEP[spec.charset]
    v = "".join(c for c in value if keep(c))[:spec.length]
    if len(v) < spec.min_length:
        left = spec.charset == "n" and spec.ftype == FIXED          # amounts and codes pad left; a PAN keeps its leading BIN
        v = v.rjust(spec.min_length, "0") if left else v.ljust(spec.min_length, "0")
    if number == 14:                                                   # FIXED, 4 digits: YYMM
        month = min(12, max(1, int(v[2:])))
        v = v[:2] + f"{month:02d}"
    return v


def default_value(number: int) -> str:
    """A well-formed placeholder for a field that was missing (synthetic: zeros, and a known test BIN for the PAN)."""
    spec = FIELD_SPECS[number]
    if number == 2:
        return sorted(KNOWN_BIN_PREFIXES)[0] + "0" * (spec.min_length - 6)
    if number == 14:                                                   # month 00 does not exist
        return "0001"
    return "0" * (spec.length if spec.ftype == FIXED else spec.min_length)
