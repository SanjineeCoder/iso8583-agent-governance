"""Working-memory vocabulary for the rule engine (agent side).

A Fact is a hashable observation or derivation. Validator Findings become Facts one-to-one (keeping
their `source`); the engine derives further Facts (SILENT, ECHO_OK, ECHO_FAILED, ...) from them by forward chaining.
`source` says which exchange a finding came from. Derived and context facts have source None, because
they summarise across facts; patterns on finding facts default to the ORIGINAL exchange (signatures.py),
so probe evidence can never be mistaken for the failed transaction itself."""
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .validator import Finding


class Derived(str, Enum):
    SILENT = "SILENT"                                    # the original transaction got no response
    STILL_WAITING = "STILL_WAITING"                      # silent, but the known wait is below the timeout threshold
    REQUEST_FAULT_PRESENT = "REQUEST_FAULT_PRESENT"      # the request itself is structurally wrong
    LOCATABLE_REQUEST_FAULT = "LOCATABLE_REQUEST_FAULT"      # we know which field to repair
    UNLOCATABLE_REQUEST_FAULT = "UNLOCATABLE_REQUEST_FAULT"  # misaligned/unreadable: diagnosable, not repairable
    APPROVED = "APPROVED"                                # response code 00 to the original transaction
    DECLINED = "DECLINED"                                # a known response code other than 00
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"        # approved although the request looks faulty
    GARBLED_RESPONSE = "GARBLED_RESPONSE"                # a response came back but is unreadable or malformed
    ECHO_OK = "ECHO_OK"                                  # an echo probe (0800) was answered with 00: the switch is reachable
    ECHO_FAILED = "ECHO_FAILED"                          # the echo probe got no response, an error, or an unreadable reply
    RETRY_APPROVED = "RETRY_APPROVED"                    # a resend of the transaction was approved
    RETRY_FAILED = "RETRY_FAILED"                        # a resend got no response or an error
    KB_GAP = "KB_GAP"                                    # something the knowledge base does not know (novelty signal)
    FLOW_ANOMALY = "FLOW_ANOMALY"                        # response does not belong to this request (novelty signal)


class Ctx(str, Enum):
    REQUEST_MTI = "REQUEST_MTI"                          # supplied by the caller, not observed in the findings


NOVELTY_KINDS = frozenset({Derived.KB_GAP.value, Derived.FLOW_ANOMALY.value, Derived.CONFLICTING_EVIDENCE.value})


def _s(x):
    return x.value if isinstance(x, Enum) else x


@dataclass(frozen=True)
class Fact:
    name: str
    side: Optional[str] = None
    field: Optional[int] = None
    value: Optional[str] = None
    source: Optional[str] = None

    @property
    def sort_key(self):
        return (self.name, self.side or "", -1 if self.field is None else self.field, self.value or "", self.source or "")

    @classmethod
    def of(cls, name, side=None, field=None, value=None, source=None) -> "Fact":
        return cls(_s(name), _s(side), field, value, _s(source))

    @classmethod
    def from_finding(cls, f: Finding) -> "Fact":
        return cls(f.kind.value, f.side.value, f.field, f.value, f.source.value)

    def __str__(self):
        bits = [self.side, self.name] if self.side else [self.name]
        if self.source and self.source != "original":
            bits.insert(0, f"[{self.source}]")
        if self.field is not None:
            bits.append(f"field={self.field}")
        if self.value is not None:
            bits.append(f"value={self.value}")
        return " ".join(bits)


@dataclass(frozen=True)
class Pattern:
    """Matches facts by name and, optionally, side / field / value / source (None = any)."""
    name: str
    side: Optional[str] = None
    field: Optional[int] = None
    value: Optional[str] = None
    source: Optional[str] = None

    def matches(self, fact: Fact) -> bool:
        return (fact.name == self.name
                and (self.side is None or fact.side == self.side)
                and (self.field is None or fact.field == self.field)
                and (self.value is None or fact.value == self.value)
                and (self.source is None or fact.source == self.source))

    @classmethod
    def of(cls, name, side=None, field=None, value=None, source=None) -> "Pattern":
        return cls(_s(name), _s(side), field, value, _s(source))
