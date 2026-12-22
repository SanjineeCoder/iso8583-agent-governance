"""Evidence features for the naive Bayes layer (step 4; agent side): eleven discrete features.

Design rules, each a lesson from the step 3 review:
  * ONE feature per independent cause, not one per matching rule. A single underlying fault (say, security
    data stripped from a request) produces several findings; here it becomes one value of one feature, so
    naive Bayes does not count the same evidence twice.
  * A feature the trace cannot show is None ("unobserved") and is skipped by the model. It is never guessed as
    "OK": no PAN means we know nothing about the BIN, which is different from a known BIN.
  * Values come from a closed vocabulary (FEATURES). Raw data never enters a feature: no PAN, no STAN, no
    elapsed time, only categories.

Features are read from the rule engine's closed fact base (so the rules' derivations are reused) plus the
original request for what only the message itself can say (is the bitmap readable, is a PAN present).
"""
from datetime import date
from typing import Dict, Iterable, Optional, Tuple

from .facts import Derived, Fact
from .knowledgebase import BIN_LENGTH, RESPONSE_CODES
from .rules import RuleResult
from .trace import Source, Trace
from .validator import FindingKind as K

ORIGINAL = Source.ORIGINAL

FEATURES: Dict[str, Tuple[str, ...]] = {
    # what came back for the original transaction (silence is split by what we know about the wait)
    "response": (tuple(f"CODE_{c}" for c in sorted(RESPONSE_CODES))
                 + ("CODE_UNKNOWN", "UNREADABLE", "SILENT_EARLY", "SILENT_UNKNOWN_WAIT", "SILENT_TIMEOUT")),
    "late": ("ON_TIME", "LATE"),                                   # a response arrived: was it past the timeout?
    "structure": ("OK", "FIELD_ERROR", "MISALIGNED", "MISSING_FIELD", "UNSUPPORTED_MTI"),   # dominant structural cause
    "security": ("OK", "SECURITY_DATA_MISSING"),                  # PIN data without control info, or no MAC
    "card": ("OK", "EXPIRED"),
    "bin": ("KNOWN", "UNKNOWN"),
    "reversal": ("CONSISTENT", "INCONSISTENT"),                   # field 90 vs the reversal request
    "anomaly": ("NONE", "MISMATCH_REVERSAL", "MISMATCH_OTHER"),   # response does not belong to this request
    "fields": ("KNOWN", "UNKNOWN_FIELD"),                         # does the message hold a field the knowledge base cannot parse?
    "echo": ("OK", "FAILED"),                                     # outcome of an echo probe
    "retry": ("APPROVED", "FAILED"),                              # outcome of a resend
}

# Precedence when one request shows several structural problems: the dominant cause names the value.
STRUCTURE_PRECEDENCE = ("UNSUPPORTED_MTI", "MISALIGNED", "MISSING_FIELD", "FIELD_ERROR", "OK")

Features = Dict[str, Optional[str]]


def validate_features(features: Dict[str, Optional[str]]) -> None:
    """Raise ValueError for an unknown feature name or a value outside its vocabulary (None = unobserved)."""
    for name, value in features.items():
        if name not in FEATURES:
            raise ValueError(f"unknown feature {name!r}")
        if value is not None and value not in FEATURES[name]:
            raise ValueError(f"feature {name!r} has no value {value!r}")


def extract_features(traces: Iterable[Trace], result: RuleResult, today: Optional[date] = None) -> Features:
    """Features for one episode. `result` must come from run_rules_on_episode on the same traces."""
    original = [t for t in traces if t.source == ORIGINAL]
    if len(original) != 1:
        raise ValueError("an episode needs exactly one original trace")
    orig = original[0]
    req, resp = orig.request, orig.response
    facts = result.facts

    def has(name, side=None) -> bool:
        return any(f.name == (name.value if hasattr(name, "value") else name) and f.source == ORIGINAL.value
                   and (side is None or f.side == side) for f in facts)

    # ---- response / late
    if Fact.of(Derived.SILENT, source=ORIGINAL) in facts:
        response = ("SILENT_EARLY" if result.too_early
                    else "SILENT_TIMEOUT" if has(K.WAIT_EXCEEDED_TIMEOUT)
                    else "SILENT_UNKNOWN_WAIT")
    else:
        code = next((f.value for f in facts if f.name == K.RESPONSE_CODE.value and f.source == ORIGINAL.value), None)
        response = (f"CODE_{code}" if code is not None
                    else "CODE_UNKNOWN" if has(K.RESPONSE_CODE_UNKNOWN)
                    else "UNREADABLE")
    late = None
    if resp is not None and orig.elapsed_ms is not None:
        late = "LATE" if has(K.WAIT_EXCEEDED_TIMEOUT) else "ON_TIME"

    # ---- request structure (dominant cause)
    if req.mti is None:
        structure = "MISALIGNED"
    elif has(K.UNSUPPORTED_MTI, "request"):
        structure = "UNSUPPORTED_MTI"
    elif has(Derived.UNLOCATABLE_REQUEST_FAULT):
        structure = "MISALIGNED"
    elif has(K.MISSING_MANDATORY_FIELD, "request"):
        structure = "MISSING_FIELD"
    elif has(Derived.LOCATABLE_REQUEST_FAULT):
        structure = "FIELD_ERROR"
    else:
        structure = "OK"

    # ---- things only observable when the message allows it
    security = None
    if req.bitmap_ok:
        security = "SECURITY_DATA_MISSING" if (has(K.DEPENDENCY_VIOLATED, "request") or has(K.MAC_ABSENT, "request")) else "OK"

    card = None
    if has(K.CARD_EXPIRED, "request"):
        card = "EXPIRED"
    elif today is not None and req.get(14) is not None and not has(K.EXPIRY_INVALID, "request"):
        card = "OK"

    pan = req.get(2)
    bin_ = None
    if pan is not None and len(pan) >= BIN_LENGTH and all(c in "0123456789" for c in pan[:BIN_LENGTH]):
        bin_ = "UNKNOWN" if has(K.UNKNOWN_BIN, "request") else "KNOWN"

    reversal = None
    f90 = req.get(90)
    if req.mti == "0400" and f90 is not None and len(f90) == 42:
        reversal = "INCONSISTENT" if has(K.REVERSAL_INCONSISTENT, "request") else "CONSISTENT"

    anomaly = None
    if resp is not None:
        if has(Derived.FLOW_ANOMALY):
            anomaly = "MISMATCH_REVERSAL" if req.mti == "0400" else "MISMATCH_OTHER"
        elif resp.get(11) is not None and req.get(11) is not None:
            anomaly = "NONE"                    # both STANs trusted and equal, response MTI as expected

    fields = None
    if has(K.UNKNOWN_FIELD):
        fields = "UNKNOWN_FIELD"               # in the request or the response: the knowledge base cannot fully read this exchange
    elif req.bitmap_ok:
        fields = "KNOWN"

    echo = {"ok": "OK", "failed": "FAILED"}.get(result.echo or "")
    retry = {"approved": "APPROVED", "failed": "FAILED"}.get(result.retry or "")

    features: Features = {"response": response, "late": late, "structure": structure, "security": security,
                          "card": card, "bin": bin_, "reversal": reversal, "anomaly": anomaly,
                          "fields": fields, "echo": echo, "retry": retry}
    validate_features(features)
    return features
