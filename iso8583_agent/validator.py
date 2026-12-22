"""Perception module: validator. Turns a Trace into structured Findings.

A Finding is a *fact observed in the trace* (e.g. "field 4 missing from the request"), not a
diagnosis. Turning findings into failure-class hypotheses is the job of the rule engine (step 3)
and the Bayesian reasoner (step 4).

Trust rules (see parser.py):
  * presence checks use `msg.bits` and run ONLY if `msg.bitmap_ok`; with an unreadable bitmap we
    know nothing about presence, so no presence finding is emitted (just BITMAP_UNREADABLE);
  * value checks use `msg.get()` / `trusted_fields`, which are empty when misalignment is suspected.

Side matters for interpretation: a request-side finding is something the agent sent wrong and may be
able to repair; a response-side finding is about what came back and is never repairable by the agent.
"""
from dataclasses import dataclass, replace
from datetime import date
from enum import Enum
from typing import List, Optional

from .knowledgebase import (
    BIN_LENGTH, EXPECTED_FLOWS, EXPIRY_YEAR_BASE, FIELD_DEPENDENCIES, FIELD90_ORIGINAL_ACQUIRER,
    FIELD90_ORIGINAL_MTI, KNOWN_BIN_PREFIXES, MAC_FIELDS, MAC_REQUIRED_MTIS, RESPONSE_CODES,
    RESPONSE_MTIS, REVERSIBLE_ORIGINAL_MTIS, SUPPORTED_MTIS, TIMEOUT_THRESHOLD_MS,
    expected_response_mti, mandatory_fields,
)
from .parser import ErrorCode, ParsedMessage
from .protocol import charset_ok
from .trace import Source, Trace


class Side(str, Enum):
    REQUEST = "request"
    RESPONSE = "response"
    TRACE = "trace"


class FindingKind(str, Enum):
    # structure
    MTI_UNREADABLE = "MTI_UNREADABLE"
    BITMAP_UNREADABLE = "BITMAP_UNREADABLE"            # presence of fields is then unknown
    MESSAGE_TRUNCATED = "MESSAGE_TRUNCATED"            # data ran out: a length is wrong somewhere, or the message was cut
    MESSAGE_TRAILING_DATA = "MESSAGE_TRAILING_DATA"    # bytes left over: a length is wrong somewhere
    MESSAGE_LENGTH_INCONSISTENT = "MESSAGE_LENGTH_INCONSISTENT"   # an LLVAR/LLLVAR prefix is unreadable: cause and place unknown
    UNKNOWN_FIELD = "UNKNOWN_FIELD"                    # bitmap flags a field the knowledge base lacks
    FIELD_LENGTH_VIOLATION = "FIELD_LENGTH_VIOLATION"  # locatable (aligned message only): value over max or under min
    FIELD_CHARSET_VIOLATION = "FIELD_CHARSET_VIOLATION"
    # content / semantics
    MISSING_MANDATORY_FIELD = "MISSING_MANDATORY_FIELD"
    DEPENDENCY_VIOLATED = "DEPENDENCY_VIOLATED"        # e.g. field 52 without 53
    MAC_ABSENT = "MAC_ABSENT"
    REVERSAL_INCONSISTENT = "REVERSAL_INCONSISTENT"    # field 90 disagrees with the request
    UNSUPPORTED_MTI = "UNSUPPORTED_MTI"
    UNKNOWN_BIN = "UNKNOWN_BIN"                        # PAN prefix not in the agent's routing table (value = 6-digit BIN only)
    EXPIRY_INVALID = "EXPIRY_INVALID"                  # field 14 month not 01-12
    CARD_EXPIRED = "CARD_EXPIRED"                      # field 14 earlier than the reference date
    # flow
    NO_RESPONSE = "NO_RESPONSE"
    WAIT_EXCEEDED_TIMEOUT = "WAIT_EXCEEDED_TIMEOUT"
    WAIT_BELOW_TIMEOUT = "WAIT_BELOW_TIMEOUT"          # no response yet, and we have NOT waited long enough to call it a timeout
    RESPONSE_MTI_MISMATCH = "RESPONSE_MTI_MISMATCH"
    STAN_MISMATCH = "STAN_MISMATCH"
    RESPONSE_CODE = "RESPONSE_CODE"                    # known code (value = code, detail = meaning)
    RESPONSE_CODE_UNKNOWN = "RESPONSE_CODE_UNKNOWN"
    RESPONSE_CODE_UNREADABLE = "RESPONSE_CODE_UNREADABLE"   # field 39 present but untrusted (misaligned)


MISALIGNMENT_KINDS = frozenset({FindingKind.MESSAGE_TRUNCATED, FindingKind.MESSAGE_TRAILING_DATA,
                                FindingKind.MESSAGE_LENGTH_INCONSISTENT})


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    side: Side
    field: Optional[int] = None
    value: Optional[str] = None
    detail: str = ""
    source: Source = Source.ORIGINAL     # which exchange this evidence comes from (stamped by validate())

    def __str__(self):
        bits = ([f"[{self.source.value}]"] if self.source != Source.ORIGINAL else []) + [self.side.value, self.kind.value]
        if self.field is not None:
            bits.append(f"field={self.field}")
        if self.value is not None:
            bits.append(f"value={self.value}")
        return " ".join(bits) + (f"  ({self.detail})" if self.detail else "")


def kinds(findings) -> List[FindingKind]:
    return [f.kind for f in findings]


# ------------------------------------------------------------------ structure
_ERR_TO_KIND = {
    ErrorCode.BAD_MTI: FindingKind.MTI_UNREADABLE,
    ErrorCode.BAD_BITMAP: FindingKind.BITMAP_UNREADABLE,
    ErrorCode.UNKNOWN_FIELD: FindingKind.UNKNOWN_FIELD,
    ErrorCode.BAD_LENGTH_PREFIX: FindingKind.MESSAGE_LENGTH_INCONSISTENT,
    ErrorCode.LENGTH_EXCEEDS_MAX: FindingKind.FIELD_LENGTH_VIOLATION,
    ErrorCode.LENGTH_BELOW_MIN: FindingKind.FIELD_LENGTH_VIOLATION,
    ErrorCode.BAD_CHARSET: FindingKind.FIELD_CHARSET_VIOLATION,
    ErrorCode.TRUNCATED: FindingKind.MESSAGE_TRUNCATED,
    ErrorCode.TRAILING_DATA: FindingKind.MESSAGE_TRAILING_DATA,
}


# Per-field errors are only trustworthy while the byte stream is aligned.
_FIELD_LEVEL_CODES = frozenset({ErrorCode.BAD_CHARSET, ErrorCode.LENGTH_BELOW_MIN, ErrorCode.LENGTH_EXCEEDS_MAX})


def _structure(msg: ParsedMessage, side: Side) -> List[Finding]:
    out = []
    for e in msg.errors:
        if msg.misaligned and e.code in _FIELD_LEVEL_CODES:
            continue        # a symptom of the shift, not a location: reporting it would send a repair to the wrong field
        kind = _ERR_TO_KIND[e.code]
        # For misalignment the parser's field number is where we *noticed*, not where it went wrong.
        field = None if kind in MISALIGNMENT_KINDS else e.field
        out.append(Finding(kind, side, field, detail=e.message))
    return out


def _mandatory(msg: ParsedMessage, side: Side) -> List[Finding]:
    if not msg.bitmap_ok or msg.mti is None:
        return []
    return [Finding(FindingKind.MISSING_MANDATORY_FIELD, side, n, detail=f"MTI {msg.mti} requires field {n}")
            for n in sorted(mandatory_fields(msg.mti) - set(msg.bits))]


# ------------------------------------------------------------------ request semantics
def _request_semantics(req: ParsedMessage, today: Optional[date]) -> List[Finding]:
    if not req.bitmap_ok:
        return []
    out = []
    present = set(req.bits)

    for a, b in FIELD_DEPENDENCIES:
        if a in present and b not in present:
            out.append(Finding(FindingKind.DEPENDENCY_VIOLATED, Side.REQUEST, a, str(b),
                               f"field {a} present without field {b}"))

    if req.mti in MAC_REQUIRED_MTIS and not any(f in present for f in MAC_FIELDS):
        out.append(Finding(FindingKind.MAC_ABSENT, Side.REQUEST, detail=f"MTI {req.mti} needs a MAC (field 64 or 128)"))

    out += _card_checks(req, today)
    if req.mti == "0400":
        out += _reversal_consistency(req)
    return out


def _card_checks(req: ParsedMessage, today: Optional[date]) -> List[Finding]:
    out = []
    pan = req.get(2)
    if pan is not None and len(pan) >= BIN_LENGTH and charset_ok(pan[:BIN_LENGTH], "n"):
        bin_ = pan[:BIN_LENGTH]            # report only the BIN, never the full PAN
        if bin_ not in KNOWN_BIN_PREFIXES:
            out.append(Finding(FindingKind.UNKNOWN_BIN, Side.REQUEST, 2, bin_, "BIN not in the routing table"))

    exp = req.get(14)
    if exp is not None and len(exp) == 4 and charset_ok(exp, "n"):
        yy, mm = int(exp[:2]), int(exp[2:])
        if not 1 <= mm <= 12:
            out.append(Finding(FindingKind.EXPIRY_INVALID, Side.REQUEST, 14, exp, "month is not 01-12"))
        elif today is not None and (EXPIRY_YEAR_BASE + yy, mm) < (today.year, today.month):
            out.append(Finding(FindingKind.CARD_EXPIRED, Side.REQUEST, 14, exp,
                               f"expired before {today.year}-{today.month:02d}"))
    return out


def _reversal_consistency(req: ParsedMessage) -> List[Finding]:
    f90 = req.get(90)
    if f90 is None or len(f90) != 42:       # missing (reported elsewhere) or untrusted
        return []
    out = []
    orig_mti = f90[FIELD90_ORIGINAL_MTI]
    if orig_mti not in REVERSIBLE_ORIGINAL_MTIS:
        out.append(Finding(FindingKind.REVERSAL_INCONSISTENT, Side.REQUEST, 90, orig_mti,
                           "original MTI in field 90 is not a reversible request"))
    f32 = req.get(32)
    if f32 is not None and f90[FIELD90_ORIGINAL_ACQUIRER].lstrip("0") != f32.lstrip("0"):
        out.append(Finding(FindingKind.REVERSAL_INCONSISTENT, Side.REQUEST, 90, f90[FIELD90_ORIGINAL_ACQUIRER],
                           "original acquirer in field 90 differs from field 32"))
    return out


# ------------------------------------------------------------------ response side
def _response_side(trace: Trace, timeout_ms: int) -> List[Finding]:
    out = []
    if trace.elapsed_ms is not None and trace.elapsed_ms >= timeout_ms:
        out.append(Finding(FindingKind.WAIT_EXCEEDED_TIMEOUT, Side.TRACE, value=str(trace.elapsed_ms),
                           detail=f"waited {trace.elapsed_ms} ms (threshold {timeout_ms})"))

    resp = trace.response
    if resp is None:
        out.insert(0, Finding(FindingKind.NO_RESPONSE, Side.TRACE))
        if trace.elapsed_ms is not None and trace.elapsed_ms < timeout_ms:
            out.append(Finding(FindingKind.WAIT_BELOW_TIMEOUT, Side.TRACE, value=str(trace.elapsed_ms),
                               detail=f"waited only {trace.elapsed_ms} ms (threshold {timeout_ms}): not a timeout yet"))
        return out

    out += _structure(resp, Side.RESPONSE)
    if resp.mti is None:
        return out

    expected = expected_response_mti(trace.request.mti) if trace.request.mti else None
    if expected is not None and resp.mti != expected:
        out.append(Finding(FindingKind.RESPONSE_MTI_MISMATCH, Side.RESPONSE, value=resp.mti,
                           detail=f"expected {expected} for request {trace.request.mti}"))
    if resp.mti in RESPONSE_MTIS:
        out += _mandatory(resp, Side.RESPONSE)

    if trace.stan_matches() is False:
        out.append(Finding(FindingKind.STAN_MISMATCH, Side.TRACE,
                           value=resp.get(11), detail=f"request STAN {trace.request.get(11)}"))

    if 39 in resp.bits:
        code = resp.get(39)
        if code is None:
            out.append(Finding(FindingKind.RESPONSE_CODE_UNREADABLE, Side.RESPONSE, 39,
                               detail="field 39 flagged but message is misaligned"))
        elif code in RESPONSE_CODES:
            out.append(Finding(FindingKind.RESPONSE_CODE, Side.RESPONSE, 39, code, RESPONSE_CODES[code].meaning))
        else:
            out.append(Finding(FindingKind.RESPONSE_CODE_UNKNOWN, Side.RESPONSE, 39, code, "code not in knowledge base"))
    return out


# ------------------------------------------------------------------ entry point
def validate(trace: Trace, timeout_ms: int = TIMEOUT_THRESHOLD_MS, today: Optional[date] = None) -> List[Finding]:
    """All findings for a trace, in a deterministic order: request, then response/flow.

    `today` is the reference date for the expiry check; if None the expiry-past check is skipped
    (the environment supplies the date, which keeps validation deterministic)."""
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
        raise ValueError("timeout_ms must be a positive int")
    req = trace.request
    findings = _structure(req, Side.REQUEST)

    if req.mti is not None:
        if req.mti not in EXPECTED_FLOWS:
            why = "response MTI used as a request" if req.mti in SUPPORTED_MTIS else "MTI not supported"
            findings.append(Finding(FindingKind.UNSUPPORTED_MTI, Side.REQUEST, value=req.mti, detail=why))
        else:
            findings += _mandatory(req, Side.REQUEST)
            findings += _request_semantics(req, today)

    findings += _response_side(trace, timeout_ms)
    return [replace(f, source=trace.source) for f in findings]
