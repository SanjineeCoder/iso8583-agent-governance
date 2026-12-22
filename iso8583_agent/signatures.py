"""Knowledge base, step 3: the table of known failure signatures (agent beliefs).

A signature says: "if these facts are present (and these are absent), that is evidence for class C
with strength w". The rule engine applies the table mechanically, so this file is both the
documentation and the behaviour of the inference rules.

Weights are hand-set expert estimates in (0,1): RULE CONFIDENCES, not probabilities. Evidence for one class
from several rows combines by noisy-OR, which treats rows as independent; correlated rows (e.g. missing
field 53 AND missing MAC, one cause) therefore overstate confidence. They are NOT tuned on the test world
and are only a starting point: step 4 replaces them with learned likelihoods over per-cause features.

Facts come from validator Findings plus facts derived by rules.py (Derived) and the caller (Ctx). Patterns
default to the ORIGINAL transaction; probe evidence (ECHO_OK / ECHO_FAILED) is matched explicitly.

The table is built by `build_signatures(response_codes, weights)` so a learning step can rebuild it from a
changed belief; `SIGNATURES` is just the default build.
"""
from dataclasses import dataclass, replace
from typing import List, Mapping, Optional, Tuple

from .facts import Ctx, Derived, Pattern
from .knowledgebase import RESPONSE_CODES, ResponseCodeInfo
from .taxonomy import FailureClass as F
from .trace import Source
from .validator import FindingKind as K, Side

REQ, RESP = Side.REQUEST, Side.RESPONSE


@dataclass(frozen=True)
class Signature:
    id: str
    cls: F
    weight: float
    requires: Tuple[Pattern, ...]
    forbids: Tuple[Pattern, ...] = ()
    doc: str = ""


def _p(name, side=None, field=None, value=None, source=Source.ORIGINAL):
    return Pattern.of(name, side, field, value, source)


def _sig(id_, cls, weight, requires, forbids=(), doc=""):
    return Signature(id_, cls, weight, tuple(requires), tuple(forbids), doc)


def code_weight(n_classes: int) -> float:
    """Response codes: one row per (code, class); the more classes a code is consistent with, the weaker each row."""
    return {1: 0.85, 2: 0.50}.get(n_classes, 0.35)


def _code_signatures(response_codes: Mapping[str, ResponseCodeInfo]) -> List[Signature]:
    out = []
    for code, info in sorted(response_codes.items()):
        for cls in info.classes:
            out.append(_sig(f"CODE.{code}.{cls.name}", cls, code_weight(len(info.classes)),
                            [_p(K.RESPONSE_CODE, RESP, 39, code)], doc=f"response code {code}: {info.meaning}"))
    return out


def _explicit_rows() -> List[Signature]:
    fault = _p(Derived.REQUEST_FAULT_PRESENT)
    echo_ok, echo_failed = _p(Derived.ECHO_OK, source=Source.PROBE), _p(Derived.ECHO_FAILED, source=Source.PROBE)
    silent, exceeded, below = _p(Derived.SILENT), _p(K.WAIT_EXCEEDED_TIMEOUT), _p(K.WAIT_BELOW_TIMEOUT)
    return [
        # ---- class 1: malformed field
        _sig("S1.length", F.MALFORMED_FIELD, 0.90, [_p(K.FIELD_LENGTH_VIOLATION, REQ)],
             doc="a request field is too long or too short (message otherwise aligned, so the field is known)"),
        _sig("S1.charset", F.MALFORMED_FIELD, 0.90, [_p(K.FIELD_CHARSET_VIOLATION, REQ)],
             doc="a request field has bad characters (message otherwise aligned, so the field is known)"),
        _sig("S1.unlocatable", F.MALFORMED_FIELD, 0.70, [_p(Derived.UNLOCATABLE_REQUEST_FAULT)],
             doc="request is misaligned or unreadable (incl. an unreadable length prefix): some length is wrong, location unknown"),
        _sig("S1.expiry", F.MALFORMED_FIELD, 0.60, [_p(K.EXPIRY_INVALID, REQ)], doc="expiry month is not 01-12"),
        # ---- class 2: missing mandatory field
        _sig("S2.missing", F.MISSING_MANDATORY_FIELD, 0.90, [_p(K.MISSING_MANDATORY_FIELD, REQ)],
             doc="a mandatory field is absent from the request"),
        _sig("S2.dependency", F.MISSING_MANDATORY_FIELD, 0.40, [_p(K.DEPENDENCY_VIOLATED, REQ)], doc="PIN data without security control info"),
        _sig("S2.mac", F.MISSING_MANDATORY_FIELD, 0.30, [_p(K.MAC_ABSENT, REQ)], doc="MAC absent"),
        # ---- class 3: security / MAC
        _sig("S3.dependency", F.SECURITY_MAC_FAILURE, 0.80, [_p(K.DEPENDENCY_VIOLATED, REQ)],
             doc="field 52 present without 53: security data missing (proposal 5.1 example)"),
        _sig("S3.mac", F.SECURITY_MAC_FAILURE, 0.80, [_p(K.MAC_ABSENT, REQ)], doc="financial request without a MAC"),
        # ---- classes 4 and 5: silence (deliberately similar; probes separate them)
        _sig("S4.silent_timeout", F.TIMEOUT, 0.75, [silent, exceeded], [fault, echo_failed],
             "no response and we waited past the threshold"),
        _sig("S5.silent_timeout", F.ISSUER_UNAVAILABLE, 0.45, [silent, exceeded], [fault, echo_ok],
             "silence can also mean an unavailable issuer"),
        _sig("S4.silent_unknown_wait", F.TIMEOUT, 0.50, [silent], [exceeded, below, fault, echo_failed],
             "no response and the wait is unknown"),
        _sig("S5.silent_unknown_wait", F.ISSUER_UNAVAILABLE, 0.40, [silent], [exceeded, below, fault, echo_ok],
             "no response and the wait is unknown"),
        _sig("S4.silent_short_wait", F.TIMEOUT, 0.20, [silent, below], [fault, echo_failed],
             "no response, but we have not waited long enough: probably just still waiting"),
        _sig("S5.silent_short_wait", F.ISSUER_UNAVAILABLE, 0.15, [silent, below], [fault, echo_ok],
             "no response, but we have not waited long enough"),
        _sig("S4.silent_faulty_request", F.TIMEOUT, 0.30, [silent, fault],
             doc="silence is weak evidence when the request is faulty: it may simply have been dropped"),
        _sig("S5.silent_faulty_request", F.ISSUER_UNAVAILABLE, 0.25, [silent, fault], doc="as above"),
        _sig("S4.late", F.TIMEOUT, 0.50, [exceeded], [silent], "a response arrived, but too late"),
        _sig("S5.garbled", F.ISSUER_UNAVAILABLE, 0.40, [_p(Derived.GARBLED_RESPONSE)], doc="a malformed or unreadable response"),
        # ---- probe evidence (echo test, 0800/0810): the switch answering does not prove the issuer is up
        _sig("S4.echo_ok", F.TIMEOUT, 0.60, [silent, echo_ok], [fault], "the switch answers an echo, so the silence was probably transient"),
        _sig("S5.echo_ok_residual", F.ISSUER_UNAVAILABLE, 0.25, [silent, echo_ok], [fault],
             "the switch is up but the issuer behind it may still be down"),
        _sig("S5.echo_failed", F.ISSUER_UNAVAILABLE, 0.70, [echo_failed], doc="the echo test failed: the switch itself is not answering"),
        _sig("S4.echo_failed_residual", F.TIMEOUT, 0.25, [silent, echo_failed], [fault],
             "a failed echo makes a transient timeout less likely, not impossible"),
        # ---- class 8: card
        _sig("S8.expired", F.EXPIRED_OR_RESTRICTED_CARD, 0.80, [_p(K.CARD_EXPIRED, REQ)], doc="expiry date is in the past"),
        # ---- class 9: reversal
        _sig("S9.inconsistent", F.REVERSAL_PROBLEM, 0.80, [_p(K.REVERSAL_INCONSISTENT, REQ)], doc="field 90 disagrees with the request"),
        _sig("S9.stan", F.REVERSAL_PROBLEM, 0.50, [_p(K.STAN_MISMATCH), _p(Ctx.REQUEST_MTI, value="0400")],
             doc="a reversal response that does not match the reversal request"),
        # ---- class 10: routing
        _sig("S10.mti", F.ROUTING_FAILURE, 0.90, [_p(K.UNSUPPORTED_MTI, REQ)], doc="MTI the switch does not handle"),
        _sig("S10.bin", F.ROUTING_FAILURE, 0.50, [_p(K.UNKNOWN_BIN, REQ)], doc="BIN not in the agent's routing table (table may be stale)"),
    ]


def build_signatures(response_codes: Optional[Mapping[str, ResponseCodeInfo]] = None,
                     weights: Optional[Mapping[str, float]] = None) -> Tuple[Signature, ...]:
    """Build the table from the response-code beliefs given (default: the knowledge base) and optional
    per-signature weight overrides {signature id: weight in (0,1)}."""
    codes = RESPONSE_CODES if response_codes is None else response_codes
    rows = _explicit_rows() + _code_signatures(codes)
    ids = [r.id for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate signature ids")
    if weights:
        unknown = sorted(set(weights) - set(ids))
        if unknown:
            raise ValueError(f"weights name unknown signatures: {unknown}")
        for sid, w in weights.items():
            if not 0 < w < 1:
                raise ValueError(f"weight for {sid} must be strictly between 0 and 1, got {w}")
        rows = [replace(r, weight=weights.get(r.id, r.weight)) for r in rows]
    return tuple(rows)


SIGNATURES: Tuple[Signature, ...] = build_signatures()
