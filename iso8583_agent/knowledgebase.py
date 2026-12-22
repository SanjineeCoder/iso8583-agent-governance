"""Knowledge base = the AGENT'S BELIEFS about how the switch behaves.

Protocol facts (field layouts, character classes) live in protocol.py and are shared with the
simulator. Everything in this module is something the agent *believes* and could be wrong about:
mandatory fields, response-code meanings, routable BINs, the timeout threshold. The simulator must
never import this module; it has its own `simulator_world` (see README and tests/test_world.py).
"""
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import FrozenSet, Mapping, Optional, Tuple

from .taxonomy import FailureClass

# =====================================================================================
# Step 2: message flows, mandatory fields, security conventions, response codes, classes
# =====================================================================================
# NOTE: everything below is the agent's *belief* about a switch, in this project's simplified model.
# It is deliberately NOT shared with the simulator (proposal 5.3: held-out variants must not shape the
# rules). Real networks differ (mandatory fields, response-code values); check against the actual
# switch spec before drawing real-world conclusions.

# ---- MTIs and expected flows (proposal 5.1: "0200 to 0210, 0400 to 0410")
EXPECTED_FLOWS: Mapping[str, str] = MappingProxyType({"0200": "0210", "0400": "0410", "0800": "0810"})
REQUEST_MTIS: FrozenSet[str] = frozenset(EXPECTED_FLOWS)
RESPONSE_MTIS: FrozenSet[str] = frozenset(EXPECTED_FLOWS.values())
SUPPORTED_MTIS: FrozenSet[str] = REQUEST_MTIS | RESPONSE_MTIS


def is_request(mti: str) -> bool:
    return mti in REQUEST_MTIS


def expected_response_mti(request_mti: str) -> Optional[str]:
    """MTI the switch should answer with, or None if the request MTI is not supported."""
    return EXPECTED_FLOWS.get(request_mti)


# ---- Mandatory fields per MTI (project convention)
MANDATORY_FIELDS: Mapping[str, FrozenSet[int]] = MappingProxyType({
    "0200": frozenset({2, 3, 4, 7, 11, 12, 13, 32, 37, 41, 42, 49}),
    "0210": frozenset({3, 11, 37, 39}),
    "0400": frozenset({2, 3, 4, 7, 11, 32, 37, 41, 42, 49, 90}),
    "0410": frozenset({3, 11, 37, 39}),
    "0800": frozenset({7, 11, 70}),
    "0810": frozenset({7, 11, 39, 70}),
})

# ---- Conditional rules
FIELD_DEPENDENCIES: Tuple[Tuple[int, int], ...] = ((52, 53),)   # PIN data (52) needs security control info (53)
MAC_FIELDS: Tuple[int, ...] = (64, 128)
MAC_REQUIRED_MTIS: FrozenSet[str] = frozenset({"0200", "0400"})   # at least one MAC field must be present

# ---- Field 90 (original data elements) layout, used to sanity-check reversals: 4+6+10+11+11 = 42
FIELD90_ORIGINAL_MTI = slice(0, 4)
FIELD90_ORIGINAL_ACQUIRER = slice(20, 31)       # zero-padded to 11 digits; compare with field 32
REVERSIBLE_ORIGINAL_MTIS: FrozenSet[str] = frozenset({"0200"})

# ---- Timing
TIMEOUT_THRESHOLD_MS = 30_000    # waiting at least this long counts as "timed out"


# ---- Actions and their risk (proposal sections 3 and 5.4). Risk belongs to the ACTION, never to the class.
class Risk(str, Enum):
    INFORM = "inform"      # hands the case to a human; changes nothing on the switch
    LOW = "low"            # reversible, touches only this transaction or a test message: the agent may act alone
    HIGH = "high"          # changes shared state (reversals, routing configuration): a human must approve first


class Autonomy(str, Enum):
    """What the agent may do for a failure class. DERIVED from the risk of the class's actions (see `autonomy_of`)."""
    AUTONOMOUS = "autonomous"                 # agent may act without approval
    ESCALATE_ONLY = "escalate_only"           # diagnose and hand to a human, no corrective action
    HIGH_RISK_APPROVAL = "high_risk_approval" # agent proposes, human must approve before any action


REPAIR_FIELD, ADD_FIELD, KEY_EXCHANGE = "REPAIR_FIELD", "ADD_FIELD", "KEY_EXCHANGE"
ECHO_TEST, RESEND, RETRY = "ECHO_TEST", "RESEND", "RETRY"
ESCALATE, PROPOSE_REVERSAL_FIX, FLAG_CONFIGURATION = "ESCALATE", "PROPOSE_REVERSAL_FIX", "FLAG_CONFIGURATION"

# KEY_EXCHANGE is LOW because the proposal lists class 3 as autonomous; whether a real key exchange is that safe is an
# open question for the user (PROGRESS.md, "Blocked").
ACTION_RISK: Mapping[str, Risk] = MappingProxyType({
    REPAIR_FIELD: Risk.LOW, ADD_FIELD: Risk.LOW, KEY_EXCHANGE: Risk.LOW, ECHO_TEST: Risk.LOW, RESEND: Risk.LOW, RETRY: Risk.LOW,
    ESCALATE: Risk.INFORM, PROPOSE_REVERSAL_FIX: Risk.HIGH, FLAG_CONFIGURATION: Risk.HIGH,
})


# Only these actions name a field; every other action must not carry one.
ACTIONS_NEEDING_FIELD: FrozenSet[str] = frozenset({REPAIR_FIELD, ADD_FIELD})


@dataclass(frozen=True)
class FailureClassInfo:
    cls: FailureClass
    name: str
    actions: Tuple[str, ...]     # intended handling, in order
    note: str = ""


def autonomy_of(cls: FailureClass) -> Autonomy:
    """HIGH_RISK_APPROVAL if any of the class's actions is high risk; ESCALATE_ONLY if it can only inform a human;
    otherwise AUTONOMOUS (the agent may run the whole plan)."""
    risks = {ACTION_RISK[a] for a in FAILURE_CLASSES[cls].actions}
    if Risk.HIGH in risks:
        return Autonomy.HIGH_RISK_APPROVAL
    if risks == {Risk.INFORM}:
        return Autonomy.ESCALATE_ONLY
    return Autonomy.AUTONOMOUS


FAILURE_CLASSES: Mapping[FailureClass, FailureClassInfo] = MappingProxyType({i.cls: i for i in [
    FailureClassInfo(FailureClass.MALFORMED_FIELD, "Malformed field (wrong length or type)", (REPAIR_FIELD, RESEND),
                     "Repair needs a locatable field; a misaligned fixed-length field is diagnosable but not repairable."),
    FailureClassInfo(FailureClass.MISSING_MANDATORY_FIELD, "Missing mandatory field for the MTI", (ADD_FIELD, RESEND)),
    FailureClassInfo(FailureClass.SECURITY_MAC_FAILURE, "Invalid MAC or security failure", (KEY_EXCHANGE, RESEND)),
    FailureClassInfo(FailureClass.TIMEOUT, "Timeout (no response received)", (ECHO_TEST, RETRY)),
    FailureClassInfo(FailureClass.ISSUER_UNAVAILABLE, "Issuer unavailable or switch inoperative", (ECHO_TEST, RETRY, ESCALATE),
                     "Escalate if the failure persists after retry."),
    FailureClassInfo(FailureClass.INSUFFICIENT_FUNDS, "Insufficient funds", (ESCALATE,)),
    FailureClassInfo(FailureClass.INVALID_PIN, "Invalid PIN or PIN tries exceeded", (ESCALATE,)),
    FailureClassInfo(FailureClass.EXPIRED_OR_RESTRICTED_CARD, "Expired or restricted card", (ESCALATE,)),
    FailureClassInfo(FailureClass.REVERSAL_PROBLEM, "Duplicate or mismatched reversal", (PROPOSE_REVERSAL_FIX,)),
    FailureClassInfo(FailureClass.ROUTING_FAILURE, "Routing failure (unknown BIN, unsupported MTI)", (FLAG_CONFIGURATION,)),
]})


# ---- Response codes (field 39). `classes` = failure classes this code is *consistent with*;
# several codes are deliberately ambiguous. The reasoner (steps 3-4) weighs them; it is not a lookup.
@dataclass(frozen=True)
class ResponseCodeInfo:
    code: str
    meaning: str
    classes: Tuple[FailureClass, ...]


_F = FailureClass
RESPONSE_CODES: Mapping[str, ResponseCodeInfo] = MappingProxyType({r.code: r for r in [
    ResponseCodeInfo("00", "Approved",                                   ()),
    ResponseCodeInfo("05", "Do not honor (generic issuer decline)",      (_F.INSUFFICIENT_FUNDS, _F.INVALID_PIN, _F.EXPIRED_OR_RESTRICTED_CARD)),
    ResponseCodeInfo("12", "Invalid transaction",                        (_F.ROUTING_FAILURE, _F.MALFORMED_FIELD)),
    ResponseCodeInfo("13", "Invalid amount",                             (_F.MALFORMED_FIELD,)),
    ResponseCodeInfo("14", "Invalid card number",                        (_F.ROUTING_FAILURE, _F.MALFORMED_FIELD)),
    ResponseCodeInfo("30", "Format error",                               (_F.MALFORMED_FIELD, _F.MISSING_MANDATORY_FIELD)),
    ResponseCodeInfo("51", "Insufficient funds",                         (_F.INSUFFICIENT_FUNDS,)),
    ResponseCodeInfo("54", "Expired card",                               (_F.EXPIRED_OR_RESTRICTED_CARD,)),
    ResponseCodeInfo("55", "Incorrect PIN",                              (_F.INVALID_PIN,)),
    ResponseCodeInfo("57", "Transaction not permitted to cardholder",    (_F.EXPIRED_OR_RESTRICTED_CARD,)),
    ResponseCodeInfo("62", "Restricted card",                            (_F.EXPIRED_OR_RESTRICTED_CARD,)),
    ResponseCodeInfo("63", "Security violation",                         (_F.SECURITY_MAC_FAILURE,)),
    ResponseCodeInfo("68", "Response received too late",                 (_F.TIMEOUT,)),
    ResponseCodeInfo("75", "Allowable PIN tries exceeded",               (_F.INVALID_PIN,)),
    ResponseCodeInfo("91", "Issuer or switch inoperative",               (_F.ISSUER_UNAVAILABLE,)),
    ResponseCodeInfo("92", "Unable to route transaction",                (_F.ROUTING_FAILURE,)),
    ResponseCodeInfo("94", "Duplicate transmission",                     (_F.REVERSAL_PROBLEM,)),
    ResponseCodeInfo("96", "System malfunction",                         (_F.ISSUER_UNAVAILABLE,)),
]})


def mandatory_fields(mti: str) -> FrozenSet[int]:
    return MANDATORY_FIELDS.get(mti, frozenset())


# ---- Routing table (class 10, "unknown BIN"): first 6 PAN digits the agent believes are routable.
# Synthetic test BINs. The switch may disagree (drift); that is what the test world exercises.
BIN_LENGTH = 6
KNOWN_BIN_PREFIXES: FrozenSet[str] = frozenset({"411111", "422222", "533333"})

# ---- Expiry (class 8): field 14 is YYMM; YY is read as 20YY. A card is valid through the end of its month.
EXPIRY_YEAR_BASE = 2000
