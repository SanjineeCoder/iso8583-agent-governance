"""Simulator, step 5a: a labelled-case GENERATOR for a world (no environment dynamics yet: no probes, no actions).

WORLD SIDE. This module may use the world definition, the parser and Trace; it MUST NOT import the agent's beliefs or
reasoning (knowledgebase, validator, facts, signatures, rules, features, bayes, diagnosis, metrics). Enforced by
tests/test_world.py::SimulatorIndependence. The generator knows what it injected and labels each case from that
record, never from the agent's validator.

Each case injects exactly one fault of one failure class into a valid base message, builds the switch's reply from
the world's own response-code table, then applies NOISE. Noise may hide evidence (an optional request field, the
elapsed time) but never touches a mandatory, dependency or MAC field, never touches a field the fault itself uses, and
so never changes the label. Every case is checked at generation time (`check_case`); a violation raises GenerationError.
"""
import random
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, List, Optional, Tuple

from .parser import build, parse
from .simulator_world import WorldConfig
from .taxonomy import FailureClass as F
from .trace import Trace

TODAY = date(2026, 11, 25)          # reference date for expiry in generated cases
PROTECTED_FIELDS = frozenset({52, 53, 64, 128})        # PIN data, security control, MACs: noise never drops these
UNROUTED_BINS = ("500000", "600000", "700000")
UNKNOWN_CODES = ("Z9", "Q7", "7X", "K3")               # in no world's code table and in no agent's belief
REQUEST_FAULT_CLASSES = frozenset({F.MALFORMED_FIELD, F.MISSING_MANDATORY_FIELD, F.SECURITY_MAC_FAILURE, F.ROUTING_FAILURE})


class GenerationError(ValueError):
    """A generated case violates the world's rules (a bug in the generator, never in the agent)."""


@dataclass(frozen=True)
class Params:
    locatable_share: float = 0.5            # class 1: share of faults whose field can be located from the bytes
    p_noise: float = 0.20                   # chance that noise drops one optional request field
    p_hide_elapsed: float = 0.30            # chance that the elapsed time is unknown
    p_silent_request_fault: float = 0.15    # chance that a switch silently drops a faulty request instead of answering
    p_drop_each: Optional[float] = None     # robustness sweep: drop EACH droppable optional field independently with this
                                            # chance (overrides p_noise, which drops at most one field)


@dataclass(frozen=True)
class Injection:
    """What the generator actually did. The label is derived from this, not from any agent code."""
    variant: str
    mti: str
    response_code: Optional[str]
    silent: bool
    locatable: Optional[bool] = None
    dropped: Tuple[int, ...] = ()           # mandatory fields the fault removed
    corrupted: Tuple[int, ...] = ()         # fields whose value/length the fault damaged
    noise_dropped: Tuple[int, ...] = ()
    elapsed_hidden: bool = False
    unrouted_bin: Optional[str] = None
    novel: Optional[str] = None             # "code" | "field" for novelty injections


@dataclass(frozen=True)
class Case:
    label: Optional[F]                      # None = a novelty injection (no class in the knowledge base fits)
    traces: Tuple[Trace, ...]
    injection: Injection
    world: str
    today: date = TODAY


@dataclass
class _Draft:
    mti: str
    req: Dict[int, str]
    code: Optional[str]
    elapsed: Optional[int]
    variant: str
    prefix: Dict[int, str] = field(default_factory=dict)
    wire_fault: bool = False                # the request bytes are deliberately invalid (build non-strict)
    locatable: Optional[bool] = None
    dropped: Tuple[int, ...] = ()
    corrupted: Tuple[int, ...] = ()
    unrouted_bin: Optional[str] = None


# ------------------------------------------------------------------------------------------------ base messages
def _digits(rng, n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def _hex(rng, n):
    return "".join(rng.choice("0123456789ABCDEF") for _ in range(n))


def _alnum(rng, n):
    return "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(n))


def base_request(world: WorldConfig, rng: random.Random) -> Dict[int, str]:
    f = {2: rng.choice(sorted(world.routed_bin_prefixes)) + _digits(rng, 10), 3: "000000", 4: _digits(rng, 12),
         7: "1125143000", 11: _digits(rng, 6), 12: "143000", 13: "1125", 18: "5411", 22: "051", 25: "00",
         32: "123456", 37: _alnum(rng, 12), 41: "TERM" + _digits(rng, 4), 42: "MERCHANT" + _digits(rng, 7),
         49: "586", 52: _hex(rng, 16), 53: "2600000000000000", 64: _hex(rng, 16)}
    missing = world.mandatory_fields["0200"] - set(f)
    if missing:
        raise GenerationError(f"the base 0200 lacks mandatory fields {sorted(missing)}")
    return f


def base_reversal(world: WorldConfig, rng: random.Random) -> Dict[int, str]:
    orig = base_request(world, rng)
    f = {n: orig[n] for n in (2, 3, 4, 7, 11, 32, 37, 41, 42, 49, 64)}
    f[11] = _digits(rng, 6)
    f[90] = "0200" + orig[11] + "1125143000" + orig[32].zfill(11) + "0" * 11
    missing = world.mandatory_fields["0400"] - set(f)
    if missing:
        raise GenerationError(f"the base 0400 lacks mandatory fields {sorted(missing)}")
    return f


def _echo(req: Dict[int, str], n: int, width: int, default: str, ok: Callable[[str], bool]) -> str:
    """A switch echoes the request's identifier when it is there and well formed; otherwise it zero-fills it."""
    v = req.get(n)
    return v if v is not None and len(v) == width and ok(v) else default


def _reply(req: Dict[int, str], code: str) -> Dict[int, str]:
    r = {3: _echo(req, 3, 6, "000000", str.isdigit), 11: _echo(req, 11, 6, "000000", str.isdigit),
         37: _echo(req, 37, 12, "0" * 12, str.isalnum), 39: code}
    if code == "00":
        r[38] = "A1B2C3"
    return r


# ------------------------------------------------------------------------------------------------ one generator per class
def _answer(world, rng, cls, d: _Draft, p_silent: float) -> None:
    """Silence with probability p_silent, else a code from the world's table for this class."""
    if rng.random() < p_silent:
        d.code, d.elapsed = None, world.no_response_wait_ms
    else:
        d.code, d.elapsed = rng.choice(world.fault_response_codes[cls]), rng.randint(40, 2500)


def _g_malformed(world, rng, p: Params) -> _Draft:
    req = base_request(world, rng)
    if rng.random() < p.locatable_share:
        variant = rng.choice(["charset", "pan_short", "pan_long", "expiry_month"])
        corrupted: Tuple[int, ...] = (4,)
        if variant == "charset":
            req[4] = _digits(rng, 11) + rng.choice("ABXZ")
        elif variant == "pan_short":
            req[2], corrupted = req[2][:12], (2,)                       # prefix stays consistent: below the 13-digit minimum
        elif variant == "pan_long":
            req[2], corrupted = req[2] + "0000", (2,)                   # 20 digits: over the maximum, prefix still consistent
        else:
            req[14], corrupted = "2613", (14,)                          # month 13
        d = _Draft("0200", req, None, None, variant, wire_fault=variant != "expiry_month", locatable=True, corrupted=corrupted)
    else:
        variant = rng.choice(["short_fixed", "long_fixed", "bad_prefix"])
        prefix: Dict[int, str] = {}
        if variant == "short_fixed":
            req[3], corrupted = "00000", (3,)
        elif variant == "long_fixed":
            req[49], corrupted = "5860", (49,)
        else:
            prefix, corrupted = {2: "XX"}, (2,)
        d = _Draft("0200", req, None, None, variant, prefix=prefix, wire_fault=True, locatable=False, corrupted=corrupted)
    _answer(world, rng, F.MALFORMED_FIELD, d, p.p_silent_request_fault)
    return d


def _g_missing(world, rng, p: Params) -> _Draft:
    req = base_request(world, rng)
    dropped = tuple(sorted(rng.sample(sorted(world.mandatory_fields["0200"]), rng.choice([1, 2]))))
    for n in dropped:
        del req[n]
    d = _Draft("0200", req, None, None, f"drop_{len(dropped)}", dropped=dropped)
    _answer(world, rng, F.MISSING_MANDATORY_FIELD, d, p.p_silent_request_fault)
    return d


def _g_security(world, rng, p: Params) -> _Draft:
    req = base_request(world, rng)
    variant = rng.choice(["wrong_mac", "mac_stripped", "control_stripped", "both_stripped"])
    dropped: Tuple[int, ...] = ()
    corrupted: Tuple[int, ...] = ()
    if variant == "wrong_mac":
        req[64], corrupted = _hex(rng, 16), (64,)
    else:
        dropped = {"mac_stripped": (64,), "control_stripped": (53,), "both_stripped": (53, 64)}[variant]
        for n in dropped:
            del req[n]
    d = _Draft("0200", req, None, None, variant, dropped=dropped, corrupted=corrupted)
    _answer(world, rng, F.SECURITY_MAC_FAILURE, d, p.p_silent_request_fault)
    return d


def _g_timeout(world, rng, p: Params) -> _Draft:
    d = _Draft("0200", base_request(world, rng), None, None, "silent")
    if F.TIMEOUT in world.silent_fault_classes and rng.random() < 0.7:
        d.code, d.elapsed = None, world.no_response_wait_ms
    else:
        d.variant = "late_reply"
        d.code, d.elapsed = rng.choice(world.fault_response_codes[F.TIMEOUT]), world.no_response_wait_ms + rng.randint(1, 5000)
    return d


def _g_issuer(world, rng, p: Params) -> _Draft:
    d = _Draft("0200", base_request(world, rng), None, None, "reply")
    if F.ISSUER_UNAVAILABLE in world.silent_fault_classes and rng.random() < 0.5:
        d.variant, d.code, d.elapsed = "silent", None, world.no_response_wait_ms
    else:
        d.code, d.elapsed = rng.choice(world.fault_response_codes[F.ISSUER_UNAVAILABLE]), rng.randint(40, 2500)
    return d


def _g_decline(cls):
    def gen(world, rng, p: Params) -> _Draft:
        d = _Draft("0200", base_request(world, rng), None, None, "decline")
        d.code, d.elapsed = rng.choice(world.fault_response_codes[cls]), rng.randint(40, 2500)
        if cls == F.EXPIRED_OR_RESTRICTED_CARD and rng.random() < 0.3:
            d.req[14], d.variant, d.corrupted = rng.choice(["2410", "2509", "2602"]), "expired_field", (14,)   # before TODAY
        return d
    return gen


def _g_reversal(world, rng, p: Params) -> _Draft:
    req = base_reversal(world, rng)
    variant = rng.choice(["orig_mti", "acquirer_mismatch", "duplicate"])
    corrupted: Tuple[int, ...] = ()
    if variant == "orig_mti":
        req[90], corrupted = "0800" + req[90][4:], (90,)
    elif variant == "acquirer_mismatch":
        req[32], corrupted = "999999", (32,)
    d = _Draft("0400", req, None, None, variant, corrupted=corrupted)
    d.code, d.elapsed = rng.choice(world.fault_response_codes[F.REVERSAL_PROBLEM]), rng.randint(40, 2500)
    return d


def _g_routing(world, rng, p: Params) -> _Draft:
    req = base_request(world, rng)
    if rng.random() < 0.5:
        d = _Draft("0300", req, None, None, "unsupported_mti", wire_fault=True)
    else:
        bad = rng.choice([b for b in UNROUTED_BINS if b not in world.routed_bin_prefixes])
        req[2] = bad + req[2][6:]
        d = _Draft("0200", req, None, None, "unknown_bin", corrupted=(2,), unrouted_bin=bad)
    _answer(world, rng, F.ROUTING_FAILURE, d, p.p_silent_request_fault)
    return d


_GENERATORS: Dict[F, Callable] = {
    F.MALFORMED_FIELD: _g_malformed, F.MISSING_MANDATORY_FIELD: _g_missing, F.SECURITY_MAC_FAILURE: _g_security,
    F.TIMEOUT: _g_timeout, F.ISSUER_UNAVAILABLE: _g_issuer, F.INSUFFICIENT_FUNDS: _g_decline(F.INSUFFICIENT_FUNDS),
    F.INVALID_PIN: _g_decline(F.INVALID_PIN), F.EXPIRED_OR_RESTRICTED_CARD: _g_decline(F.EXPIRED_OR_RESTRICTED_CARD),
    F.REVERSAL_PROBLEM: _g_reversal, F.ROUTING_FAILURE: _g_routing,
}


# ------------------------------------------------------------------------------------------------ noise, building, checking
def _apply_noise(world: WorldConfig, rng: random.Random, p: Params, d: _Draft) -> Tuple[Tuple[int, ...], bool]:
    """Hide evidence. Never touches mandatory, dependency or MAC fields, nor any field the fault uses."""
    mandatory = frozenset().union(*world.mandatory_fields.values())
    protected = mandatory | PROTECTED_FIELDS | set(d.dropped) | set(d.corrupted)
    candidates = sorted(n for n in world.noise_droppable_request_fields if n in d.req and n not in protected)
    dropped: Tuple[int, ...] = ()
    if p.p_drop_each is not None:
        dropped = tuple(n for n in candidates if rng.random() < p.p_drop_each)
        for n in dropped:
            del d.req[n]
    elif candidates and rng.random() < p.p_noise:
        n = rng.choice(candidates)
        del d.req[n]
        dropped = (n,)
    hidden = False
    if world.noise_can_hide_elapsed and d.elapsed is not None and rng.random() < p.p_hide_elapsed:
        d.elapsed, hidden = None, True
    return dropped, hidden


def _to_trace(d: _Draft) -> Trace:
    request = build(d.mti, d.req, strict=not d.wire_fault, prefix_override=d.prefix or None)
    response = None
    if d.code is not None:
        response = build("0410" if d.mti == "0400" else "0310" if d.mti == "0300" else "0210", _reply(d.req, d.code))
    return Trace.from_raw(request, response, d.elapsed)


def check_case(case: Case, world: WorldConfig) -> None:
    """Re-derive what the injection record says must hold, from the WORLD's own tables and the bytes. Raises GenerationError."""
    inj, req = case.injection, case.traces[0].request
    bits = set(parse(case.traces[0].request.raw).bits)
    mandatory_all = frozenset().union(*world.mandatory_fields.values())

    # noise policy
    bad_noise = set(inj.noise_dropped) & (mandatory_all | PROTECTED_FIELDS | set(inj.dropped) | set(inj.corrupted))
    if bad_noise:
        raise GenerationError(f"noise dropped protected fields {sorted(bad_noise)}")
    if not set(inj.noise_dropped) <= world.noise_droppable_request_fields:
        raise GenerationError("noise dropped a field outside the world's droppable set")
    if set(inj.noise_dropped) & bits:
        raise GenerationError("a field recorded as dropped by noise is still in the message")
    if inj.elapsed_hidden and not world.noise_can_hide_elapsed:
        raise GenerationError("elapsed time hidden in a world that forbids it")
    if inj.elapsed_hidden and case.traces[0].elapsed_ms is not None:
        raise GenerationError("elapsed recorded as hidden but present")

    # the world's own response table
    if inj.response_code is not None and case.label is not None and inj.response_code not in world.fault_response_codes[case.label]:
        raise GenerationError(f"code {inj.response_code} is not in the world's table for {case.label.name}")
    if inj.silent != (case.traces[0].response is None):
        raise GenerationError("silent flag disagrees with the trace")
    if inj.silent and case.label is not None and case.label not in world.silent_fault_classes and case.label not in REQUEST_FAULT_CLASSES:
        raise GenerationError(f"{case.label.name} may not be silent in this world")

    # the injected fault is really in the bytes
    if set(inj.dropped) & bits:
        raise GenerationError(f"fields {sorted(set(inj.dropped) & bits)} were to be dropped but are present")
    if case.label == F.MISSING_MANDATORY_FIELD and not (set(inj.dropped) and set(inj.dropped) <= world.mandatory_fields[inj.mti]):
        raise GenerationError("a MISSING case must drop at least one field the WORLD requires")
    if case.label == F.ROUTING_FAILURE:
        if inj.variant == "unsupported_mti" and inj.mti in world.supported_request_mtis:
            raise GenerationError("unsupported_mti case uses a supported MTI")
        if inj.variant == "unknown_bin" and (inj.unrouted_bin is None or inj.unrouted_bin in world.routed_bin_prefixes):
            raise GenerationError("unknown_bin case uses a routed BIN")
    if case.label == F.MALFORMED_FIELD and inj.locatable is None:
        raise GenerationError("a MALFORMED case must say whether its fault is locatable")
    if case.label == F.TIMEOUT and inj.silent and case.traces[0].elapsed_ms not in (None, world.no_response_wait_ms):
        raise GenerationError("a silent timeout must report the world's wait")
    if case.label is None and inj.novel is None:
        raise GenerationError("an unlabelled case must be a novelty injection")
    if req.mti != inj.mti:
        raise GenerationError("the request MTI differs from the injection record")


def _make(world: WorldConfig, d: _Draft, label: Optional[F], noise: Tuple[int, ...], hidden: bool, novel: Optional[str] = None) -> Case:
    inj = Injection(d.variant, d.mti, d.code, d.code is None, d.locatable, d.dropped, d.corrupted, noise, hidden, d.unrouted_bin, novel)
    case = Case(label, (_to_trace(d),), inj, world.name)
    check_case(case, world)
    return case


def generate_case(world: WorldConfig, rng: random.Random, cls: F, params: Params = Params()) -> Case:
    d = _GENERATORS[cls](world, rng, params)
    noise, hidden = _apply_noise(world, rng, params, d)
    return _make(world, d, cls, noise, hidden)


def generate_dataset(world: WorldConfig, n: int, seed: int, params: Params = Params()) -> List[Case]:
    """n labelled cases, balanced across the ten classes (round robin), shuffled, reproducible from `seed`."""
    rng = random.Random(seed)
    classes = list(F)
    cases = [generate_case(world, rng, classes[i % len(classes)], params) for i in range(n)]
    rng.shuffle(cases)
    return cases


def generate_novel_cases(world: WorldConfig, n: int, seed: int, params: Params = Params()) -> List[Case]:
    """Novelty injections for calibrating the novelty test: an otherwise ordinary failure that also carries something
    no knowledge base has seen: a response code from no table, or a request field outside the field table."""
    rng = random.Random(seed)
    known = {c for codes in world.fault_response_codes.values() for c in codes}
    classes = list(F)
    cases: List[Case] = []
    for i in range(n):
        d = _GENERATORS[classes[i % len(classes)]](world, rng, params)
        if i % 2 == 0:
            code = rng.choice([c for c in UNKNOWN_CODES if c not in known])
            d.code, d.elapsed, d.variant = code, rng.randint(40, 2500), d.variant + "+unknown_code"
            novel = "code"
        else:
            d.req[99], d.wire_fault, d.variant = "XX", True, d.variant + "+unknown_field"
            d.corrupted += (99,)
            novel = "field"
        noise, hidden = _apply_noise(world, rng, params, d)
        cases.append(_make(world, d, None, noise, hidden, novel))
    rng.shuffle(cases)
    return cases
