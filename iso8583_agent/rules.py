"""Reasoning engine: forward-chaining rule engine (deterministic, explainable).

Two phases
  1. DERIVE (forward chaining to a fixpoint): derive rules read the working memory and assert new
     facts (SILENT, REQUEST_FAULT_PRESENT, APPROVED, ECHO_OK, CONFLICTING_EVIDENCE, ...). All rules in a round
     see the same snapshot, so the result does not depend on rule order; chains (APPROVED +
     REQUEST_FAULT_PRESENT => CONFLICTING_EVIDENCE) resolve over several rounds.
  2. INFER (one pass over the closed memory): each signature in signatures.py that matches (all `requires`
     present, no `forbids` present) adds one Support for its class. Negation is only evaluated here, over
     the finished fact base, which keeps it sound.

Evidence comes from an EPISODE: one ORIGINAL trace plus at most one PROBE trace and one RETRY trace. Every fact
carries its source; derive rules for the original transaction read only ORIGINAL facts, so a probe's 00 is
ECHO_OK, never APPROVED.

Class scores combine by noisy-OR: score = 1 - prod(1 - w). These are rule confidences, not probabilities
(correlated rows are double counted; see signatures.py). Ranking is by score, ties broken by class number so
output is deterministic; `tied_top` says when that tie-break is arbitrary, and metrics.py credits ties
fractionally. Rules produce hypotheses, never actions: corrective actions are chosen in step 5.
"""
from dataclasses import dataclass, field
from datetime import date
from math import prod
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from .facts import NOVELTY_KINDS, Ctx, Derived, Fact
from .knowledgebase import TIMEOUT_THRESHOLD_MS
from .signatures import SIGNATURES, Signature
from .taxonomy import FailureClass
from .trace import Source, Trace
from .validator import Finding, FindingKind as K, Side, validate

MAX_ROUNDS = 25
CONFIDENT_SCORE = 0.76       # calibrated on DEV (make calibrate): below this, a trace that also contains something the KB does not know is 'unexplained'


# ------------------------------------------------------------------ derive rules
@dataclass(frozen=True)
class DeriveRule:
    id: str
    doc: str
    fn: Callable[[FrozenSet[Fact]], List[Tuple[Fact, Tuple[Fact, ...]]]]   # (new fact, premises)


@dataclass(frozen=True)
class Derivation:
    rule_id: str
    premises: Tuple[Fact, ...]


def _select(facts, names=None, side=None, source=Source.ORIGINAL):
    """Facts by name / side / source (default: the ORIGINAL transaction; source=None means any), sorted."""
    wanted = {n.value for n in names} if names else None
    src = source.value if source is not None else None
    out = [f for f in facts
           if (wanted is None or f.name in wanted)
           and (side is None or f.side == side.value)
           and (src is None or f.source == src)]
    return sorted(out, key=lambda f: f.sort_key)


_REQUEST_FAULT_KINDS = (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION, K.MESSAGE_TRUNCATED, K.MESSAGE_TRAILING_DATA,
                        K.MESSAGE_LENGTH_INCONSISTENT,
                        K.MISSING_MANDATORY_FIELD, K.DEPENDENCY_VIOLATED, K.MAC_ABSENT, K.UNSUPPORTED_MTI,
                        K.MTI_UNREADABLE, K.BITMAP_UNREADABLE, K.EXPIRY_INVALID, K.REVERSAL_INCONSISTENT)
_LOCATABLE_KINDS = (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION, K.MISSING_MANDATORY_FIELD, K.EXPIRY_INVALID)
_UNLOCATABLE_KINDS = (K.MESSAGE_TRUNCATED, K.MESSAGE_TRAILING_DATA, K.MESSAGE_LENGTH_INCONSISTENT, K.MTI_UNREADABLE, K.BITMAP_UNREADABLE)
_GARBLED_RESPONSE_KINDS = (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION, K.MESSAGE_TRUNCATED, K.MESSAGE_TRAILING_DATA,
                           K.MESSAGE_LENGTH_INCONSISTENT,
                           K.MTI_UNREADABLE, K.BITMAP_UNREADABLE, K.MISSING_MANDATORY_FIELD, K.RESPONSE_CODE_UNREADABLE)
_NOT_OK_RESPONSE_KINDS = (K.RESPONSE_CODE_UNKNOWN, K.RESPONSE_CODE_UNREADABLE, K.MTI_UNREADABLE, K.BITMAP_UNREADABLE)


def _summary(name, premises, source=Source.ORIGINAL):
    return [(Fact.of(name, source=source), tuple(premises))] if premises else []


def _d_silent(facts):
    return [(Fact.of(Derived.SILENT, source=Source.ORIGINAL), (f,)) for f in _select(facts, [K.NO_RESPONSE])][:1]


def _d_still_waiting(facts):
    silent, below = _select(facts, [Derived.SILENT]), _select(facts, [K.WAIT_BELOW_TIMEOUT])
    return _summary(Derived.STILL_WAITING, silent + below) if silent and below else []


def _d_request_fault(facts):
    return _summary(Derived.REQUEST_FAULT_PRESENT, _select(facts, _REQUEST_FAULT_KINDS, Side.REQUEST))


def _d_locatable(facts):
    return _summary(Derived.LOCATABLE_REQUEST_FAULT, _select(facts, _LOCATABLE_KINDS, Side.REQUEST))


def _d_unlocatable(facts):
    return _summary(Derived.UNLOCATABLE_REQUEST_FAULT, _select(facts, _UNLOCATABLE_KINDS, Side.REQUEST))


def _d_approved(facts):
    return _summary(Derived.APPROVED, [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE) if f.value == "00"])


def _d_declined(facts):
    return _summary(Derived.DECLINED, [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE) if f.value != "00"])


def _d_conflict(facts):
    approved = _select(facts, [Derived.APPROVED])
    fault = _select(facts, [Derived.REQUEST_FAULT_PRESENT])
    return _summary(Derived.CONFLICTING_EVIDENCE, approved + fault) if approved and fault else []


def _d_garbled(facts):
    return _summary(Derived.GARBLED_RESPONSE, _select(facts, _GARBLED_RESPONSE_KINDS, Side.RESPONSE))


def _d_kb_gap(facts):                        # any exchange: a gap in the KB is a gap wherever it shows
    return [(Fact.of(Derived.KB_GAP, f.side, f.field, f.value, f.source), (f,))
            for f in _select(facts, [K.UNKNOWN_FIELD, K.RESPONSE_CODE_UNKNOWN], source=None)]


def _d_flow_anomaly(facts):
    return [(Fact.of(Derived.FLOW_ANOMALY, f.side, f.field, f.name, f.source), (f,))
            for f in _select(facts, [K.STAN_MISMATCH, K.RESPONSE_MTI_MISMATCH], source=None)]


def _outcome(facts, source):
    """('ok', premises) / ('failed', premises) / (None, ()) for the exchange `source`."""
    ok = [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE, source) if f.value == "00"]
    bad = (_select(facts, [K.NO_RESPONSE], source=source)
           + [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE, source) if f.value != "00"]
           + _select(facts, _NOT_OK_RESPONSE_KINDS, source=source))
    if ok:
        return "ok", tuple(ok)
    return ("failed", tuple(bad)) if bad else (None, ())


def _d_echo(facts):
    """An echo probe = a PROBE exchange whose request MTI is 0800. 00 => ECHO_OK; no answer / anything else => ECHO_FAILED."""
    echo = tuple(f for f in _select(facts, [Ctx.REQUEST_MTI], source=Source.PROBE) if f.value == "0800")
    if not echo:
        return []
    state, premises = _outcome(facts, Source.PROBE)
    name = {"ok": Derived.ECHO_OK, "failed": Derived.ECHO_FAILED}.get(state)
    return [(Fact.of(name, source=Source.PROBE), echo + premises)] if name else []


def _d_retry(facts):
    state, premises = _outcome(facts, Source.RETRY)
    name = {"ok": Derived.RETRY_APPROVED, "failed": Derived.RETRY_FAILED}.get(state)
    return [(Fact.of(name, source=Source.RETRY), premises)] if name else []


DERIVE_RULES: Tuple[DeriveRule, ...] = (
    DeriveRule("D.silent", "no response", _d_silent),
    DeriveRule("D.still_waiting", "no response and not yet past the timeout threshold", _d_still_waiting),
    DeriveRule("D.request_fault", "any structural fault in the request", _d_request_fault),
    DeriveRule("D.locatable", "request fault whose field is known (repairable)", _d_locatable),
    DeriveRule("D.unlocatable", "request misaligned/unreadable (not repairable)", _d_unlocatable),
    DeriveRule("D.approved", "response code 00", _d_approved),
    DeriveRule("D.declined", "known response code other than 00", _d_declined),
    DeriveRule("D.conflict", "approved although the request looks faulty", _d_conflict),
    DeriveRule("D.garbled", "response unreadable or malformed", _d_garbled),
    DeriveRule("D.kb_gap", "unknown field or response code", _d_kb_gap),
    DeriveRule("D.flow_anomaly", "STAN or response MTI does not fit the request", _d_flow_anomaly),
    DeriveRule("D.echo", "outcome of an echo probe", _d_echo),
    DeriveRule("D.retry", "outcome of a corrective resend", _d_retry),
)


def forward_chain(initial: Iterable[Fact], rules: Sequence[DeriveRule] = DERIVE_RULES):
    """Close `initial` under `rules`. Returns (all facts, {derived fact: Derivation})."""
    memory = set(initial)
    provenance: Dict[Fact, Derivation] = {}
    for _ in range(MAX_ROUNDS):
        snapshot = frozenset(memory)                 # every rule sees the same snapshot: order-independent
        new: Dict[Fact, Derivation] = {}
        for rule in rules:
            for fact, premises in rule.fn(snapshot):
                if fact not in memory and fact not in new:
                    new[fact] = Derivation(rule.id, premises)
        if not new:
            return frozenset(memory), provenance
        memory.update(new)
        provenance.update(new)
    raise RuntimeError(f"derive rules did not reach a fixpoint in {MAX_ROUNDS} rounds")


# ------------------------------------------------------------------ inference
@dataclass(frozen=True)
class Support:
    signature_id: str
    cls: FailureClass
    weight: float
    evidence: Tuple[Fact, ...]
    doc: str = ""


@dataclass(frozen=True)
class Hypothesis:
    cls: FailureClass
    score: float
    supports: Tuple[Support, ...]


def match_signature(sig: Signature, facts: FrozenSet[Fact]) -> Optional[Tuple[Fact, ...]]:
    evidence = []
    for pattern in sig.requires:
        hits = [f for f in facts if pattern.matches(f)]
        if not hits:
            return None
        evidence += hits
    for pattern in sig.forbids:
        if any(pattern.matches(f) for f in facts):
            return None
    return tuple(sorted(set(evidence), key=lambda f: f.sort_key))


def noisy_or(weights: Iterable[float]) -> float:
    return 1.0 - prod(1.0 - w for w in weights)


@dataclass
class RuleResult:
    facts: FrozenSet[Fact]
    provenance: Dict[Fact, Derivation]
    hypotheses: List[Hypothesis]                      # best first
    supports: List[Support] = field(default_factory=list)

    @property
    def top(self) -> Optional[Hypothesis]:
        return self.hypotheses[0] if self.hypotheses else None

    @property
    def margin(self) -> float:
        """Score gap between the best and second-best class (best score if there is only one; 0 if none)."""
        if not self.hypotheses:
            return 0.0
        return self.hypotheses[0].score - (self.hypotheses[1].score if len(self.hypotheses) > 1 else 0.0)

    @property
    def tied_top(self) -> List[FailureClass]:
        """Classes whose score equals the best score. More than one means the ranking order is arbitrary."""
        if not self.hypotheses:
            return []
        best = round(self.hypotheses[0].score, 9)
        return [h.cls for h in self.hypotheses if round(h.score, 9) == best]

    def _has(self, d: Derived, source: Source = Source.ORIGINAL) -> bool:
        return Fact.of(d, source=source) in self.facts

    @property
    def no_failure(self) -> bool:
        return self._has(Derived.APPROVED) and not self.hypotheses

    @property
    def conflict(self) -> bool:
        return self._has(Derived.CONFLICTING_EVIDENCE)

    @property
    def too_early(self) -> bool:
        """No response yet and not enough time has passed to call it a failure: the right move is to wait."""
        return self._has(Derived.STILL_WAITING)

    @property
    def unexplained(self) -> bool:
        """The knowledge base does not explain this trace well: nothing matched (and it was not approved), or
        something unrecognised (KB_GAP) appeared and the best hypothesis is below CONFIDENT_SCORE."""
        if not self.hypotheses:
            return not self._has(Derived.APPROVED)
        has_gap = any(f.name == Derived.KB_GAP.value for f in self.facts)
        return has_gap and round(self.hypotheses[0].score, 9) < CONFIDENT_SCORE

    @property
    def novelty_signals(self) -> List[Fact]:
        return sorted((f for f in self.facts if f.name in NOVELTY_KINDS), key=lambda f: f.sort_key)

    @property
    def repair_target(self) -> Optional[str]:
        """'locatable' (a field to repair is known), 'unlocatable' (misaligned/unreadable), 'mixed', or None."""
        loc, unloc = self._has(Derived.LOCATABLE_REQUEST_FAULT), self._has(Derived.UNLOCATABLE_REQUEST_FAULT)
        return "mixed" if loc and unloc else "locatable" if loc else "unlocatable" if unloc else None

    @property
    def echo(self) -> Optional[str]:
        """'ok' / 'failed' if an echo probe is part of the episode, else None."""
        return "ok" if self._has(Derived.ECHO_OK, Source.PROBE) else "failed" if self._has(Derived.ECHO_FAILED, Source.PROBE) else None

    @property
    def retry(self) -> Optional[str]:
        """'approved' / 'failed' if a corrective resend is part of the episode, else None."""
        return ("approved" if self._has(Derived.RETRY_APPROVED, Source.RETRY)
                else "failed" if self._has(Derived.RETRY_FAILED, Source.RETRY) else None)

    def explain(self, cls: FailureClass) -> List[str]:
        h = next((x for x in self.hypotheses if x.cls == cls), None)
        if h is None:
            return []
        return [f"{s.signature_id} (w={s.weight:.2f}): " + "; ".join(str(e) for e in s.evidence) for s in h.supports]


def run_rules(findings: Iterable[Finding], context: Optional[Dict[Ctx, str]] = None,
              derive_rules: Sequence[DeriveRule] = DERIVE_RULES,
              signatures: Sequence[Signature] = SIGNATURES,
              context_facts: Iterable[Fact] = ()) -> RuleResult:
    """Low-level entry point. `context` adds ORIGINAL-exchange context (e.g. the request MTI); `context_facts`
    adds arbitrary context facts (used for probe/retry exchanges). Prefer run_rules_on_episode()."""
    initial = {Fact.from_finding(f) for f in findings}
    for key, value in (context or {}).items():
        initial.add(Fact.of(key, value=value, source=Source.ORIGINAL))
    initial.update(context_facts)
    facts, provenance = forward_chain(initial, derive_rules)

    by_class: Dict[FailureClass, List[Support]] = {}
    supports: List[Support] = []
    for sig in signatures:
        evidence = match_signature(sig, facts)
        if evidence is not None:
            s = Support(sig.id, sig.cls, sig.weight, evidence, sig.doc)
            supports.append(s)
            by_class.setdefault(sig.cls, []).append(s)

    hypotheses = [Hypothesis(cls, noisy_or(s.weight for s in sups),
                             tuple(sorted(sups, key=lambda s: (-s.weight, s.signature_id))))
                  for cls, sups in by_class.items()]
    hypotheses.sort(key=lambda h: (-round(h.score, 9), int(h.cls)))
    return RuleResult(facts, provenance, hypotheses, supports)


def run_rules_on_episode(traces: Iterable[Trace], today: Optional[date] = None,
                         timeout_ms: int = TIMEOUT_THRESHOLD_MS) -> RuleResult:
    """Diagnose an episode: exactly one ORIGINAL trace, plus at most one PROBE and one RETRY trace.
    (Pass the latest probe/retry; ordering between several probes is not modelled.)"""
    traces = list(traces)
    sources = [t.source for t in traces]
    if sources.count(Source.ORIGINAL) != 1:
        raise ValueError("an episode needs exactly one ORIGINAL trace")
    repeated = sorted({s.value for s in sources if sources.count(s) > 1})
    if repeated:
        raise ValueError(f"at most one trace per source; repeated: {repeated}")
    findings: List[Finding] = []
    context: List[Fact] = []
    for t in traces:
        findings += validate(t, timeout_ms=timeout_ms, today=today)       # findings are stamped with t.source
        if t.request.mti:
            context.append(Fact.of(Ctx.REQUEST_MTI, value=t.request.mti, source=t.source))
    return run_rules(findings, context_facts=context)


def run_rules_on_trace(trace: Trace, today: Optional[date] = None,
                       timeout_ms: int = TIMEOUT_THRESHOLD_MS) -> RuleResult:
    """Diagnose a single ORIGINAL trace (an episode of one)."""
    return run_rules_on_episode([trace], today=today, timeout_ms=timeout_ms)
