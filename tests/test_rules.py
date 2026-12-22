import itertools, math, random, unittest
from datetime import date
from iso8583_agent.facts import Ctx, Derived, Fact, Pattern
from iso8583_agent.parser import build
from iso8583_agent.rules import (DERIVE_RULES, DeriveRule, forward_chain, match_signature, noisy_or, run_rules,
                                 run_rules_on_trace, MAX_ROUNDS)
from iso8583_agent.signatures import SIGNATURES, Signature
from iso8583_agent.taxonomy import FailureClass as F
from iso8583_agent.trace import Source, Trace
from iso8583_agent.validator import FindingKind as K, Side, validate
from tests.fixtures import (REQ_0200, RESP_0210, REQ_0400, RESP_0410, with_, without, trace)

TODAY = date(2026, 11, 25)


def diag(t, today=None):
    return run_rules_on_trace(t, today=today)


def classes(r):
    return [h.cls for h in r.hypotheses]


def resp_code(code, **kw):
    return trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: code}), **kw)


# --------------------------------------------------------------------------- engine mechanics
class ForwardChaining(unittest.TestCase):
    @staticmethod
    def step(src, dst):
        return DeriveRule(f"{src}->{dst}", "", lambda facts: [(Fact(dst), (Fact(src),))] if Fact(src) in facts else [])

    def test_chains_over_several_rounds(self):
        rules = [self.step("A", "B"), self.step("B", "C"), self.step("C", "D")]
        facts, prov = forward_chain([Fact("A")], rules)
        self.assertEqual({f.name for f in facts}, {"A", "B", "C", "D"})
        self.assertEqual(prov[Fact("D")].premises, (Fact("C"),))
        self.assertEqual(prov[Fact("B")].rule_id, "A->B")

    def test_result_does_not_depend_on_rule_order(self):
        base = [self.step("A", "B"), self.step("B", "C"), self.step("C", "D")]
        results = {forward_chain([Fact("A")], list(p))[0] for p in itertools.permutations(base)}
        self.assertEqual(len(results), 1)

    def test_initial_facts_are_not_rederived_or_given_provenance(self):
        facts, prov = forward_chain([Fact("A"), Fact("B")], [self.step("A", "B")])
        self.assertEqual(prov, {})

    def test_nonterminating_rules_are_caught(self):
        runaway = DeriveRule("runaway", "", lambda facts: [(Fact("n", value=str(len(facts))), ())])
        with self.assertRaises(RuntimeError):
            forward_chain([Fact("A")], [runaway])
        self.assertGreater(MAX_ROUNDS, 3)

    def test_real_rules_are_order_independent_on_random_findings(self):
        rng = random.Random(3)
        for _ in range(200):
            t = random_trace(rng)
            findings = validate(t, today=TODAY)
            expected = run_rules(findings).facts
            shuffled = list(DERIVE_RULES)
            rng.shuffle(shuffled)
            self.assertEqual(run_rules(findings, derive_rules=shuffled).facts, expected)

    def test_conflict_needs_two_rounds_of_chaining(self):
        r = diag(trace("0200", without(REQ_0200, 4), "0210", RESP_0210))
        self.assertTrue(r.conflict)
        chain = r.provenance[Fact.of(Derived.CONFLICTING_EVIDENCE, source=Source.ORIGINAL)]
        self.assertEqual({f.name for f in chain.premises}, {"APPROVED", "REQUEST_FAULT_PRESENT"})


class SignatureMatching(unittest.TestCase):
    SIG = Signature("T", F.TIMEOUT, 0.5, (Pattern("A"), Pattern("B", side="request")), (Pattern("C"),))

    def test_requires_all(self):
        self.assertIsNotNone(match_signature(self.SIG, frozenset({Fact("A"), Fact("B", "request")})))
        self.assertIsNone(match_signature(self.SIG, frozenset({Fact("A")})))
        self.assertIsNone(match_signature(self.SIG, frozenset({Fact("A"), Fact("B", "response")})))

    def test_forbids(self):
        self.assertIsNone(match_signature(self.SIG, frozenset({Fact("A"), Fact("B", "request"), Fact("C")})))

    def test_evidence_is_deduplicated_and_sorted(self):
        ev = match_signature(self.SIG, frozenset({Fact("B", "request", 9), Fact("B", "request", 2), Fact("A")}))
        self.assertEqual([f.name for f in ev], ["A", "B", "B"])
        self.assertEqual([f.field for f in ev if f.name == "B"], [2, 9])

    def test_pattern_field_and_value_filters(self):
        p = Pattern("X", field=4, value="v")
        self.assertTrue(p.matches(Fact("X", None, 4, "v")))
        self.assertFalse(p.matches(Fact("X", None, 5, "v")))
        self.assertFalse(p.matches(Fact("X", None, 4, "w")))


class Scoring(unittest.TestCase):
    def test_noisy_or(self):
        self.assertAlmostEqual(noisy_or([0.5, 0.9]), 0.95)
        self.assertAlmostEqual(noisy_or([0.3]), 0.3)
        self.assertEqual(noisy_or([]), 0.0)

    def test_corroboration_beats_a_single_clue(self):
        alone = diag(resp_code("30"))
        both = diag(trace("0200", without(REQ_0200, 4), "0210", with_(RESP_0210, {39: "30"})))
        self.assertGreater(both.hypotheses[0].score, alone.hypotheses[0].score)
        self.assertEqual(both.top.cls, F.MISSING_MANDATORY_FIELD)

    def test_ambiguous_code_ties_and_says_so(self):
        r = diag(resp_code("05"))
        self.assertEqual(sorted(r.tied_top), [F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD])
        self.assertEqual(r.margin, 0.0)

    def test_unique_best_is_not_tied(self):
        self.assertEqual(diag(resp_code("55")).tied_top, [F.INVALID_PIN])

    def test_margin_for_timeout_vs_issuer(self):
        r = diag(trace("0200", REQ_0200, elapsed=30000))
        self.assertEqual(classes(r), [F.TIMEOUT, F.ISSUER_UNAVAILABLE])
        self.assertAlmostEqual(r.margin, 0.30)

    def test_hypotheses_sorted_best_first_with_class_number_tiebreak(self):
        r = diag(resp_code("05"))
        self.assertEqual([int(c) for c in classes(r)], sorted(int(c) for c in classes(r)))


# --------------------------------------------------------------------------- one scenario per class (DEV world)
class ClassScenarios(unittest.TestCase):
    def top(self, t, today=None):
        return diag(t, today).top.cls

    # 1 malformed
    def test_1_charset_fault_with_format_error_code(self):
        t = trace("0200", with_(REQ_0200, {4: "00000001000X"}), "0210", with_(RESP_0210, {39: "30"}), req_strict=False)
        r = diag(t)
        self.assertEqual(r.top.cls, F.MALFORMED_FIELD)
        self.assertEqual(r.repair_target, "locatable")

    def test_1_bad_prefix_without_any_response_is_unlocatable(self):
        r = diag(trace("0200", REQ_0200, elapsed=30000, req_prefix={2: "XX"}))
        self.assertEqual(r.top.cls, F.MALFORMED_FIELD)
        self.assertEqual(r.repair_target, "unlocatable")           # the cause may be upstream of field 2's prefix

    def test_1_overlong_pan_is_locatable(self):
        r = diag(trace("0200", with_(REQ_0200, {2: "1" * 20}), "0210", with_(RESP_0210, {39: "30"}), req_strict=False))
        self.assertEqual(r.top.cls, F.MALFORMED_FIELD)
        self.assertEqual(r.repair_target, "locatable")

    def test_1_single_short_field_is_never_mislocated(self):
        """Regression: used to look 'locatable' (a bogus length violation at field 32)."""
        r = diag(trace("0200", with_(REQ_0200, {3: "00000"}), "0210", with_(RESP_0210, {39: "30"}), req_strict=False))
        self.assertEqual(r.repair_target, "unlocatable")
        self.assertNotIn("LOCATABLE_REQUEST_FAULT", {f.name for f in r.facts})

    def test_1_unlocatable_short_fixed_field_is_diagnosed_but_flagged_unrepairable(self):
        r = diag(trace("0200", with_(REQ_0200, {3: "00000"}), elapsed=30000, req_strict=False))
        self.assertEqual(r.top.cls, F.MALFORMED_FIELD)
        self.assertEqual(r.repair_target, "unlocatable")

    def test_1_unreadable_bitmap_is_class_1_and_never_class_2(self):
        r = diag(Trace.from_raw("0200ZZZZZZZZZZZZZZZZ", None, 30000))
        self.assertEqual(r.top.cls, F.MALFORMED_FIELD)
        self.assertNotIn(F.MISSING_MANDATORY_FIELD, classes(r))

    def test_1_invalid_expiry_month_is_class_1_and_repairable(self):
        r = diag(trace("0200", with_(REQ_0200, {14: "2613"}), "0210", with_(RESP_0210, {39: "30"})))
        self.assertEqual(r.top.cls, F.MALFORMED_FIELD)
        self.assertEqual(r.repair_target, "locatable")             # field 14 is known

    # 2 missing
    def test_2_missing_field(self):
        self.assertEqual(self.top(trace("0200", without(REQ_0200, 4), "0210", with_(RESP_0210, {39: "30"}))), F.MISSING_MANDATORY_FIELD)

    def test_2_missing_field_even_when_silent(self):
        r = diag(trace("0200", without(REQ_0200, 4), elapsed=30000))
        self.assertEqual(r.top.cls, F.MISSING_MANDATORY_FIELD)
        self.assertEqual(r.repair_target, "locatable")

    # 3 security
    def test_3_security_violation_code(self):
        self.assertEqual(self.top(resp_code("63")), F.SECURITY_MAC_FAILURE)

    def test_3_pin_without_security_control_follows_the_proposal_example(self):
        r = diag(trace("0200", without(REQ_0200, 53), "0210", with_(RESP_0210, {39: "30"})))
        self.assertEqual(r.top.cls, F.SECURITY_MAC_FAILURE)
        self.assertIn(F.MISSING_MANDATORY_FIELD, classes(r))          # secondary hypothesis kept

    def test_3_mac_absent(self):
        self.assertEqual(self.top(trace("0200", without(REQ_0200, 64), elapsed=30000)), F.SECURITY_MAC_FAILURE)

    # 4 / 5 silence and availability
    def test_4_timeout_after_long_wait(self):
        self.assertEqual(self.top(trace("0200", REQ_0200, elapsed=30000)), F.TIMEOUT)

    def test_4_timeout_with_unknown_wait_is_less_certain(self):
        r = diag(trace("0200", REQ_0200))
        self.assertEqual(classes(r), [F.TIMEOUT, F.ISSUER_UNAVAILABLE])
        self.assertAlmostEqual(r.top.score, 0.5)

    def test_4_late_response(self):
        r = diag(trace("0200", REQ_0200, "0210", RESP_0210, elapsed=45000))
        self.assertEqual(r.top.cls, F.TIMEOUT)
        self.assertFalse(r.no_failure)

    def test_4_response_code_68(self):
        self.assertEqual(self.top(resp_code("68")), F.TIMEOUT)

    def test_5_issuer_codes(self):
        for code in ("91", "96"):
            self.assertEqual(self.top(resp_code(code)), F.ISSUER_UNAVAILABLE, code)

    def test_5_garbled_response(self):
        r = diag(Trace.from_raw(build("0200", REQ_0200), "garbage"))
        self.assertEqual(r.top.cls, F.ISSUER_UNAVAILABLE)

    def test_5_response_missing_its_response_code_is_not_a_class_2_request_fault(self):
        r = diag(trace("0200", REQ_0200, "0210", without(RESP_0210, 39)))
        self.assertEqual(r.top.cls, F.ISSUER_UNAVAILABLE)
        self.assertNotIn(F.MISSING_MANDATORY_FIELD, classes(r))

    def test_timeout_and_issuer_are_deliberately_hard_to_separate(self):
        r = diag(trace("0200", REQ_0200, elapsed=30000))
        self.assertLess(r.margin, 0.5)                                 # step 4's probes must resolve this

    # 6 7 8 declines
    def test_6_insufficient_funds(self):
        self.assertEqual(self.top(resp_code("51")), F.INSUFFICIENT_FUNDS)

    def test_7_pin_codes(self):
        for code in ("55", "75"):
            self.assertEqual(self.top(resp_code(code)), F.INVALID_PIN, code)

    def test_8_card_codes(self):
        for code in ("54", "62", "57"):
            self.assertEqual(self.top(resp_code(code)), F.EXPIRED_OR_RESTRICTED_CARD, code)

    def test_8_expired_card_is_visible_before_any_response(self):
        r = diag(trace("0200", with_(REQ_0200, {14: "2501"}), elapsed=30000), today=TODAY)
        self.assertEqual(r.top.cls, F.EXPIRED_OR_RESTRICTED_CARD)

    # 9 reversal
    def test_9_duplicate_code(self):
        self.assertEqual(self.top(trace("0400", REQ_0400, "0410", with_(RESP_0410, {39: "94"}))), F.REVERSAL_PROBLEM)

    def test_9_inconsistent_field_90(self):
        t = trace("0400", with_(REQ_0400, {32: "999999"}), elapsed=30000)
        self.assertEqual(self.top(t), F.REVERSAL_PROBLEM)

    def test_9_stan_mismatch_counts_only_for_reversals(self):
        rev = diag(trace("0400", REQ_0400, "0410", with_(RESP_0410, {11: "000999"})))
        self.assertEqual(rev.top.cls, F.REVERSAL_PROBLEM)
        fin = diag(trace("0200", REQ_0200, "0210", with_(RESP_0210, {11: "000999"})))
        self.assertEqual(fin.hypotheses, [])
        self.assertIn("FLOW_ANOMALY", [f.name for f in fin.novelty_signals])

    # 10 routing
    def test_10_unable_to_route(self):
        self.assertEqual(self.top(resp_code("92")), F.ROUTING_FAILURE)

    def test_10_unsupported_mti_with_no_response(self):
        r = diag(Trace.from_raw(build("0300", {11: "000001"}), None, 30000))
        self.assertEqual(r.top.cls, F.ROUTING_FAILURE)
        self.assertIn("REQUEST_FAULT_PRESENT", {f.name for f in r.facts})
        scores = {h.cls: h.score for h in r.hypotheses}
        self.assertLessEqual(scores[F.TIMEOUT], 0.30 + 1e-9)       # silence is explained by the unsupported MTI

    def test_10_unknown_bin_is_weaker_than_silence_and_than_a_routing_code(self):
        """The BIN table may be stale, so an unknown BIN (0.5) does not outrank clear silence (0.75)."""
        alone = diag(trace("0200", with_(REQ_0200, {2: "5000001111111111"}), elapsed=30000))
        scores = {h.cls: h.score for h in alone.hypotheses}
        self.assertEqual(alone.top.cls, F.TIMEOUT)
        self.assertAlmostEqual(scores[F.ROUTING_FAILURE], 0.5)
        with_code = diag(trace("0200", with_(REQ_0200, {2: "5000001111111111"}), "0210", with_(RESP_0210, {39: "92"})))
        self.assertEqual(with_code.top.cls, F.ROUTING_FAILURE)
        self.assertGreater(with_code.top.score, 0.9)

    # no failure / novelty / conflict
    def test_clean_approved_trace_is_no_failure(self):
        r = diag(trace("0200", REQ_0200, "0210", RESP_0210))
        self.assertTrue(r.no_failure)
        self.assertFalse(r.unexplained)
        self.assertEqual(r.hypotheses, [])

    def test_approved_despite_a_faulty_request_is_flagged_as_conflicting(self):
        r = diag(trace("0200", without(REQ_0200, 4), "0210", RESP_0210))
        self.assertTrue(r.conflict)
        self.assertFalse(r.no_failure)
        self.assertEqual(r.top.cls, F.MISSING_MANDATORY_FIELD)
        self.assertIn("CONFLICTING_EVIDENCE", [f.name for f in r.novelty_signals])

    def test_declined_and_approved_facts(self):
        for code, approved in (("00", True), ("51", False), ("55", False), ("68", False)):
            names = {f.name for f in diag(resp_code(code)).facts}
            self.assertEqual("APPROVED" in names, approved, code)
            self.assertEqual("DECLINED" in names, not approved, code)
        self.assertNotIn("DECLINED", {f.name for f in diag(trace("0200", REQ_0200, elapsed=30000)).facts})
        self.assertNotIn("DECLINED", {f.name for f in diag(resp_code("ZZ")).facts})      # unknown code: neither

    def test_unknown_response_code_is_unexplained_and_novel(self):
        for code in ("ZZ", "A0"):                                    # A0: held-out TEST-world code
            r = diag(resp_code(code))
            self.assertTrue(r.unexplained, code)
            self.assertEqual(r.hypotheses, [], code)
            self.assertEqual([f.name for f in r.novelty_signals], ["KB_GAP"], code)
            self.assertEqual(r.novelty_signals[0].value, code)

    def test_test_world_collision_is_not_something_rules_can_see(self):
        """TEST world answers a timeout with code 96; rules (DEV beliefs) say issuer unavailable. Documented limit."""
        self.assertEqual(self.top(resp_code("96")), F.ISSUER_UNAVAILABLE)

    def test_unknown_request_field_is_a_novelty_signal(self):
        r = diag(trace("0200", with_(REQ_0200, {99: "XX"}), "0210", RESP_0210, req_strict=False))
        self.assertIn("KB_GAP", [f.name for f in r.novelty_signals])

    def test_no_findings_at_all_is_unexplained(self):
        self.assertTrue(run_rules([]).unexplained)

    def test_silence_with_a_faulty_request_is_explained_by_the_fault_not_a_timeout(self):
        r = diag(trace("0200", without(REQ_0200, 4), elapsed=30000))
        scores = {h.cls: h.score for h in r.hypotheses}
        self.assertGreater(scores[F.MISSING_MANDATORY_FIELD], 0.85)
        self.assertLess(scores[F.TIMEOUT], 0.35)                      # weakened, not the 0.75 of a clean request

    def test_explain_lists_rule_ids_and_evidence(self):
        r = diag(trace("0200", without(REQ_0200, 4), "0210", with_(RESP_0210, {39: "30"})))
        lines = r.explain(F.MISSING_MANDATORY_FIELD)
        self.assertTrue(any(l.startswith("S2.missing") and "field=4" in l for l in lines))
        self.assertEqual(r.explain(F.ROUTING_FAILURE), [])


# --------------------------------------------------------------------------- integration property test
def random_trace(rng):
    req = dict(REQ_0200)
    for n in rng.sample([2, 3, 4, 7, 11, 12, 13, 32, 37, 41, 42, 49], rng.choice([0, 0, 1, 2])):
        req.pop(n, None)
    if rng.random() < .15:
        req.pop(53, None)
    if rng.random() < .15:
        req.pop(64, None)
    if rng.random() < .10 and 4 in req:
        req[4] = "00000001000X"
    if rng.random() < .08 and 3 in req:
        req[3] = "00000"
    if rng.random() < .05 and 49 in req:
        req[49] = "5860"
    if rng.random() < .10 and 2 in req:
        req[2] = "5000001111111111"
    if rng.random() < .10:
        req[14] = rng.choice(["2501", "2613", "2712"])
    if rng.random() < .05:
        req[99] = "XX"
    prefix = {2: rng.choice(["XX", "25", "14"])} if (2 in req and rng.random() < .05) else None
    raw_req = build("0200", req, strict=False, prefix_override=prefix)
    if rng.random() < .05:
        raw_req = raw_req[:4] + "Z" * 16 + raw_req[20:]

    kind = rng.choice(["none", "normal", "normal", "normal", "garbled", "no39", "stan", "wrong_mti"])
    raw_resp = None
    if kind == "normal":
        raw_resp = build("0210", with_(RESP_0210, {39: rng.choice(["00", "30", "51", "55", "63", "68", "91", "92", "94", "96", "05", "ZZ"])}))
    elif kind == "garbled":
        raw_resp = "0210" + "garbage"
    elif kind == "no39":
        raw_resp = build("0210", without(RESP_0210, 39))
    elif kind == "stan":
        raw_resp = build("0210", with_(RESP_0210, {11: "000999"}))
    elif kind == "wrong_mti":
        raw_resp = build("0810", {7: "1125143000", 11: "000123", 39: "00", 70: "301"})
    return Trace.from_raw(raw_req, raw_resp, rng.choice([None, 100, 29999, 30000, 60000]))


# hand-written restatement of the spec, independent of rules.py / signatures.py
REQ_FAULTS = {"FIELD_LENGTH_VIOLATION", "FIELD_CHARSET_VIOLATION", "MESSAGE_TRUNCATED", "MESSAGE_TRAILING_DATA",
              "MESSAGE_LENGTH_INCONSISTENT",
              "MISSING_MANDATORY_FIELD", "DEPENDENCY_VIOLATED", "MAC_ABSENT", "UNSUPPORTED_MTI", "MTI_UNREADABLE",
              "BITMAP_UNREADABLE", "EXPIRY_INVALID", "REVERSAL_INCONSISTENT"}


def fires(sig, facts):
    def hit(p, f):
        return f.name == p.name and (p.side is None or f.side == p.side) and (p.field is None or f.field == p.field) \
               and (p.value is None or f.value == p.value) and (p.source is None or f.source == p.source)
    return all(any(hit(p, f) for f in facts) for p in sig.requires) and not any(hit(p, f) for p in sig.forbids for f in facts)


class IntegrationProperties(unittest.TestCase):
    def test_pipeline_invariants_on_random_traces(self):
        rng = random.Random(11)
        for i in range(3000):
            t = random_trace(rng)
            findings = validate(t, today=TODAY)
            r = run_rules_on_trace(t, today=TODAY)
            names = {f.name for f in r.facts}
            raw = {(f.kind.value, f.side.value) for f in findings}

            # derived facts agree with an independent restatement
            self.assertEqual("SILENT" in names, ("NO_RESPONSE", "trace") in raw, i)
            self.assertEqual("REQUEST_FAULT_PRESENT" in names, any(k in REQ_FAULTS and s == "request" for k, s in raw), i)
            approved = any(f.kind == K.RESPONSE_CODE and f.value == "00" for f in findings)
            self.assertEqual("APPROVED" in names, approved, i)
            self.assertEqual("CONFLICTING_EVIDENCE" in names, approved and "REQUEST_FAULT_PRESENT" in names, i)

            # the set of fired signatures equals an independent re-evaluation of the table
            fired = {s.signature_id for s in r.supports}
            expected = {s.id for s in SIGNATURES if fires(s, r.facts)}
            self.assertEqual(fired, expected, i)

            # structure of the result
            scores = [h.score for h in r.hypotheses]
            self.assertTrue(all(0 < s < 1 for s in scores), i)
            self.assertEqual(scores, sorted(scores, reverse=True), i)
            self.assertEqual({h.cls for h in r.hypotheses}, {s.cls for s in r.supports}, i)
            for h in r.hypotheses:
                self.assertAlmostEqual(h.score, 1 - math.prod(1 - s.weight for s in h.supports))
                self.assertTrue(h.supports and all(s.cls == h.cls for s in h.supports), i)
                for s in h.supports:
                    self.assertTrue(set(s.evidence) <= r.facts)
            for fact, d in r.provenance.items():
                self.assertTrue(set(d.premises) <= r.facts)
            # locatable only when the request is aligned or the fault is bitmap-based (a missing field)
            if t.request.misaligned:
                self.assertFalse({f.kind.value for f in findings if f.side == Side.REQUEST} & {"FIELD_LENGTH_VIOLATION", "FIELD_CHARSET_VIOLATION"}, i)
            if r.no_failure:
                self.assertIn("APPROVED", names)
                self.assertEqual(r.hypotheses, [])

    def test_result_is_independent_of_finding_order(self):
        rng = random.Random(21)
        for _ in range(300):
            t = random_trace(rng)
            findings = validate(t, today=TODAY)
            ctx = {Ctx.REQUEST_MTI: t.request.mti} if t.request.mti else {}
            base = run_rules(findings, ctx)
            shuffled = findings[:]
            rng.shuffle(shuffled)
            other = run_rules(shuffled, ctx)
            self.assertEqual(base.facts, other.facts)
            self.assertEqual([(h.cls, h.score) for h in base.hypotheses], [(h.cls, h.score) for h in other.hypotheses])

    def test_a_clean_request_never_yields_request_side_classes(self):
        """With a clean request (all fields fine), classes 1/2/3/9/10 can come only from response codes."""
        for code in ("00", "51", "55", "54", "68", "91"):
            t = trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: code}))
            ids = {s.signature_id for s in run_rules_on_trace(t).supports}
            self.assertTrue(all(i.startswith("CODE.") for i in ids), (code, ids))


if __name__ == "__main__":
    unittest.main()
