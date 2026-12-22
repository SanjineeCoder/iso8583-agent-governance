"""Evidence from several exchanges (original / probe / retry) must stay separate."""
import unittest
from unittest import mock

from iso8583_agent import rules as rules_module
from iso8583_agent.facts import Ctx, Derived, Fact
from iso8583_agent.facts import Pattern
from iso8583_agent.rules import CONFIDENT_SCORE, run_rules, run_rules_on_episode, run_rules_on_trace
from iso8583_agent.signatures import Signature
from iso8583_agent.taxonomy import FailureClass as F
from iso8583_agent.trace import Source, Trace
from iso8583_agent.validator import Finding, FindingKind, Side, validate
from tests.fixtures import (REQ_0200, REQ_0400, REQ_0800, RESP_0210, RESP_0410, RESP_0810, echo_probe, retry_trace,
                            trace, with_, without)

ORIG, PROBE, RETRY = Source.ORIGINAL, Source.PROBE, Source.RETRY


def silent(elapsed=30000, req=REQ_0200, **kw):
    return trace("0200", req, elapsed=elapsed, **kw)


def scores(r):
    return {h.cls: round(h.score, 4) for h in r.hypotheses}


def names(r, source=None):
    return {f.name for f in r.facts if source is None or f.source == source}


class ProbeIsNotTheOriginal(unittest.TestCase):
    """The collision found in the step 3 review: an echo's 00 used to look like the original being approved."""

    def test_echo_00_is_not_approval_of_the_original(self):
        r = run_rules_on_episode([silent(), echo_probe("00")])
        self.assertNotIn(Fact.of(Derived.APPROVED, source=ORIG), r.facts)
        self.assertNotIn("APPROVED", names(r))
        self.assertFalse(r.no_failure)
        self.assertEqual(r.echo, "ok")
        self.assertIn(Fact.of(Derived.SILENT, source=ORIG), r.facts)

    def test_low_level_merge_of_tagged_findings_gives_the_same_facts(self):
        orig, echo = silent(), echo_probe("00")
        merged = run_rules(validate(orig) + validate(echo),
                           context_facts=[Fact.of(Ctx.REQUEST_MTI, value="0200", source=ORIG),
                                          Fact.of(Ctx.REQUEST_MTI, value="0800", source=PROBE)])
        self.assertEqual(merged.facts, run_rules_on_episode([orig, echo]).facts)

    def test_a_malformed_probe_request_is_not_a_fault_of_the_original(self):
        bad_probe = trace("0800", without(REQ_0800, 11), "0810", RESP_0810, source=PROBE)
        r = run_rules_on_episode([silent(), bad_probe])
        self.assertNotIn("REQUEST_FAULT_PRESENT", names(r, "original"))
        self.assertEqual(scores(r), scores(run_rules_on_episode([silent(), echo_probe("00")])))

    def test_a_declined_probe_does_not_become_evidence_about_the_original(self):
        r = run_rules_on_episode([silent(), echo_probe("51")])
        self.assertNotIn(F.INSUFFICIENT_FUNDS, [h.cls for h in r.hypotheses])
        self.assertEqual(r.echo, "failed")

    def test_unknown_code_in_a_probe_is_a_novelty_signal_that_remembers_its_source(self):
        r = run_rules_on_episode([silent(), echo_probe("ZZ")])
        gaps = [f for f in r.novelty_signals if f.name == "KB_GAP"]
        self.assertEqual([(f.source, f.value) for f in gaps], [("probe", "ZZ")])

    def test_silent_fact_is_stamped_original_and_late_rule_does_not_fire_on_silence(self):
        """Regression: SILENT used to carry no source, so no silence row matched and S4.late fired instead."""
        r = run_rules_on_trace(silent())
        self.assertIn(Fact.of(Derived.SILENT, source=ORIG), r.facts)
        self.assertNotIn(Fact.of(Derived.SILENT), r.facts)
        self.assertNotIn("S4.late", {s.signature_id for s in r.supports})
        self.assertEqual(scores(r), {F.TIMEOUT: 0.75, F.ISSUER_UNAVAILABLE: 0.45})


class EchoOutcome(unittest.TestCase):
    def test_baseline_silence(self):
        self.assertEqual(scores(run_rules_on_trace(silent())), {F.TIMEOUT: 0.75, F.ISSUER_UNAVAILABLE: 0.45})

    def test_echo_ok_points_to_a_transient_timeout_but_not_to_certainty(self):
        r = run_rules_on_episode([silent(), echo_probe("00")])
        self.assertEqual(scores(r), {F.TIMEOUT: 0.9, F.ISSUER_UNAVAILABLE: 0.25})     # the issuer may still be down
        self.assertAlmostEqual(r.margin, 0.65)

    def test_echo_failure_points_to_the_switch_being_down(self):
        for probe in (echo_probe("91"), echo_probe(answered=False), echo_probe("ZZ")):
            r = run_rules_on_episode([silent(), probe])
            self.assertEqual(r.echo, "failed")
            self.assertEqual(r.top.cls, F.ISSUER_UNAVAILABLE)
            self.assertEqual(scores(r)[F.ISSUER_UNAVAILABLE], 0.835)
            self.assertEqual(scores(r)[F.TIMEOUT], 0.25)                               # unlikely, not impossible

    def test_echo_resolves_the_deliberately_hard_pair(self):
        base = run_rules_on_trace(silent())
        self.assertLess(base.margin, 0.5)
        for probe in (echo_probe("00"), echo_probe(answered=False)):
            self.assertGreater(run_rules_on_episode([silent(), probe]).margin, base.margin)

    def test_echo_does_nothing_when_the_original_was_not_silent(self):
        orig = trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "05"}))
        self.assertEqual(scores(run_rules_on_episode([orig, echo_probe("00")])), scores(run_rules_on_trace(orig)))

    def test_a_probe_that_is_not_an_echo_is_not_treated_as_one(self):
        not_echo = trace("0200", REQ_0200, "0210", RESP_0210, source=PROBE)
        r = run_rules_on_episode([silent(), not_echo])
        self.assertIsNone(r.echo)
        self.assertEqual(scores(r), scores(run_rules_on_trace(silent())))

    def test_echo_facts_carry_the_probe_source_and_derivation(self):
        r = run_rules_on_episode([silent(), echo_probe("00")])
        fact = Fact.of(Derived.ECHO_OK, source=PROBE)
        self.assertIn(fact, r.facts)
        self.assertEqual(r.provenance[fact].rule_id, "D.echo")
        self.assertIn("REQUEST_MTI", {f.name for f in r.provenance[fact].premises})

    def test_no_probe_means_no_echo_result(self):
        self.assertIsNone(run_rules_on_trace(silent()).echo)


class RetryOutcome(unittest.TestCase):
    """Retry outcomes are recorded as facts for step 5 (what a retry means depends on the action taken, e.g.
    after a repair). The rules deliberately do not score them."""

    def test_retry_outcomes_are_facts_but_do_not_change_scores(self):
        base = scores(run_rules_on_trace(silent()))
        for retry, expected in ((retry_trace("00"), "approved"), (retry_trace("91"), "failed"),
                                (retry_trace(answered=False), "failed")):
            r = run_rules_on_episode([silent(), retry])
            self.assertEqual(r.retry, expected)
            self.assertEqual(scores(r), base)
            self.assertFalse(r.no_failure)

    def test_a_retry_decline_is_not_evidence_about_the_original(self):
        r = run_rules_on_episode([silent(), retry_trace("51")])
        self.assertNotIn(F.INSUFFICIENT_FUNDS, [h.cls for h in r.hypotheses])

    def test_retry_approval_is_not_approval_of_the_original(self):
        r = run_rules_on_episode([silent(), retry_trace("00")])
        self.assertNotIn(Fact.of(Derived.APPROVED, source=ORIG), r.facts)
        self.assertIn(Fact.of(Derived.RETRY_APPROVED, source=RETRY), r.facts)

    def test_probe_and_retry_together(self):
        r = run_rules_on_episode([silent(), echo_probe("00"), retry_trace("00")])
        self.assertEqual((r.echo, r.retry), ("ok", "approved"))


class EpisodeArguments(unittest.TestCase):
    def test_needs_exactly_one_original(self):
        with self.assertRaises(ValueError):
            run_rules_on_episode([])
        with self.assertRaises(ValueError):
            run_rules_on_episode([echo_probe("00")])
        with self.assertRaises(ValueError):
            run_rules_on_episode([silent(), silent()])

    def test_at_most_one_trace_per_source_and_the_error_names_it(self):
        with self.assertRaises(ValueError) as cm:
            run_rules_on_episode([silent(), echo_probe("00"), echo_probe("91")])
        self.assertIn("probe", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            run_rules_on_episode([silent(), retry_trace("00"), retry_trace("91")])
        self.assertIn("retry", str(cm.exception))

    def test_trace_order_does_not_matter(self):
        a, e, r = silent(), echo_probe("00"), retry_trace("00")
        self.assertEqual(run_rules_on_episode([a, e, r]).facts, run_rules_on_episode([r, e, a]).facts)

    def test_single_trace_wrapper_is_an_episode_of_one(self):
        t = silent()
        self.assertEqual(run_rules_on_trace(t).facts, run_rules_on_episode([t]).facts)

    def test_accepts_any_iterable(self):
        self.assertEqual(scores(run_rules_on_episode(iter([silent()]))), scores(run_rules_on_trace(silent())))


class ContextIsPerSource(unittest.TestCase):
    def test_request_mti_context_carries_each_traces_source(self):
        r = run_rules_on_episode([silent(), echo_probe("00"), retry_trace("00")])
        ctx = {(f.source, f.value) for f in r.facts if f.name == "REQUEST_MTI"}
        self.assertEqual(ctx, {("original", "0200"), ("probe", "0800"), ("retry", "0200")})

    def test_an_unreadable_request_mti_yields_no_context_fact(self):
        r = run_rules_on_episode([Trace.from_raw("garbage", None, 30000)])
        self.assertNotIn("REQUEST_MTI", {f.name for f in r.facts})

    def test_a_retrys_mti_cannot_trigger_the_reversal_rule_for_the_original(self):
        orig = trace("0200", REQ_0200, "0210", with_(RESP_0210, {11: "000999"}))
        retry_as_reversal = trace("0400", REQ_0400, "0410", RESP_0410, source=RETRY)
        r = run_rules_on_episode([orig, retry_as_reversal])
        self.assertNotIn(F.REVERSAL_PROBLEM, [h.cls for h in r.hypotheses])

    def test_reversal_rule_works_through_the_episode_api_and_the_low_level_context_path(self):
        t = trace("0400", REQ_0400, "0410", with_(RESP_0410, {11: "000999"}))
        self.assertEqual(run_rules_on_trace(t).top.cls, F.REVERSAL_PROBLEM)
        low = run_rules(validate(t), context={Ctx.REQUEST_MTI: "0400"})          # source-less context used to be ignored
        self.assertEqual(low.top.cls, F.REVERSAL_PROBLEM)
        self.assertEqual(run_rules(validate(t)).hypotheses, [])                    # no MTI context: rule cannot fire


class TooEarly(unittest.TestCase):
    def test_short_known_wait_is_too_early_not_a_timeout(self):
        r = run_rules_on_trace(silent(elapsed=100))
        self.assertTrue(r.too_early)
        self.assertEqual(scores(r), {F.TIMEOUT: 0.20, F.ISSUER_UNAVAILABLE: 0.15})

    def test_unknown_wait_is_not_too_early(self):
        r = run_rules_on_trace(silent(elapsed=None))
        self.assertFalse(r.too_early)
        self.assertEqual(scores(r), {F.TIMEOUT: 0.50, F.ISSUER_UNAVAILABLE: 0.40})

    def test_threshold_boundary(self):
        self.assertTrue(run_rules_on_trace(silent(elapsed=29999)).too_early)
        r = run_rules_on_trace(silent(elapsed=30000))
        self.assertFalse(r.too_early)
        self.assertEqual(r.top.score, 0.75)

    def test_a_response_means_nothing_is_too_early(self):
        t = trace("0200", REQ_0200, "0210", RESP_0210, elapsed=100)
        self.assertFalse(run_rules_on_trace(t).too_early)

    def test_still_waiting_comes_from_silence_plus_a_below_threshold_wait(self):
        r = run_rules_on_trace(silent(elapsed=100))
        d = r.provenance[Fact.of(Derived.STILL_WAITING, source=ORIG)]
        self.assertEqual(d.rule_id, "D.still_waiting")
        self.assertEqual({f.name for f in d.premises}, {"SILENT", "WAIT_BELOW_TIMEOUT"})

    def test_a_faulty_request_explains_the_silence_even_when_it_is_too_early(self):
        r = run_rules_on_trace(silent(elapsed=100, req=without(REQ_0200, 4)))
        self.assertEqual(r.top.cls, F.MISSING_MANDATORY_FIELD)
        self.assertLessEqual(scores(r)[F.TIMEOUT], 0.30)


class Unexplained(unittest.TestCase):
    def test_unknown_code_answered_promptly(self):
        self.assertTrue(run_rules_on_trace(trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "ZZ"}), elapsed=200)).unexplained)

    def test_unknown_code_plus_only_weak_evidence_is_still_unexplained(self):
        """Regression for the review finding: ZZ answered after 45 s used to be forced to TIMEOUT 0.50."""
        r = run_rules_on_trace(trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "ZZ"}), elapsed=45000))
        self.assertEqual(scores(r), {F.TIMEOUT: 0.5})
        self.assertLess(r.top.score, CONFIDENT_SCORE)
        self.assertTrue(r.unexplained)

    def test_unknown_code_plus_strong_evidence_is_explained_but_stays_novel(self):
        r = run_rules_on_trace(trace("0200", without(REQ_0200, 4), "0210", with_(RESP_0210, {39: "A0"})))
        self.assertGreaterEqual(r.top.score, CONFIDENT_SCORE)
        self.assertFalse(r.unexplained)
        self.assertEqual([f.name for f in r.novelty_signals], ["KB_GAP"])

    def test_a_top_score_exactly_at_the_confidence_bar_counts_as_explained(self):
        """S1.expiry alone scores 0.60. With the bar set to exactly that, an unknown response code beside it leaves the
        trace explained (the bar is 'below', not 'at or below'); one notch higher it is unexplained."""
        t = trace("0200", with_(REQ_0200, {14: "2613"}), "0210", with_(RESP_0210, {39: "ZZ"}))
        r = run_rules_on_trace(t)
        self.assertEqual(scores(r), {F.MALFORMED_FIELD: 0.6})
        self.assertEqual([f.name for f in r.novelty_signals], ["KB_GAP"])
        for bar, expected in ((0.6, False), (0.61, True)):
            with mock.patch.object(rules_module, "CONFIDENT_SCORE", bar):
                self.assertEqual(r.unexplained, expected, bar)

    def test_float_noise_below_the_bar_does_not_make_a_trace_unexplained(self):
        """noisy_or([0.45]) is 0.44999999999999996: a score that IS the bar must count as at the bar."""
        from iso8583_agent.rules import Hypothesis, RuleResult, noisy_or
        score = noisy_or([0.45])
        self.assertLess(score, 0.45)
        gap = frozenset({Fact.of(Derived.KB_GAP)})
        r = RuleResult(gap, {}, [Hypothesis(F.TIMEOUT, score, ())])
        with mock.patch.object(rules_module, "CONFIDENT_SCORE", 0.45):
            self.assertFalse(r.unexplained)
        with mock.patch.object(rules_module, "CONFIDENT_SCORE", 0.46):
            self.assertTrue(r.unexplained)

    def test_weak_evidence_without_a_kb_gap_is_not_unexplained(self):
        r = run_rules_on_trace(silent(elapsed=None))
        self.assertLess(r.top.score, CONFIDENT_SCORE)
        self.assertFalse(r.unexplained)

    def test_approved_is_never_unexplained(self):
        self.assertFalse(run_rules_on_trace(trace("0200", REQ_0200, "0210", RESP_0210)).unexplained)
        r = run_rules_on_trace(trace("0200", with_(REQ_0200, {99: "XX"}), "0210", RESP_0210, req_strict=False))
        self.assertTrue(r.no_failure)
        self.assertFalse(r.unexplained)

    def test_nothing_at_all_is_unexplained(self):
        self.assertTrue(run_rules([]).unexplained)


class TieTolerance(unittest.TestCase):
    """Scores equal to 9 decimals are ties (float noise must not decide a ranking); order is then by class number."""
    FINDING = Finding(FindingKind.NO_RESPONSE, Side.TRACE)

    def rules(self, w_low_class, w_high_class):
        pat = (Pattern("NO_RESPONSE"),)
        return (Signature("A", F.INSUFFICIENT_FUNDS, w_low_class, pat), Signature("B", F.INVALID_PIN, w_high_class, pat))

    def test_scores_within_1e_9_tie_and_fall_back_to_class_number(self):
        r = run_rules([self.FINDING], signatures=self.rules(0.5, 0.5 + 3e-10))
        self.assertEqual([h.cls for h in r.hypotheses], [F.INSUFFICIENT_FUNDS, F.INVALID_PIN])
        self.assertEqual(r.tied_top, [F.INSUFFICIENT_FUNDS, F.INVALID_PIN])

    def test_tie_holds_whichever_member_scores_marginally_higher(self):
        r = run_rules([self.FINDING], signatures=self.rules(0.5 + 3e-10, 0.5))
        self.assertEqual([h.cls for h in r.hypotheses], [F.INSUFFICIENT_FUNDS, F.INVALID_PIN])
        self.assertEqual(r.tied_top, [F.INSUFFICIENT_FUNDS, F.INVALID_PIN])

    def test_scores_further_apart_are_not_ties(self):
        r = run_rules([self.FINDING], signatures=self.rules(0.5, 0.5 + 3e-6))
        self.assertEqual([h.cls for h in r.hypotheses], [F.INVALID_PIN, F.INSUFFICIENT_FUNDS])
        self.assertEqual(r.tied_top, [F.INVALID_PIN])


class MarginEdges(unittest.TestCase):
    def test_margin_with_zero_one_and_two_hypotheses(self):
        self.assertEqual(run_rules([]).margin, 0.0)
        one = run_rules_on_trace(trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "55"})))
        self.assertEqual(len(one.hypotheses), 1)
        self.assertAlmostEqual(one.margin, 0.85)
        two = run_rules_on_trace(silent())
        self.assertAlmostEqual(two.margin, 0.30)

    def test_tied_top_is_empty_without_hypotheses(self):
        self.assertEqual(run_rules([]).tied_top, [])


if __name__ == "__main__":
    unittest.main()
