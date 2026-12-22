import math, random, unittest
from datetime import date
from iso8583_agent.bayes import CONFIDENT_POSTERIOR, expert_model
from iso8583_agent.diagnosis import Diagnosis, diagnose
from iso8583_agent.features import FEATURES, extract_features
from iso8583_agent.rules import run_rules_on_episode
from iso8583_agent.taxonomy import FailureClass as F
from iso8583_agent.trace import Source
from tests.fixtures import (REQ_0200, REQ_0400, RESP_0210, RESP_0410, echo_probe, retry_trace, trace, with_, without)
from tests.test_rules import random_trace

TODAY = date(2026, 11, 25)
REQ_0800_FOR_TEST = {7: "1125143000", 11: "000200", 70: "301"}
RESP_0810_FOR_TEST = {7: "1125143000", 11: "000200", 39: "00", 70: "301"}
M = expert_model()


def resp(code, req=REQ_0200, **kw):
    return trace("0200", req, "0210", with_(RESP_0210, {39: code}), elapsed=200, **kw)


# one canonical DEV-world scenario per failure class
SCENARIOS = {
    F.MALFORMED_FIELD: lambda: [resp("30", with_(REQ_0200, {4: "00000001000X"}), req_strict=False)],
    F.MISSING_MANDATORY_FIELD: lambda: [resp("30", without(REQ_0200, 4))],
    F.SECURITY_MAC_FAILURE: lambda: [resp("63")],
    F.TIMEOUT: lambda: [trace("0200", REQ_0200, elapsed=30000)],
    F.ISSUER_UNAVAILABLE: lambda: [resp("91")],
    F.INSUFFICIENT_FUNDS: lambda: [resp("51")],
    F.INVALID_PIN: lambda: [resp("55")],
    F.EXPIRED_OR_RESTRICTED_CARD: lambda: [resp("54")],
    F.REVERSAL_PROBLEM: lambda: [trace("0400", REQ_0400, "0410", with_(RESP_0410, {39: "94"}), elapsed=200)],
    F.ROUTING_FAILURE: lambda: [resp("92")],
}


class EveryClass(unittest.TestCase):
    def test_the_posterior_top_is_the_right_class_for_every_canonical_scenario(self):
        for cls, build in SCENARIOS.items():
            self.assertEqual(diagnose(build(), M).top, cls, cls.name)

    def test_and_it_agrees_with_the_rule_engine_on_all_of_them(self):
        for cls, build in SCENARIOS.items():
            self.assertEqual(diagnose(build(), M).rules.top.cls, cls, cls.name)

    def test_unambiguous_codes_are_confident_and_not_novel(self):
        for cls in (F.SECURITY_MAC_FAILURE, F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.ISSUER_UNAVAILABLE, F.ROUTING_FAILURE,
                    F.REVERSAL_PROBLEM, F.EXPIRED_OR_RESTRICTED_CARD):
            d = diagnose(SCENARIOS[cls](), M)
            self.assertTrue(d.confident, cls.name)
            self.assertFalse(d.is_novel(), cls.name)
            self.assertGreaterEqual(d.posterior.top_prob, CONFIDENT_POSTERIOR)

    def test_the_result_carries_features_rules_and_posterior(self):
        d = diagnose(SCENARIOS[F.INVALID_PIN](), M)
        self.assertIsInstance(d, Diagnosis)
        self.assertEqual(set(d.features), set(FEATURES))
        self.assertEqual(d.rules.top.cls, F.INVALID_PIN)
        self.assertAlmostEqual(sum(d.posterior.probs.values()), 1.0)
        self.assertEqual(d.surprising, ())


class DoubleCountingIsGone(unittest.TestCase):
    def test_one_cause_that_trips_two_rules_gives_the_same_posterior(self):
        """Step 3's noisy-OR scored 'missing 53' at 0.80 and 'missing 53 and 64' at 0.96 for one cause.
        As a feature both are SECURITY_DATA_MISSING, so the posterior is identical."""
        one = diagnose([trace("0200", without(REQ_0200, 53), elapsed=30000)], M)
        two = diagnose([trace("0200", without(REQ_0200, 53, 64), elapsed=30000)], M)
        self.assertEqual(one.features, two.features)
        self.assertEqual(one.posterior.probs, two.posterior.probs)
        self.assertEqual(one.top, F.SECURITY_MAC_FAILURE)

    def test_unrelated_extra_evidence_no_longer_creates_a_near_tie(self):
        d = diagnose([resp("30", without(REQ_0200, 4, 53, 64))], M)
        self.assertEqual(d.top, F.MISSING_MANDATORY_FIELD)
        self.assertGreater(d.posterior.margin, 0.9)


class Explaining(unittest.TestCase):
    def test_a_faulty_request_explains_the_silence(self):
        d = diagnose([trace("0200", without(REQ_0200, 4), elapsed=30000)], M)
        self.assertEqual(d.top, F.MISSING_MANDATORY_FIELD)
        self.assertGreater(d.posterior.probs[F.MISSING_MANDATORY_FIELD], 0.8)

    def test_the_wait_matters(self):
        timeout = diagnose([trace("0200", REQ_0200, elapsed=30000)], M).posterior.probs
        early = diagnose([trace("0200", REQ_0200, elapsed=100)], M).posterior.probs
        self.assertGreater(timeout[F.TIMEOUT], early[F.TIMEOUT])

    def test_ambiguous_code_is_shared_not_novel(self):
        d = diagnose([resp("05")], M)
        top3 = [c for c, _ in d.posterior.ranking[:3]]
        self.assertEqual(set(top3), {F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD})
        self.assertFalse(d.confident)
        self.assertFalse(d.is_novel())
        self.assertTrue(d.is_novel(probes_exhausted=True))          # nothing left to probe and still not confident


class Probes(unittest.TestCase):
    def setUp(self):
        self.orig = trace("0200", REQ_0200, elapsed=30000)

    def test_echo_failure_moves_belief_to_the_issuer_or_switch(self):
        base = diagnose([self.orig], M).posterior.probs
        failed = diagnose([self.orig, echo_probe(answered=False)], M)
        self.assertEqual(failed.top, F.ISSUER_UNAVAILABLE)
        self.assertGreater(failed.posterior.probs[F.ISSUER_UNAVAILABLE], base[F.ISSUER_UNAVAILABLE])
        self.assertLess(failed.posterior.probs[F.TIMEOUT], base[F.TIMEOUT])

    def test_echo_ok_moves_belief_towards_a_transient_timeout(self):
        base = diagnose([self.orig], M).posterior.probs
        ok = diagnose([self.orig, echo_probe("00")], M).posterior.probs
        self.assertGreater(ok[F.TIMEOUT], base[F.TIMEOUT])
        self.assertLess(ok[F.ISSUER_UNAVAILABLE], base[F.ISSUER_UNAVAILABLE])

    def test_updating_the_original_posterior_with_the_probe_equals_diagnosing_the_whole_episode(self):
        before = diagnose([self.orig], M)
        episode = [self.orig, echo_probe(answered=False)]
        after = diagnose(episode, M)
        stepped = M.update_posterior(before.posterior, {"echo": after.features["echo"]})
        for c in F:
            self.assertAlmostEqual(stepped.probs[c], after.posterior.probs[c], places=12)

    def test_only_the_probe_features_change_when_a_probe_arrives(self):
        a = diagnose([self.orig], M).features
        b = diagnose([self.orig, echo_probe("00")], M).features
        self.assertEqual({k for k in a if a[k] != b[k]}, {"echo"})

    def test_retry_has_no_effect_until_the_model_has_learned_what_it_means(self):
        base = diagnose([self.orig], M).posterior.probs
        for retry in (retry_trace("00"), retry_trace("91")):
            after = diagnose([self.orig, retry], M).posterior.probs
            for c in F:
                self.assertAlmostEqual(after[c], base[c], places=12)

    def test_a_probes_unknown_code_counts_as_a_failed_echo_and_is_logged_by_the_rules_not_the_posterior(self):
        d = diagnose([self.orig, echo_probe("ZZ")], M)
        self.assertEqual(d.features["echo"], "FAILED")
        self.assertEqual(d.surprising, ())                                   # the echo feature absorbs it
        self.assertEqual([(f.name, f.source, f.value) for f in d.rules.novelty_signals], [("KB_GAP", "probe", "ZZ")])
        self.assertEqual(d.top, F.ISSUER_UNAVAILABLE)

    def test_a_clean_echo_is_not_novel(self):
        self.assertFalse(diagnose([self.orig, echo_probe("00")], M).is_novel())


class Novelty(unittest.TestCase):
    def test_unknown_codes_are_novel_even_when_the_posterior_looks_decided(self):
        for code in ("ZZ", "A0"):
            d = diagnose([resp(code)], M)
            self.assertEqual(d.surprising, (("response", "CODE_UNKNOWN"),), code)
            self.assertTrue(d.is_novel(), code)
            self.assertTrue(d.is_novel(probes_exhausted=True), code)

    def test_an_unknown_field_is_novel_even_when_the_diagnosis_is_otherwise_confident(self):
        """Found while preparing calibration: the rules saw KB_GAP but the Bayes novelty test did not."""
        t = trace("0200", with_(REQ_0200, {99: "XX"}), "0210", with_(RESP_0210, {39: "55"}), elapsed=200, req_strict=False)
        d = diagnose([t], M)
        self.assertEqual(d.top, F.INVALID_PIN)
        self.assertTrue(d.confident)
        self.assertEqual(d.surprising, (("fields", "UNKNOWN_FIELD"),))
        self.assertTrue(d.is_novel())

    def test_an_unknown_field_in_a_probe_is_not_novelty_for_the_original(self):
        orig = trace("0200", REQ_0200, elapsed=30000)
        probe = trace("0800", with_(REQ_0800_FOR_TEST, {99: "XX"}), "0810", RESP_0810_FOR_TEST, source=Source.PROBE, req_strict=False)
        self.assertEqual(diagnose([orig, probe], M).surprising, ())

    def test_confident_diagnoses_stay_confident_after_probes_run_out(self):
        d = diagnose(SCENARIOS[F.INVALID_PIN](), M)
        self.assertFalse(d.is_novel(probes_exhausted=True))

    def test_novel_means_surprising_or_exhausted_and_unsure(self):
        rng = random.Random(77)
        for _ in range(500):
            d = diagnose([random_trace(rng)], M, today=TODAY)
            self.assertEqual(d.is_novel(False), bool(d.surprising) and not d.no_failure)
            self.assertEqual(d.is_novel(True), (bool(d.surprising) or not d.confident) and not d.no_failure)

    def test_an_approved_transaction_has_no_failure_and_is_never_novel(self):
        d = diagnose([trace("0200", REQ_0200, "0210", RESP_0210)], M)
        self.assertTrue(d.no_failure)
        self.assertFalse(d.is_novel(False))
        self.assertFalse(d.is_novel(True))                 # not confident of any failure class, and rightly so

    def test_a_failure_is_not_a_no_failure(self):
        self.assertFalse(diagnose([resp("55")], M).no_failure)
        self.assertFalse(diagnose([trace("0200", REQ_0200)], M).no_failure)

    def test_a_learned_code_stops_being_novel(self):
        learner = M.copy()
        evidence = diagnose([resp("A0")], learner).features
        for _ in range(40):
            learner.update_labeled(evidence, F.SECURITY_MAC_FAILURE)
        d = diagnose([resp("A0")], learner)
        self.assertEqual(d.surprising, ())
        self.assertEqual(d.top, F.SECURITY_MAC_FAILURE)
        self.assertTrue(diagnose([resp("A0")], M).is_novel())          # the frozen model still calls it novel


class HeldOutBehaviour(unittest.TestCase):
    """Known limits on the TEST world: the expert model shares the rules' DEV beliefs."""

    def test_a_timeout_answered_with_code_96_looks_like_an_unavailable_issuer(self):
        self.assertEqual(diagnose([resp("96")], M).top, F.ISSUER_UNAVAILABLE)

    def test_a_generic_decline_is_ambiguous_between_the_three_decline_classes(self):
        self.assertFalse(diagnose([resp("05")], M).confident)


class Explanation(unittest.TestCase):
    def test_evidence_is_ranked_by_strength_and_defaults_to_the_runner_up(self):
        d = diagnose([resp("55")], M)
        ev = d.evidence_for(M, F.INVALID_PIN)
        self.assertEqual(ev[0][0], "response")
        self.assertEqual(ev[0][1], "CODE_55")
        self.assertEqual([abs(x[2]) for x in ev], sorted((abs(x[2]) for x in ev), reverse=True))
        runner_up = d.posterior.ranking[1][0]
        self.assertEqual(ev, d.evidence_for(M, F.INVALID_PIN, versus=runner_up))

    def test_equal_strength_evidence_is_listed_alphabetically_by_feature(self):
        from iso8583_agent.rules import run_rules
        m = expert_model()
        for feature, (hi, lo) in (("late", ("LATE", "ON_TIME")), ("bin", ("UNKNOWN", "KNOWN"))):
            m.counts[F.TIMEOUT][feature][hi], m.counts[F.TIMEOUT][feature][lo] = 3.0, 1.0
            m.counts[F.ROUTING_FAILURE][feature][hi], m.counts[F.ROUTING_FAILURE][feature][lo] = 1.0, 3.0
        feats = {"late": "LATE", "bin": "UNKNOWN"}
        d = Diagnosis(feats, m.posterior(feats), run_rules([]), ())
        ev = d.evidence_for(m, F.TIMEOUT, versus=F.ROUTING_FAILURE)
        self.assertAlmostEqual(ev[0][2], ev[1][2])
        self.assertEqual([e[0] for e in ev], ["bin", "late"])

    def test_default_comparison_is_never_the_class_itself(self):
        d = diagnose([resp("55")], M)
        other = d.evidence_for(M, d.posterior.ranking[0][0])
        self.assertTrue(other)
        runner_up_view = d.evidence_for(M, d.posterior.ranking[1][0])
        self.assertTrue(all(isinstance(x[2], float) for x in runner_up_view))

    def test_the_evidence_explains_the_posterior_log_odds(self):
        d = diagnose([resp("05")], M)
        a, b = d.posterior.ranking[0][0], d.posterior.ranking[1][0]
        total = sum(x[2] for x in d.evidence_for(M, a, versus=b))
        self.assertAlmostEqual(total + math.log(M.prior()[a] / M.prior()[b]),
                               math.log(d.posterior.probs[a] / d.posterior.probs[b]), places=12)


class Arguments(unittest.TestCase):
    def test_an_episode_needs_one_original(self):
        with self.assertRaises(ValueError):
            diagnose([], M)
        with self.assertRaises(ValueError):
            diagnose([echo_probe("00")], M)

    def test_today_and_timeout_are_passed_through(self):
        t = trace("0200", with_(REQ_0200, {14: "2501"}), "0210", with_(RESP_0210, {39: "30"}), elapsed=200)
        self.assertIsNone(diagnose([t], M).features["card"])
        self.assertEqual(diagnose([t], M, today=TODAY).features["card"], "EXPIRED")
        silent = trace("0200", REQ_0200, elapsed=5000)
        self.assertEqual(diagnose([silent], M).features["response"], "SILENT_EARLY")
        self.assertEqual(diagnose([silent], M, timeout_ms=4000).features["response"], "SILENT_TIMEOUT")


class Properties(unittest.TestCase):
    def test_random_traces(self):
        rng = random.Random(123)
        for _ in range(1500):
            t = random_trace(rng)
            d = diagnose([t], M, today=TODAY)
            self.assertAlmostEqual(sum(d.posterior.probs.values()), 1.0)
            self.assertTrue(all(0.0 < p < 1.0 for p in d.posterior.probs.values()))
            self.assertEqual(d.confident, d.posterior.top_prob >= CONFIDENT_POSTERIOR)
            observed = {f for f, v in d.features.items() if v is not None}
            self.assertTrue({f for f, _ in d.surprising} <= observed)
            self.assertEqual(d.top, d.posterior.ranking[0][0])
            self.assertEqual(d.features, extract_features([t], run_rules_on_episode([t], today=TODAY), TODAY))


if __name__ == "__main__":
    unittest.main()
