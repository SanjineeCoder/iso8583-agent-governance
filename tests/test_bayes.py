import math, random, unittest
from iso8583_agent import bayes
from iso8583_agent.bayes import (ALPHA, CLASSES, CONFIDENT_POSTERIOR, EXPLAINED_MIN, STRENGTH, NaiveBayes, Posterior,
                                 expert_model)
from iso8583_agent.features import FEATURES
from iso8583_agent.knowledgebase import RESPONSE_CODES
from iso8583_agent.taxonomy import FailureClass as F

N_RESP = len(FEATURES["response"])
ROW = STRENGTH + ALPHA * N_RESP          # every expert row sums to STRENGTH (a probability profile) plus smoothing


def lik(model, cls, feature, value):
    return model.likelihood(cls, feature, value)


class ExpertTables(unittest.TestCase):
    def setUp(self):
        self.m = expert_model()

    def test_shape_and_normalisation(self):
        self.assertEqual(set(self.m.counts), set(F))
        for c in CLASSES:
            for f, values in FEATURES.items():
                probs = [lik(self.m, c, f, v) for v in values]
                self.assertAlmostEqual(sum(probs), 1.0, places=12)
                self.assertTrue(all(p > 0 for p in probs), (c.name, f))

    def test_prior_is_uniform_and_sums_to_one(self):
        self.assertAlmostEqual(sum(self.m.prior().values()), 1.0)
        self.assertEqual({round(p, 12) for p in self.m.prior().values()}, {0.1})

    def test_hand_derived_response_likelihoods(self):
        """P(CODE_55 | INVALID_PIN): rest .98, 2% to unknown/unreadable, the remainder split over the class's 3 codes."""
        expected = (STRENGTH * .98 * .98 / 3 + ALPHA) / ROW
        self.assertAlmostEqual(lik(self.m, F.INVALID_PIN, "response", "CODE_55"), expected)
        self.assertAlmostEqual(lik(self.m, F.INVALID_PIN, "response", "CODE_05"), expected)
        self.assertAlmostEqual(lik(self.m, F.INSUFFICIENT_FUNDS, "response", "CODE_55"), ALPHA / ROW)   # no belief: floor only

    def test_hand_derived_silence_and_late_approval(self):
        self.assertAlmostEqual(lik(self.m, F.TIMEOUT, "response", "SILENT_TIMEOUT"), (STRENGTH * .85 * .6 + ALPHA) / ROW)
        self.assertAlmostEqual(lik(self.m, F.TIMEOUT, "response", "SILENT_EARLY"), (STRENGTH * .85 * .1 + ALPHA) / ROW)
        self.assertAlmostEqual(lik(self.m, F.TIMEOUT, "response", "CODE_00"), (STRENGTH * .15 * .05 + ALPHA) / ROW)
        self.assertAlmostEqual(lik(self.m, F.TIMEOUT, "response", "CODE_68"), (STRENGTH * .15 * .93 + ALPHA) / ROW)

    def test_each_code_is_most_likely_under_a_class_the_kb_associates_with_it(self):
        for code, info in RESPONSE_CODES.items():
            if not info.classes:
                continue
            best = max(CLASSES, key=lambda c: lik(self.m, c, "response", f"CODE_{code}"))
            self.assertIn(best, info.classes, code)

    def test_single_class_codes_point_at_their_class(self):
        expected = {"51": F.INSUFFICIENT_FUNDS, "55": F.INVALID_PIN, "63": F.SECURITY_MAC_FAILURE, "68": F.TIMEOUT,
                    "75": F.INVALID_PIN, "91": F.ISSUER_UNAVAILABLE, "92": F.ROUTING_FAILURE, "94": F.REVERSAL_PROBLEM,
                    "54": F.EXPIRED_OR_RESTRICTED_CARD, "13": F.MALFORMED_FIELD}
        for code, cls in expected.items():
            ranked = sorted(CLASSES, key=lambda c: -lik(self.m, c, "response", f"CODE_{code}"))
            self.assertEqual(ranked[0], cls, code)

    def test_ambiguity_is_shared_in_proportion_to_each_classs_code_set(self):
        """Code 05 belongs to classes 6 (2 codes), 7 (3 codes) and 8 (4 codes): the smaller the set, the likelier."""
        a, b, c = (lik(self.m, k, "response", "CODE_05") for k in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD))
        self.assertGreater(a, b)
        self.assertGreater(b, c)

    def test_silence_is_expected_from_timeouts_and_not_from_declines(self):
        silent = ("SILENT_TIMEOUT", "SILENT_UNKNOWN_WAIT", "SILENT_EARLY")
        mass = {c: sum(lik(self.m, c, "response", v) for v in silent) for c in CLASSES}
        self.assertEqual(max(mass, key=mass.get), F.TIMEOUT)
        for c in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD):
            self.assertLess(mass[c], 0.1)

    def test_the_unknown_code_bucket_is_explained_by_no_class(self):
        self.assertTrue(all(lik(self.m, c, "response", "CODE_UNKNOWN") < EXPLAINED_MIN for c in CLASSES))
        self.assertFalse(self.m.explained("response", "CODE_UNKNOWN"))

    def test_an_unreadable_field_is_something_no_class_explains(self):
        for c in CLASSES:
            self.assertAlmostEqual(lik(self.m, c, "fields", "UNKNOWN_FIELD"), (STRENGTH * .005 + ALPHA) / (STRENGTH + 2 * ALPHA))
        self.assertFalse(self.m.explained("fields", "UNKNOWN_FIELD"))
        self.assertTrue(self.m.explained("fields", "KNOWN"))

    def test_retry_is_uninformative_until_learned(self):
        for c in CLASSES:
            self.assertAlmostEqual(lik(self.m, c, "retry", "APPROVED"), 0.5)

    def test_smoothing_strength_flattens_or_sharpens(self):
        flat = expert_model(alpha=5.0)
        self.assertLess(lik(flat, F.INVALID_PIN, "response", "CODE_55"), lik(self.m, F.INVALID_PIN, "response", "CODE_55"))
        sharp = expert_model(strength=200.0)
        self.assertGreater(lik(sharp, F.INVALID_PIN, "response", "CODE_55"), lik(self.m, F.INVALID_PIN, "response", "CODE_55"))

    def test_structure_belief_pins(self):
        self.assertGreater(lik(self.m, F.MISSING_MANDATORY_FIELD, "structure", "MISSING_FIELD"), 0.85)
        self.assertGreater(lik(self.m, F.MALFORMED_FIELD, "structure", "FIELD_ERROR"), 0.45)
        self.assertGreater(lik(self.m, F.ROUTING_FAILURE, "structure", "UNSUPPORTED_MTI"), 0.4)
        self.assertGreater(lik(self.m, F.INVALID_PIN, "structure", "OK"), 0.9)

    def test_probe_beliefs(self):
        self.assertGreater(lik(self.m, F.ISSUER_UNAVAILABLE, "echo", "FAILED"), lik(self.m, F.TIMEOUT, "echo", "FAILED"))
        self.assertGreater(lik(self.m, F.TIMEOUT, "echo", "OK"), lik(self.m, F.ISSUER_UNAVAILABLE, "echo", "OK"))
        self.assertGreater(lik(self.m, F.TIMEOUT, "late", "LATE"), lik(self.m, F.INVALID_PIN, "late", "LATE"))

    def test_the_other_feature_beliefs(self):
        self.assertGreater(lik(self.m, F.SECURITY_MAC_FAILURE, "security", "SECURITY_DATA_MISSING"), 0.5)
        self.assertGreater(lik(self.m, F.EXPIRED_OR_RESTRICTED_CARD, "card", "EXPIRED"), 0.4)
        self.assertGreater(lik(self.m, F.ROUTING_FAILURE, "bin", "UNKNOWN"), 0.4)
        self.assertGreater(lik(self.m, F.REVERSAL_PROBLEM, "reversal", "INCONSISTENT"), 0.5)
        self.assertGreater(lik(self.m, F.REVERSAL_PROBLEM, "anomaly", "MISMATCH_REVERSAL"), 0.3)


class ModelValidation(unittest.TestCase):
    def test_constructor_rejects_bad_tables(self):
        m = expert_model()
        with self.assertRaises(ValueError):
            NaiveBayes({c: v for c, v in m.counts.items() if c != F.TIMEOUT}, m.prior_counts)
        with self.assertRaises(ValueError):
            NaiveBayes(m.counts, {c: 0.0 for c in CLASSES})
        bad = {c: {f: dict(v) for f, v in fs.items()} for c, fs in m.counts.items()}
        del bad[F.TIMEOUT]["echo"]
        with self.assertRaises(ValueError):
            NaiveBayes(bad, m.prior_counts)
        bad = {c: {f: dict(v) for f, v in fs.items()} for c, fs in m.counts.items()}
        bad[F.TIMEOUT]["echo"]["OK"] = 0.0
        with self.assertRaises(ValueError):
            NaiveBayes(bad, m.prior_counts)
        bad = {c: {f: dict(v) for f, v in fs.items()} for c, fs in m.counts.items()}
        del bad[F.TIMEOUT]["echo"]["OK"]
        with self.assertRaises(ValueError):
            NaiveBayes(bad, m.prior_counts)

    def test_constructor_copies_its_inputs(self):
        m = expert_model()
        twin = NaiveBayes(m.counts, m.prior_counts)
        twin.counts[F.TIMEOUT]["echo"]["OK"] += 100
        self.assertNotEqual(twin.counts[F.TIMEOUT]["echo"]["OK"], m.counts[F.TIMEOUT]["echo"]["OK"])

    def test_inference_rejects_unknown_features_and_values(self):
        m = expert_model()
        for call in (lambda: m.posterior({"nope": "OK"}), lambda: m.posterior({"echo": "MAYBE"}),
                     lambda: m.surprising({"nope": "OK"}), lambda: m.llr_by_feature({"echo": "MAYBE"}, F.TIMEOUT, F.INVALID_PIN),
                     lambda: m.update_labeled({"echo": "MAYBE"}, F.TIMEOUT)):
            with self.assertRaises(ValueError):
                call()


class PosteriorMath(unittest.TestCase):
    def setUp(self):
        self.m = expert_model()

    def test_no_evidence_gives_the_prior(self):
        p = self.m.posterior({})
        for c in CLASSES:
            self.assertAlmostEqual(p.probs[c], 0.1)
        self.assertAlmostEqual(p.entropy, math.log2(10))
        self.assertFalse(p.confident)

    def test_unobserved_none_equals_a_missing_key(self):
        a = self.m.posterior({"response": "CODE_55", "echo": None, "bin": None})
        b = self.m.posterior({"response": "CODE_55"})
        for c in CLASSES:
            self.assertAlmostEqual(a.probs[c], b.probs[c], places=14)

    def test_hand_derived_posterior_ratio(self):
        p = self.m.posterior({"response": "CODE_55"})
        ratio = p.probs[F.INVALID_PIN] / p.probs[F.INSUFFICIENT_FUNDS]
        self.assertAlmostEqual(ratio, (STRENGTH * .98 * .98 / 3 + ALPHA) / ALPHA, places=9)

    def test_probabilities_sum_to_one_and_are_in_the_open_interval(self):
        rng = random.Random(5)
        for _ in range(300):
            f = {n: rng.choice(v + (None,)) for n, v in FEATURES.items()}
            p = self.m.posterior(f)
            self.assertAlmostEqual(sum(p.probs.values()), 1.0, places=12)
            self.assertTrue(all(0.0 < x < 1.0 for x in p.probs.values()))
            self.assertGreaterEqual(p.entropy, 0.0)
            self.assertLessEqual(p.entropy, math.log2(10) + 1e-12)

    def test_evidence_order_does_not_matter(self):
        f = {"response": "SILENT_TIMEOUT", "structure": "OK", "echo": "FAILED", "bin": "KNOWN"}
        reordered = dict(reversed(list(f.items())))
        for c in CLASSES:
            self.assertAlmostEqual(self.m.posterior(f).probs[c], self.m.posterior(reordered).probs[c], places=14)

    def test_sequential_update_equals_batch(self):
        first = {"response": "SILENT_TIMEOUT", "structure": "OK", "security": "OK"}
        later = {"echo": "FAILED", "late": None}
        step = self.m.update_posterior(self.m.posterior(first), later)
        batch = self.m.posterior({**first, **later})
        for c in CLASSES:
            self.assertAlmostEqual(step.probs[c], batch.probs[c], places=12)
            self.assertAlmostEqual(step.logw[c], batch.logw[c], places=12)

    def test_the_prior_can_be_overridden(self):
        prior = {c: (0.91 if c == F.TIMEOUT else 0.01) for c in CLASSES}
        p = self.m.posterior({}, prior=prior)
        self.assertAlmostEqual(p.probs[F.TIMEOUT], 0.91)

    def test_no_underflow_after_very_many_updates(self):
        p = self.m.posterior({"response": "CODE_55"})
        for _ in range(2000):
            p = self.m.update_posterior(p, {"response": "CODE_55"})
        self.assertAlmostEqual(sum(p.probs.values()), 1.0)
        self.assertEqual(p.top, F.INVALID_PIN)
        self.assertTrue(all(math.isfinite(v) for v in p.logw.values()))

    def test_log_odds_identity(self):
        f = {"response": "CODE_05", "structure": "OK", "bin": "KNOWN"}
        p = self.m.posterior(f)
        a, b = F.INVALID_PIN, F.INSUFFICIENT_FUNDS
        llr = self.m.llr_by_feature(f, a, b)
        prior = self.m.prior()
        lhs = math.log(p.probs[a]) - math.log(p.probs[b])
        rhs = sum(llr.values()) + math.log(prior[a]) - math.log(prior[b])
        self.assertAlmostEqual(lhs, rhs, places=12)
        self.assertEqual(set(llr), set(f))
        self.assertEqual(self.m.llr_by_feature({"echo": None}, a, b), {})


class PosteriorObject(unittest.TestCase):
    def test_ranking_is_best_first_with_class_number_breaking_exact_ties(self):
        p = Posterior.from_logw({c: 0.0 for c in CLASSES})
        self.assertEqual([c for c, _ in p.ranking], sorted(CLASSES, key=int))
        self.assertEqual(p.top, F.MALFORMED_FIELD)
        self.assertEqual(p.margin, 0.0)

    def post(self, weights):
        return Posterior.from_logw({c: math.log(w) for c, w in zip(CLASSES, weights)})

    def test_tie_groups_are_by_equal_probability_best_first_and_by_class_number_within(self):
        p = self.post([0.1] * 3 + [0.2] + [0.05] * 6)
        g = p.tie_groups()
        self.assertEqual(g[0], [CLASSES[3]])
        self.assertEqual(g[1], list(CLASSES[:3]))
        self.assertEqual(g[2], list(CLASSES[4:]))
        self.assertEqual([c for grp in g for c in grp], [c for c, _ in p.ranking])

    def test_float_noise_does_not_split_a_tie(self):
        p = Posterior({c: 0.0 for c in CLASSES}, {c: (0.25 if c in CLASSES[:2] else 0.5 / 8) + (1e-12 if c == CLASSES[1] else 0.0) for c in CLASSES})
        self.assertEqual(p.tie_groups()[0], list(CLASSES[:2]))

    def test_topk_credit_is_the_chance_of_landing_in_the_top_k_under_random_tie_breaking(self):
        p = self.post([0.1] * 3 + [0.2] + [0.05] * 6)
        c = CLASSES
        self.assertEqual(p.topk_credit(c[3], 1), 1.0)
        self.assertAlmostEqual(p.topk_credit(c[0], 1), 0.0)             # the single best class takes the only top-1 slot
        self.assertAlmostEqual(p.topk_credit(c[0], 2), 1 / 3)           # one slot left for three tied classes
        self.assertAlmostEqual(p.topk_credit(c[1], 3), 2 / 3)
        self.assertAlmostEqual(p.topk_credit(c[2], 4), 1.0)
        self.assertEqual(p.topk_credit(c[9], 3), 0.0)
        self.assertAlmostEqual(p.topk_credit(c[9], 10), 1.0)

    def test_no_evidence_gives_every_class_the_same_chance(self):
        p = self.post([1.0] * 10)
        for k in (1, 3, 10):
            for cls in CLASSES:
                self.assertAlmostEqual(p.topk_credit(cls, k), k / 10)

    def test_topk_credit_defaults_to_top_one_and_rejects_k_below_one(self):
        p = self.post([0.1] * 10)
        self.assertAlmostEqual(p.topk_credit(CLASSES[4]), 0.1)
        with self.assertRaises(ValueError):
            p.topk_credit(CLASSES[0], 0)
        with self.assertRaises(ValueError):
            p.topk_credit("TIMEOUT", 1)

    def test_float_noise_below_the_bar_still_counts_as_confident(self):
        top = CONFIDENT_POSTERIOR - 1e-12
        probs = {c: (1 - top) / 9 for c in CLASSES}
        probs[CLASSES[0]] = top
        self.assertTrue(Posterior({c: 0.0 for c in CLASSES}, probs).confident)
        probs[CLASSES[0]] = CONFIDENT_POSTERIOR - 1e-6
        self.assertFalse(Posterior({c: 0.0 for c in CLASSES}, probs).confident)

    def test_an_exact_tie_goes_to_the_lower_class_number_whatever_the_insertion_order(self):
        logw = {c: math.log(0.1) for c in reversed(CLASSES)}
        p = Posterior.from_logw(logw)
        self.assertEqual([c for c, _ in p.ranking], list(CLASSES))
        self.assertEqual(p.top, CLASSES[0])

    def test_top_margin_and_confidence(self):
        bar = CONFIDENT_POSTERIOR
        rest = (1 - bar - 0.30) / 8
        p = Posterior.from_logw({c: math.log(x) for c, x in zip(CLASSES, [bar, 0.30] + [rest] * 8)})
        self.assertEqual(p.top, F.MALFORMED_FIELD)
        self.assertAlmostEqual(p.top_prob, bar)
        self.assertAlmostEqual(p.margin, bar - 0.30)
        self.assertEqual(CONFIDENT_POSTERIOR, 0.49)
        self.assertTrue(p.confident)                                 # at the bar counts as confident (despite float noise)
        rest = (1 - (bar - 0.01) - 0.31) / 8
        below = Posterior.from_logw({c: math.log(x) for c, x in zip(CLASSES, [bar - 0.01, 0.31] + [rest] * 8)})
        self.assertFalse(below.confident)

    def test_entropy_extremes(self):
        certain = Posterior.from_logw({c: (0.0 if c == F.TIMEOUT else -800.0) for c in CLASSES})
        self.assertAlmostEqual(certain.entropy, 0.0, places=9)
        two = Posterior.from_logw({c: (0.0 if c in (F.TIMEOUT, F.ISSUER_UNAVAILABLE) else -800.0) for c in CLASSES})
        self.assertAlmostEqual(two.entropy, 1.0, places=9)

    def test_posterior_is_immutable(self):
        import dataclasses
        with self.assertRaises(dataclasses.FrozenInstanceError):
            expert_model().posterior({}).probs = {}


class Novelty(unittest.TestCase):
    def test_least_explained_names_the_worst_pair_with_its_best_class_probability(self):
        m = expert_model()
        f = {"response": "CODE_UNKNOWN", "late": "ON_TIME", "fields": "UNKNOWN_FIELD"}
        worst = m.least_explained(f)
        self.assertEqual(worst[:2], ("fields", "UNKNOWN_FIELD"))
        self.assertAlmostEqual(worst[2], max(m.likelihood(c, "fields", "UNKNOWN_FIELD") for c in CLASSES))
        self.assertLess(worst[2], EXPLAINED_MIN)

    def test_least_explained_of_nothing_observed_is_none(self):
        self.assertIsNone(expert_model().least_explained({"response": None}))
        self.assertIsNone(expert_model().least_explained({}))

    def test_a_pair_is_surprising_exactly_when_its_best_probability_is_below_the_bar(self):
        m = expert_model()
        p = m.best_explanation("response", "CODE_UNKNOWN")
        f = {"response": "CODE_UNKNOWN"}
        self.assertEqual(m.surprising(f, eps=p + 1e-6), [("response", "CODE_UNKNOWN")])
        self.assertEqual(m.surprising(f, eps=p), [])             # at the bar counts as explained
        self.assertTrue(m.explained("response", "CODE_UNKNOWN", eps=p))

    def test_surprising_lists_only_observed_unexplained_pairs(self):
        m = expert_model()
        self.assertEqual(m.surprising({"response": "CODE_UNKNOWN", "echo": None, "structure": "OK"}), [("response", "CODE_UNKNOWN")])
        self.assertEqual(m.surprising({"response": "CODE_55", "structure": "OK"}), [])
        self.assertEqual(m.surprising({}), [])

    def test_surprising_output_is_sorted_by_feature_name(self):
        m = expert_model()
        for feature, value in (("late", "LATE"), ("bin", "UNKNOWN")):          # force two unexplained values
            for c in CLASSES:
                m.counts[c][feature][value] = 1e-9
        got = m.surprising({"response": "CODE_UNKNOWN", "late": "LATE", "bin": "UNKNOWN"})
        self.assertEqual([f for f, _ in got], ["bin", "late", "response"])

    def test_the_explained_threshold_is_inclusive(self):
        m = expert_model()
        for c in CLASSES:                                    # make every class give "LATE" exactly EXPLAINED_MIN
            row = m.counts[c]["late"]
            row["LATE"], row["ON_TIME"] = EXPLAINED_MIN, 1.0 - EXPLAINED_MIN
        self.assertTrue(m.explained("late", "LATE"))
        for c in CLASSES:
            m.counts[c]["late"]["LATE"], m.counts[c]["late"]["ON_TIME"] = EXPLAINED_MIN - 1e-6, 1.0 - EXPLAINED_MIN + 1e-6
        self.assertFalse(m.explained("late", "LATE"))

    def test_one_class_is_enough_to_explain_a_value(self):
        m = expert_model()
        self.assertTrue(m.explained("response", "CODE_55"))             # only the PIN class makes it plausible


class ProbeValue(unittest.TestCase):
    def setUp(self):
        self.m = expert_model()

    def test_predictive_is_a_distribution_and_matches_the_definition(self):
        p = self.m.posterior({"response": "SILENT_TIMEOUT"})
        pred = self.m.predictive(p, "echo")
        self.assertAlmostEqual(sum(pred.values()), 1.0)
        manual = sum(p.probs[c] * lik(self.m, c, "echo", "OK") for c in CLASSES)
        self.assertAlmostEqual(pred["OK"], manual)

    def test_gain_is_non_negative_and_zero_for_an_uninformative_feature(self):
        p = self.m.posterior({"response": "SILENT_TIMEOUT"})
        for feature in FEATURES:
            self.assertGreaterEqual(self.m.expected_information_gain(p, feature), 0.0)
        self.assertAlmostEqual(self.m.expected_information_gain(p, "retry"), 0.0, places=12)

    def test_an_echo_is_worth_more_than_an_irrelevant_feature_when_silence_is_unexplained(self):
        p = self.m.posterior({"response": "SILENT_TIMEOUT", "structure": "OK", "security": "OK"})
        self.assertGreater(self.m.expected_information_gain(p, "echo"), self.m.expected_information_gain(p, "retry") + 0.01)
        self.assertGreater(self.m.expected_information_gain(p, "echo"), self.m.expected_information_gain(p, "reversal"))

    def test_a_perfectly_splitting_feature_is_worth_one_bit(self):
        m = expert_model()
        for c in CLASSES:                                   # classes 1-5 almost always LATE, classes 6-10 almost never
            late = int(c) <= 5
            m.counts[c]["late"]["LATE"], m.counts[c]["late"]["ON_TIME"] = (1e6, 1e-6) if late else (1e-6, 1e6)
        self.assertAlmostEqual(m.expected_information_gain(m.posterior({}), "late"), math.log2(10) - math.log2(5), places=4)

    def test_nothing_left_to_learn_from_a_near_certain_posterior(self):
        p = self.m.posterior({"response": "CODE_55"})
        self.assertLess(self.m.expected_information_gain(p, "echo"), 0.2)


class Learning(unittest.TestCase):
    def test_labeled_update_adds_counts_only_for_observed_features(self):
        m = expert_model()
        before = m.copy()
        m.update_labeled({"response": "CODE_55", "echo": None, "bin": "KNOWN"}, F.INVALID_PIN, weight=3.0)
        self.assertEqual(m.prior_counts[F.INVALID_PIN], before.prior_counts[F.INVALID_PIN] + 3.0)
        self.assertEqual(m.counts[F.INVALID_PIN]["response"]["CODE_55"], before.counts[F.INVALID_PIN]["response"]["CODE_55"] + 3.0)
        self.assertEqual(m.counts[F.INVALID_PIN]["bin"]["KNOWN"], before.counts[F.INVALID_PIN]["bin"]["KNOWN"] + 3.0)
        self.assertEqual(m.counts[F.INVALID_PIN]["echo"], before.counts[F.INVALID_PIN]["echo"])         # unobserved: untouched
        self.assertEqual(m.counts[F.TIMEOUT], before.counts[F.TIMEOUT])                                  # other classes: untouched
        self.assertEqual(m.prior_counts[F.TIMEOUT], before.prior_counts[F.TIMEOUT])

    def test_weights_must_be_positive(self):
        for w in (0, -1.0):
            with self.assertRaises(ValueError):
                expert_model().update_labeled({"echo": "OK"}, F.TIMEOUT, weight=w)

    def test_soft_update_splits_the_weight_in_proportion(self):
        m = expert_model()
        before = m.copy()
        m.update_soft({"response": "CODE_05"}, {F.INVALID_PIN: 1.0, F.INSUFFICIENT_FUNDS: 3.0, F.TIMEOUT: 0.0}, weight=2.0)
        self.assertAlmostEqual(m.counts[F.INVALID_PIN]["response"]["CODE_05"] - before.counts[F.INVALID_PIN]["response"]["CODE_05"], 0.5)
        self.assertAlmostEqual(m.counts[F.INSUFFICIENT_FUNDS]["response"]["CODE_05"] - before.counts[F.INSUFFICIENT_FUNDS]["response"]["CODE_05"], 1.5)
        self.assertEqual(m.counts[F.TIMEOUT], before.counts[F.TIMEOUT])
        with self.assertRaises(ValueError):
            m.update_soft({"echo": "OK"}, {F.TIMEOUT: 0.0})
        with self.assertRaises(ValueError):
            m.update_soft({"echo": "OK"}, {F.TIMEOUT: -1.0, F.INVALID_PIN: 2.0})

    def test_reinforce_confirmed_is_a_labeled_update_of_the_likelihoods_only(self):
        f = {"response": "CODE_05"}
        a, b = expert_model(), expert_model()
        a.reinforce(f, F.INVALID_PIN, a.posterior(f), confirmed=True, weight=2.0)
        b.update_labeled(f, F.INVALID_PIN, 2.0, count_prior=False)
        self.assertEqual(a.counts, b.counts)
        self.assertEqual(a.prior_counts, expert_model().prior_counts)             # verified outcomes are a biased sample of classes
        self.assertGreater(a.counts[F.INVALID_PIN]["response"]["CODE_05"], expert_model().counts[F.INVALID_PIN]["response"]["CODE_05"])

    def test_reinforce_refuted_moves_belief_away_from_the_refuted_class(self):
        m = expert_model()
        f = {"response": "CODE_05"}
        post = m.posterior(f)
        before = post.probs[F.INSUFFICIENT_FUNDS]
        m.reinforce(f, F.INSUFFICIENT_FUNDS, post, confirmed=False, weight=5.0)
        after = m.posterior(f).probs
        self.assertLess(after[F.INSUFFICIENT_FUNDS], before)
        self.assertGreater(after[F.INVALID_PIN], post.probs[F.INVALID_PIN])
        self.assertEqual(m.prior_counts[F.INSUFFICIENT_FUNDS], 1.0)           # the refuted class received nothing

    def test_reinforce_refuted_shares_in_proportion_to_the_remaining_posterior(self):
        m = expert_model()
        before = m.copy()
        f = {"response": "CODE_05"}
        post = m.posterior(f)
        m.reinforce(f, F.INSUFFICIENT_FUNDS, post, confirmed=False, weight=2.0)
        rest = 1.0 - post.probs[F.INSUFFICIENT_FUNDS]
        for c in (F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD, F.TIMEOUT):
            gained = m.counts[c]["response"]["CODE_05"] - before.counts[c]["response"]["CODE_05"]
            self.assertAlmostEqual(gained, 2.0 * post.probs[c] / rest, places=12)

    def test_reinforce_refuted_never_changes_the_class_priors(self):
        """Fifty failed retries are not fifty new cases of the runner-up class."""
        m = expert_model()
        f = {"response": "CODE_05"}
        post = m.posterior(f)
        for _ in range(50):
            m.reinforce(f, F.INSUFFICIENT_FUNDS, post, confirmed=False)
        self.assertEqual(m.prior_counts, expert_model().prior_counts)
        self.assertNotEqual(m.counts, expert_model().counts)                   # the likelihoods did move
        self.assertEqual(m.prior(), expert_model().prior())

    def test_count_prior_false_updates_only_the_likelihoods(self):
        a, b = expert_model(), expert_model()
        a.update_labeled({"response": "CODE_55"}, F.INVALID_PIN, 2.0, count_prior=False)
        self.assertEqual(a.prior_counts, b.prior_counts)
        self.assertAlmostEqual(a.counts[F.INVALID_PIN]["response"]["CODE_55"] - b.counts[F.INVALID_PIN]["response"]["CODE_55"], 2.0)
        s = expert_model()
        s.update_soft({"response": "CODE_55"}, {F.INVALID_PIN: 1.0, F.TIMEOUT: 1.0}, 2.0, count_prior=False)
        self.assertEqual(s.prior_counts, b.prior_counts)

    def test_reinforce_refuted_with_no_alternative_does_nothing(self):
        m = expert_model()
        before = m.copy()
        certain = Posterior(logw={c: 0.0 for c in CLASSES}, probs={c: (1.0 if c == F.TIMEOUT else 0.0) for c in CLASSES})
        m.reinforce({"response": "CODE_55"}, F.TIMEOUT, certain, confirmed=False)
        self.assertEqual(m.counts, before.counts)
        self.assertEqual(m.prior_counts, before.prior_counts)

    def test_a_frozen_copy_is_unaffected_by_learning(self):
        frozen = expert_model()
        learner = frozen.copy()
        for _ in range(20):
            learner.update_labeled({"response": "CODE_UNKNOWN"}, F.SECURITY_MAC_FAILURE)
        self.assertEqual(frozen.counts, expert_model().counts)
        self.assertNotEqual(learner.counts, frozen.counts)

    def test_a_held_out_code_stops_being_novel_once_it_has_been_learned(self):
        frozen = expert_model()
        learner = frozen.copy()
        evidence = {"response": "CODE_UNKNOWN", "structure": "OK", "security": "OK"}
        self.assertTrue(frozen.surprising(evidence))
        for _ in range(40):                                   # e.g. outcomes confirmed that this unknown code meant a MAC failure
            learner.update_labeled(evidence, F.SECURITY_MAC_FAILURE)
        self.assertEqual(learner.surprising(evidence), [])
        self.assertEqual(learner.posterior(evidence).top, F.SECURITY_MAC_FAILURE)
        self.assertTrue(frozen.surprising(evidence))          # the baseline still finds it surprising

    def test_learning_converges_towards_the_true_distribution(self):
        """The world emits code 05 mostly for PIN failures; the expert believes class 6 is likelier. Learn from labelled outcomes."""
        rng = random.Random(2)
        truth = [F.INVALID_PIN] * 8 + [F.INSUFFICIENT_FUNDS] * 1 + [F.EXPIRED_OR_RESTRICTED_CARD] * 1
        frozen, learner = expert_model(), expert_model()
        for _ in range(300):
            learner.update_labeled({"response": "CODE_05"}, rng.choice(truth))
        f = {"response": "CODE_05"}
        self.assertEqual(frozen.posterior(f).top, F.INSUFFICIENT_FUNDS)
        self.assertEqual(learner.posterior(f).top, F.INVALID_PIN)
        self.assertGreater(learner.posterior(f).probs[F.INVALID_PIN], 0.6)


class Module(unittest.TestCase):
    def test_constants_are_the_documented_ones(self):
        self.assertEqual((bayes.STRENGTH, bayes.ALPHA, bayes.EXPLAINED_MIN, bayes.CONFIDENT_POSTERIOR), (20.0, 0.05, 0.0397, 0.49))
        self.assertEqual(CLASSES, tuple(F))


if __name__ == "__main__":
    unittest.main()


class GoldenExpertModel(unittest.TestCase):
    """Every expert belief is a deliberate assumption. If this fails after an intended change, run
    `python tests/update_golden.py` and review the diff; if you did not intend a change, you found a bug."""

    def test_the_expert_model_matches_the_golden_snapshot(self):
        import json, pathlib, sys
        root = pathlib.Path(__file__).resolve().parent
        sys.path.insert(0, str(root))
        from update_golden import serialise_model
        golden = json.loads((root / "golden" / "expert_model.json").read_text())
        self.assertEqual(serialise_model(expert_model()), golden)

    def test_the_golden_file_covers_every_class_feature_and_value(self):
        import json, pathlib
        golden = json.loads((pathlib.Path(__file__).resolve().parent / "golden" / "expert_model.json").read_text())
        self.assertEqual(set(golden["likelihood"]), {c.name for c in F})
        for cls, features in golden["likelihood"].items():
            self.assertEqual(set(features), set(FEATURES))
            for f, values in features.items():
                self.assertEqual(set(values), set(FEATURES[f]))
                self.assertAlmostEqual(sum(values.values()), 1.0, places=6)


class LearningDefaults(unittest.TestCase):
    def test_the_default_weight_is_one(self):
        m = expert_model()
        before = m.copy()
        m.update_labeled({"response": "CODE_55"}, F.INVALID_PIN)
        self.assertEqual(m.prior_counts[F.INVALID_PIN] - before.prior_counts[F.INVALID_PIN], 1.0)
        self.assertEqual(m.counts[F.INVALID_PIN]["response"]["CODE_55"] - before.counts[F.INVALID_PIN]["response"]["CODE_55"], 1.0)

        s = expert_model()
        s.update_soft({"response": "CODE_55"}, {F.INVALID_PIN: 1.0, F.TIMEOUT: 1.0})
        self.assertAlmostEqual(s.prior_counts[F.INVALID_PIN] - 1.0, 0.5)
        self.assertAlmostEqual(s.prior_counts[F.TIMEOUT] - 1.0, 0.5)

        r = expert_model()
        post = r.posterior({"response": "CODE_55"})
        r.reinforce({"response": "CODE_55"}, F.INVALID_PIN, post, confirmed=True)
        self.assertEqual(r.prior_counts, expert_model().prior_counts)
        r2 = expert_model()
        r2.reinforce({"response": "CODE_55"}, F.INVALID_PIN, post, confirmed=False)
        spread = sum(r2.counts[c]["response"]["CODE_55"] - expert_model().counts[c]["response"]["CODE_55"] for c in CLASSES)
        self.assertAlmostEqual(spread, 1.0)                                         # the whole default weight was spread
        self.assertEqual(r2.prior_counts, expert_model().prior_counts)

    def test_refuting_a_nearly_certain_class_still_teaches_the_alternatives(self):
        m = expert_model()
        post = m.posterior({"response": "CODE_55"})
        self.assertGreater(post.probs[F.INVALID_PIN], 0.9)
        self.assertLess(1.0 - post.probs[F.INVALID_PIN], 0.15)
        before = m.copy()
        m.reinforce({"response": "CODE_55"}, F.INVALID_PIN, post, confirmed=False, weight=3.0)
        taught = sum(m.counts[c]["response"]["CODE_55"] - before.counts[c]["response"]["CODE_55"] for c in CLASSES)
        self.assertAlmostEqual(taught, 3.0)

    def test_the_no_alternative_cutoff_is_exclusive(self):
        m = expert_model()
        before = m.copy()
        edge = Posterior(logw={c: 0.0 for c in CLASSES},
                         probs={c: (1.0 if c == F.TIMEOUT else 1e-12 if c == F.INVALID_PIN else 0.0) for c in CLASSES})
        m.reinforce({"response": "CODE_55"}, F.TIMEOUT, edge, confirmed=False)
        self.assertEqual(m.counts, before.counts)
        edge2 = Posterior(logw={c: 0.0 for c in CLASSES},
                          probs={c: (1.0 if c == F.TIMEOUT else 2e-12 if c == F.INVALID_PIN else 0.0) for c in CLASSES})
        m.reinforce({"response": "CODE_55"}, F.TIMEOUT, edge2, confirmed=False)
        self.assertNotEqual(m.counts, before.counts)
