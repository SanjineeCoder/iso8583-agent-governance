"""The probe policy: expected information gain per cost, an epsilon-greedy bandit, and the fixed-order baseline."""
import dataclasses
import random
import unittest
from collections import Counter
from unittest import mock

from iso8583_agent import policy as P
from iso8583_agent.bayes import expert_model
from iso8583_agent.diagnosis import diagnose
from iso8583_agent.knowledgebase import ACTION_RISK, ECHO_TEST, ESCALATE, RETRY, Risk
from iso8583_agent.policy import FixedOrderPolicy, InfoGainPolicy, Probe, PROBES
from iso8583_agent.taxonomy import FailureClass as F

from tests.worldkit import make_case

MODEL = expert_model()
ECHO, RETR = PROBES


def silent_timeout():
    """A request that got no answer: the cheap echo is what separates a timeout from an unavailable issuer."""
    d = diagnose(make_case(F.TIMEOUT).traces, MODEL)
    assert not d.confident and d.top is F.TIMEOUT
    return d


def values(echo, retry):
    return mock.patch.object(P, "model_value", side_effect=lambda model, post, probe: {ECHO_TEST: echo, RETRY: retry}[probe.action])


class Probes(unittest.TestCase):
    def test_the_two_probes_costs_and_evidence_are_designer_constants(self):
        self.assertEqual([(p.action, p.feature, p.cost) for p in PROBES], [(ECHO_TEST, "echo", 1.0), (RETRY, "retry", 2.0)])

    def test_a_probe_must_be_a_low_risk_action_with_a_known_feature_and_a_positive_cost(self):
        for bad in (dict(action=ESCALATE), dict(action="NOPE"), dict(action="PROPOSE_REVERSAL_FIX"), dict(feature="nope"),
                    dict(cost=0.0), dict(cost=-1.0), dict(cost=float("nan"))):
            args = dict(action=ECHO_TEST, feature="echo", cost=1.0)
            args.update(bad)
            with self.assertRaises(ValueError, msg=str(bad)):
                Probe(**args)
        self.assertIs(ACTION_RISK[ECHO_TEST], Risk.LOW)

    def test_probes_and_choices_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ECHO.cost = 5.0
        d = silent_timeout()
        c = FixedOrderPolicy().choose(MODEL, d.posterior, d.features)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            c.explored = True

    def test_eligible_drops_observed_evidence_and_probes_already_run(self):
        self.assertEqual(P.eligible(PROBES, {"echo": None, "retry": None}, ()), list(PROBES))
        self.assertEqual(P.eligible(PROBES, {"echo": "OK", "retry": None}, ()), [RETR])
        self.assertEqual(P.eligible(PROBES, {}, [ECHO_TEST]), [RETR])
        self.assertEqual(P.eligible(PROBES, {"echo": "OK", "retry": "FAILED"}, ()), [])
        self.assertEqual(P.eligible(PROBES, {}, [ECHO_TEST, RETRY]), [])


class Values(unittest.TestCase):
    def test_model_value_is_expected_gain_per_unit_cost(self):
        d = silent_timeout()
        for p in PROBES:
            self.assertAlmostEqual(P.model_value(MODEL, d.posterior, p), MODEL.expected_information_gain(d.posterior, p.feature) / p.cost, 12)

    def test_a_dearer_probe_with_the_same_evidence_is_worth_proportionally_less(self):
        d = silent_timeout()
        gain = MODEL.expected_information_gain(d.posterior, "echo")
        self.assertGreater(gain, 0)
        for cost in (0.5, 1.0, 4.0):
            self.assertAlmostEqual(P.model_value(MODEL, d.posterior, Probe(ECHO_TEST, "echo", cost)), gain / cost, 12)
        cheap, dear = Probe(ECHO_TEST, "echo", 1.0), Probe(RETRY, "echo", 3.0)       # same feature, so the same gain
        pol = InfoGainPolicy(epsilon=0.0, probes=(dear, cheap))
        self.assertEqual(pol.choose(MODEL, d.posterior, d.features).probe, cheap)

    def test_realised_gain_is_the_entropy_actually_removed_and_negative_for_a_surprise(self):
        d = silent_timeout()
        sure = MODEL.update_posterior(d.posterior, {"echo": "FAILED"})
        odd = MODEL.update_posterior(d.posterior, {"echo": "OK"})
        self.assertAlmostEqual(P.realised_gain(d.posterior, sure), d.posterior.entropy - sure.entropy, 12)
        self.assertGreater(P.realised_gain(d.posterior, sure), 0)
        self.assertAlmostEqual(P.realised_gain(sure, d.posterior), -P.realised_gain(d.posterior, sure), 12)
        self.assertEqual(P.realised_gain(odd, odd), 0.0)

    def test_the_model_is_expected_to_gain_what_it_will_on_average_realise(self):
        d = silent_timeout()
        for p in PROBES:
            pred = MODEL.predictive(d.posterior, p.feature)
            mean = sum(pv * P.realised_gain(d.posterior, MODEL.update_posterior(d.posterior, {p.feature: v})) for v, pv in pred.items())
            self.assertAlmostEqual(mean, MODEL.expected_information_gain(d.posterior, p.feature), 9)


class FixedOrder(unittest.TestCase):
    def test_probes_in_the_listed_order_whatever_they_are_worth(self):
        d = silent_timeout()
        pol = FixedOrderPolicy()
        c = pol.choose(MODEL, d.posterior, d.features)
        self.assertEqual((c.probe, c.explored), (ECHO, False))
        c = pol.choose(MODEL, d.posterior, dict(d.features, echo="OK"))
        self.assertEqual(c.probe, RETR)
        c = pol.choose(MODEL, d.posterior, d.features, tried=[ECHO_TEST])
        self.assertEqual(c.probe, RETR)
        rev = FixedOrderPolicy((RETR, ECHO))
        self.assertEqual(rev.choose(MODEL, d.posterior, d.features).probe, RETR)

    def test_it_stops_when_confident_or_out_of_probes_and_never_learns(self):
        d = silent_timeout()
        pol = FixedOrderPolicy()
        sure = diagnose(make_case(F.MISSING_MANDATORY_FIELD).traces, MODEL)
        self.assertIsNone(pol.choose(MODEL, sure.posterior, sure.features))
        self.assertIsNone(pol.choose(MODEL, d.posterior, d.features, tried=[ECHO_TEST, RETRY]))
        self.assertIsNone(pol.learn(F.TIMEOUT, ECHO_TEST, 5.0))
        self.assertEqual(pol.choose(MODEL, d.posterior, d.features).probe, ECHO)
        self.assertEqual(pol.copy().probes, pol.probes)

    def test_the_choice_reports_the_models_gain_and_value(self):
        d = silent_timeout()
        c = FixedOrderPolicy().choose(MODEL, d.posterior, d.features)
        self.assertAlmostEqual(c.gain, MODEL.expected_information_gain(d.posterior, "echo"), 12)
        self.assertAlmostEqual(c.value, c.gain / ECHO.cost, 12)


class Greedy(unittest.TestCase):
    def pol(self, **kw):
        kw.setdefault("epsilon", 0.0)
        return InfoGainPolicy(random.Random(1), **kw)

    def test_it_picks_the_probe_with_the_best_gain_per_cost(self):
        d = silent_timeout()
        with values(0.3, 0.1):
            self.assertEqual(self.pol().choose(MODEL, d.posterior, d.features).probe, ECHO)
        with values(0.1, 0.3):
            c = self.pol().choose(MODEL, d.posterior, d.features)
        self.assertEqual((c.probe, c.explored), (RETR, False))
        self.assertAlmostEqual(c.value, 0.3, 12)

    def test_a_tie_goes_to_the_probe_listed_first(self):
        d = silent_timeout()
        with values(0.2, 0.2):
            self.assertEqual(self.pol().choose(MODEL, d.posterior, d.features).probe, ECHO)

    def test_the_real_model_chooses_the_cheap_echo_for_a_silent_request(self):
        d = silent_timeout()
        c = self.pol().choose(MODEL, d.posterior, d.features)
        self.assertEqual(c.probe, ECHO)
        self.assertGreater(c.value, P.MIN_VALUE)

    def test_it_never_probes_for_something_already_known_or_already_run(self):
        d = silent_timeout()
        with values(0.1, 0.3):
            c = self.pol().choose(MODEL, d.posterior, dict(d.features, retry="FAILED"))
            self.assertEqual(c.probe, ECHO)
            c = self.pol().choose(MODEL, d.posterior, d.features, tried=[RETRY])
            self.assertEqual(c.probe, ECHO)
            self.assertIsNone(self.pol().choose(MODEL, d.posterior, d.features, tried=[RETRY, ECHO_TEST]))

    def test_it_stops_when_confident(self):
        sure = diagnose(make_case(F.MISSING_MANDATORY_FIELD).traces, MODEL)
        self.assertTrue(sure.confident)
        with values(9.0, 9.0):
            self.assertIsNone(self.pol().choose(MODEL, sure.posterior, sure.features))

    def test_it_stops_when_the_best_probe_is_worth_less_than_the_minimum_and_not_when_equal(self):
        d = silent_timeout()
        with values(0.0099, 0.0001):
            self.assertIsNone(self.pol(min_value=0.01).choose(MODEL, d.posterior, d.features))
        with values(0.01, 0.0):
            self.assertEqual(self.pol(min_value=0.01).choose(MODEL, d.posterior, d.features).probe, ECHO)
        with values(0.0, 0.0):
            self.assertIsNone(self.pol().choose(MODEL, d.posterior, d.features))

    def test_the_default_floor_is_small_but_positive(self):
        self.assertEqual(P.MIN_VALUE, 0.01)
        self.assertEqual(InfoGainPolicy().min_value, 0.01)

    def test_arguments_are_checked(self):
        for kw in (dict(epsilon=-0.1), dict(epsilon=1.1), dict(prior_strength=0.0), dict(prior_strength=-1.0), dict(min_value=-0.1)):
            with self.assertRaises(ValueError, msg=str(kw)):
                InfoGainPolicy(**kw)
        self.assertEqual((P.EPSILON, P.PRIOR_STRENGTH), (0.1, 5.0))                  # designer constants, pinned
        self.assertEqual((InfoGainPolicy().epsilon, InfoGainPolicy().prior_strength), (0.1, 5.0))
        InfoGainPolicy(prior_strength=0.5)                                              # any positive strength is fine
        self.assertEqual(InfoGainPolicy().rng.getstate(), random.Random(0).getstate())  # a default policy is reproducible
        InfoGainPolicy(epsilon=0.0, min_value=0.0)
        InfoGainPolicy(epsilon=1.0)


class Exploring(unittest.TestCase):
    def draws(self, epsilon, n=1000):
        d = silent_timeout()
        pol = InfoGainPolicy(random.Random(7), epsilon=epsilon)
        with values(0.5, 0.01):
            return [pol.choose(MODEL, d.posterior, d.features) for _ in range(n)]

    def test_epsilon_zero_never_explores_and_one_always_does(self):
        self.assertFalse(any(c.explored for c in self.draws(0.0, 300)))
        self.assertEqual({c.probe for c in self.draws(0.0, 300)}, {ECHO})
        cs = self.draws(1.0, 600)
        self.assertTrue(all(c.explored for c in cs))
        n = Counter(c.probe.action for c in cs)
        self.assertAlmostEqual(n[RETRY] / 600, 0.5, delta=0.07)                    # uniform over what is eligible

    def test_the_exploration_rate_is_about_epsilon(self):
        for eps in (0.1, 0.3):
            rate = sum(c.explored for c in self.draws(eps)) / 1000
            self.assertAlmostEqual(rate, eps, delta=0.05)             # sd of the rate is about 0.015

    def test_exploration_only_picks_eligible_probes(self):
        d = silent_timeout()
        pol = InfoGainPolicy(random.Random(3), epsilon=1.0)
        for _ in range(100):
            self.assertEqual(pol.choose(MODEL, d.posterior, dict(d.features, echo="OK")).probe, RETR)

    def test_exploration_does_not_apply_when_confident_or_nothing_is_left(self):
        d = silent_timeout()
        pol = InfoGainPolicy(random.Random(3), epsilon=1.0)
        self.assertIsNone(pol.choose(MODEL, d.posterior, d.features, tried=[ECHO_TEST, RETRY]))
        sure = diagnose(make_case(F.ROUTING_FAILURE).traces, MODEL)
        self.assertIsNone(pol.choose(MODEL, sure.posterior, sure.features))

    def test_same_seed_same_choices(self):
        a = [(c.probe, c.explored) for c in self.draws(0.3, 200)]
        b = [(c.probe, c.explored) for c in self.draws(0.3, 200)]
        self.assertEqual(a, b)


class Learning(unittest.TestCase):
    def test_no_experience_means_the_model_decides_exactly(self):
        d = silent_timeout()
        pol = InfoGainPolicy(epsilon=0.0)
        for p in PROBES:
            self.assertEqual(pol.experience(F.TIMEOUT, p.action), (0, 0.0))
            self.assertAlmostEqual(pol.value(MODEL, d.posterior, p), P.model_value(MODEL, d.posterior, p), 12)

    def test_experience_is_blended_with_the_model_by_a_shrinkage_average(self):
        d = silent_timeout()
        pol = InfoGainPolicy(epsilon=0.0, prior_strength=5.0)
        for g in (1.0, 3.0):                                                    # realised bits; the echo costs 1
            pol.learn(F.TIMEOUT, ECHO_TEST, g)
        self.assertEqual(pol.experience(F.TIMEOUT, ECHO_TEST), (2, 2.0))
        with values(0.4, 0.0):
            # (5 * 0.4 + 2 * 2.0) / (5 + 2) = 6 / 7
            self.assertAlmostEqual(pol.value(MODEL, d.posterior, ECHO), 6 / 7, 12)

    def test_what_is_learned_is_per_cost(self):
        pol = InfoGainPolicy()
        pol.learn(F.TIMEOUT, RETRY, 1.0)                                        # the retry costs 2: 0.5 bits per cost
        self.assertEqual(pol.experience(F.TIMEOUT, RETRY), (1, 0.5))
        pol.learn(F.TIMEOUT, RETRY, 3.0)
        self.assertEqual(pol.experience(F.TIMEOUT, RETRY), (2, 1.0))

    def test_an_unknown_probe_cannot_be_learned(self):
        with self.assertRaises(ValueError):
            InfoGainPolicy().learn(F.TIMEOUT, "KEY_EXCHANGE", 1.0)

    def test_experience_is_kept_per_context_and_per_probe(self):
        pol = InfoGainPolicy()
        pol.learn(F.TIMEOUT, ECHO_TEST, 2.0)
        self.assertEqual(pol.experience(F.ISSUER_UNAVAILABLE, ECHO_TEST), (0, 0.0))
        self.assertEqual(pol.experience(F.TIMEOUT, RETRY), (0, 0.0))

    def test_enough_bad_news_about_the_favourite_changes_the_choice(self):
        d = silent_timeout()
        pol = InfoGainPolicy(epsilon=0.0)
        with values(0.3, 0.1):
            self.assertEqual(pol.choose(MODEL, d.posterior, d.features).probe, ECHO)
            for _ in range(30):
                pol.learn(F.TIMEOUT, ECHO_TEST, 0.0)                            # the echo keeps teaching nothing here
                pol.learn(F.TIMEOUT, RETRY, 1.0)                                # the retry delivers 0.5 per cost
            self.assertEqual(pol.choose(MODEL, d.posterior, d.features).probe, RETR)

    def test_experience_only_counts_when_the_best_class_is_the_context_it_was_learned_in(self):
        pol = InfoGainPolicy(epsilon=0.0)
        for _ in range(20):
            pol.learn(F.TIMEOUT, ECHO_TEST, 4.0)
        d = silent_timeout()
        other = diagnose(make_case(F.INSUFFICIENT_FUNDS).traces, MODEL).posterior
        self.assertIsNot(other.top, F.TIMEOUT)
        self.assertAlmostEqual(pol.value(MODEL, other, ECHO), P.model_value(MODEL, other, ECHO), 12)
        self.assertGreater(pol.value(MODEL, d.posterior, ECHO), 3.0)

    def test_a_copy_keeps_the_experience_but_not_the_future(self):
        pol = InfoGainPolicy(random.Random(5), epsilon=0.3)
        pol.learn(F.TIMEOUT, ECHO_TEST, 1.0)
        frozen = pol.copy()
        self.assertEqual(frozen.experience(F.TIMEOUT, ECHO_TEST), (1, 1.0))
        pol.learn(F.TIMEOUT, ECHO_TEST, 1.0)
        self.assertEqual(frozen.experience(F.TIMEOUT, ECHO_TEST), (1, 1.0))
        self.assertEqual(pol.experience(F.TIMEOUT, ECHO_TEST), (2, 1.0))
        self.assertEqual((frozen.epsilon, frozen.prior_strength, frozen.min_value, frozen.probes), (0.3, P.PRIOR_STRENGTH, P.MIN_VALUE, PROBES))
        a, b = pol.copy(), pol.copy()                                           # same stream from the same point
        self.assertEqual([a.rng.random() for _ in range(3)], [b.rng.random() for _ in range(3)])
        pol.rng.random()
        self.assertNotEqual(pol.rng.getstate(), a.rng.getstate())


class OnGeneratedCases(unittest.TestCase):
    def test_only_the_ambiguous_silent_cases_are_probed_and_always_with_the_echo_first(self):
        pol = InfoGainPolicy(epsilon=0.0)
        probed = Counter()
        for world_seed in range(1, 6):
            for cls in F:
                d = diagnose(make_case(cls, seed=world_seed).traces, MODEL)
                c = pol.choose(MODEL, d.posterior, d.features)
                if c is not None:
                    probed[cls] += 1
                    self.assertFalse(d.confident)
                    self.assertEqual(c.probe, ECHO, cls)
        self.assertTrue(probed[F.TIMEOUT] and probed[F.ISSUER_UNAVAILABLE])


if __name__ == "__main__":
    unittest.main()
