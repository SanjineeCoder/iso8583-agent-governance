import random, unittest
from iso8583_agent.metrics import expected_topk_credit, ranked_with_random_ties, tie_groups, top1_credit
from iso8583_agent.rules import Hypothesis, RuleResult, run_rules, run_rules_on_trace
from iso8583_agent.taxonomy import FailureClass as F
from tests.fixtures import REQ_0200, RESP_0210, trace, with_
from tests.test_rules import random_trace


def result(*pairs):
    return RuleResult(frozenset(), {}, [Hypothesis(c, s, ()) for c, s in pairs])


def code(c):
    return run_rules_on_trace(trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: c})))


class TieGroups(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(tie_groups(code("05")), [[F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD]])
        self.assertEqual(tie_groups(run_rules_on_trace(trace("0200", REQ_0200, elapsed=30000))),
                         [[F.TIMEOUT], [F.ISSUER_UNAVAILABLE]])
        self.assertEqual(tie_groups(run_rules([])), [])

    def test_classes_inside_a_group_are_sorted_by_number(self):
        r = result((F.ROUTING_FAILURE, 0.5), (F.TIMEOUT, 0.5), (F.MALFORMED_FIELD, 0.5))
        self.assertEqual(tie_groups(r), [[F.MALFORMED_FIELD, F.TIMEOUT, F.ROUTING_FAILURE]])

    def test_scores_equal_to_nine_decimals_tie(self):
        self.assertEqual(len(tie_groups(result((F.TIMEOUT, 0.5), (F.INVALID_PIN, 0.5 - 1e-12)))), 1)
        self.assertEqual(len(tie_groups(result((F.TIMEOUT, 0.5), (F.INVALID_PIN, 0.5 - 1e-6)))), 2)
        self.assertEqual(len(tie_groups(result((F.TIMEOUT, 0.5 + 3e-10), (F.INVALID_PIN, 0.5)))), 1)     # 9-decimal tolerance


class Credit(unittest.TestCase):
    def test_unique_top(self):
        r = code("55")
        self.assertEqual(top1_credit(r, F.INVALID_PIN), 1.0)
        self.assertEqual(top1_credit(r, F.INSUFFICIENT_FUNDS), 0.0)

    def test_three_way_tie_is_credited_fractionally_and_fairly(self):
        r = code("05")
        for c in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD):
            self.assertAlmostEqual(expected_topk_credit(r, c, 1), 1 / 3)
            self.assertAlmostEqual(expected_topk_credit(r, c, 2), 2 / 3)
            self.assertAlmostEqual(expected_topk_credit(r, c, 3), 1.0)
        self.assertEqual(expected_topk_credit(r, F.TIMEOUT, 3), 0.0)       # not a hypothesis at all

    def test_tie_straddling_the_k_boundary(self):
        r = result((F.TIMEOUT, 0.9), (F.INVALID_PIN, 0.5), (F.INSUFFICIENT_FUNDS, 0.5), (F.MALFORMED_FIELD, 0.5))
        self.assertEqual(expected_topk_credit(r, F.TIMEOUT, 1), 1.0)
        self.assertEqual(expected_topk_credit(r, F.INVALID_PIN, 1), 0.0)
        self.assertAlmostEqual(expected_topk_credit(r, F.INVALID_PIN, 2), 1 / 3)
        self.assertAlmostEqual(expected_topk_credit(r, F.INVALID_PIN, 3), 2 / 3)
        self.assertAlmostEqual(expected_topk_credit(r, F.INVALID_PIN, 4), 1.0)
        self.assertAlmostEqual(expected_topk_credit(r, F.INVALID_PIN, 10), 1.0)

    def test_second_group_unreachable_when_first_fills_k(self):
        r = result((F.TIMEOUT, 0.9), (F.ISSUER_UNAVAILABLE, 0.9), (F.INVALID_PIN, 0.5))
        self.assertEqual(expected_topk_credit(r, F.INVALID_PIN, 2), 0.0)
        self.assertEqual(expected_topk_credit(r, F.INVALID_PIN, 3), 1.0)

    def test_k_must_be_positive(self):
        for k in (0, -1):
            with self.assertRaises(ValueError):
                expected_topk_credit(code("55"), F.INVALID_PIN, k)

    def test_no_hypotheses_means_no_credit(self):
        self.assertEqual(top1_credit(run_rules([]), F.TIMEOUT), 0.0)

    def test_top1_credit_over_all_classes_sums_to_one_when_there_is_any_hypothesis(self):
        rng = random.Random(4)
        for _ in range(400):
            r = run_rules_on_trace(random_trace(rng))
            total = sum(top1_credit(r, c) for c in F)
            self.assertAlmostEqual(total, 1.0 if r.hypotheses else 0.0)

    def test_credit_never_exceeds_one_and_grows_with_k(self):
        rng = random.Random(9)
        for _ in range(200):
            r = run_rules_on_trace(random_trace(rng))
            for c in F:
                values = [expected_topk_credit(r, c, k) for k in range(1, 11)]
                self.assertTrue(all(0.0 <= v <= 1.0 for v in values))
                self.assertEqual(values, sorted(values))


class RandomTieBreaking(unittest.TestCase):
    def test_is_a_reproducible_permutation_that_respects_group_order(self):
        r = result((F.TIMEOUT, 0.9), (F.INVALID_PIN, 0.5), (F.INSUFFICIENT_FUNDS, 0.5), (F.MALFORMED_FIELD, 0.1))
        a = ranked_with_random_ties(r, random.Random(1))
        self.assertEqual(a, ranked_with_random_ties(r, random.Random(1)))
        self.assertEqual(sorted(a, key=int), sorted([h.cls for h in r.hypotheses], key=int))
        self.assertEqual(a[0], F.TIMEOUT)
        self.assertEqual(a[3], F.MALFORMED_FIELD)

    def test_every_tied_class_gets_to_be_first_sometimes(self):
        r = code("05")
        firsts = {ranked_with_random_ties(r, random.Random(seed))[0] for seed in range(60)}
        self.assertEqual(firsts, {F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD})

    def test_does_not_mutate_the_result(self):
        r = code("05")
        before = [h.cls for h in r.hypotheses]
        ranked_with_random_ties(r, random.Random(3))
        self.assertEqual([h.cls for h in r.hypotheses], before)
        self.assertEqual(tie_groups(r), tie_groups(code("05")))


class WhyCreditExists(unittest.TestCase):
    def test_class_number_tiebreak_alone_would_bias_recall(self):
        """With code 05 the plain ranking always puts class 6 first; fractional credit treats 6, 7 and 8 alike."""
        r = code("05")
        self.assertEqual(r.top.cls, F.INSUFFICIENT_FUNDS)
        hard = {c: 1.0 if r.top.cls == c else 0.0 for c in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD)}
        fair = {c: top1_credit(r, c) for c in hard}
        self.assertEqual(sorted(hard.values()), [0.0, 0.0, 1.0])
        self.assertEqual(len({round(v, 9) for v in fair.values()}), 1)


if __name__ == "__main__":
    unittest.main()
