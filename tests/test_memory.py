"""Case memory: what is stored (derived evidence only), similarity, the neighbours' opinion, and how it is mixed in."""
import dataclasses
import math
import unittest

from iso8583_agent import memory as M
from iso8583_agent.bayes import CLASSES, expert_model
from iso8583_agent.diagnosis import diagnose
from iso8583_agent.features import FEATURES
from iso8583_agent.memory import Case, CaseMemory, similarity
from iso8583_agent.policy import InfoGainPolicy
from iso8583_agent.taxonomy import FailureClass as F
from tests.worldkit import make_case

MODEL = expert_model()
A = {"response": "CODE_91", "structure": "OK", "security": "OK"}
B = {"response": "CODE_91", "structure": "OK", "security": "SECURITY_DATA_MISSING"}      # 2 of 4 pairs shared with A


def filled(n, cls=F.TIMEOUT, features=A, **kw):
    mem = CaseMemory(**kw)
    for _ in range(n):
        mem.add(features, cls, 3)
    return mem


class WhatIsStored(unittest.TestCase):
    def test_only_closed_vocabulary_evidence_can_be_stored(self):
        for bad in ({"pan": "4111111111111111"}, {"response": "4111111111111111"}, {"response": "CODE_91", "mac": "AB"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                CaseMemory().add(bad, F.TIMEOUT, 1)
        for pairs in ((("response", "NOPE"),), (("nope", "OK"),), (("echo", "OK"),), (("structure", "OK"), ("response", "CODE_91"))):
            with self.assertRaises(ValueError, msg=str(pairs)):
                Case(pairs, F.TIMEOUT, 1)

    def test_probe_evidence_and_unobserved_features_are_dropped(self):
        case = CaseMemory().add({**A, "echo": "OK", "retry": "FAILED", "late": None, "bin": None}, F.TIMEOUT, 2)
        self.assertEqual(case.features, (("response", "CODE_91"), ("security", "OK"), ("structure", "OK")))

    def test_a_case_needs_a_class_and_a_sensible_step_count_and_is_frozen(self):
        with self.assertRaises(TypeError):
            Case((), 4, 1)
        for steps in (-1, 1.5, True, "2"):
            with self.assertRaises(ValueError, msg=str(steps)):
                Case((), F.TIMEOUT, steps)
        c = Case((), F.TIMEOUT, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            c.steps = 3

    def test_everything_stored_is_a_feature_value_a_class_and_a_count(self):
        mem = filled(3)
        for case in mem.cases:
            for f, v in case.features:
                self.assertIn(v, FEATURES[f])
            self.assertEqual(set(dataclasses.asdict(case)), {"features", "cls", "steps"})

    def test_the_oldest_case_is_forgotten_first(self):
        mem = CaseMemory(capacity=3)
        for steps, cls in enumerate((F.TIMEOUT, F.INVALID_PIN, F.ROUTING_FAILURE, F.REVERSAL_PROBLEM)):
            mem.add(A, cls, steps)
        self.assertEqual([c.steps for c in mem.cases], [1, 2, 3])
        self.assertEqual(len(mem), 3)
        self.assertEqual(mem.class_counts()[F.TIMEOUT], 0)
        self.assertEqual(mem.class_counts()[F.REVERSAL_PROBLEM], 1)

    def test_a_copy_is_independent(self):
        mem = filled(2)
        twin = mem.copy()
        mem.add(A, F.TIMEOUT, 1)
        self.assertEqual((len(mem), len(twin)), (3, 2))
        self.assertEqual((twin.k, twin.capacity, twin.min_similarity, twin.min_neighbours, twin.prior_cases, twin.smoothing),
                         (M.NEIGHBOURS, M.CAPACITY, M.MIN_SIMILARITY, M.MIN_NEIGHBOURS, M.PRIOR_CASES, M.SMOOTHING))

    def test_arguments_are_checked(self):
        for kw in (dict(capacity=0), dict(k=0), dict(min_neighbours=0), dict(min_similarity=0.0), dict(min_similarity=1.1),
                   dict(prior_cases=0.0), dict(smoothing=0.0)):
            with self.assertRaises(ValueError, msg=str(kw)):
                CaseMemory(**kw)
        CaseMemory(min_similarity=1.0)
        CaseMemory(min_similarity=0.05, prior_cases=0.5, smoothing=0.01)       # small positive values are legitimate
        CaseMemory(capacity=1, k=1, min_neighbours=1)

    def test_the_designer_constants_are_pinned(self):
        self.assertEqual((M.CAPACITY, M.NEIGHBOURS, M.MIN_SIMILARITY, M.MIN_NEIGHBOURS, M.PRIOR_CASES, M.SMOOTHING), (500, 10, 0.5, 3, 10.0, 0.1))
        self.assertEqual(M.PROBE_FEATURES, {"echo", "retry"})


class Similarity(unittest.TestCase):
    def test_jaccard_over_the_observed_pairs(self):
        a, b = M._pairs(A), M._pairs(B)
        self.assertEqual(similarity(a, a), 1.0)
        self.assertEqual(similarity(a, b), 2 / 4)
        self.assertEqual(similarity(a, M._pairs({"response": "CODE_55"})), 0.0)
        self.assertEqual(similarity(a, M._pairs({"response": "CODE_91"})), 1 / 3)
        self.assertEqual(similarity((), ()), 0.0)

    def test_neighbours_are_the_closest_k_newest_first_among_equals_and_not_too_unlike(self):
        mem = CaseMemory(k=3)
        mem.add(A, F.TIMEOUT, 10)                                        # sim 1.0, oldest
        mem.add(B, F.INVALID_PIN, 11)                                    # sim 0.5
        mem.add(A, F.TIMEOUT, 12)                                        # sim 1.0, newer
        mem.add({"response": "CODE_55"}, F.INSUFFICIENT_FUNDS, 13)       # sim 0.0: never a neighbour
        mem.add(A, F.TIMEOUT, 14)                                        # sim 1.0, newest
        near = mem.neighbours(A)
        self.assertEqual([(s, c.steps) for s, c in near], [(1.0, 14), (1.0, 12), (1.0, 10)])          # k = 3 cuts the 0.5
        mem.k = 4
        self.assertEqual([(s, c.steps) for s, c in mem.neighbours(A)], [(1.0, 14), (1.0, 12), (1.0, 10), (0.5, 11)])
        mem.min_similarity = 0.6
        self.assertEqual(len(mem.neighbours(A)), 3)
        mem.min_similarity = 0.5
        self.assertEqual(len(mem.neighbours(A)), 4)                      # the bar is inclusive

    def test_a_case_with_a_different_response_is_never_a_neighbour_however_alike_the_rest_looks(self):
        rest = {"structure": "OK", "security": "OK", "card": "OK", "bin": "KNOWN", "fields": "KNOWN"}
        mem = CaseMemory()
        for _ in range(5):
            mem.add({"response": "CODE_51", **rest}, F.INSUFFICIENT_FUNDS, 1)
        query = {"response": "SILENT_TIMEOUT", **rest}
        self.assertGreater(similarity(M._pairs(query), M._pairs({"response": "CODE_51", **rest})), 0.5)    # alike without the gate
        self.assertEqual(mem.neighbours(query), [])
        self.assertEqual(len(mem.neighbours({"response": "CODE_51", **rest})), 5)
        self.assertEqual(M.GATE_FEATURE, "response")

    def test_a_query_without_a_response_cannot_be_gated_and_is_compared_on_everything_else(self):
        mem = filled(3)                                                  # A has three pairs; the query shares two of them
        for query in ({"structure": "OK", "security": "OK"}, {"structure": "OK", "security": "OK", "response": None}):
            near = mem.neighbours(query)
            self.assertEqual(len(near), 3)
            self.assertAlmostEqual(near[0][0], 2 / 3, 12)

    def test_a_query_is_compared_without_its_probe_results(self):
        mem = filled(3)
        self.assertEqual(len(mem.neighbours({**A, "echo": "FAILED", "retry": "FAILED"})), 3)


class TheNeighboursOpinion(unittest.TestCase):
    def test_too_few_neighbours_means_no_opinion(self):
        self.assertIsNone(filled(2).distribution(A))
        self.assertIsNotNone(filled(3).distribution(A))
        self.assertIsNone(CaseMemory().distribution(A))

    def test_the_distribution_is_similarity_weighted_class_counts_with_smoothing(self):
        mem = filled(3, F.TIMEOUT)
        mem.add(A, F.ISSUER_UNAVAILABLE, 2)
        dist, mass = mem.distribution(A)
        self.assertEqual(mass, 4.0)
        total = 4.0 + 10 * 0.1                                           # four identical cases plus 0.1 for each of ten classes
        self.assertAlmostEqual(dist[F.TIMEOUT], 3.1 / total, 12)
        self.assertAlmostEqual(dist[F.ISSUER_UNAVAILABLE], 1.1 / total, 12)
        self.assertAlmostEqual(dist[F.INVALID_PIN], 0.1 / total, 12)
        self.assertAlmostEqual(sum(dist.values()), 1.0, 12)
        self.assertTrue(all(p > 0 for p in dist.values()))

    def test_a_less_similar_neighbour_counts_for_less(self):
        mem = filled(3, F.TIMEOUT)
        mem.add(B, F.INVALID_PIN, 1)
        dist, mass = mem.distribution(A)
        self.assertEqual(mass, 3.5)
        self.assertAlmostEqual(dist[F.INVALID_PIN], 0.6 / 4.5, 12)

    def test_the_weight_of_the_memory_grows_with_the_similarity_mass_and_never_passes_a_half_with_k_ten(self):
        mem = CaseMemory()
        self.assertEqual(mem.weight(0.0), 0.0)
        self.assertEqual(mem.weight(10.0), 0.5)
        self.assertAlmostEqual(mem.weight(4.0), 4 / 14, 12)
        self.assertLess(mem.weight(1.0), mem.weight(2.0))
        big = filled(60, F.TIMEOUT)
        dist, mass = big.distribution(A)
        self.assertEqual(mass, 10.0)                                     # only K = 10 neighbours are counted
        self.assertEqual(big.weight(mass), 0.5)


class Blending(unittest.TestCase):
    def silent(self):
        d = diagnose(make_case(F.TIMEOUT).traces, MODEL)
        assert not d.confident
        return d

    def test_with_no_opinion_the_posterior_is_returned_untouched(self):
        d = self.silent()
        self.assertIs(CaseMemory().blend(d.posterior, d.features), d.posterior)
        self.assertIs(filled(2).blend(d.posterior, d.features), d.posterior)

    def test_the_result_is_the_exact_mixture_and_still_a_distribution(self):
        d = self.silent()
        mem = CaseMemory()
        for _ in range(5):
            mem.add(d.features, F.ISSUER_UNAVAILABLE, 4)
        dist, mass = mem.distribution(d.features)
        w = mass / (mass + 10.0)
        self.assertEqual(w, 5 / 15)
        out = mem.blend(d.posterior, d.features)
        for c in CLASSES:
            self.assertAlmostEqual(out.probs[c], (1 - w) * d.posterior.probs[c] + w * dist[c], 12)
        self.assertAlmostEqual(sum(out.probs.values()), 1.0, 12)
        self.assertGreater(out.probs[F.ISSUER_UNAVAILABLE], d.posterior.probs[F.ISSUER_UNAVAILABLE])

    def test_the_memory_can_move_belief_by_at_most_half_and_never_rules_a_class_out(self):
        d = self.silent()
        mem = CaseMemory()
        for _ in range(40):
            mem.add(d.features, F.ROUTING_FAILURE, 4)
        out = mem.blend(d.posterior, d.features)
        for c in CLASSES:
            self.assertGreater(out.probs[c], 0.5 * d.posterior.probs[c] - 1e-12)
            self.assertGreater(out.probs[c], 0.0)
        self.assertLessEqual(out.probs[F.ROUTING_FAILURE], 0.5 * d.posterior.probs[F.ROUTING_FAILURE] + 0.5 + 1e-12)

    def test_later_evidence_still_updates_the_blended_belief_like_any_posterior(self):
        d = self.silent()
        mem = filled(5, F.TIMEOUT, d.features)
        out = mem.blend(d.posterior, d.features)
        after = MODEL.update_posterior(out, {"echo": "FAILED"})
        self.assertAlmostEqual(sum(after.probs.values()), 1.0, 12)
        want = {c: out.probs[c] * MODEL.likelihood(c, "echo", "FAILED") for c in CLASSES}
        z = sum(want.values())
        for c in CLASSES:
            self.assertAlmostEqual(after.probs[c], want[c] / z, 9)

    def test_it_never_looks_at_the_probe_results_of_the_query(self):
        d = self.silent()
        mem = filled(5, F.TIMEOUT, d.features)
        a = mem.blend(d.posterior, d.features)
        b = mem.blend(d.posterior, {**d.features, "echo": "OK"})
        self.assertEqual(a.probs, b.probs)


class WhatItIsFor(unittest.TestCase):
    def test_enough_similar_resolved_cases_make_an_ambiguous_silence_confident_so_no_probe_is_needed(self):
        d = diagnose(make_case(F.TIMEOUT).traces, MODEL)
        self.assertFalse(d.confident)
        pol = InfoGainPolicy(epsilon=0.0)
        self.assertIsNotNone(pol.choose(MODEL, d.posterior, d.features))
        mem = filled(10, F.TIMEOUT, d.features)
        blended = mem.blend(d.posterior, d.features)
        self.assertTrue(blended.confident)
        self.assertIs(blended.top, F.TIMEOUT)
        self.assertIsNone(pol.choose(MODEL, blended, d.features))

    def test_memory_of_a_different_symptom_does_not_change_a_diagnosis(self):
        d = diagnose(make_case(F.TIMEOUT).traces, MODEL)
        other = diagnose(make_case(F.INSUFFICIENT_FUNDS).traces, MODEL)
        mem = filled(20, F.INSUFFICIENT_FUNDS, other.features)
        self.assertIs(mem.blend(d.posterior, d.features), d.posterior)

    def test_it_stores_one_case_per_class_from_real_generated_traces_without_error(self):
        mem = CaseMemory()
        for cls in F:
            d = diagnose(make_case(cls).traces, MODEL)
            mem.add(d.features, cls, 1)
        self.assertEqual(sum(mem.class_counts().values()), 10)
        self.assertTrue(math.isclose(sum(mem.class_counts().values()), len(mem)))


if __name__ == "__main__":
    unittest.main()
