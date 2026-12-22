"""Calibration: the method (hand-derived cases) and the recorded result (golden file, replayed)."""
import dataclasses
import json
import pathlib
import unittest

from iso8583_agent import bayes, calibration as C, rules
from iso8583_agent.bayes import expert_model
from iso8583_agent.simulator import generate_dataset, generate_novel_cases
from iso8583_agent.simulator_world import DEV_WORLD
from iso8583_agent.taxonomy import FailureClass as F
from tests.fixtures import REQ_0200, RESP_0210, trace

from iso8583_agent.simulator import TODAY as DEV_TODAY  # noqa: E402

GOLDEN = pathlib.Path(__file__).resolve().parent / "golden" / "calibration.json"


def out(least=1.0, label=F.TIMEOUT, top_correct=1.0, top_prob=0.9, rule_correct=1.0, rule_score=0.9):
    return C.Outcome(label, top_correct, top_prob, rule_correct, rule_score, least)


class ChooseThreshold(unittest.TestCase):
    def test_a_weak_cluster_below_a_strong_one_sets_the_bar_just_above_the_weak_one(self):
        pairs = [(0.5, 1.0)] * 50 + [(0.5, 0.0)] * 50 + [(0.9, 1.0)] * 100
        self.assertEqual(C.choose_threshold(pairs), 0.51)

    def test_when_everything_is_reliable_the_bar_is_the_lowest(self):
        self.assertEqual(C.choose_threshold([(0.3, 1.0)] * 30), 0.01)

    def test_a_bad_stretch_hidden_inside_a_large_good_sample_is_still_found(self):
        """Cumulative precision would call this 98% and accept it; the windowed rule sees the 30 weak cases."""
        pairs = [(0.6, 0.0)] * 30 + [(0.9, 1.0)] * 1500
        self.assertEqual(C.choose_threshold(pairs), 0.61)

    def test_equal_scores_are_judged_together_not_in_whatever_order_they_arrive(self):
        """4 wrong of 30 tied cases is 87% whichever order they come in: the bar must exclude them."""
        right_first = [(0.5, 1.0)] * 26 + [(0.5, 0.0)] * 4 + [(0.9, 1.0)] * 100
        wrong_first = [(0.5, 0.0)] * 4 + [(0.5, 1.0)] * 26 + [(0.9, 1.0)] * 100
        self.assertEqual(C.choose_threshold(right_first), 0.51)
        self.assertEqual(C.choose_threshold(wrong_first), 0.51)

    def test_errors_spread_evenly_through_the_scores_are_not_bunched_together(self):
        """One wrong answer in ten at every score level is 90% in every window of 30. Sorting the wrong ones to the
        front (as if they were all low scored) would fake a bad stretch and reject a bar that is fine."""
        pairs = [(0.3 + 0.001 * i, 0.0 if i % 10 == 0 else 1.0) for i in range(200)]
        self.assertEqual(C.choose_threshold(pairs), 0.01)

    def test_the_bar_can_be_as_high_as_one(self):
        pairs = [(0.99, 0.0)] * 100 + [(1.0, 1.0)] * 30
        self.assertEqual(C.choose_threshold(pairs), 1.0)

    def test_exactly_the_target_precision_passes(self):
        pairs = [(0.5, 1.0)] * 27 + [(0.5, 0.0)] * 3
        self.assertEqual(C.choose_threshold(pairs), 0.01)
        self.assertEqual(C.choose_threshold([(0.5, 1.0)] * 26 + [(0.5, 0.0)] * 4 + [(0.9, 1.0)] * 30), 0.51)

    def test_float_noise_in_a_score_does_not_move_the_bar(self):
        pairs = [(0.44999999999999996, 1.0)] * 30 + [(0.44, 0.0)] * 30
        self.assertEqual(C.choose_threshold(pairs), 0.45)

    def test_fractional_credit_counts_as_a_fraction(self):
        self.assertEqual(C.choose_threshold([(0.5, 0.5)] * 60 + [(0.8, 1.0)] * 30), 0.51)

    def test_too_little_evidence_is_an_error_not_a_guess(self):
        with self.assertRaises(ValueError):
            C.choose_threshold([(0.9, 1.0)] * 29)
        with self.assertRaises(ValueError):
            C.choose_threshold([(0.9, 0.0)] * 100)

    def test_bad_arguments_are_rejected_for_the_right_reason(self):
        for kw in ({"target": 0}, {"target": 1.1}, {"window": 0}):
            with self.assertRaisesRegex(ValueError, "target must be"):
                C.choose_threshold([(0.9, 1.0)] * 40, **kw)

    def test_the_extreme_valid_arguments_are_accepted(self):
        self.assertEqual(C.choose_threshold([(0.9, 1.0)], window=1), 0.01)           # a window of one case
        self.assertEqual(C.choose_threshold([(0.9, 1.0)] * 40, target=1.0), 0.01)    # a perfect target

    def test_a_stricter_target_never_lowers_the_bar(self):
        pairs = [(0.3, 0.7)] * 100 + [(0.6, 0.9)] * 100 + [(0.9, 1.0)] * 100
        bars = [C.choose_threshold(pairs, target=t) for t in (0.6, 0.8, 0.9, 1.0)]
        self.assertEqual(bars, sorted(bars))
        self.assertEqual(bars, [0.01, 0.31, 0.31, 0.61])

    def test_the_two_wrappers_read_the_right_columns_and_skip_novel_cases(self):
        a = [out(top_prob=0.9, top_correct=1.0, rule_score=0.4, rule_correct=0.0)] * 40
        b = [out(top_prob=0.2, top_correct=0.0, rule_score=0.9, rule_correct=1.0)] * 40
        junk = [out(label=None, top_prob=0.5, top_correct=0.0, rule_score=0.95, rule_correct=0.0)] * 50
        self.assertEqual(C.choose_confident_posterior(a + b + junk), 0.21)
        self.assertEqual(C.choose_rule_confident_score(a + b + junk), 0.41)


class Reliability(unittest.TestCase):
    def test_bands_count_and_average(self):
        rows = C.reliability_table([(0.05, 1.0), (0.05, 0.0), (0.95, 1.0), (1.0, 1.0), (0.5, 0.5)])
        self.assertEqual(rows, [(0.0, 2, 0.5), (0.5, 1, 0.5), (0.9, 2, 1.0)])


class Novelty(unittest.TestCase):
    def test_rates(self):
        known = [out(least=0.5)] * 98 + [out(least=0.01)] * 2
        novel = [out(least=0.01, label=None)] * 9 + [out(least=0.5, label=None)]
        self.assertEqual(C.novelty_rates(known, novel, 0.03), (0.02, 0.9))
        self.assertEqual(C.novelty_rates(known, novel, 0.01), (0.0, 0.0))        # strictly below the bar

    def test_the_chosen_bar_sits_between_the_two_populations_on_a_log_scale(self):
        known = [out(least=1.0)] * 100
        novel = [out(least=0.01, label=None)] * 100
        eps = C.choose_explained_min(known, novel)
        self.assertGreater(eps, 0.01)
        self.assertLess(eps, 0.996)
        self.assertEqual(C.novelty_rates(known, novel, eps), (0.0, 1.0))
        self.assertAlmostEqual(eps, (0.01 * 0.996) ** 0.5, delta=0.03)            # log-midpoint of the feasible range (0.0101 .. 0.996)

    def test_no_feasible_bar_is_an_error(self):
        with self.assertRaises(ValueError):
            C.choose_explained_min([out(least=0.001)] * 100, [out(least=0.01, label=None)] * 100)

    def test_one_false_novelty_in_a_hundred_is_allowed_two_are_not(self):
        novel = [out(least=0.01, label=None)] * 100
        self.assertIsInstance(C.choose_explained_min([out(least=0.001)] + [out()] * 99, novel), float)
        with self.assertRaises(ValueError):
            C.choose_explained_min([out(least=0.001)] * 2 + [out()] * 98, novel)

    def test_one_missed_novelty_in_a_hundred_is_allowed_two_are_not(self):
        known = [out()] * 100
        self.assertIsInstance(C.choose_explained_min(known, [out(least=1.0, label=None)] + [out(least=0.01, label=None)] * 99), float)
        with self.assertRaises(ValueError):
            C.choose_explained_min(known, [out(least=1.0, label=None)] * 2 + [out(least=0.01, label=None)] * 98)

    def test_both_populations_are_required(self):
        with self.assertRaises(ValueError):
            C.novelty_rates([], [out()], 0.1)
        with self.assertRaises(ValueError):
            C.novelty_rates([out()], [], 0.1)

    def test_the_grid(self):
        self.assertEqual(len(C.EPS_GRID), 258)
        self.assertAlmostEqual(C.EPS_GRID[0], 0.0005)
        self.assertAlmostEqual(C.EPS_GRID[-1], 0.996)
        self.assertEqual(list(C.EPS_GRID), sorted(C.EPS_GRID))


class Evaluate(unittest.TestCase):
    def setUp(self):
        self.model = expert_model()

    def run_cases(self, cases):
        return C.evaluate([(c.label, c.traces, c.today) for c in cases], self.model)

    def test_one_outcome_per_case_with_the_label_carried_through(self):
        cases = generate_dataset(DEV_WORLD, 40, 5)
        outcomes = self.run_cases(cases)
        self.assertEqual([o.label for o in outcomes], [c.label for c in cases])
        for o in outcomes:
            self.assertIn(o.top_correct, (0.0, 1.0))
            self.assertTrue(0 < o.top_prob <= 1 and 0 <= o.rule_score <= 1 and 0 < o.least_explained <= 1)
        self.assertGreater(C.accuracy(outcomes), 0.8)

    def test_injected_novelties_are_flagged_and_ordinary_failures_are_not(self):
        known = self.run_cases(generate_dataset(DEV_WORLD, 200, 6))
        novel = self.run_cases(generate_novel_cases(DEV_WORLD, 100, 7))
        self.assertTrue(all(o.label is None and o.top_correct == 0.0 and o.rule_correct == 0.0 for o in novel))
        self.assertTrue(all(o.least_explained < bayes.EXPLAINED_MIN for o in novel))
        self.assertTrue(all(o.least_explained >= bayes.EXPLAINED_MIN for o in known))

    def test_an_approved_transaction_has_no_hypothesis_so_the_rule_score_is_zero(self):
        (o,) = C.evaluate([(F.TIMEOUT, [trace("0200", REQ_0200, "0210", RESP_0210)], DEV_TODAY)], self.model)
        self.assertEqual((o.rule_score, o.rule_correct), (0.0, 0.0))

    def test_outcomes_are_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            out().top_prob = 0.0

    def test_accuracy_ignores_novel_cases(self):
        self.assertEqual(C.accuracy([out(top_correct=1.0), out(top_correct=0.0), out(label=None, top_correct=0.0)]), 0.5)


class RecordedResult(unittest.TestCase):
    """The golden file is the evidence behind three constants. These tests make it impossible to change a constant, or
    the generator or the expert model underneath it, without re-running `make calibrate` and reviewing the diff."""

    @classmethod
    def setUpClass(cls):
        cls.g = json.loads(GOLDEN.read_text())

    def test_the_constants_in_the_code_are_the_recorded_choice(self):
        self.assertEqual(self.g["chosen"], {"CONFIDENT_POSTERIOR": bayes.CONFIDENT_POSTERIOR,
                                            "CONFIDENT_SCORE": rules.CONFIDENT_SCORE, "EXPLAINED_MIN": bayes.EXPLAINED_MIN})

    def test_the_recorded_policy_is_the_modules_policy(self):
        self.assertEqual(self.g["policy"], {"target_precision": C.TARGET_PRECISION, "max_false_novelty": C.MAX_FALSE_NOVELTY,
                                            "min_detection": C.MIN_DETECTION, "window": C.MIN_SUPPORT})

    def test_it_was_fitted_on_dev_only_and_validated_on_fresh_seeds(self):
        self.assertEqual(self.g["world"], "dev")
        self.assertEqual(len(set(self.g["seeds"].values())), 4)

    def test_the_validation_run_meets_the_policy(self):
        v = self.g["validation"]
        self.assertGreaterEqual(v["posterior_above_bar"]["precision"], C.TARGET_PRECISION)
        self.assertGreaterEqual(v["rule_score_above_bar"]["precision"], C.TARGET_PRECISION)
        self.assertLessEqual(v["novelty"]["false"], C.MAX_FALSE_NOVELTY)
        self.assertGreaterEqual(v["novelty"]["detected"], C.MIN_DETECTION)

    def test_replaying_the_calibration_reproduces_the_recorded_file(self):
        import sys
        sys.path.insert(0, str(GOLDEN.parent.parent))
        try:
            import calibrate
        finally:
            sys.path.pop(0)
        self.assertEqual(json.loads(json.dumps(calibrate.run(), sort_keys=True)), self.g)


if __name__ == "__main__":
    unittest.main()
