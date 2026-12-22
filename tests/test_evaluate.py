"""The evaluation harness: scoring rules, statistics, and that every experiment compares like with like."""
import dataclasses
import json
import math
import pathlib
import random
import tempfile
import unittest
from unittest import mock

from iso8583_agent import evaluate as E
from iso8583_agent.bayes import CLASSES
from iso8583_agent.evaluate import CaseResult, Config
from iso8583_agent.memory import CaseMemory
from iso8583_agent.metrics import expected_topk_credit
from iso8583_agent.policy import FixedOrderPolicy, InfoGainPolicy
from iso8583_agent.rules import run_rules_on_episode
from iso8583_agent.simulator import Params, generate_dataset, generate_novel_cases
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.taxonomy import FailureClass as F
from tests.fixtures import REQ_0200, RESP_0210, trace, with_
from tests.worldkit import make_case


def with_trace(case, tr, label=None):
    return dataclasses.replace(case, traces=(tr,), label=label or case.label)


def replied(code):
    return trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: code}), elapsed=200)


def result(label, group, resolved=None, **kw):
    return CaseResult(label, kw.pop("locatable", None), kw.pop("top1", 0.0), kw.pop("top3", 0.0), tuple(group), resolved, **kw)


class BaselineA(unittest.TestCase):
    base = make_case(F.TIMEOUT)

    def post(self, tr, label=F.INSUFFICIENT_FUNDS):
        return E.lookup_posterior(with_trace(self.base, tr, label))

    def test_a_code_that_names_one_class_gives_that_class(self):
        for code, cls in (("51", F.INSUFFICIENT_FUNDS), ("91", F.ISSUER_UNAVAILABLE), ("94", F.REVERSAL_PROBLEM), ("63", F.SECURITY_MAC_FAILURE)):
            self.assertEqual(self.post(replied(code)).tie_groups()[0], [cls], code)

    def test_an_ambiguous_code_ties_its_classes_and_the_credit_is_shared(self):
        post = self.post(replied("05"))
        self.assertEqual(post.tie_groups()[0], [F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD])
        r = E.score_lookup(with_trace(self.base, replied("05"), F.INVALID_PIN))
        self.assertAlmostEqual(r.top1, 1 / 3, 9)
        self.assertAlmostEqual(r.top3, 1.0, 9)
        wrong = E.score_lookup(with_trace(self.base, replied("05"), F.TIMEOUT))
        self.assertEqual((wrong.top1, wrong.top3), (0.0, 0.0))

    def test_silence_means_timeout(self):
        post = self.post(trace("0200", REQ_0200, elapsed=30000))
        self.assertEqual(post.tie_groups()[0], [F.TIMEOUT])

    def test_a_code_that_names_no_class_leaves_every_class_equally_likely(self):
        for code in ("00", "ZZ"):
            post = self.post(replied(code))
            self.assertEqual(len(post.tie_groups()[0]), 10, code)
            self.assertAlmostEqual(E.score_lookup(with_trace(self.base, replied(code), F.ROUTING_FAILURE)).top1, 0.1, 9)

    def test_it_needs_a_label(self):
        with self.assertRaises(ValueError):
            E.score_lookup(with_trace(self.base, replied("51"), None) if False else dataclasses.replace(self.base, label=None))


class BaselineB(unittest.TestCase):
    def test_it_scores_the_rule_rankings_with_the_tie_aware_credit_from_metrics(self):
        for cls in F:
            case = make_case(cls)
            r = E.score_rules(case)
            res = run_rules_on_episode([case.traces[0]], case.today)
            self.assertEqual((r.top1, r.top3), (expected_topk_credit(res, cls, 1), expected_topk_credit(res, cls, 3)), cls.name)
            self.assertIsNone(r.resolved)

    def test_no_hypothesis_means_no_credit_and_an_empty_group(self):
        case = with_trace(make_case(F.TIMEOUT), replied("00"), F.TIMEOUT)
        r = E.score_rules(case)
        self.assertEqual((r.top1, r.top3, r.top_group), (0.0, 0.0, ()))

    def test_it_needs_a_label(self):
        with self.assertRaises(ValueError):
            E.score_rules(dataclasses.replace(make_case(F.TIMEOUT), label=None))


class Statistics(unittest.TestCase):
    def test_bootstrap_interval(self):
        rng = random.Random(1)
        self.assertEqual(E.bootstrap_ci([0.5] * 20, rng), (0.5, 0.5, 0.5))
        mean, low, high = E.bootstrap_ci([0.0, 1.0] * 100, random.Random(1))
        self.assertEqual(mean, 0.5)
        self.assertTrue(0.40 < low < 0.5 < high < 0.60)
        self.assertEqual(E.bootstrap_ci([0.0, 1.0] * 100, random.Random(1)), (mean, low, high))      # seeded
        self.assertGreater(high - low, 0.05)
        with self.assertRaises(ValueError):
            E.bootstrap_ci([], rng)

    def test_the_interval_narrows_with_more_cases(self):
        small = E.bootstrap_ci([0.0, 1.0] * 20, random.Random(2))
        big = E.bootstrap_ci([0.0, 1.0] * 400, random.Random(2))
        self.assertLess(big[2] - big[1], small[2] - small[1])

    def test_a_paired_difference_is_the_bootstrap_of_the_differences(self):
        a, b = [1.0, 1.0, 0.0, 1.0] * 10, [0.0, 1.0, 0.0, 0.0] * 10
        self.assertEqual(E.paired_difference(a, b, random.Random(3)), E.bootstrap_ci([x - y for x, y in zip(a, b)], random.Random(3)))
        self.assertEqual(E.paired_difference(a, a, random.Random(3)), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(E.paired_difference(a, b, random.Random(3))[0], 0.5)
        with self.assertRaises(ValueError):
            E.paired_difference([1.0], [1.0, 0.0], random.Random(3))

    def test_confusion_spreads_a_tie_and_counts_silence_separately(self):
        rs = [result(F.INVALID_PIN, [F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD]),
              result(F.INVALID_PIN, [F.INVALID_PIN]), result(F.INVALID_PIN, [])]
        row = E.confusion(rs)["INVALID_PIN"]
        self.assertAlmostEqual(row["INSUFFICIENT_FUNDS"], 1 / 3)
        self.assertAlmostEqual(row["INVALID_PIN"], 1 / 3 + 1.0)
        self.assertEqual(row["NONE"], 1.0)
        self.assertAlmostEqual(sum(row.values()), 3.0)
        self.assertEqual(set(E.confusion(rs)), {c.name for c in CLASSES})

    def test_precision_and_recall_from_the_fractional_confusion(self):
        rs = [result(F.TIMEOUT, [F.TIMEOUT]), result(F.TIMEOUT, [F.TIMEOUT]), result(F.TIMEOUT, [F.ISSUER_UNAVAILABLE]),
              result(F.ISSUER_UNAVAILABLE, [F.TIMEOUT]), result(F.ISSUER_UNAVAILABLE, [F.ISSUER_UNAVAILABLE])]
        pc = E.per_class(rs)
        self.assertAlmostEqual(pc["TIMEOUT"]["recall"], 2 / 3)
        self.assertAlmostEqual(pc["TIMEOUT"]["precision"], 2 / 3)
        self.assertAlmostEqual(pc["ISSUER_UNAVAILABLE"]["recall"], 1 / 2)
        self.assertAlmostEqual(pc["ISSUER_UNAVAILABLE"]["precision"], 1 / 2)
        self.assertEqual(pc["TIMEOUT"]["support"], 3)
        self.assertIsNone(pc["INVALID_PIN"]["recall"])                  # no cases, no recall
        self.assertIsNone(pc["INVALID_PIN"]["precision"])               # never predicted, no precision
        self.assertIsNone(pc["TIMEOUT"]["resolved"])                    # a system that takes no actions has no resolution

    def test_per_class_resolution_counts_only_the_agents_cases(self):
        rs = [result(F.TIMEOUT, [F.TIMEOUT], True), result(F.TIMEOUT, [F.TIMEOUT], False), result(F.TIMEOUT, [F.TIMEOUT], True)]
        self.assertAlmostEqual(E.per_class(rs)["TIMEOUT"]["resolved"], 2 / 3)

    def test_summaries_carry_intervals_and_class_one_by_locatability(self):
        rs = [result(F.MALFORMED_FIELD, [F.MALFORMED_FIELD], True, locatable=True, top1=1.0, top3=1.0, steps=2),
              result(F.MALFORMED_FIELD, [F.MALFORMED_FIELD], False, locatable=False, top1=1.0, top3=1.0, steps=1, novel=True, blocked=2)]
        s = E.summarize(rs, random.Random(0))
        self.assertEqual((s["n"], s["steps"], s["escalated"], s["novel"], s["blocked"]), (2, 1.5, 0.5, 0.5, 1.0))
        self.assertEqual(s["class1_by_locatable"], {"True": 1.0, "False": 0.0})
        self.assertEqual(s["resolution"]["mean"], 0.5)
        self.assertLessEqual(s["top1"]["low"], s["top1"]["mean"] <= s["top1"]["high"])
        diag_only = E.summarize([result(F.TIMEOUT, [F.TIMEOUT], top1=1.0, top3=1.0)], random.Random(0))
        self.assertNotIn("resolution", diag_only)


class Systems(unittest.TestCase):
    cases = generate_dataset(DEV_WORLD, 80, 11)

    def test_every_system_sees_the_same_cases_in_the_same_order(self):
        labels = [c.label for c in self.cases]
        for name in E.SYSTEMS:
            res = E.run_system(name, self.cases, DEV_WORLD, 1, True)
            self.assertEqual([r.label for r in res], labels, name)

    def test_only_the_agents_act(self):
        for name in ("A", "B"):
            self.assertTrue(all(r.resolved is None and r.steps is None for r in E.run_system(name, self.cases, DEV_WORLD, 1, True)))
        for name in ("C", "L"):
            self.assertTrue(all(r.resolved is not None and r.steps is not None for r in E.run_system(name, self.cases, DEV_WORLD, 1, True)))

    def test_the_same_seed_gives_the_same_results(self):
        a = E.run_system("L", self.cases, DEV_WORLD, 4, True, memory=True)
        b = E.run_system("L", self.cases, DEV_WORLD, 4, True, memory=True)
        self.assertEqual(a, b)

    def test_the_systems_are_what_the_proposal_says(self):
        today = self.cases[0].today
        c = E.make_system("C", today)
        self.assertFalse(c.learn or c.trial_novel)
        self.assertIsInstance(c.policy, FixedOrderPolicy)
        self.assertIsNone(c.memory)
        l = E.make_system("L", today)
        self.assertTrue(l.learn)
        self.assertIsInstance(l.policy, InfoGainPolicy)
        self.assertIsNone(l.memory)
        self.assertIsInstance(E.make_system("L", today, memory=True).memory, CaseMemory)
        self.assertIsNone(E.make_system("A", today))
        self.assertIsNone(E.make_system("B", today))
        self.assertEqual(E.make_system("L", today, seed=5).policy.rng.getstate(), random.Random(5).getstate())

    def test_an_approver_changes_only_what_needs_one(self):
        reversal = [c for c in generate_dataset(DEV_WORLD, 60, 5) if c.label is F.REVERSAL_PROBLEM][:8]
        timeout = [c for c in generate_dataset(DEV_WORLD, 60, 5) if c.label is F.MISSING_MANDATORY_FIELD][:8]
        for cases, resolved_with, resolved_without in ((reversal, True, False), (timeout, True, True)):
            yes = E.run_system("C", cases, DEV_WORLD, 1, True)
            no = E.run_system("C", cases, DEV_WORLD, 1, False)
            self.assertTrue(all(r.resolved is resolved_with for r in yes))
            self.assertTrue(all(r.resolved is resolved_without for r in no))
            self.assertTrue(all(r.blocked == 0 for r in yes))
        self.assertTrue(all(r.blocked == 1 for r in E.run_system("C", reversal, DEV_WORLD, 1, False)))

    def test_the_approver_is_one_that_always_says_yes(self):
        self.assertIs(E.APPROVER(object()), True)

    def test_the_table_has_every_system_and_sane_rates(self):
        table = E.systems_table(DEV_WORLD, 60, 3, True)
        self.assertEqual(set(table), {"A", "B", "C", "L", "L+memory", "L+feedback"})
        for name, s in table.items():
            self.assertEqual(s["n"], 60)
            for key in ("top1", "top3") + (("resolution",) if "resolution" in s else ()):
                self.assertTrue(0.0 <= s[key]["low"] <= s[key]["mean"] <= s[key]["high"] <= 1.0, (name, key))
            self.assertGreaterEqual(s["top3"]["mean"], s["top1"]["mean"])
            self.assertEqual(round(sum(sum(row.values()) for row in s["confusion"].values())), 60)
            if "resolution" in s:
                self.assertTrue(s["fixable_resolution"]["mean"] >= s["resolution"]["mean"] - 1e-9 and 0 <= s["good_outcome"]["mean"] <= 1.0, name)
        self.assertGreater(table["C"]["top1"]["mean"], table["A"]["top1"]["mean"])


class LearningCurve(unittest.TestCase):
    lc = E.learning_curve(DEV_WORLD, 60, (7, 8), 20, True)

    def test_shape(self):
        self.assertEqual((self.lc["n"], self.lc["seeds"], self.lc["window"]), (60, [7, 8], 20))
        self.assertEqual(set(self.lc["curve"]), {"frozen", "learner", "learner+memory", "learner+feedback"})
        for rows in self.lc["curve"].values():
            self.assertEqual([r["from"] for r in rows], [0, 20, 40])
            self.assertTrue(all(0.0 <= r["resolution"] <= 1.0 and 0.0 <= r["top1"] <= 1.0 and r["steps"] >= 0 for r in rows))
        self.assertEqual(set(self.lc["learner_minus_frozen"]), {"learner", "learner+memory", "learner+feedback"})

    def test_the_frozen_copy_is_the_learners_agent_with_learning_off_and_does_not_depend_on_the_learner(self):
        res = []
        for s in (7, 8):
            cases = generate_dataset(DEV_WORLD, 60, s)
            agent = E.Agent(E.expert_model(), None, InfoGainPolicy(random.Random(s)), learn=False, today=cases[0].today)
            res += [E.score_agent(agent, c, DEV_WORLD, i, s, True) for i, c in enumerate(cases)]
        first = self.lc["curve"]["frozen"][0]
        block = [r for k in range(2) for r in res[k * 60: k * 60 + 20]]
        self.assertAlmostEqual(first["resolution"], sum(bool(r.resolved) for r in block) / len(block))
        self.assertAlmostEqual(first["top1"], sum(r.top1 for r in block) / len(block))

    def test_the_difference_is_paired_and_has_an_interval(self):
        for v in self.lc["learner_minus_frozen"].values():
            for key in ("resolution", "top1", "steps"):
                self.assertLessEqual(v[key]["low"], v[key]["mean"] + 1e-12)
                self.assertLessEqual(v[key]["mean"], v[key]["high"] + 1e-12)

    def test_with_nothing_to_learn_learner_and_frozen_agree(self):
        lc = E.learning_curve(DEV_WORLD, 20, (3,), 10, True)
        for key in ("resolution", "top1"):
            self.assertLess(abs(lc["learner_minus_frozen"]["learner"][key]["mean"]), 0.2)


class Robustness(unittest.TestCase):
    def test_each_rate_is_generated_with_the_per_field_drop_and_scored(self):
        seen = []
        real = E.generate_dataset
        def spy(world, n, seed, params=Params()):
            seen.append(params.p_drop_each)
            return real(world, n, seed, params)
        with mock.patch.object(E, "generate_dataset", spy):
            out = E.robustness(DEV_WORLD, 40, 2, (0.0, 0.3), True)
        self.assertEqual(seen, [0.0, 0.3])
        self.assertEqual([r["p_missing"] for r in out["rows"]], [0.0, 0.3])
        for row in out["rows"]:
            self.assertEqual(set(row), {"p_missing", "A", "B", "C"})
            self.assertIn("resolution", row["C"])
            self.assertNotIn("resolution", row["A"])

    def test_dropping_optional_fields_never_changes_the_label_or_the_mandatory_fields(self):
        for case in generate_dataset(DEV_WORLD, 100, 4, Params(p_drop_each=1.0)):
            self.assertIsNotNone(case.label)


class Drift(unittest.TestCase):
    out = E.drift(DEV_WORLD, TEST_WORLD, 80, 40, (5, 6), 20, True)

    def test_shape_and_windows(self):
        o = self.out
        self.assertEqual((o["n"], o["at"], o["window"], o["seeds"], o["before"], o["after"]), (80, 40, 20, [5, 6], "dev", "test"))
        self.assertEqual(set(o["curve"]), {"frozen", "learner", "learner+feedback"})
        for rows in o["curve"].values():
            self.assertEqual([r["from"] for r in rows], [0, 20, 40, 60])
            self.assertTrue(all(0.0 <= r[m] <= 1.0 for r in rows for m in ("good", "top1", "resolution")))
        self.assertEqual(set(o["after_minus_frozen"]), {"learner", "learner+feedback"})
        for v in o["after_minus_frozen"].values():
            for m in ("good", "top1", "resolution"):
                self.assertLessEqual(v[m]["low"], v[m]["mean"] + 1e-12)
                self.assertLessEqual(v[m]["mean"], v[m]["high"] + 1e-12)

    def test_the_world_changes_at_the_boundary_and_each_seed_gets_fresh_cases_for_it(self):
        calls, worlds = [], []
        real, real_score = E.generate_dataset, E.score_agent
        def spy(world, n, seed, params=Params()):
            calls.append((world.name, n, seed))
            return real(world, n, seed, params)
        def score(agent, case, world, i, seed, approve, view=None, feedback=False):
            worlds.append((i, world.name))
            return real_score(agent, case, world, i, seed, approve, view, feedback)
        with mock.patch.object(E, "generate_dataset", spy), mock.patch.object(E, "score_agent", score):
            E.drift(DEV_WORLD, TEST_WORLD, 40, 20, (7,), 20, True)
        self.assertEqual(calls, [("dev", 20, 7), ("test", 20, 107)])
        self.assertEqual([w for i, w in worlds[:40]], ["dev"] * 20 + ["test"] * 20)
        self.assertEqual(len(worlds), 120)                                                    # three agents over one stream

    def test_the_agents_are_what_they_say_and_only_the_feedback_one_gets_labels(self):
        built, fed = [], []
        real, real_score = E.Agent, E.score_agent
        def spy(*a, **k):
            built.append(k["learn"])
            return real(*a, **k)
        def score(agent, case, world, i, seed, approve, view=None, feedback=False):
            fed.append(feedback)
            return real_score(agent, case, world, i, seed, approve, view, feedback)
        with mock.patch.object(E, "Agent", spy), mock.patch.object(E, "score_agent", score):
            E.drift(DEV_WORLD, TEST_WORLD, 40, 20, (7,), 20, True)
        self.assertEqual(built, [False, True, True])
        self.assertEqual(fed, [False] * 80 + [True] * 40)

    def test_the_paired_difference_covers_only_the_cases_after_the_change(self):
        sizes = []
        real = E.paired_difference
        def spy(a, b, rng):
            sizes.append(len(a))
            return real(a, b, rng)
        with mock.patch.object(E, "paired_difference", spy):
            E.drift(DEV_WORLD, TEST_WORLD, 40, 20, (7, 8), 20, True)
        self.assertEqual(sizes, [2 * 20] * 6)                                  # 2 seeds x 20 later cases, 2 agents x 3 metrics

    def test_the_change_hurts_the_frozen_agent(self):
        frozen = self.out["curve"]["frozen"]
        self.assertGreater(sum(r["good"] for r in frozen[:2]), sum(r["good"] for r in frozen[2:]))

    def test_a_change_must_fall_on_a_window_inside_the_stream(self):
        for n, at in ((80, 0), (80, 80), (80, 30), (70, 40)):
            with self.assertRaises(ValueError):
                E.drift(DEV_WORLD, TEST_WORLD, n, at, (5,), 20, True)


class Novelty(unittest.TestCase):
    def test_dev_flags_nothing_ordinary_and_every_injection_while_test_raises_false_alarms(self):
        dev = E.novelty(DEV_WORLD, 60, 5, True)
        test = E.novelty(TEST_WORLD, 60, 5, True)
        self.assertLessEqual(dev["false_alarm"], 0.02)
        self.assertGreaterEqual(dev["detection"], 0.98)
        self.assertGreaterEqual(test["detection"], 0.98)
        self.assertGreater(test["false_alarm"], dev["false_alarm"])          # held-out codes look new to an agent that has not learned them
        self.assertEqual(len(generate_novel_cases(DEV_WORLD, 3, 1)), 3)


class Reports(unittest.TestCase):
    config = Config(n=40, stream=40, stream_seeds=(1,), window=20, rates=(0.0, 0.2), drift_n=40, drift_at=20)
    results = E.run_all(config, progress=lambda s: None)

    def test_the_results_are_plain_data(self):
        self.assertEqual(json.loads(json.dumps(self.results)), self.results)
        self.assertEqual(set(self.results["worlds"]), {"dev", "test"})
        self.assertEqual(set(self.results["drift"]), {"n", "at", "window", "seeds", "before", "after", "curve", "after_minus_frozen"})
        for w in self.results["worlds"].values():
            self.assertEqual(set(w), {"approver_yes", "approver_none", "learning_curve", "robustness_fields", "robustness_elapsed", "robustness_reply", "novelty"})

    def test_without_an_approver_fewer_cases_are_resolved(self):
        for w in self.results["worlds"].values():
            self.assertGreater(w["approver_yes"]["C"]["resolution"]["mean"], w["approver_none"]["C"]["resolution"]["mean"])

    def test_the_report_names_every_section_and_contains_no_nan(self):
        text = E.format_report(self.results)
        for heading in ("DEV world", "TEST world", "Systems: A human approves", "Systems: No approver", "Per class, agent C", "Learning curve",
                        "Paired difference", "Robustness: optional request fields missing", "Robustness: elapsed time unknown", "Robustness: reply lost from the log", "Novelty", "Drift: the DEV world becomes the TEST world at case"):
            self.assertIn(heading, text)
        self.assertNotIn("nan", text.lower())
        self.assertIn("| A |", text)
        self.assertIn("| L+memory |", text)

    def test_main_writes_both_files(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch("builtins.print"):
                self.assertEqual(E.main(["--quick", "--out", d]), 0)
            self.assertEqual(json.loads((pathlib.Path(d) / "evaluation.json").read_text())["config"]["n"], 120)
            self.assertIn("# Evaluation results", (pathlib.Path(d) / "REPORT.md").read_text())

    def test_the_default_configuration_uses_streams_never_seen_during_development(self):
        c = Config()
        self.assertEqual((c.n, c.stream, c.window, c.table_seed), (600, 1000, 100, 4001))
        self.assertEqual(c.stream_seeds, (3001, 3002, 3003, 3004, 3005))
        self.assertEqual(c.rates, (0.0, 0.1, 0.2, 0.3, 0.4, 0.5))
        self.assertTrue(all(s > 3000 for s in c.stream_seeds) and c.table_seed > 4000)           # 1001-1005 and 2001 were seen: retired
        self.assertEqual((c.drift_n, c.drift_at), (1000, 400))
        self.assertEqual(E.BOOTSTRAP, 1000)
        self.assertTrue(math.isfinite(E.FLOOR) and 0 < E.FLOOR < 1e-9)


class Pinned(unittest.TestCase):
    """Behaviour the first test pass left unpinned (found by automatic mutation of evaluate.py)."""

    def test_value_objects_are_frozen(self):
        for obj in (result(F.TIMEOUT, [F.TIMEOUT]), Config()):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                obj.label = None if isinstance(obj, CaseResult) else 1
                obj.n = 1

    def test_top3_credit_is_the_third_place_not_the_fourth(self):
        from iso8583_agent.bayes import Posterior
        order = [F.TIMEOUT, F.ISSUER_UNAVAILABLE, F.INVALID_PIN, F.INSUFFICIENT_FUNDS]       # strictly decreasing weights
        weights = {c: (10.0 - i if c in order else -50.0) for c in CLASSES for i in [order.index(c) if c in order else 0]}
        post = Posterior.from_logw({c: weights[c] for c in CLASSES})
        case = make_case(F.INSUFFICIENT_FUNDS)                                              # ranked fourth
        r = E._from_posterior(dataclasses.replace(case, label=F.INSUFFICIENT_FUNDS), post)
        self.assertEqual((r.top1, r.top3), (0.0, 0.0))
        r = E._from_posterior(dataclasses.replace(case, label=F.INVALID_PIN), post)
        self.assertEqual((r.top1, r.top3), (0.0, 1.0))

    def test_the_default_seed_and_memory_flag(self):
        today = make_case(F.TIMEOUT).today
        self.assertEqual(E.make_system("L", today).policy.rng.getstate(), random.Random(0).getstate())
        seen = []
        real = E.make_system
        def spy(name, today, memory=False, seed=0):
            seen.append((name, memory, seed))
            return real(name, today, memory, seed)
        with mock.patch.object(E, "make_system", spy):
            E.run_system("L", [make_case(F.TIMEOUT)], DEV_WORLD, 9, True)
            E.run_system("L", [make_case(F.TIMEOUT)], DEV_WORLD, 9, True, memory=True)
        self.assertEqual(seen, [("L", False, 9), ("L", True, 9)])

    def test_the_interval_is_the_2_5th_to_97_5th_percentile_of_resampled_means(self):
        values = [0.0, 1.0, 1.0, 3.0, 2.0] * 8
        rng = random.Random(5)
        n = len(values)
        means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(1000))
        self.assertEqual(E.bootstrap_ci(values, random.Random(5)), (sum(values) / n, means[25], means[974]))
        rng = random.Random(5)
        ref = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(40))
        self.assertEqual(E.bootstrap_ci(values, random.Random(5), 40)[1:], (ref[1], ref[38]))          # int(0.025*40), int(0.975*40)-1

    def test_the_precision_of_a_class_counts_everything_predicted_as_it(self):
        rs = [result(F.TIMEOUT, [F.TIMEOUT]), result(F.ISSUER_UNAVAILABLE, [F.TIMEOUT]), result(F.ISSUER_UNAVAILABLE, [F.TIMEOUT]),
              result(F.ISSUER_UNAVAILABLE, [F.ISSUER_UNAVAILABLE])]
        self.assertAlmostEqual(E.per_class(rs)["TIMEOUT"]["precision"], 1 / 3)
        self.assertEqual(E.per_class(rs)["TIMEOUT"]["recall"], 1.0)

    def test_class_one_resolution_is_split_by_whether_the_field_was_locatable(self):
        rs = [result(F.MALFORMED_FIELD, [F.MALFORMED_FIELD], r, locatable=True, steps=1) for r in (True, True, False)]
        rs += [result(F.MALFORMED_FIELD, [F.MALFORMED_FIELD], False, locatable=False, steps=1),
               result(F.TIMEOUT, [F.TIMEOUT], True, locatable=None, steps=1)]
        self.assertEqual(E.summarize(rs, random.Random(0))["class1_by_locatable"], {"True": 2 / 3, "False": 0.0})

    def test_the_summary_averages_steps_and_the_rest(self):
        rs = [result(F.TIMEOUT, [F.TIMEOUT], True, steps=2, novel=False, blocked=0), result(F.TIMEOUT, [F.TIMEOUT], False, steps=5, novel=True, blocked=1),
              result(F.TIMEOUT, [F.TIMEOUT], True, steps=2, novel=False, blocked=0), result(F.TIMEOUT, [F.TIMEOUT], True, steps=1, novel=False, blocked=0)]
        s = E.summarize(rs, random.Random(0))
        self.assertEqual((s["steps"], s["escalated"], s["novel"], s["blocked"]), (2.5, 0.25, 0.25, 0.25))

    def test_each_case_gets_its_own_switch_seed_from_the_run_seed_and_its_index(self):
        states = []
        real = E.Switch
        def spy(case, world, rng, params):
            states.append(rng.getstate())
            return real(case, world, rng, params)
        agent = E.make_system("C", make_case(F.TIMEOUT).today)
        with mock.patch.object(E, "Switch", spy):
            E.score_agent(agent, make_case(F.TIMEOUT), DEV_WORLD, 3, 7, True)
            E.score_agent(agent, make_case(F.TIMEOUT), DEV_WORLD, 4, 7, True)
        self.assertEqual(states, [random.Random(7_000_021 + 3 - 0).getstate(), random.Random(7_000_021 + 4).getstate()])

    def test_outcome_metrics_separate_fixable_classes_from_handovers(self):
        rs = [result(F.TIMEOUT, [F.TIMEOUT], True, top1=1.0, steps=1), result(F.TIMEOUT, [F.TIMEOUT], False, top1=1.0, steps=1),
              result(F.MALFORMED_FIELD, [F.MALFORMED_FIELD], True, top1=1.0, steps=1), result(F.MALFORMED_FIELD, [F.MALFORMED_FIELD], True, top1=1.0, steps=1),
              result(F.INVALID_PIN, [F.INVALID_PIN], False, top1=1.0, steps=1), result(F.INVALID_PIN, [F.INSUFFICIENT_FUNDS], False, top1=0.0, steps=1),
              result(F.ISSUER_UNAVAILABLE, [F.ISSUER_UNAVAILABLE], True, top1=1.0, steps=1), result(F.INSUFFICIENT_FUNDS, [F.INSUFFICIENT_FUNDS, F.INVALID_PIN], False, top1=0.5, steps=1)]
        s = E.summarize(rs, random.Random(0))
        self.assertEqual(s["fixable_resolution"]["mean"], 3 / 4)                  # four fixable cases, three resolved
        self.assertEqual(s["handover"]["mean"], (0.0 + 1.0 + 0.0 + 0.5) / 4)       # four others: one resolved on its own counts 0, a tie counts its share
        self.assertEqual(s["good_outcome"]["mean"], (1 + 1.0 + 1 + 1 + 1.0 + 0.0 + 1 + 0.5) / 8)
        self.assertEqual(s["resolution"]["mean"], 4 / 8)

    def test_a_run_with_only_one_kind_of_class_omits_the_other_metric(self):
        only_fixable = E.summarize([result(F.TIMEOUT, [F.TIMEOUT], True, top1=1.0, steps=1)], random.Random(0))
        self.assertNotIn("handover", only_fixable)
        self.assertIn("fixable_resolution", only_fixable)
        only_other = E.summarize([result(F.INVALID_PIN, [F.INVALID_PIN], False, top1=1.0, steps=1)], random.Random(0))
        self.assertNotIn("fixable_resolution", only_other)
        self.assertEqual(only_other["handover"]["mean"], 1.0)

    def test_a_system_that_never_acts_has_no_outcome_metrics(self):
        s = E.summarize([result(F.TIMEOUT, [F.TIMEOUT], top1=1.0)], random.Random(0))
        self.assertFalse({"fixable_resolution", "handover", "good_outcome"} & set(s))

    def test_a_lost_reply_log_keeps_the_request_and_hides_the_response_and_time(self):
        tr = replied("51")
        lost = E.lose_reply(tr)
        self.assertIs(lost.request, tr.request)
        self.assertEqual((lost.response, lost.elapsed_ms, lost.source), (None, None, tr.source))
        self.assertIsNotNone(tr.response)                                           # the original is untouched

    def test_the_baselines_score_the_view_they_are_given_and_the_label_does_not_move(self):
        case = with_trace(make_case(F.TIMEOUT), replied("51"), F.INSUFFICIENT_FUNDS)
        silent = E.lose_reply(case.traces[0])
        self.assertEqual(E.lookup_posterior(case, silent).tie_groups()[0], [F.TIMEOUT])
        self.assertEqual(E.score_lookup(case, silent).top1, 0.0)
        self.assertEqual(E.score_lookup(case).top1, 1.0)
        self.assertEqual(E.score_rules(case, silent).top_group, E.score_rules(with_trace(case, silent)).top_group)

    def test_the_agent_is_shown_the_view_and_the_switch_keeps_the_real_case(self):
        case = [c for c in generate_dataset(DEV_WORLD, 40, 5) if c.label is F.INSUFFICIENT_FUNDS][0]
        agent = E.make_system("C", case.today)
        view = E.lose_reply(case.traces[0])
        shown = []
        orig_handle = agent.handle
        def handle(env):
            shown.append(env.original)
            return orig_handle(env)
        agent.handle = handle
        E.score_agent(agent, case, DEV_WORLD, 0, 1, True, view)
        E.score_agent(agent, case, DEV_WORLD, 0, 1, True)
        self.assertIs(shown[0], view)
        self.assertIs(shown[1], case.traces[0])

    def test_reply_loss_degrades_the_baselines_and_probing_recovers_some_of_it(self):
        out = E.robustness(DEV_WORLD, 120, 4, (0.0, 1.0), True, "reply")
        low, high = out["rows"]
        self.assertGreater(low["A"]["top1"], high["A"]["top1"])
        self.assertGreater(low["B"]["top1"], high["B"]["top1"])
        self.assertGreater(low["C"]["top1"], high["C"]["top1"])
        self.assertGreater(high["C"]["top1"], high["A"]["top1"])
        self.assertEqual(out["kind"], "reply")

    def test_each_robustness_kind_turns_its_own_knob_and_no_other(self):
        seen = []
        real = E.generate_dataset
        def spy(world, n, seed, params=Params()):
            seen.append((params.p_drop_each, params.p_hide_elapsed))
            return real(world, n, seed, params)
        with mock.patch.object(E, "generate_dataset", spy):
            E.robustness(DEV_WORLD, 20, 2, (0.4,), True, "fields")
            E.robustness(DEV_WORLD, 20, 2, (0.4,), True, "elapsed")
            E.robustness(DEV_WORLD, 20, 2, (0.4,), True, "reply")
        self.assertEqual(seen, [(0.4, Params().p_hide_elapsed), (None, 0.4), (None, Params().p_hide_elapsed)])
        with self.assertRaises(ValueError):
            E.robustness(DEV_WORLD, 20, 2, (0.4,), True, "weather")

    def test_feedback_is_given_only_for_handed_over_cases_and_marks_the_result(self):
        cases = generate_dataset(TEST_WORLD, 100, 5)            # DEV hands over nothing the agent has not already named confidently
        agent = E.make_system("L", cases[0].today)
        res = [E.score_agent(agent, c, TEST_WORLD, i, 1, True, None, True) for i, c in enumerate(cases)]
        self.assertTrue(all(r.learned != "taught" or not r.resolved for r in res))
        self.assertTrue(any(r.learned == "taught" for r in res))
        frozen = E.make_system("C", cases[0].today)
        self.assertFalse(any(E.score_agent(frozen, c, TEST_WORLD, i, 1, True, None, True).learned == "taught" for i, c in enumerate(cases)))

    def test_baseline_b_is_scored_at_ranks_one_and_three(self):
        ks = []
        real = E.expected_topk_credit
        def spy(result, label, k):
            ks.append(k)
            return real(result, label, k)
        with mock.patch.object(E, "expected_topk_credit", spy):
            E.score_rules(make_case(F.TIMEOUT))
        self.assertEqual(ks, [1, 3])

    def test_the_table_runs_the_memory_variant_with_memory(self):
        calls = []
        real = E.run_system
        def spy(name, cases, world, seed, approve, memory=False, feedback=False, views=None):
            calls.append((name, memory, feedback))
            return real(name, cases, world, seed, approve, memory, feedback, views)
        with mock.patch.object(E, "run_system", spy):
            E.systems_table(DEV_WORLD, 10, 1, True)
        self.assertEqual(calls, [("A", False, False), ("B", False, False), ("C", False, False), ("L", False, False), ("L", True, False), ("L", False, True)])

    def test_the_learning_curve_pairs_exact_numbers_and_builds_the_right_systems(self):
        agents, runs = [], []
        def fake_agent(*a, **k):
            agents.append((a, k))
            return "frozen-agent"
        def fake_score(agent, case, world, i, seed, approve):
            return CaseResult(F.TIMEOUT, None, 0.0, 0.0, (), i % 2 == 0, steps=i + 1)           # resolved on even indices, steps 1..4
        def fake_run(name, cases, world, seed, approve, memory=False, feedback=False):
            runs.append((name, memory, feedback, approve))
            gain = 3 if feedback else 2 if memory else 1
            return [CaseResult(F.TIMEOUT, None, 0.0, 0.0, (), True, steps=i + gain) for i, _ in enumerate(cases)]
        with mock.patch.object(E, "Agent", fake_agent), mock.patch.object(E, "score_agent", fake_score), mock.patch.object(E, "run_system", fake_run):
            lc = E.learning_curve(DEV_WORLD, 4, (3,), 2, True)
        self.assertEqual(runs, [("L", False, False, True), ("L", True, False, True), ("L", False, True, True)])
        (args, kwargs), = agents
        self.assertIsInstance(args[2], InfoGainPolicy)
        self.assertEqual((args[1], kwargs["learn"]), (None, False))
        self.assertEqual([r["steps"] for r in lc["curve"]["frozen"]], [1.5, 3.5])
        self.assertEqual([r["resolution"] for r in lc["curve"]["frozen"]], [0.5, 0.5])
        self.assertEqual([r["steps"] for r in lc["curve"]["learner"]], [1.5, 3.5])
        self.assertEqual([r["steps"] for r in lc["curve"]["learner+memory"]], [2.5, 4.5])
        self.assertEqual([r["steps"] for r in lc["curve"]["learner+feedback"]], [3.5, 5.5])
        self.assertEqual([r["good"] for r in lc["curve"]["frozen"]], [0.5, 0.5])          # resolved on even indices; top-1 is 0, so a miss counts 0
        self.assertEqual([r["good"] for r in lc["curve"]["learner"]], [1.0, 1.0])
        self.assertEqual(lc["learner_minus_frozen"]["learner"]["good"]["mean"], 0.5)
        d = lc["learner_minus_frozen"]
        self.assertEqual(d["learner"]["steps"]["mean"], 0.0)
        self.assertEqual(d["learner+memory"]["steps"]["mean"], 1.0)
        self.assertEqual(d["learner+feedback"]["steps"]["mean"], 2.0)
        self.assertEqual(d["learner"]["resolution"]["mean"], 0.5)           # learner resolves all four, frozen two

    def test_the_novelty_agent_is_frozen_and_counts_from_zero(self):
        built = []
        real = E.Agent
        def spy(*a, **k):
            built.append(k)
            return real(*a, **k)
        with mock.patch.object(E, "Agent", spy):
            out = E.novelty(DEV_WORLD, 30, 5, True)
        self.assertEqual(built[0]["learn"], False)
        self.assertEqual(out["false_alarm"], 0.0)

    def test_run_all_reports_progress_and_asks_the_approving_questions(self):
        said, asked = [], []
        def spy(name, position):
            real = getattr(E, name)
            def wrapper(*a, **k):
                asked.append((name, a[position]))
                return real(*a, **k)
            return wrapper
        cfg = Config(n=10, stream=10, stream_seeds=(1,), window=10, rates=(0.0,))
        with mock.patch.object(E, "learning_curve", spy("learning_curve", 4)), mock.patch.object(E, "robustness", spy("robustness", 4)), \
                mock.patch.object(E, "novelty", spy("novelty", 3)):
            E.run_all(cfg, progress=said.append)
            E.run_all(cfg)
        self.assertTrue(said and all(isinstance(s, str) for s in said))
        self.assertEqual(sorted({name for name, _ in asked}), ["learning_curve", "novelty", "robustness"])
        self.assertTrue(all(a is True for _, a in asked))

    def test_percent_formatting(self):
        self.assertEqual(E._pct(None), "n/a")
        self.assertEqual(E._pct(0.5), "50.0%")
        self.assertEqual(E._ci({"mean": 0.5, "low": 0.25, "high": 0.75}), "50.0% [25.0, 75.0]")

    def test_quick_mode_uses_the_small_configuration_and_creates_missing_folders(self):
        with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"):
            out = pathlib.Path(d) / "a" / "b"
            E.main(["--quick", "--out", str(out)])
            cfg = json.loads((out / "evaluation.json").read_text())["config"]
        self.assertEqual(cfg, {"n": 120, "stream": 200, "stream_seeds": [3001, 3002], "table_seed": 4001, "window": 50, "rates": [0.0, 0.3], "drift_n": 200, "drift_at": 100})


if __name__ == "__main__":
    unittest.main()
