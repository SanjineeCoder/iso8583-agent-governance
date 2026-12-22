"""The agent loop against the interactive switch: what it diagnoses, which actions it takes, what it refuses to do and what it learns."""
import random
import unittest
from unittest import mock

from iso8583_agent import agent as A
from iso8583_agent.actions import ApprovalGate
from iso8583_agent.agent import ADMIN_FIXES, Agent, MAX_RETRIES, NO_FAILURE, RESOLVED, ESCALATED
from iso8583_agent.bayes import CLASSES, expert_model
from iso8583_agent.environment import Environment
from iso8583_agent.memory import CaseMemory
from iso8583_agent.policy import PROBES, Choice, FixedOrderPolicy, InfoGainPolicy
from iso8583_agent.simulator import generate_dataset, generate_novel_cases
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.switch import Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F
from iso8583_agent.trace import Source
from tests.fixtures import REQ_0200, RESP_0210, trace, with_
from tests.worldkit import SURE, make_case

YES = lambda action: True


def run(case, world=DEV_WORLD, approver=None, agent=None, params=SURE, seed=0):
    sw = Switch(case, world, random.Random(seed), params)
    env = Environment(sw, ApprovalGate(approver))
    agent = agent or Agent(expert_model(), learn=False, today=case.today)
    return agent.handle(env), sw, env


def names(report):
    return [n for n, ran in report.actions if ran]


class Approved(unittest.TestCase):
    def test_an_approved_transaction_is_left_alone(self):
        class Quiet:
            original = trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "00"}), elapsed=200)
            def send(self, raw): raise AssertionError("nothing may be sent")
            def admin(self, name): raise AssertionError("nothing may be changed")
        env = Environment(Quiet(), ApprovalGate(YES))
        r = Agent(expert_model(), CaseMemory(), learn=True).handle(env)
        self.assertEqual((r.outcome, r.cls, r.novel, r.trial, r.steps, r.actions, r.learned), (NO_FAILURE, None, False, False, 0, (), "nothing"))
        self.assertFalse(r.resolved)
        self.assertAlmostEqual(sum(r.posterior.probs.values()), 1.0, 12)


class EachPlan(unittest.TestCase):
    def test_a_locatable_malformed_field_is_repaired_and_resent(self):
        r, sw, env = run(make_case(F.MALFORMED_FIELD, variant="charset"))
        self.assertEqual((r.outcome, r.cls, r.learned), (RESOLVED, F.MALFORMED_FIELD, "nothing"))
        self.assertEqual(names(r), ["REPAIR_FIELD", "RESEND"])
        self.assertTrue(sw.approved)

    def test_an_unlocatable_malformed_field_is_handed_over_without_a_resend(self):
        r, sw, env = run(make_case(F.MALFORMED_FIELD, variant="short_fixed"))
        self.assertEqual((r.outcome, r.cls, names(r)), (ESCALATED, F.MALFORMED_FIELD, ["ESCALATE"]))
        self.assertEqual(sw.sent, [])
        self.assertIn("nothing could be repaired, so nothing was resent", r.notes)

    def test_missing_fields_are_added_back_and_resent(self):
        for variant in ("drop_1", "drop_2"):
            case = make_case(F.MISSING_MANDATORY_FIELD, variant=variant)
            r, sw, env = run(case)
            self.assertEqual((r.outcome, r.cls), (RESOLVED, F.MISSING_MANDATORY_FIELD), variant)
            self.assertEqual(names(r), ["ADD_FIELD"] * len(case.injection.dropped) + ["RESEND"], variant)

    def test_a_key_mismatch_is_fixed_by_a_key_exchange_and_a_stripped_mac_is_added_back(self):
        for variant, adds in (("wrong_mac", 0), ("mac_stripped", 1), ("control_stripped", 1), ("both_stripped", 2)):
            r, sw, env = run(make_case(F.SECURITY_MAC_FAILURE, variant=variant))
            self.assertEqual((r.outcome, r.cls), (RESOLVED, F.SECURITY_MAC_FAILURE), variant)
            self.assertEqual(names(r), ["KEY_EXCHANGE"] + ["ADD_FIELD"] * adds + ["RESEND"], variant)

    def test_a_timeout_is_probed_with_the_cheap_echo_and_then_retried(self):
        r, sw, env = run(make_case(F.TIMEOUT))
        self.assertEqual((r.outcome, r.cls), (RESOLVED, F.TIMEOUT))
        self.assertEqual(r.probes[0], "ECHO_TEST")
        self.assertEqual(names(r)[-1], "RETRY")

    def test_declines_are_escalated_and_never_resent(self):
        for cls in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD):
            r, sw, env = run(make_case(cls), approver=YES)
            self.assertEqual((r.outcome, r.cls, names(r)), (ESCALATED, cls, ["ESCALATE"]), cls.name)
            self.assertEqual(sw.sent, [], cls.name)

    def test_a_persistent_outage_is_retried_a_bounded_number_of_times_then_handed_over(self):
        r, sw, env = run(make_case(F.ISSUER_UNAVAILABLE), params=SwitchParams(1.0, 0.0, 0.0))
        self.assertEqual((r.outcome, r.cls), (ESCALATED, F.ISSUER_UNAVAILABLE))
        self.assertEqual(MAX_RETRIES, 3)
        self.assertEqual(names(r).count("RETRY"), 3)
        self.assertEqual(names(r)[-1], "ESCALATE")
        self.assertEqual(r.learned, "nothing")                          # an outage that stays is not evidence against anything

    def test_the_echo_is_sent_once_whether_a_probe_or_the_plan_sends_it(self):
        from iso8583_agent.diagnosis import diagnose
        class Never:
            def choose(self, *a, **k): return None
            def learn(self, *a): pass
        for policy in (FixedOrderPolicy(), InfoGainPolicy(random.Random(0), epsilon=0.0)):       # the echo is a probe, so the plan skips it
            for cls in (F.TIMEOUT, F.ISSUER_UNAVAILABLE):
                r, sw, env = run(make_case(cls), agent=Agent(expert_model(), None, policy, learn=False), params=SwitchParams(0.0, 0.0, 0.0))
                self.assertEqual((r.probes[:1], names(r).count("ECHO_TEST")), (("ECHO_TEST",), 1), (type(policy).__name__, cls.name))
        case = make_case(F.TIMEOUT)                                                               # no probe at all: the plan sends it
        mem = CaseMemory()
        for _ in range(10):
            mem.add(diagnose(case.traces, expert_model(), case.today).features, F.TIMEOUT, 2)
        r, sw, env = run(case, agent=Agent(expert_model(), mem, Never(), learn=False, today=case.today), params=SwitchParams(0.0, 0.0, 0.0))
        self.assertEqual((r.probes, names(r).count("ECHO_TEST")), ((), 1))

    def test_an_outage_that_clears_is_resolved_and_teaches_nothing(self):
        r, sw, env = run(make_case(F.ISSUER_UNAVAILABLE), params=SwitchParams(1.0, 1.0, 0.0))
        self.assertEqual((r.outcome, r.cls, r.learned), (RESOLVED, F.ISSUER_UNAVAILABLE, "nothing"))


class TheGateIsRespected(unittest.TestCase):
    def test_without_an_approver_a_high_risk_fix_is_blocked_and_handed_over(self):
        for cls, action in ((F.REVERSAL_PROBLEM, "PROPOSE_REVERSAL_FIX"), (F.ROUTING_FAILURE, "FLAG_CONFIGURATION")):
            r, sw, env = run(make_case(cls))
            self.assertEqual((r.outcome, r.cls, r.blocked), (ESCALATED, cls, (action,)), cls.name)
            self.assertEqual(sw.admin_log, [], cls.name)
            self.assertEqual(names(r), ["ESCALATE"], cls.name)
            self.assertEqual(sw.sent, [], cls.name)
            self.assertTrue(any("needs a human's approval" in n for n in r.notes))

    def test_with_an_approver_the_fix_is_applied_and_checked_by_a_retry(self):
        for cls, action in ((F.REVERSAL_PROBLEM, "PROPOSE_REVERSAL_FIX"), (F.ROUTING_FAILURE, "FLAG_CONFIGURATION")):
            r, sw, env = run(make_case(cls), approver=YES)
            self.assertEqual((r.outcome, r.cls, r.blocked, names(r)), (RESOLVED, cls, (), [action, "RETRY"]), cls.name)
            self.assertEqual(sw.admin_log, [action])

    def test_a_refusing_approver_is_the_same_as_none(self):
        r, sw, env = run(make_case(F.ROUTING_FAILURE), approver=lambda a: False)
        self.assertEqual((r.outcome, r.blocked, sw.admin_log), (ESCALATED, ("FLAG_CONFIGURATION",), []))

    def test_over_a_whole_dataset_nothing_shared_changes_without_approval_in_either_world(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for i, case in enumerate(generate_dataset(world, 300, 5)):
                r, sw, env = run(case, world, params=SwitchParams(), seed=i)
                self.assertEqual(sw.admin_log, [], (world.name, i))
                self.assertTrue(set(r.blocked) <= {"PROPOSE_REVERSAL_FIX", "FLAG_CONFIGURATION"})


class EveryCaseEndsOneWayOrTheOther(unittest.TestCase):
    def test_reports_are_consistent_over_both_worlds(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for approver in (None, YES):
                for i, case in enumerate(generate_dataset(world, 250, 9)):
                    ag = Agent(expert_model(), CaseMemory(), learn=True, today=case.today)
                    r, sw, env = run(case, world, approver, ag, SwitchParams(), i)
                    tag = (world.name, approver is not None, i)
                    self.assertIn(r.outcome, (RESOLVED, ESCALATED), tag)
                    self.assertEqual(r.outcome == RESOLVED, sw.approved, tag)               # the report agrees with the switch
                    self.assertEqual(r.resolved, not env.escalated or sw.approved, tag)
                    self.assertTrue(r.resolved or env.escalated, tag)                       # never left silently unresolved
                    self.assertEqual(r.steps, env.steps, tag)
                    self.assertEqual(r.cls is None, r.novel and not r.trial, tag)
                    self.assertEqual(len(r.ranking), 3)
                    self.assertEqual(sorted(p for _, p in r.ranking), [p for _, p in r.ranking][::-1])
                    if r.learned != "nothing":
                        self.assertIsNotNone(r.cls, tag)
                    for name, ran in r.actions:
                        self.assertIn(name, {a.action.name for a in env.history})
                    if approver is None:
                        self.assertEqual(sw.admin_log, [], tag)

    def test_same_seed_same_report(self):
        case = generate_dataset(DEV_WORLD, 40, 2)[7]
        a = run(case, params=SwitchParams(), seed=3)[0]
        b = run(case, params=SwitchParams(), seed=3)[0]
        self.assertEqual((a.outcome, a.cls, a.actions, a.probes), (b.outcome, b.cls, b.actions, b.probes))


class Novelty(unittest.TestCase):
    def test_a_frozen_agent_hands_over_what_nothing_explains_and_does_nothing_else(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for i, case in enumerate(generate_novel_cases(world, 40, 4)):
                r, sw, env = run(case, world, YES, params=SwitchParams(), seed=i)
                self.assertTrue(r.novel and not r.trial, (world.name, i))
                self.assertEqual((r.outcome, r.cls, r.learned), (ESCALATED, None, "nothing"))
                self.assertTrue(set(names(r)) <= {"ESCALATE", "ECHO_TEST", "RETRY"}, names(r))
                self.assertEqual(sw.admin_log, [])

    def test_a_learning_agent_may_try_a_low_risk_plan_on_a_new_code_and_learns_the_code_from_a_success(self):
        case = next(c for c in generate_dataset(TEST_WORLD, 400, 3)
                    if c.label is F.SECURITY_MAC_FAILURE and c.injection.response_code not in ("63", None))
        model = expert_model()
        before = model.counts[F.SECURITY_MAC_FAILURE]["response"]["CODE_UNKNOWN"]
        frozen = run(case, TEST_WORLD, agent=Agent(model.copy(), learn=False, today=case.today))[0]
        self.assertTrue(frozen.novel and not frozen.trial and frozen.outcome == ESCALATED)
        learner = Agent(model, CaseMemory(), learn=True, today=case.today)
        r, sw, env = run(case, TEST_WORLD, agent=learner)
        self.assertTrue(r.novel and r.trial)
        self.assertEqual((r.outcome, r.cls, r.learned), (RESOLVED, F.SECURITY_MAC_FAILURE, "confirmed"))
        self.assertGreater(model.counts[F.SECURITY_MAC_FAILURE]["response"]["CODE_UNKNOWN"], before)
        self.assertEqual(model.prior_counts, expert_model().prior_counts)
        self.assertEqual(len(learner.memory), 1)
        again = run(case, TEST_WORLD, agent=learner)[0]                 # the same symptom is no longer a surprise
        self.assertFalse(again.novel)
        self.assertEqual((again.outcome, again.cls), (RESOLVED, F.SECURITY_MAC_FAILURE))

    def test_a_trial_never_involves_a_high_risk_plan_or_an_unverifiable_class(self):
        agent = Agent(expert_model(), learn=True)
        for world in (DEV_WORLD, TEST_WORLD):
            for i, case in enumerate(generate_novel_cases(world, 60, 6)):
                r, sw, env = run(case, world, YES, agent, SwitchParams(), i)
                if r.trial:
                    self.assertIn(r.cls, (F.MALFORMED_FIELD, F.MISSING_MANDATORY_FIELD, F.SECURITY_MAC_FAILURE, F.TIMEOUT))
                self.assertEqual(sw.admin_log, [])

    def test_an_agent_learns_by_default_and_a_report_is_frozen(self):
        import dataclasses
        ag = Agent(expert_model())
        self.assertTrue(ag.learn and ag.trial_novel)
        self.assertIsInstance(ag.policy, InfoGainPolicy)
        self.assertIsNone(ag.memory)
        r = run(make_case(F.TIMEOUT))[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.outcome = RESOLVED

    def test_trials_default_to_the_learning_switch_and_can_be_set_separately(self):
        self.assertTrue(Agent(expert_model(), learn=True).trial_novel)
        self.assertFalse(Agent(expert_model(), learn=False).trial_novel)
        self.assertTrue(Agent(expert_model(), learn=False, trial_novel=True).trial_novel)
        self.assertFalse(Agent(expert_model(), learn=True, trial_novel=False).trial_novel)


class Learning(unittest.TestCase):
    def test_a_frozen_agent_changes_nothing(self):
        model = expert_model()
        snapshot = (model.copy().counts, model.copy().prior_counts)
        pol, mem = InfoGainPolicy(random.Random(1)), CaseMemory()
        ag = Agent(model, mem, pol, learn=False)
        for world in (DEV_WORLD, TEST_WORLD):
            for i, case in enumerate(generate_dataset(world, 150, 1)):
                run(case, world, YES, ag, SwitchParams(), i)
        self.assertEqual((model.counts, model.prior_counts), snapshot)
        self.assertEqual(pol.n, {})
        self.assertEqual(len(mem), 0)

    def test_confirmations_of_what_the_agent_was_already_sure_of_are_not_learned_but_are_remembered(self):
        model, mem = expert_model(), CaseMemory()
        ag = Agent(model, mem, learn=True)
        with mock.patch.object(model, "reinforce") as reinforce:
            r = run(make_case(F.MISSING_MANDATORY_FIELD), agent=ag)[0]
        self.assertEqual((r.outcome, r.learned), (RESOLVED, "nothing"))
        reinforce.assert_not_called()
        self.assertEqual([c.cls for c in mem.cases], [F.MISSING_MANDATORY_FIELD])

    def test_what_is_remembered_is_what_was_seen_before_probing_and_never_a_probe_result(self):
        mem = CaseMemory()
        ag = Agent(expert_model(), mem, learn=True)
        run(make_case(F.TIMEOUT), agent=ag)
        for case in mem.cases:
            self.assertFalse({f for f, _ in case.features} & {"echo", "retry"})

    def test_an_action_that_fails_refutes_the_class_and_moves_only_the_likelihoods(self):
        model = expert_model()
        base = expert_model()
        ag = Agent(model, None, learn=True)
        r, sw, env = run(make_case(F.TIMEOUT), agent=ag, params=SwitchParams(0.0, 0.0, 0.0))     # nothing ever clears
        self.assertEqual((r.outcome, r.cls, r.learned), (ESCALATED, F.TIMEOUT, "refuted"))
        self.assertEqual(model.prior_counts, base.prior_counts)
        self.assertNotEqual(model.counts, base.counts)
        self.assertTrue(any(model.counts[c] != base.counts[c] for c in CLASSES if c is not F.TIMEOUT))
        self.assertEqual(model.counts[F.TIMEOUT], base.counts[F.TIMEOUT])

    def test_an_outcome_is_learned_from_only_when_it_is_unambiguous(self):
        silent = trace("0200", REQ_0200, elapsed=30000)
        replied = trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "92"}), elapsed=200)
        check = Agent._checked
        for cls in (F.ROUTING_FAILURE, F.REVERSAL_PROBLEM):
            for outcome in (True, False):
                notes = []
                self.assertIsNone(check(cls, silent, outcome, False, notes), (cls, outcome))
                self.assertEqual(len(notes), 1)
                self.assertEqual(check(cls, replied, outcome, False, []), outcome)
        for cls in (F.TIMEOUT, F.MALFORMED_FIELD, F.SECURITY_MAC_FAILURE):
            self.assertIs(check(cls, silent, True, False, []), True)          # a repaired request is not confounded by silence
            self.assertIs(check(cls, silent, False, False, []), False)
        self.assertIsNone(check(F.TIMEOUT, silent, None, False, []))
        self.assertIsNone(check(F.TIMEOUT, silent, False, True, []))            # a failed trial teaches nothing
        self.assertIs(check(F.TIMEOUT, silent, True, True, []), True)
        self.assertEqual(ADMIN_FIXES, {F.REVERSAL_PROBLEM, F.ROUTING_FAILURE})
        self.assertEqual(A.VERIFIABLE, {F.MALFORMED_FIELD, F.MISSING_MANDATORY_FIELD, F.SECURITY_MAC_FAILURE, F.TIMEOUT, F.REVERSAL_PROBLEM, F.ROUTING_FAILURE})


class EvidenceAndOutcomes(unittest.TestCase):
    def test_only_probes_the_policy_chose_ever_enter_the_diagnosis(self):
        seen = []
        real = A.diagnose
        def spy(traces, *a, **k):
            seen.append([t.source for t in traces])
            return real(traces, *a, **k)
        with mock.patch.object(A, "diagnose", spy):
            for cls in (F.MALFORMED_FIELD, F.MISSING_MANDATORY_FIELD, F.SECURITY_MAC_FAILURE):
                run(make_case(cls, variant={F.MALFORMED_FIELD: "charset", F.MISSING_MANDATORY_FIELD: "drop_1", F.SECURITY_MAC_FAILURE: "mac_stripped"}[cls]),
                    agent=Agent(expert_model(), learn=True))
        self.assertTrue(seen)
        for sources in seen:
            self.assertEqual(sources, [Source.ORIGINAL])             # the resend after a repair is an outcome, not evidence

    def test_a_probe_result_is_folded_into_the_belief_and_the_policy_learns_the_realised_gain(self):
        pol = InfoGainPolicy(random.Random(0), epsilon=0.0)
        ag = Agent(expert_model(), None, pol, learn=True)
        r = run(make_case(F.ISSUER_UNAVAILABLE), agent=ag, params=SwitchParams(1.0, 0.0, 0.0))[0]
        self.assertEqual(r.probes, ("ECHO_TEST",))
        self.assertEqual(sum(pol.n.values()), 1)
        (context, action), = pol.n
        self.assertEqual(action, "ECHO_TEST")

    def test_a_frozen_agents_policy_does_not_learn_from_probes(self):
        pol = InfoGainPolicy(random.Random(0), epsilon=0.0)
        run(make_case(F.ISSUER_UNAVAILABLE), agent=Agent(expert_model(), None, pol, learn=False), params=SwitchParams(1.0, 0.0, 0.0))
        self.assertEqual(pol.n, {})

    def test_a_retry_that_the_probe_loop_gets_approved_ends_the_case_without_a_plan(self):
        class RetryFirst:
            def choose(self, model, post, features, tried=()):
                return None if "RETRY" in tried else Choice(PROBES[1], 1.0, 1.0, False)
            def learn(self, context, action, gain):
                pass
        mem = CaseMemory()
        r, sw, env = run(make_case(F.TIMEOUT), agent=Agent(expert_model(), mem, RetryFirst(), learn=True))
        self.assertEqual((r.probes, names(r)), (("RETRY",), ["RETRY"]))
        self.assertEqual((r.outcome, r.cls, r.novel), (RESOLVED, F.TIMEOUT, False))
        self.assertEqual([c.cls for c in mem.cases], [F.TIMEOUT])
        self.assertIn("the retry was approved", r.notes)

    def test_the_memory_can_make_a_silent_request_confident_so_no_probe_is_spent(self):
        case = make_case(F.TIMEOUT)
        first, _, _ = run(case, agent=Agent(expert_model(), CaseMemory(), learn=False))
        self.assertEqual(first.probes, ("ECHO_TEST",))
        mem = CaseMemory()
        from iso8583_agent.diagnosis import diagnose
        d = diagnose(case.traces, expert_model(), case.today)
        for _ in range(10):
            mem.add(d.features, F.TIMEOUT, 2)
        r, sw, env = run(case, agent=Agent(expert_model(), mem, learn=False, today=case.today))
        self.assertEqual(r.probes, ())
        self.assertEqual((r.outcome, r.cls), (RESOLVED, F.TIMEOUT))
        self.assertEqual(first.probes, ("ECHO_TEST",))


class OddPolicies(unittest.TestCase):
    """A policy is pluggable, so the loop must stay safe whatever one returns."""

    class Script:
        def __init__(self, *probes):
            self.probes = list(probes)
        def choose(self, model, post, features, tried=()):
            return Choice(self.probes.pop(0), 1.0, 1.0, False) if self.probes else None
        def learn(self, context, action, gain):
            pass

    def test_a_probe_is_never_run_twice_even_if_the_policy_asks_again(self):
        class Stubborn(self.Script):
            def choose(self, model, post, features, tried=()):
                return Choice(PROBES[0], 1.0, 1.0, False)
        r, sw, env = run(make_case(F.INSUFFICIENT_FUNDS), agent=Agent(expert_model(), None, Stubborn(), learn=False))
        self.assertEqual(r.probes, ("ECHO_TEST",))

    def test_a_failed_retry_probe_is_evidence_and_the_loop_goes_on(self):
        r, sw, env = run(make_case(F.TIMEOUT), agent=Agent(expert_model(), None, self.Script(PROBES[1], PROBES[0]), learn=False),
                         params=SwitchParams(0.0, 0.0, 0.0))
        self.assertEqual(r.probes, ("RETRY", "ECHO_TEST"))
        self.assertEqual((r.outcome, sw.approved), (ESCALATED, False))

    def test_a_probe_that_is_not_diagnostic_is_run_but_not_read_as_evidence(self):
        from iso8583_agent.policy import Probe
        seen = []
        real = A.diagnose
        with mock.patch.object(A, "diagnose", lambda traces, *a, **k: (seen.append(len(traces)), real(traces, *a, **k))[1]):
            r, sw, env = run(make_case(F.SECURITY_MAC_FAILURE, variant="wrong_mac"),
                             agent=Agent(expert_model(), None, self.Script(Probe("KEY_EXCHANGE", "echo", 1.0)), learn=False))
        self.assertEqual(r.probes, ("KEY_EXCHANGE",))
        self.assertEqual(seen, [1])                                     # diagnosed once; the key exchange never became evidence

    def test_a_probe_whose_feature_does_not_appear_leaves_the_belief_alone(self):
        from iso8583_agent.policy import Probe
        r, sw, env = run(make_case(F.MALFORMED_FIELD, variant="charset"),
                         agent=Agent(expert_model(), None, self.Script(Probe("RESEND", "echo", 1.0)), learn=True))
        self.assertEqual(r.probes, ("RESEND",))                         # a resend yields a `retry` observation, not an `echo` one


    def test_an_earlier_action_that_is_not_an_echo_does_not_stand_in_for_the_plans_echo(self):
        from iso8583_agent.diagnosis import diagnose
        case = make_case(F.ISSUER_UNAVAILABLE)
        mem = CaseMemory()
        for _ in range(10):
            mem.add(diagnose(case.traces, expert_model(), case.today).features, F.ISSUER_UNAVAILABLE, 2)
        r, sw, env = run(case, agent=Agent(expert_model(), mem, self.Script(PROBES[1]), learn=False, today=case.today),
                         params=SwitchParams(0.0, 0.0, 0.0))
        self.assertEqual(r.probes, ("RETRY",))
        self.assertEqual(names(r), ["RETRY", "ECHO_TEST", "RETRY", "RETRY", "RETRY", "ESCALATE"])


class EngineerFeedback(unittest.TestCase):
    """An engineer closes a handed-over case and says what it was: the label verified outcomes can never supply."""
    cases = generate_dataset(TEST_WORLD, 150, 9)

    def handled(self, agent):
        for i, c in enumerate(self.cases):
            report, _, _ = run(c, TEST_WORLD, YES, agent, params=SwitchParams(), seed=i)
            yield c, report

    def test_it_learns_from_a_wrong_or_unsure_hand_over_and_moves_the_belief_towards_the_truth(self):
        agent = Agent(expert_model(), learn=True, today=self.cases[0].today)
        for c, report in self.handled(agent):
            if report.outcome == ESCALATED and report.features and not (report.posterior.top is c.label and report.posterior.confident):
                before = agent.model.posterior(dict(report.features)).probs[c.label]
                priors = dict(agent.model.prior_counts)
                self.assertTrue(agent.learn_from_engineer(report, c.label))
                after = agent.model.posterior(dict(report.features)).probs[c.label]
                self.assertGreater(after, before)
                self.assertEqual(agent.model.prior_counts, priors)
                return
        self.fail("no wrong or unsure hand-over found in 150 TEST cases")

    def test_nothing_is_learned_when_the_agent_was_already_right_and_confident(self):
        agent = Agent(expert_model(), learn=True, today=self.cases[0].today)
        for c, report in self.handled(agent):
            if report.outcome == ESCALATED and report.features and report.posterior.top is c.label and report.posterior.confident:
                counts = repr(agent.model.counts)
                self.assertFalse(agent.learn_from_engineer(report, c.label))
                self.assertEqual(repr(agent.model.counts), counts)
                return
        self.fail("no right and confident hand-over found")

    def test_resolved_cases_and_frozen_agents_take_no_feedback(self):
        learner = Agent(expert_model(), learn=True, today=self.cases[0].today)
        frozen = Agent(expert_model(), learn=False, today=self.cases[0].today)
        resolved = next(r for _, r in self.handled(learner) if r.outcome == RESOLVED)
        self.assertFalse(learner.learn_from_engineer(resolved, F.TIMEOUT))
        wrong = next(r for c, r in self.handled(Agent(expert_model(), learn=False, today=self.cases[0].today))
                     if r.outcome == ESCALATED and r.features and r.posterior.top is not c.label)
        self.assertFalse(frozen.learn_from_engineer(wrong, F.TIMEOUT))

    def test_a_report_carries_only_derived_evidence(self):
        r, _, _ = run(make_case(F.TIMEOUT))
        self.assertTrue(r.features and all(isinstance(k, str) and isinstance(v, str) for k, v in r.features))
        self.assertEqual(r.features, tuple(sorted(r.features)))
        self.assertEqual(Agent(expert_model(), learn=False).handle(Environment(type("Q", (), {"original": trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "00"}), elapsed=200)})(), ApprovalGate(YES))).features, ())


class Targets(unittest.TestCase):
    def targets(self, case):
        sw = Switch(case, DEV_WORLD, random.Random(0), SURE)
        return Agent(expert_model(), today=case.today)._targets(Environment(sw, ApprovalGate()))

    def test_repairs_come_from_length_charset_and_expiry_findings_and_additions_from_what_is_missing(self):
        self.assertEqual(self.targets(make_case(F.MALFORMED_FIELD, variant="charset")), ([make_case(F.MALFORMED_FIELD, variant="charset").injection.corrupted[0]], []))
        self.assertEqual(self.targets(make_case(F.MALFORMED_FIELD, variant="expiry_month"))[0], [14])
        case = make_case(F.MISSING_MANDATORY_FIELD, variant="drop_2")
        repairs, adds = self.targets(case)
        self.assertEqual((repairs, sorted(adds)), ([], sorted(case.injection.dropped)))
        self.assertEqual(self.targets(make_case(F.SECURITY_MAC_FAILURE, variant="mac_stripped")), ([], [64]))
        self.assertEqual(self.targets(make_case(F.SECURITY_MAC_FAILURE, variant="control_stripped")), ([], [53]))
        self.assertEqual(sorted(self.targets(make_case(F.SECURITY_MAC_FAILURE, variant="both_stripped"))[1]), [53, 64])
        self.assertEqual(self.targets(make_case(F.INSUFFICIENT_FUNDS)), ([], []))

    def test_no_field_is_listed_twice(self):
        for world_case in generate_dataset(DEV_WORLD, 200, 8):
            repairs, adds = self.targets(world_case)
            self.assertEqual(len(repairs), len(set(repairs)))
            self.assertEqual(len(adds), len(set(adds)))


if __name__ == "__main__":
    unittest.main()
