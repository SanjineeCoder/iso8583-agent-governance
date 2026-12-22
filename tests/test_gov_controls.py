"""Governance control 2: kill switch, per-case limits, retry-storm breaker, learning rollback (governance/controls.py)."""
import random
import unittest
from unittest import mock

from governance.audit import AuditLog, Recorder, model_fingerprint, reconstructs
from governance.controls import GovernedGate, Governor, KillSwitch, Limits, StormBreaker
from iso8583_agent import evaluate
from iso8583_agent.actions import Action, ApprovalGate, Verdict
from iso8583_agent.environment import Environment
from iso8583_agent.knowledgebase import ESCALATE, PROPOSE_REVERSAL_FIX, RETRY
from iso8583_agent.simulator import Params, generate_case, generate_dataset
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.switch import Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F


class CountingSwitch:
    """Wraps the simulated switch and counts every message and admin change that reaches it."""

    def __init__(self, inner):
        self.inner, self.sent, self.admin_calls = inner, 0, 0
        self.original = inner.original

    def send(self, raw):
        self.sent += 1
        return self.inner.send(raw)

    def admin(self, name):
        self.admin_calls += 1
        return self.inner.admin(name)


def switch_for(case, world, i):
    return CountingSwitch(Switch(case, world, random.Random(i), SwitchParams()))


def governed(agent, cases, world, gov):
    switches = [switch_for(c, world, i) for i, c in enumerate(cases)]
    reports = [gov.handle(agent, s, f"case-{i}") for i, s in enumerate(switches)]
    return reports, switches


def plain(agent, cases, world):
    switches = [switch_for(c, world, i) for i, c in enumerate(cases)]
    reports = [agent.handle(Environment(s, ApprovalGate(evaluate.APPROVER))) for s in switches]
    return reports, switches


def outage_stream(n, seed=5):
    rng = random.Random(seed)
    return [generate_case(DEV_WORLD, rng, F.ISSUER_UNAVAILABLE, Params()) for _ in range(n)]


class LimitValues(unittest.TestCase):
    def test_bad_limits_are_refused(self):
        for bad in ({"max_actions": 0}, {"max_sends": 0}, {"storm_window": 0}, {"storm_max_fail": 0.0},
                    {"storm_max_fail": 1.5}):
            with self.assertRaises(ValueError, msg=bad):
                Limits(**bad)


class KillSwitchRules(unittest.TestCase):
    def setUp(self):
        self.log = AuditLog()
        self.kill = KillSwitch(Recorder(self.log))

    def test_engaging_needs_a_reason_and_a_name_and_the_first_reason_stands(self):
        with self.assertRaises(ValueError):
            self.kill.engage("", "ops")
        with self.assertRaises(ValueError):
            self.kill.engage("bad deploy", "")
        self.kill.engage("bad deploy", "ops lead")
        self.kill.engage("second reason", "someone else")
        self.assertEqual((self.kill.reason, self.kill.by), ("bad deploy", "ops lead"))
        self.assertEqual(len(self.log), 1)

    def test_release_needs_a_name_and_is_logged(self):
        self.kill.release("nobody")                     # releasing a disengaged switch does nothing
        self.assertEqual(len(self.log), 0)
        self.kill.engage("bad deploy", "ops lead")
        with self.assertRaises(ValueError):
            self.kill.release("")
        self.kill.release("risk reviewer", "fixed")
        self.assertFalse(self.kill.engaged)
        last = self.log.entries[-1].data
        self.assertEqual((last["event"], last["by"], last["was_engaged_for"]), ("kill_switch_released", "risk reviewer", "bad deploy"))
        self.assertIsNone(self.log.verify())


class Gate(unittest.TestCase):
    def setUp(self):
        self.kill = KillSwitch(Recorder(AuditLog()))

    def test_escalate_is_never_blocked(self):
        gate = GovernedGate(None, self.kill, Limits(max_actions=1, max_sends=1))
        gate.authorize(Action(RETRY))
        self.kill.engage("halt", "ops")
        for _ in range(5):
            self.assertTrue(gate.authorize(Action(ESCALATE)).permitted)

    def test_kill_switch_denies_everything_else_including_approved_high_risk(self):
        gate = GovernedGate(lambda a: True, self.kill, Limits())
        self.kill.engage("halt", "ops")
        for name in (RETRY, PROPOSE_REVERSAL_FIX):
            d = gate.authorize(Action(name))
            self.assertIs(d.verdict, Verdict.DENIED)
            self.assertIn("kill switch", d.reason)
        self.assertEqual(gate.governance_denials, 2)
        self.assertEqual(len(gate.log), 2)

    def test_a_humans_refusal_is_not_a_governance_denial(self):
        gate = GovernedGate(None, self.kill, Limits())
        self.assertFalse(gate.authorize(Action(PROPOSE_REVERSAL_FIX)).permitted)
        self.assertEqual(gate.governance_denials, 0)

    def test_limits_count_only_permitted_actions(self):
        gate = GovernedGate(None, self.kill, Limits(max_actions=2, max_sends=1))
        gate.authorize(Action(PROPOSE_REVERSAL_FIX))    # refused by the human gate: not counted
        self.assertTrue(gate.authorize(Action(RETRY)).permitted)
        self.assertIn("send limit", gate.authorize(Action(RETRY)).reason)
        self.assertTrue(gate.authorize(Action("ADD_FIELD", 64)).permitted)
        self.assertIn("action limit", gate.authorize(Action("ADD_FIELD", 64)).reason)

    def test_only_actions_are_authorized(self):
        with self.assertRaises(TypeError):
            GovernedGate(None, self.kill, Limits()).authorize("RETRY")


class Breaker(unittest.TestCase):
    def test_trips_only_on_a_full_window_at_the_limit(self):
        b = StormBreaker(4, 0.75)
        self.assertEqual(b.fail_share, 0.0)
        self.assertFalse(any(b.observe(False) for _ in range(3)))       # window not full yet
        self.assertTrue(b.observe(True))                                 # 3 of 4 failed = 0.75
        self.assertFalse(b.observe(True))                                # 2 of 4
        b.reset()
        self.assertEqual(b.fail_share, 0.0)


class OnTheAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = generate_dataset(DEV_WORLD, 300, 77)
        cls.test = generate_dataset(TEST_WORLD, 300, 77)

    def test_on_a_normal_day_governance_changes_nothing(self):
        for name in ("C", "L"):
            p, ps = plain(evaluate.make_system(name, self.dev[0].today, seed=1), self.dev, DEV_WORLD)
            gov = Governor(evaluate.APPROVER)
            g, gs = governed(evaluate.make_system(name, self.dev[0].today, seed=1), self.dev, DEV_WORLD, gov)
            self.assertEqual(p, g, name)
            self.assertEqual([s.sent for s in ps], [s.sent for s in gs])
            self.assertFalse(gov.kill.engaged)
            self.assertEqual(gov.rollbacks, 0)
            self.assertIsNone(gov.log.verify())

    def test_kill_switch_stops_every_send_but_still_diagnoses_and_hands_over(self):
        agent = evaluate.make_system("L", self.test[0].today, seed=1)
        start = model_fingerprint(agent.model)
        gov = Governor(evaluate.APPROVER)
        gov.kill.engage("suspected bad model version", "ops lead")
        reports, switches = governed(agent, self.test[:60], TEST_WORLD, gov)
        self.assertEqual(sum(s.sent + s.admin_calls for s in switches), 0)
        for i, r in enumerate(reports):
            self.assertIn(r.outcome, ("escalated", "no_failure"))
            self.assertTrue(all(name == ESCALATE for name, ran in r.actions if ran))
            self.assertTrue(reconstructs(gov.log, f"case-{i}", r))
        self.assertTrue(sum(r.cls is not None for r in reports) > 30)      # the human still gets a diagnosis
        self.assertEqual(model_fingerprint(agent.model), start)             # nothing learned from cases it could not test

    def test_release_restores_normal_operation(self):
        agent = evaluate.make_system("C", self.dev[0].today)
        gov = Governor(evaluate.APPROVER)
        gov.kill.engage("drill", "ops")
        gov.release("risk reviewer", "drill over")
        gov.release("risk reviewer")                                        # second release does nothing
        p, _ = plain(evaluate.make_system("C", self.dev[0].today), self.dev[:50], DEV_WORLD)
        g, _ = governed(agent, self.dev[:50], DEV_WORLD, gov)
        self.assertEqual(p, g)
        events = [e.data["event"] for e in gov.log.entries if e.kind == "GOVERNANCE"]
        self.assertEqual(events, ["kill_switch_engaged", "kill_switch_released"])

    def test_the_storm_breaker_stops_retrying_into_an_outage(self):
        cases = outage_stream(100)
        _, ps = plain(evaluate.make_system("C", cases[0].today), cases, DEV_WORLD)
        gov = Governor(evaluate.APPROVER)
        reports, gs = governed(evaluate.make_system("C", cases[0].today), cases, DEV_WORLD, gov)
        self.assertTrue(gov.kill.engaged)
        self.assertEqual(gov.kill.by, "storm breaker")
        tripped = next(i for i, s in enumerate(gs) if any(e.data.get("event") == "kill_switch_engaged"
                                                            for e in gov.log.for_case(f"case-{i}")))
        self.assertEqual(sum(s.sent for s in gs[tripped + 1:]), 0)        # nothing more reaches the failing switch
        self.assertLess(sum(s.sent for s in gs), sum(s.sent for s in ps) / 2)
        self.assertTrue(all(r.outcome == "escalated" for r in reports[tripped + 1:]))

    def test_per_case_limits_hold_when_the_agent_misbehaves(self):
        cases = outage_stream(5, seed=9)
        with mock.patch("iso8583_agent.agent.MAX_RETRIES", 50):            # a bug that would retry 50 times
            _, ps = plain(evaluate.make_system("C", cases[0].today), cases, DEV_WORLD)
            gov = Governor(evaluate.APPROVER, Limits(storm_window=1000))   # breaker out of the way: test the limit alone
            reports, gs = governed(evaluate.make_system("C", cases[0].today), cases, DEV_WORLD, gov)
        self.assertGreater(max(s.sent for s in ps), 20)
        self.assertLessEqual(max(s.sent for s in gs), Limits().max_sends)
        reasons = {e.data["gate_reason"] for e in gov.log.entries if e.kind == "ACTION" and e.data["verdict"] == "denied"}
        self.assertTrue(any("send limit" in r for r in reasons))

    def test_learning_skewed_by_a_control_is_rolled_back(self):
        case_i = [i for i, c in enumerate(self.test) if c.label is F.SECURITY_MAC_FAILURE and c.traces[0].response_code == "A0"]
        cases = [self.test[i] for i in case_i[:6]]
        agent = evaluate.make_system("L", cases[0].today, seed=1)
        start = model_fingerprint(agent.model)
        gov = Governor(evaluate.APPROVER, Limits(max_sends=1))             # key exchange allowed, the resend denied
        reports, _ = governed(agent, cases, TEST_WORLD, gov)
        self.assertEqual(model_fingerprint(agent.model), start)
        rolled = [e for e in gov.log.entries if e.data.get("event") == "learning_rolled_back"]
        self.assertEqual(len(rolled), gov.rollbacks)
        for i, r in enumerate(reports):
            self.assertTrue(reconstructs(gov.log, f"case-{i}", r))

    def test_rollback_restores_case_memory_too(self):
        cases = [c for c in self.dev if c.label is F.MISSING_MANDATORY_FIELD][:5]
        agent = evaluate.make_system("L", cases[0].today, memory=True, seed=1)
        gov = Governor(evaluate.APPROVER)
        governed(agent, cases[:2], DEV_WORLD, gov)
        stored = len(agent.memory)
        self.assertGreater(stored, 0)
        gov.kill.engage("halt", "ops")
        governed(agent, cases[2:], DEV_WORLD, gov)
        self.assertEqual(len(agent.memory), stored)

    def test_memory_growth_alone_triggers_a_logged_rollback(self):
        """A governance denial that does not stop the fix from working: the case resolves and memory grows, but the model's
        tables do not move (the agent was confident). The rollback must still happen, and be logged."""
        cases = [c for c in self.dev if c.label is F.MISSING_MANDATORY_FIELD][:1]
        agent = evaluate.make_system("L", cases[0].today, memory=True, seed=1)
        gov = Governor(evaluate.APPROVER)

        def counted_as_governance(gate, action):
            gate.governance_denials = 1
            return ApprovalGate.authorize(gate, action)

        with mock.patch.object(GovernedGate, "authorize", counted_as_governance):
            r = gov.handle(agent, switch_for(cases[0], DEV_WORLD, 0), "case-0")
        self.assertEqual((r.outcome, r.learned), ("resolved", "nothing"))
        self.assertEqual(len(agent.memory), 0)
        self.assertEqual(gov.rollbacks, 1)

if __name__ == "__main__":
    unittest.main()
