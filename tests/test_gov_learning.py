"""Governance control 3: learned state, version registry, learning budget, drift monitor (governance/state.py, learning.py)."""
import random
import unittest

from governance.audit import AuditedEnvironment, AuditingPolicy, AuditLog, Recorder, audited_handle, reconstructs
from governance.controls import Governor
from governance.learning import DriftMonitor, LearningGovernance, VersionRegistry, model_shift
from governance.state import inner_policy, restore, snapshot, state_fingerprint
from iso8583_agent import evaluate
from iso8583_agent.actions import ApprovalGate
from iso8583_agent.bayes import expert_model
from iso8583_agent.simulator import generate_dataset
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.switch import Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F


def stream(agent, cases, worlds, gov):
    if not isinstance(worlds, list):
        worlds = [worlds] * len(cases)
    return [gov.handle(agent, Switch(c, worlds[i], random.Random(i), SwitchParams()), f"case-{i}") for i, c in enumerate(cases)]


def events(log, name):
    return [e.data for e in log.entries if e.kind == "GOVERNANCE" and e.data["event"] == name]


class FakeReport:
    def __init__(self, novel=False, outcome="resolved"):
        self.novel, self.outcome = novel, outcome


class LearnedStateTests(unittest.TestCase):
    def test_fingerprint_covers_model_policy_and_memory(self):
        today = generate_dataset(DEV_WORLD, 1, 1)[0].today
        a, b = (evaluate.make_system("L", today, memory=True, seed=1) for _ in range(2))
        self.assertEqual(state_fingerprint(a), state_fingerprint(b))
        self.assertRegex(state_fingerprint(a), r"^[g-z]{16}$")
        b.policy.learn(F.TIMEOUT, "ECHO_TEST", -0.5)
        self.assertNotEqual(state_fingerprint(a), state_fingerprint(b))
        c = evaluate.make_system("L", today, memory=True, seed=1)
        c.model.reinforce({"response": "CODE_55"}, F.INVALID_PIN, c.model.posterior({"response": "CODE_55"}), confirmed=True)
        self.assertNotEqual(state_fingerprint(a), state_fingerprint(c))
        d = evaluate.make_system("L", today, memory=True, seed=1)
        d.memory.add({"response": "CODE_55"}, F.INVALID_PIN, 1)
        self.assertNotEqual(state_fingerprint(a), state_fingerprint(d))

    def test_snapshot_is_independent_and_restore_keeps_the_audit_wrapper(self):
        today = generate_dataset(DEV_WORLD, 1, 1)[0].today
        agent = evaluate.make_system("L", today, seed=1)
        agent.policy = AuditingPolicy(agent.policy, Recorder(AuditLog()))
        snap = snapshot(agent)
        inner_policy(agent).learn(F.TIMEOUT, "ECHO_TEST", -0.5)
        self.assertNotEqual(state_fingerprint(agent), snap.fingerprint)
        restore(agent, snap)
        self.assertIsInstance(agent.policy, AuditingPolicy)
        self.assertEqual(state_fingerprint(agent), snap.fingerprint)
        inner_policy(agent).learn(F.TIMEOUT, "ECHO_TEST", -0.5)     # the snapshot itself is not touched by later learning
        restore(agent, snap)
        self.assertEqual(state_fingerprint(agent), snap.fingerprint)
        plain = evaluate.make_system("C", today)
        restore(plain, snapshot(plain))
        self.assertNotIsInstance(plain.policy, AuditingPolicy)


class ModelShift(unittest.TestCase):
    def test_zero_for_the_same_beliefs_and_grows_with_learning(self):
        m = expert_model()
        self.assertEqual(model_shift(m, m.copy()), 0.0)
        n = m.copy()
        for _ in range(20):
            n.reinforce({"response": "CODE_55"}, F.TIMEOUT, n.posterior({"response": "CODE_55"}), confirmed=True)
        self.assertGreater(model_shift(m, n), 0.1)
        self.assertLessEqual(model_shift(m, n), 1.0)
        self.assertAlmostEqual(model_shift(m, n), model_shift(n, m))


class Registry(unittest.TestCase):
    def setUp(self):
        today = generate_dataset(DEV_WORLD, 1, 1)[0].today
        self.agent = evaluate.make_system("L", today, seed=1)
        self.log = AuditLog()
        self.reg = VersionRegistry(self.agent, Recorder(self.log), "model owner")

    def learn_something(self):
        self.agent.policy.learn(F.TIMEOUT, "ECHO_TEST", random.random())

    def test_deployed_version_is_zero_and_approved(self):
        self.assertEqual((self.reg.current, self.reg.last_approved), (0, 0))
        self.assertEqual(self.reg.approvals, {0: "model owner"})
        self.assertIsNone(self.reg.observe(self.agent, "case-0"))   # nothing changed, nothing registered
        with self.assertRaises(ValueError):
            VersionRegistry(self.agent, Recorder(AuditLog()), "")

    def test_changes_form_a_chain_and_rollback_restores_exactly(self):
        fp0 = state_fingerprint(self.agent)
        self.learn_something()
        v1 = self.reg.observe(self.agent, "case-1")
        self.learn_something()
        v2 = self.reg.observe(self.agent, "case-2")
        self.assertEqual((v1.parent, v2.parent), (0, 1))
        self.assertEqual(self.reg.state(2).fingerprint, state_fingerprint(self.agent))
        self.assertEqual(self.reg.rollback(self.agent, None, "risk reviewer", "test"), 0)
        self.assertEqual(state_fingerprint(self.agent), fp0)
        self.reg.rollback(self.agent, 1, "risk reviewer", "test")
        self.assertEqual(state_fingerprint(self.agent), v1.fingerprint)
        self.assertEqual(self.reg.current, 1)
        with self.assertRaises(KeyError):
            self.reg.rollback(self.agent, 9, "x", "y")
        with self.assertRaises(ValueError):
            self.reg.rollback(self.agent, 0, "", "y")
        self.assertIsNone(self.log.verify())

    def test_approval_moves_the_reference_and_resumes_learning(self):
        self.learn_something()
        self.reg.observe(self.agent, "case-1")
        self.reg.pause("budget")
        self.reg.pause("second reason")                            # the first reason stands
        self.assertEqual(self.reg.paused, "budget")
        with self.assertRaises(ValueError):
            self.reg.approve(None, "")
        with self.assertRaises(KeyError):
            self.reg.approve(7, "x")
        self.reg.approve(None, "risk reviewer", "looked fine")
        self.assertEqual((self.reg.last_approved, self.reg.paused), (1, ""))
        self.reg.approve(0, "risk reviewer")                       # approving an older version does not resume anything
        self.assertEqual(self.reg.last_approved, 0)
        names = [e.data["event"] for e in self.log.entries]
        self.assertIn("learning_resumed", names)

    def test_resume_needs_a_name_and_does_nothing_when_not_paused(self):
        with self.assertRaises(ValueError):
            self.reg.resume("")
        n = len(self.log)
        self.reg.resume("reviewer")
        self.assertEqual(len(self.log), n)


class Monitor(unittest.TestCase):
    def test_bad_limits_are_refused(self):
        for bad in ({"window": 0}, {"max_novel": 0}, {"max_escalated": 1.5}):
            with self.assertRaises(ValueError):
                DriftMonitor(**bad)

    def test_needs_a_full_window_then_alarms_on_either_rate(self):
        m = DriftMonitor(window=10, max_novel=0.2, max_escalated=0.5)
        self.assertEqual(m.rates, {"novel": 0.0, "escalated": 0.0})
        self.assertFalse(any(m.observe(FakeReport(novel=True)) for _ in range(1)))
        for _ in range(8):
            self.assertIsNone(m.observe(FakeReport()))
        self.assertIn("novel share", m.observe(FakeReport(novel=True)))      # 2 of 10
        m.reset()
        for _ in range(9):
            m.observe(FakeReport(outcome="escalated" if _ % 2 else "resolved"))
        self.assertIn("escalated share", m.observe(FakeReport(outcome="escalated")))   # 5 of 10


class Wiring(unittest.TestCase):
    def test_bad_settings_are_refused(self):
        today = generate_dataset(DEV_WORLD, 1, 1)[0].today
        agent = evaluate.make_system("L", today, seed=1)
        with self.assertRaises(ValueError):
            LearningGovernance(Governor(), agent, "o", on_world_drift="ignore")
        with self.assertRaises(ValueError):
            LearningGovernance(Governor(), agent, "o", max_model_shift=0)

    def test_hooks_ignore_other_agents(self):
        cases = generate_dataset(DEV_WORLD, 20, 77)
        mine, other = evaluate.make_system("L", cases[0].today, seed=1), evaluate.make_system("L", cases[0].today, seed=2)
        gov = Governor(evaluate.APPROVER)
        lg = LearningGovernance(gov, mine, "owner", monitor=DriftMonitor(window=1, max_novel=0.01, max_escalated=0.01))
        stream(other, cases, DEV_WORLD, gov)
        self.assertEqual((len(lg.registry.versions), lg.alarms), (1, []))


class OnTheAgent(unittest.TestCase):
    def test_on_a_normal_day_the_frozen_agent_raises_no_alarm(self):
        cases = generate_dataset(DEV_WORLD, 600, 11)
        agent = evaluate.make_system("C", cases[0].today)
        gov = Governor(evaluate.APPROVER)
        lg = LearningGovernance(gov, agent, "owner")
        reports = stream(agent, cases, DEV_WORLD, gov)
        self.assertEqual(lg.alarms, [])
        self.assertEqual(len(lg.registry.versions), 1)
        self.assertTrue(all(reconstructs(gov.log, f"case-{i}", r) for i, r in enumerate(reports)))

    def test_self_inflicted_drift_is_caught_and_rolled_back(self):
        """DEV stream 12: the bandit learns to skip the echo probe and the learner starts calling timeouts unexplained."""
        cases = generate_dataset(DEV_WORLD, 1000, 12)
        ungoverned = stream(evaluate.make_system("L", cases[0].today, seed=1), cases, DEV_WORLD, Governor(evaluate.APPROVER))
        agent = evaluate.make_system("L", cases[0].today, seed=1)
        gov = Governor(evaluate.APPROVER)
        lg = LearningGovernance(gov, agent, "owner")
        governed = stream(agent, cases, DEV_WORLD, gov)
        self.assertGreater(sum(r.novel for r in ungoverned), 80)
        self.assertLess(sum(r.novel for r in governed), 15)
        self.assertGreater(sum(r.resolved for r in governed), sum(r.resolved for r in ungoverned))
        first = lg.alarms[0]
        self.assertIn("suspected the agent", first["response"])
        self.assertTrue(lg.registry.paused)
        self.assertEqual(lg.registry.current, 0)
        self.assertEqual(events(gov.log, "rolled_back_to_version")[0]["by"], "drift monitor")
        self.assertIsNone(gov.log.verify())

    def test_world_drift_is_detected_soon_after_the_change(self):
        cases = list(generate_dataset(DEV_WORLD, 300, 3001)) + list(generate_dataset(TEST_WORLD, 300, 3101))
        worlds = [DEV_WORLD] * 300 + [TEST_WORLD] * 300
        for response, kill in (("alert", False), ("kill", True), ("pause", False)):
            agent = evaluate.make_system("C", cases[0].today)
            gov = Governor(evaluate.APPROVER)
            lg = LearningGovernance(gov, agent, "owner", on_world_drift=response)
            stream(agent, cases, worlds, gov)
            first = int(lg.alarms[0]["case"].split("-")[1])
            self.assertTrue(300 <= first < 360, first)              # no false alarm before the change, found within 60
            self.assertIn("suspected the world", lg.alarms[0]["response"])
            self.assertEqual(gov.kill.engaged, kill)
            self.assertEqual(bool(lg.registry.paused), response == "pause")

    def test_the_learning_budget_pauses_learning_past_the_limit(self):
        cases = [c for c in generate_dataset(TEST_WORLD, 600, 77) if c.label is F.SECURITY_MAC_FAILURE][:30]
        agent = evaluate.make_system("L", cases[0].today, seed=1)
        gov = Governor(evaluate.APPROVER)
        lg = LearningGovernance(gov, agent, "owner", max_model_shift=0.001)
        stream(agent, cases, TEST_WORLD, gov)
        self.assertIn("learning budget exceeded", lg.registry.paused)
        self.assertLessEqual(model_shift(agent.model, lg.registry.approved_state.model), 0.001)
        whys = [e["why"] for e in events(gov.log, "learning_rolled_back")]
        self.assertTrue(whys and whys[0].startswith("learning budget exceeded"))
        lg.registry.approve(None, "risk reviewer", "reviewed")
        self.assertEqual(lg.registry.paused, "")

    def test_audited_handle_without_settle_still_works(self):
        cases = generate_dataset(DEV_WORLD, 3, 77)
        agent = evaluate.make_system("C", cases[0].today)
        rec = Recorder(AuditLog())
        env = AuditedEnvironment(Switch(cases[0], DEV_WORLD, random.Random(0), SwitchParams()),
                                 ApprovalGate(evaluate.APPROVER), rec, "c")
        self.assertTrue(reconstructs(rec.log, "c", audited_handle(agent, env)))


if __name__ == "__main__":
    unittest.main()
