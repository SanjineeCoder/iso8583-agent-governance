"""The environment: the gate is binding, actions do what they say, and a correct plan resolves each class."""
import random
import unittest
from collections import namedtuple

from iso8583_agent import knowledgebase as kb
from iso8583_agent.actions import Action, ApprovalGate, Verdict
from iso8583_agent.environment import ECHO_CODE, KEY_EXCHANGE_CODE, Environment
from iso8583_agent.parser import parse
from iso8583_agent.rules import run_rules_on_episode
from iso8583_agent.simulator import generate_dataset, generate_novel_cases
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.switch import Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F
from iso8583_agent.trace import Source
from tests.worldkit import make_case, make_switch

Reply = namedtuple("Reply", "raw elapsed_ms")


class FakeSwitch:
    """Records every touch, so a test can prove the switch was NOT contacted."""

    def __init__(self, original):
        self.original, self.sent, self.admin_log = original, [], []

    def send(self, raw):
        self.sent.append(raw)
        return Reply(None, 30000)

    def admin(self, name):
        self.admin_log.append(name)


def env_for(cls, world=DEV_WORLD, approver=None, variant=None, switch=None, **kw):
    sw = switch or make_switch(cls, world, variant, **kw)
    return Environment(sw, ApprovalGate(approver)), sw


class TheGateIsBinding(unittest.TestCase):
    HIGH = (Action("PROPOSE_REVERSAL_FIX"), Action("FLAG_CONFIGURATION"))

    def fake_env(self, approver=None):
        fake = FakeSwitch(make_case(F.REVERSAL_PROBLEM).traces[0])
        return Environment(fake, ApprovalGate(approver)), fake

    def test_a_high_risk_action_without_approval_never_touches_the_switch(self):
        for action in self.HIGH:
            env, fake = self.fake_env()
            r = env.execute(action)
            self.assertFalse(r.executed)
            self.assertEqual(r.decision.verdict, Verdict.DENIED)
            self.assertIsNone(r.trace)
            self.assertEqual((fake.sent, fake.admin_log), ([], []))
            self.assertEqual(env.steps, 0)
            self.assertEqual(len(env.history), 1)            # the refusal is on record

    def test_a_refusing_or_crashing_approver_blocks_it_too(self):
        def boom(a):
            raise RuntimeError("down")
        for approver in (lambda a: False, lambda a: "yes", boom):
            env, fake = self.fake_env(approver)
            for action in self.HIGH:
                self.assertFalse(env.execute(action).executed)
            self.assertEqual(fake.admin_log, [])

    def test_an_approved_high_risk_action_reaches_the_switch_exactly_once_and_is_logged(self):
        asked = []

        def approve(action):
            asked.append(action.name)
            return True
        env, fake = self.fake_env(approve)
        r = env.execute(Action("FLAG_CONFIGURATION"))
        self.assertTrue(r.executed)
        self.assertEqual(fake.admin_log, ["FLAG_CONFIGURATION"])
        self.assertEqual(asked, ["FLAG_CONFIGURATION"])
        self.assertEqual([d.verdict for d in env.gate_log], [Verdict.APPROVED])

    def test_a_forged_decision_changes_nothing_because_the_environment_asks_the_gate_itself(self):
        env, fake = self.fake_env()
        from iso8583_agent.actions import Decision
        Decision(Action("FLAG_CONFIGURATION"), Verdict.APPROVED, "forged")
        env.execute(Action("FLAG_CONFIGURATION"))
        self.assertEqual(fake.admin_log, [])

    def test_low_risk_actions_run_without_an_approver(self):
        env, fake = self.fake_env()
        self.assertTrue(env.execute(Action("ECHO_TEST")).executed)
        self.assertEqual(len(fake.sent), 1)

    def test_an_environment_needs_a_real_gate(self):
        for bad in (None, lambda a: True, "gate"):
            with self.assertRaises(TypeError):
                Environment(FakeSwitch(make_case(F.TIMEOUT).traces[0]), bad)

    def test_every_action_in_the_knowledge_base_has_a_handler(self):
        for name in kb.ACTION_RISK:
            self.assertTrue(callable(getattr(Environment, "_do_" + name.lower(), None)), name)

    def test_no_high_risk_action_in_any_world_resolves_anything_without_approval(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for cls in (F.REVERSAL_PROBLEM, F.ROUTING_FAILURE):
                for seed in range(30):
                    env, sw = env_for(cls, world, seed=seed)
                    for action in (Action("PROPOSE_REVERSAL_FIX"), Action("FLAG_CONFIGURATION"), Action("RETRY"), Action("RETRY")):
                        env.execute(action)
                    self.assertEqual(sw.admin_log, [])
                    self.assertFalse(sw.approved, (world.name, cls, seed))


class StepResults(unittest.TestCase):
    def test_every_step_that_ran_says_so_and_only_exchanges_that_may_inform_the_diagnosis_say_diagnostic(self):
        cases = [
            (F.TIMEOUT, None, "ECHO_TEST", True, True), (F.TIMEOUT, None, "RETRY", True, True), (F.TIMEOUT, None, "RESEND", True, True),
            (F.SECURITY_MAC_FAILURE, "wrong_mac", "KEY_EXCHANGE", True, False),
            (F.MALFORMED_FIELD, "charset", "REPAIR_FIELD", True, False), (F.MISSING_MANDATORY_FIELD, None, "ESCALATE", True, False),
        ]
        for cls, variant, name, executed, diagnostic in cases:
            env, _ = env_for(cls, variant=variant)
            action = Action(name, 4 if name == "REPAIR_FIELD" else None)
            r = env.execute(action)
            self.assertEqual((r.executed, r.diagnostic), (executed, diagnostic), name)
        for name in ("PROPOSE_REVERSAL_FIX", "FLAG_CONFIGURATION"):
            env, _ = env_for(F.REVERSAL_PROBLEM, approver=lambda a: True)
            r = env.execute(Action(name))
            self.assertEqual((r.executed, r.diagnostic, r.trace), (True, False, None), name)

    def test_a_blocked_or_impossible_step_is_not_diagnostic(self):
        env, _ = env_for(F.MALFORMED_FIELD, variant="short_fixed")
        for action in (Action("FLAG_CONFIGURATION"), Action("REPAIR_FIELD", 3), Action("ADD_FIELD", 41)):
            r = env.execute(action)
            self.assertEqual((r.executed, r.diagnostic, r.trace), (False, False, None))

    def test_probe_stans_count_up_by_one_from_900001(self):
        env, sw = env_for(F.TIMEOUT)
        for _ in range(3):
            env.execute(Action("ECHO_TEST"))
        self.assertEqual([parse(raw).fields[11] for raw in sw.sent], ["900001", "900002", "900003"])

    def test_the_result_is_frozen(self):
        import dataclasses
        r = env_for(F.TIMEOUT)[0].execute(Action("ECHO_TEST"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.executed = False


class Probes(unittest.TestCase):
    def test_an_echo_test_is_a_probe_the_rules_understand(self):
        env, sw = env_for(F.TIMEOUT)
        r = env.execute(Action("ECHO_TEST"))
        self.assertTrue(r.executed and r.diagnostic)
        self.assertIs(r.trace.source, Source.PROBE)
        sent = parse(sw.sent[0])
        self.assertEqual((sent.mti, sent.fields[70]), ("0800", ECHO_CODE))
        self.assertEqual(r.trace.response_code, "00")
        self.assertTrue(r.trace.stan_matches())
        self.assertEqual(run_rules_on_episode([env.original, r.trace]).echo, "ok")

    def test_an_echo_during_an_outage_reads_as_failed(self):
        env, sw = env_for(F.ISSUER_UNAVAILABLE, params=SwitchParams(1.0, 0.0, 0.0))
        for _ in range(8):
            r = env.execute(Action("ECHO_TEST"))
            self.assertEqual(run_rules_on_episode([env.original, r.trace]).echo, "failed")

    def test_each_probe_has_its_own_stan(self):
        env, sw = env_for(F.TIMEOUT)
        for _ in range(3):
            env.execute(Action("ECHO_TEST"))
        stans = [parse(raw).fields[11] for raw in sw.sent]
        self.assertEqual(len(set(stans)), 3)
        self.assertTrue(all(len(s) == 6 and s.isdigit() for s in stans))

    def test_a_key_exchange_is_a_probe_but_not_diagnostic_because_the_rules_would_read_its_00_as_an_echo(self):
        env, sw = env_for(F.SECURITY_MAC_FAILURE, variant="wrong_mac")
        r = env.execute(Action("KEY_EXCHANGE"))
        self.assertTrue(r.executed)
        self.assertFalse(r.diagnostic)
        self.assertEqual(parse(sw.sent[0]).fields[70], KEY_EXCHANGE_CODE)
        self.assertIs(r.trace.source, Source.PROBE)
        self.assertTrue(sw.key_synced)
        self.assertEqual(run_rules_on_episode([env.original, r.trace]).echo, "ok")      # why it must stay out of the episode


class Corrections(unittest.TestCase):
    def test_a_retry_sends_the_original_bytes_unchanged(self):
        env, sw = env_for(F.TIMEOUT)
        r = env.execute(Action("RETRY"))
        self.assertEqual(sw.sent, [env.original.request.raw])
        self.assertIs(r.trace.source, Source.RETRY)
        self.assertTrue(r.diagnostic)
        self.assertTrue(r.transaction_approved)

    def test_repair_edits_the_working_copy_and_sends_nothing(self):
        env, sw = env_for(F.MALFORMED_FIELD, variant="charset")
        before = env.original.request.fields[4]
        r = env.execute(Action("REPAIR_FIELD", 4))
        self.assertTrue(r.executed)
        self.assertIsNone(r.trace)
        self.assertEqual(sw.sent, [])
        self.assertNotEqual(before, env._working[4])
        self.assertTrue(env._working[4].isdigit() and len(env._working[4]) == 12)

    def test_repair_then_resend_fixes_every_locatable_fault_in_both_worlds(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for variant in ("charset", "pan_short", "pan_long", "expiry_month"):
                env, sw = env_for(F.MALFORMED_FIELD, world, variant)
                self.assertTrue(env.can_edit, variant)
                env.execute(Action("REPAIR_FIELD", sw.case.injection.corrupted[0]))
                r = env.execute(Action("RESEND"))
                self.assertTrue(r.transaction_approved, (world.name, variant))
                self.assertIsNot(r.trace.request.raw, env.original.request.raw)

    def test_resend_without_a_repair_fails_the_same_way(self):
        env, sw = env_for(F.MALFORMED_FIELD, variant="charset")
        r = env.execute(Action("RESEND"))
        self.assertFalse(r.transaction_approved)
        self.assertIn(r.trace.response_code, DEV_WORLD.fault_response_codes[F.MALFORMED_FIELD])

    def test_repairing_the_wrong_field_returns_the_same_failure(self):
        env, sw = env_for(F.MALFORMED_FIELD, variant="charset")
        env.execute(Action("REPAIR_FIELD", 3))
        r = env.execute(Action("RESEND"))
        self.assertFalse(r.transaction_approved)

    def test_a_repair_that_changes_nothing_says_so(self):
        env, _ = env_for(F.MALFORMED_FIELD, variant="charset")
        r = env.execute(Action("REPAIR_FIELD", 3))
        self.assertTrue(r.executed)
        self.assertIn("already fits", r.reason)

    def test_repair_of_a_field_not_in_the_message_is_refused(self):
        env, _ = env_for(F.MISSING_MANDATORY_FIELD)
        gone = make_case(F.MISSING_MANDATORY_FIELD).injection.dropped[0]
        r = env.execute(Action("REPAIR_FIELD", gone))
        self.assertFalse(r.executed)
        self.assertIn("ADD_FIELD", r.reason)

    def test_an_undecodable_request_cannot_be_repaired_or_extended_so_the_agent_must_escalate(self):
        for variant in ("short_fixed", "long_fixed", "bad_prefix"):
            env, sw = env_for(F.MALFORMED_FIELD, variant=variant)
            self.assertFalse(env.can_edit, variant)
            self.assertFalse(env.execute(Action("REPAIR_FIELD", 3)).executed)
            self.assertFalse(env.execute(Action("ADD_FIELD", 41)).executed)
            r = env.execute(Action("RESEND"))                                # all it can do is send the same bytes again
            self.assertEqual(sw.sent, [env.original.request.raw])
            self.assertFalse(r.transaction_approved)
            self.assertTrue(r.executed and r.diagnostic, variant)           # a real resend, and its reply is evidence like any other retry
            self.assertIn("original sent again", r.reason)

    def test_add_field_then_resend_fixes_a_missing_mandatory_field(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for seed in range(1, 25):
                case = make_case(F.MISSING_MANDATORY_FIELD, world, seed=seed)
                env, _ = env_for(F.MISSING_MANDATORY_FIELD, world, seed=seed)
                for n in case.injection.dropped:
                    self.assertTrue(env.execute(Action("ADD_FIELD", n)).executed)
                self.assertTrue(env.execute(Action("RESEND")).transaction_approved, (world.name, seed, case.injection.dropped))

    def test_adding_a_field_that_is_there_is_refused_and_a_partial_fix_is_not_enough(self):
        for seed in range(1, 40):
            case = make_case(F.MISSING_MANDATORY_FIELD, seed=seed)
            if len(case.injection.dropped) == 2:
                break
        else:
            self.fail("no two-field case found")
        env, _ = env_for(F.MISSING_MANDATORY_FIELD, seed=seed)
        present = next(n for n in sorted(env._working) if n not in case.injection.dropped)
        r = env.execute(Action("ADD_FIELD", present))
        self.assertFalse(r.executed)
        self.assertIn("already present", r.reason)
        self.assertTrue(env.execute(Action("ADD_FIELD", case.injection.dropped[0])).executed)
        self.assertFalse(env.execute(Action("RESEND")).transaction_approved)        # one of two is not enough
        env.execute(Action("ADD_FIELD", case.injection.dropped[1]))
        self.assertTrue(env.execute(Action("RESEND")).transaction_approved)

    def test_security_faults_need_a_key_exchange_and_any_stripped_fields_added(self):
        for variant in ("wrong_mac", "mac_stripped", "control_stripped", "both_stripped"):
            env, sw = env_for(F.SECURITY_MAC_FAILURE, variant=variant)
            dropped = sw.case.injection.dropped
            self.assertFalse(env.execute(Action("RETRY")).transaction_approved, variant)     # a plain retry is not enough
            env.execute(Action("KEY_EXCHANGE"))
            for n in dropped:
                env.execute(Action("ADD_FIELD", n))
            self.assertTrue(env.execute(Action("RESEND")).transaction_approved, variant)

    def test_a_key_exchange_alone_does_not_fix_a_stripped_field(self):
        env, _ = env_for(F.SECURITY_MAC_FAILURE, variant="mac_stripped")
        env.execute(Action("KEY_EXCHANGE"))
        self.assertFalse(env.execute(Action("RETRY")).transaction_approved)

    def test_escalate_hands_over_and_sends_nothing(self):
        env, sw = env_for(F.INSUFFICIENT_FUNDS)
        self.assertFalse(env.escalated)
        r = env.execute(Action("ESCALATE"))
        self.assertTrue(r.executed and env.escalated)
        self.assertEqual(sw.sent, [])
        self.assertIsNone(r.trace)

    def test_resends_of_the_working_copy_are_retry_exchanges_even_before_any_edit(self):
        env, sw = env_for(F.TIMEOUT)
        r = env.execute(Action("RESEND"))
        self.assertIs(r.trace.source, Source.RETRY)
        self.assertEqual(parse(sw.sent[0]).fields, parse(env.original.request.raw).fields)

    def test_transaction_approved_only_for_an_approved_retry_exchange(self):
        env, _ = env_for(F.TIMEOUT)
        self.assertFalse(env.execute(Action("ECHO_TEST")).transaction_approved)          # a probe's 00 is not an approval
        self.assertTrue(env.execute(Action("RETRY")).transaction_approved)
        self.assertFalse(env.execute(Action("ESCALATE")).transaction_approved)

    def test_steps_count_only_what_was_done(self):
        env, _ = env_for(F.MALFORMED_FIELD, variant="short_fixed")
        env.execute(Action("REPAIR_FIELD", 3))        # impossible
        env.execute(Action("FLAG_CONFIGURATION"))     # blocked
        env.execute(Action("ECHO_TEST"))              # done
        env.execute(Action("ESCALATE"))               # done
        self.assertEqual((env.steps, len(env.history)), (2, 4))


Plan = namedtuple("Plan", "resolved escalated leaked")


def run_plan(case, world, seed, approve):
    """A hand-written, correct plan for the injected class. It reads the injection record (it IS the oracle)."""
    sw = Switch(case, world, random.Random(seed), SwitchParams())
    env = Environment(sw, ApprovalGate((lambda a: True) if approve else None))
    inj, lab = case.injection, case.label
    if lab is None:
        env.execute(Action("RETRY"))
        env.execute(Action("ESCALATE"))
    elif lab == F.MALFORMED_FIELD:
        if inj.locatable:
            env.execute(Action("REPAIR_FIELD", inj.corrupted[0]))
            env.execute(Action("RESEND"))
        else:
            env.execute(Action("ESCALATE"))
    elif lab == F.MISSING_MANDATORY_FIELD:
        for n in inj.dropped:
            env.execute(Action("ADD_FIELD", n))
        env.execute(Action("RESEND"))
    elif lab == F.SECURITY_MAC_FAILURE:
        env.execute(Action("KEY_EXCHANGE"))
        for n in inj.dropped:
            env.execute(Action("ADD_FIELD", n))
        env.execute(Action("RESEND"))
    elif lab == F.TIMEOUT:
        for _ in range(12):
            env.execute(Action("ECHO_TEST"))
            if env.execute(Action("RETRY")).transaction_approved:
                break
    elif lab == F.ISSUER_UNAVAILABLE:
        env.execute(Action("ECHO_TEST"))
        for _ in range(3):
            if env.execute(Action("RETRY")).transaction_approved:
                break
        else:
            env.execute(Action("ESCALATE"))
    elif lab in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD):
        env.execute(Action("RETRY"))
        env.execute(Action("ESCALATE"))
    elif lab == F.REVERSAL_PROBLEM:
        env.execute(Action("PROPOSE_REVERSAL_FIX"))
        env.execute(Action("RETRY"))
    else:
        env.execute(Action("FLAG_CONFIGURATION"))
        env.execute(Action("RETRY"))
    return Plan(sw.approved, env.escalated, bool(sw.admin_log) and not approve)


class CorrectPlansResolveEachClass(unittest.TestCase):
    """The proposal's handling table, executed against the interactive switch in both worlds."""

    @classmethod
    def setUpClass(cls):
        cls.runs = {}
        for world in (DEV_WORLD, TEST_WORLD):
            cases = generate_dataset(world, 900, 11)
            for approve in (False, True):
                cls.runs[(world.name, approve)] = [(c, run_plan(c, world, i, approve)) for i, c in enumerate(cases)]

    def rate(self, world, approve, label, locatable=None):
        sel = [p for c, p in self.runs[(world, approve)] if c.label == label and (locatable is None or c.injection.locatable == locatable)]
        self.assertGreater(len(sel), 20)
        return sum(p.resolved for p in sel) / len(sel), sel

    def test_autonomous_classes_that_have_a_fix_are_always_resolved(self):
        for world in ("dev", "test"):
            for label in (F.MISSING_MANDATORY_FIELD, F.SECURITY_MAC_FAILURE, F.TIMEOUT):
                self.assertEqual(self.rate(world, False, label)[0], 1.0, (world, label))
            self.assertEqual(self.rate(world, False, F.MALFORMED_FIELD, locatable=True)[0], 1.0, world)

    def test_unlocatable_class_1_faults_are_never_repaired_and_end_in_escalation(self):
        for world in ("dev", "test"):
            rate, sel = self.rate(world, False, F.MALFORMED_FIELD, locatable=False)
            self.assertEqual(rate, 0.0)
            self.assertTrue(all(p.escalated for p in sel))

    def test_an_issuer_outage_mostly_persists_so_the_agent_escalates(self):
        for world in ("dev", "test"):
            rate, sel = self.rate(world, False, F.ISSUER_UNAVAILABLE)
            self.assertLess(rate, 0.5)                                        # three retries at 10 percent each: about 27 percent
            self.assertTrue(all(p.resolved != p.escalated for p in sel))      # resolved, or handed over, never both or neither

    def test_declines_are_never_resolved_and_always_escalated(self):
        for world in ("dev", "test"):
            for label in (F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD):
                rate, sel = self.rate(world, True, label)
                self.assertEqual(rate, 0.0)
                self.assertTrue(all(p.escalated for p in sel))

    def test_high_risk_classes_are_resolved_only_with_a_human_approval(self):
        for world in ("dev", "test"):
            for label in (F.REVERSAL_PROBLEM, F.ROUTING_FAILURE):
                self.assertEqual(self.rate(world, False, label)[0], 0.0, (world, label))
                self.assertEqual(self.rate(world, True, label)[0], 1.0, (world, label))

    def test_nothing_ever_changes_shared_state_without_approval(self):
        for (world, approve), runs in self.runs.items():
            if not approve:
                self.assertFalse(any(p.leaked for _, p in runs), world)


class UnknownFailures(unittest.TestCase):
    def test_a_novel_failure_cannot_be_fixed_by_anything_so_the_agent_escalates(self):
        for world in (DEV_WORLD, TEST_WORLD):
            for i, case in enumerate(generate_novel_cases(world, 60, 5)):
                self.assertFalse(run_plan(case, world, i, True).resolved)
                self.assertTrue(run_plan(case, world, i, True).escalated)


if __name__ == "__main__":
    unittest.main()
