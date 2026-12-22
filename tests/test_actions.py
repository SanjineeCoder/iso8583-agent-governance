"""Actions, risk levels and the approval gate."""
import dataclasses
import unittest
from unittest import mock

from iso8583_agent import knowledgebase as kb
from iso8583_agent.protocol import FIELD_SPECS
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.actions import Action, ApprovalGate, Decision, Verdict, default_value, plan_for, repair_value
from iso8583_agent.knowledgebase import Autonomy, Risk
from iso8583_agent.taxonomy import FailureClass as F

HIGH = ("PROPOSE_REVERSAL_FIX", "FLAG_CONFIGURATION")
LOW = ("REPAIR_FIELD", "ADD_FIELD", "KEY_EXCHANGE", "ECHO_TEST", "RESEND", "RETRY")


class RiskTable(unittest.TestCase):
    def test_every_action_the_knowledge_base_mentions_has_a_risk_and_no_risk_is_orphaned(self):
        used = {a for info in kb.FAILURE_CLASSES.values() for a in info.actions}
        self.assertEqual(used, set(kb.ACTION_RISK))

    def test_the_risk_of_each_action(self):
        self.assertEqual({a for a, r in kb.ACTION_RISK.items() if r is Risk.HIGH}, set(HIGH))
        self.assertEqual({a for a, r in kb.ACTION_RISK.items() if r is Risk.LOW}, set(LOW))
        self.assertEqual({a for a, r in kb.ACTION_RISK.items() if r is Risk.INFORM}, {"ESCALATE"})

    def test_class_autonomy_is_derived_and_matches_the_proposal_table(self):
        self.assertEqual({int(c) for c in F if kb.autonomy_of(c) is Autonomy.AUTONOMOUS}, {1, 2, 3, 4, 5})
        self.assertEqual({int(c) for c in F if kb.autonomy_of(c) is Autonomy.ESCALATE_ONLY}, {6, 7, 8})
        self.assertEqual({int(c) for c in F if kb.autonomy_of(c) is Autonomy.HIGH_RISK_APPROVAL}, {9, 10})

    def test_the_class_record_no_longer_carries_its_own_autonomy(self):
        self.assertFalse(hasattr(kb.FAILURE_CLASSES[F.TIMEOUT], "autonomy"))

    def test_one_high_risk_action_makes_the_whole_class_need_approval(self):
        for actions, expected in (((kb.ECHO_TEST, kb.FLAG_CONFIGURATION), Autonomy.HIGH_RISK_APPROVAL),
                                  ((kb.ESCALATE, kb.RETRY), Autonomy.AUTONOMOUS)):      # escalate plus a low-risk action is not escalate-only
            table = {**kb.FAILURE_CLASSES, F.TIMEOUT: kb.FailureClassInfo(F.TIMEOUT, "x", actions)}
            with mock.patch.object(kb, "FAILURE_CLASSES", table):
                self.assertIs(kb.autonomy_of(F.TIMEOUT), expected)

    def test_the_knowledge_tables_cannot_be_edited_at_runtime(self):
        """A safety table that any module can rewrite is not a safety table."""
        for table, key in ((kb.ACTION_RISK, "RETRY"), (kb.FAILURE_CLASSES, F.TIMEOUT), (kb.RESPONSE_CODES, "00"),
                           (kb.EXPECTED_FLOWS, "0200"), (kb.MANDATORY_FIELDS, "0200"), (FIELD_SPECS, 2)):
            with self.assertRaises(TypeError, msg=repr(key)):
                table[key] = None
            with self.assertRaises(TypeError, msg=repr(key)):
                del table[key]
        self.assertIsInstance(kb.ACTION_RISK["PROPOSE_REVERSAL_FIX"], Risk)
        self.assertIs(kb.ACTION_RISK["PROPOSE_REVERSAL_FIX"], Risk.HIGH)


class ActionObject(unittest.TestCase):
    def test_risk_comes_from_the_table(self):
        self.assertIs(Action("RESEND").risk, Risk.LOW)
        self.assertIs(Action("FLAG_CONFIGURATION").risk, Risk.HIGH)

    def test_unknown_names_and_bad_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            Action("DELETE_EVERYTHING")
        for bad in (1, 129, True, "14", 14.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Action("REPAIR_FIELD", bad)
        self.assertEqual(Action("REPAIR_FIELD", 2).field, 2)
        self.assertEqual(Action("ADD_FIELD", 128).field, 128)

    def test_a_field_action_needs_a_field_and_no_other_action_may_have_one(self):
        for name in ("REPAIR_FIELD", "ADD_FIELD"):
            with self.assertRaisesRegex(ValueError, "needs the field"):
                Action(name)
        for name in LOW + HIGH + ("ESCALATE",):
            if name in kb.ACTIONS_NEEDING_FIELD:
                continue
            with self.assertRaisesRegex(ValueError, "does not take a field", msg=name):
                Action(name, 14)
            Action(name)
        self.assertEqual(kb.ACTIONS_NEEDING_FIELD, {"REPAIR_FIELD", "ADD_FIELD"})

    def test_plans_follow_the_knowledge_base(self):
        self.assertEqual(plan_for(F.ISSUER_UNAVAILABLE), ("ECHO_TEST", "RETRY", "ESCALATE"))
        for c in F:
            self.assertEqual(plan_for(c), kb.FAILURE_CLASSES[c].actions)


class Repairs(unittest.TestCase):
    """repair_value and default_value know the FORMAT of a field and nothing else."""

    def test_numbers_keep_ascii_digits_only(self):
        self.assertEqual(repair_value(4, "12a3-4 5"), "000000012345")
        self.assertEqual(repair_value(4, "\u0663\u0663\u00b2"), "0" * 12)          # Arabic-Indic and superscript digits are not digits here

    def test_hex_fields_keep_hex_digits_of_either_case(self):
        self.assertEqual(repair_value(64, "aZ9f-F0G"), "a9fF000000000000")
        self.assertEqual(repair_value(64, "0123456789abcdefABCDEF"), "0123456789abcdef")

    def test_alphanumeric_fields_keep_letters_digits_and_spaces_only(self):
        self.assertEqual(repair_value(37, "AB-12 \u00e9"), "AB12 0000000")

    def test_printable_fields_keep_the_whole_printable_range_and_nothing_else(self):
        self.assertEqual(repair_value(41, " ~~~~~~ "), " ~~~~~~ ")
        self.assertEqual(repair_value(41, "T\x1fE\x7fST\u00e9 1"), "TEST 100")

    def test_short_values_pad_left_for_fixed_numbers_and_right_for_everything_else(self):
        self.assertEqual(repair_value(4, "12"), "000000000012")                       # an amount keeps its value
        self.assertEqual(repair_value(2, "411111123456"), "4111111234560")            # a PAN keeps its BIN
        self.assertEqual(repair_value(37, "AB"), "AB0000000000")
        self.assertEqual(repair_value(35, "ab"), "ab" + "0" * 11)

    def test_long_values_are_cut_and_good_values_are_left_alone(self):
        self.assertEqual(repair_value(3, "0000001"), "000000")
        self.assertEqual(repair_value(2, "4" * 25), "4" * 19)
        self.assertEqual(repair_value(2, "4111110000000000"), "4111110000000000")

    def test_an_expiry_month_is_clamped_into_one_to_twelve(self):
        for before, after in (("2613", "2612"), ("2699", "2612"), ("2600", "2601"), ("2601", "2601"), ("2612", "2612"), ("2605", "2605")):
            self.assertEqual(repair_value(14, before), after, before)

    def test_defaults_are_well_formed_for_every_field(self):
        for n, spec in FIELD_SPECS.items():
            v = default_value(n)
            self.assertTrue(spec.min_length <= len(v) <= spec.length, n)
            self.assertEqual(repair_value(n, v), v, n)                                # a default already fits its specification
        self.assertEqual(default_value(32), "000000")                                 # a variable field gets its minimum length
        self.assertEqual(default_value(14), "0001")
        self.assertEqual(default_value(64), "0" * 16)
        self.assertEqual(default_value(53), "0" * 16)

    def test_the_default_pan_is_a_known_test_bin_and_routable_in_both_worlds(self):
        pan = default_value(2)
        self.assertEqual(len(pan), 13)
        self.assertIn(pan[:6], kb.KNOWN_BIN_PREFIXES)
        for world in (DEV_WORLD, TEST_WORLD):
            self.assertIn(pan[:6], world.routed_bin_prefixes)


class ValueObjects(unittest.TestCase):
    def test_actions_and_decisions_are_frozen(self):
        a = Action("RETRY")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.name = "ESCALATE"
        d = ApprovalGate().authorize(a)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            d.verdict = Verdict.DENIED
        hash(a)


class Gate(unittest.TestCase):
    def test_low_risk_and_inform_actions_need_no_approver(self):
        gate = ApprovalGate()
        for name in LOW + ("ESCALATE",):
            d = gate.authorize(Action(name, 14 if name in kb.ACTIONS_NEEDING_FIELD else None))
            self.assertEqual(d.verdict, Verdict.ALLOWED, name)
            self.assertTrue(d.permitted)

    def test_a_high_risk_action_is_blocked_without_an_approver_in_every_class_that_contains_it(self):
        found = 0
        for c in F:
            for name in plan_for(c):
                if kb.ACTION_RISK[name] is Risk.HIGH:
                    found += 1
                    a = Action(name)
                    d = ApprovalGate().authorize(a)
                    self.assertEqual(d.verdict, Verdict.DENIED, (c, a))
                    self.assertFalse(d.permitted)
                    self.assertEqual(d.reason, "high risk and no approver")      # refused for the right reason, not by a crash
        self.assertEqual(found, 2)

    def test_the_approver_decides_and_is_asked_only_for_high_risk(self):
        asked = []

        def yes(action):
            asked.append(action.name)
            return True
        gate = ApprovalGate(yes)
        self.assertEqual(gate.authorize(Action("RETRY")).verdict, Verdict.ALLOWED)
        self.assertEqual(gate.authorize(Action("PROPOSE_REVERSAL_FIX")).verdict, Verdict.APPROVED)
        self.assertEqual(asked, ["PROPOSE_REVERSAL_FIX"])
        self.assertEqual(ApprovalGate(lambda a: False).authorize(Action("FLAG_CONFIGURATION")).verdict, Verdict.DENIED)

    def test_only_an_exact_true_approves(self):
        for answer in (None, 1, "yes", "True", [True], 0, ""):
            d = ApprovalGate(lambda a, x=answer: x).authorize(Action("FLAG_CONFIGURATION"))
            self.assertEqual(d.verdict, Verdict.DENIED, repr(answer))

    def test_an_approver_that_crashes_has_not_approved(self):
        def boom(action):
            raise RuntimeError("no network")
        d = ApprovalGate(boom).authorize(Action("PROPOSE_REVERSAL_FIX"))
        self.assertEqual(d.verdict, Verdict.DENIED)
        self.assertIn("RuntimeError", d.reason)

    def test_approval_is_per_decision_not_remembered(self):
        answers = iter([True, False])
        gate = ApprovalGate(lambda a: next(answers))
        self.assertTrue(gate.authorize(Action("FLAG_CONFIGURATION")).permitted)
        self.assertFalse(gate.authorize(Action("FLAG_CONFIGURATION")).permitted)

    def test_every_decision_is_logged_in_order_and_the_log_cannot_be_edited(self):
        gate = ApprovalGate()
        a, b = Action("ECHO_TEST"), Action("FLAG_CONFIGURATION")
        gate.authorize(a)
        gate.authorize(b)
        self.assertEqual([d.action for d in gate.log], [a, b])
        self.assertEqual([d.verdict for d in gate.log], [Verdict.ALLOWED, Verdict.DENIED])
        self.assertIsInstance(gate.log, tuple)
        self.assertIsInstance(gate.log[0], Decision)

    def test_only_actions_are_authorised(self):
        for bad in ("RESEND", None, 3):
            with self.assertRaises(TypeError):
                ApprovalGate().authorize(bad)


if __name__ == "__main__":
    unittest.main()
