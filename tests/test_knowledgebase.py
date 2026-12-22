import unittest
from iso8583_agent import knowledgebase as kb
from iso8583_agent.knowledgebase import FailureClass, Autonomy
from iso8583_agent.protocol import FIELD_SPECS, FIXED, charset_ok


class ProtocolTests(unittest.TestCase):
    def test_length_bounds_are_sane(self):
        for n, s in FIELD_SPECS.items():
            self.assertEqual(n, s.number)
            self.assertTrue(1 <= s.min_length <= s.length, n)
            if s.ftype == FIXED:
                self.assertEqual(s.min_length, s.length, n)
            else:
                self.assertGreaterEqual(s.min_length, 1, f"variable field {n} must not allow empty values")

    def test_pan_and_acquirer_minimums(self):
        self.assertEqual((FIELD_SPECS[2].min_length, FIELD_SPECS[2].length), (13, 19))
        self.assertEqual((FIELD_SPECS[32].min_length, FIELD_SPECS[32].length), (6, 11))

    def test_charsets(self):
        self.assertTrue(charset_ok("", "n"))                 # emptiness is min_length's job
        self.assertFalse(charset_ok("\u00b2", "n"))
        self.assertTrue(charset_ok("AB 12", "an"))
        for look_alike in ("\u00e9", "\u00b2", "\u0663", "\uff21"):   # accented, superscript, Arabic-Indic, fullwidth
            for cs in ("n", "an", "x", "ans"):
                self.assertFalse(charset_ok(look_alike, cs), (look_alike, cs))
        self.assertFalse(charset_ok("AB-12", "an"))
        self.assertTrue(charset_ok("aF09", "x"))
        self.assertFalse(charset_ok("\u00e9", "ans"))
        with self.assertRaises(ValueError):
            charset_ok("x", "zz")


class ProtocolBoundaries(unittest.TestCase):
    def test_printable_ascii_boundaries(self):
        for ok in (" ", "~", "A", "0"):
            self.assertTrue(charset_ok(ok, "ans"), repr(ok))
        for bad in ("\x1f", "\x7f", "\x80", "\u00e9"):
            self.assertFalse(charset_ok(bad, "ans"), repr(bad))

    def test_variable_fields_without_an_explicit_minimum_default_to_1(self):
        for n in (48, 54, 55, 60, 63, 102):
            self.assertEqual(FIELD_SPECS[n].min_length, 1, n)

    def test_field_numbers_are_unique_and_match_keys(self):
        self.assertEqual(len(FIELD_SPECS), 32)
        self.assertEqual(sorted(FIELD_SPECS), [s.number for s in sorted(FIELD_SPECS.values(), key=lambda s: s.number)])


class Immutability(unittest.TestCase):
    """Shared knowledge objects must not be mutable by accident (steps 4 and 5 pass them around)."""

    def test_value_classes_are_frozen(self):
        import dataclasses
        from iso8583_agent.facts import Fact, Pattern
        from iso8583_agent.rules import Derivation, DeriveRule, Hypothesis, Support
        from iso8583_agent.signatures import Signature
        from iso8583_agent.simulator_world import DEV_WORLD
        from iso8583_agent.validator import Finding, FindingKind, Side
        samples = [
            FIELD_SPECS[3], next(iter(kb.RESPONSE_CODES.values())), next(iter(kb.FAILURE_CLASSES.values())),
            Fact("A"), Pattern("A"), Finding(FindingKind.NO_RESPONSE, Side.TRACE), DEV_WORLD,
            Signature("x", FailureClass.TIMEOUT, .5, ()), Support("x", FailureClass.TIMEOUT, .5, ()),
            Hypothesis(FailureClass.TIMEOUT, .5, ()), Derivation("r", ()), DeriveRule("r", "", lambda f: []),
        ]
        for obj in samples:
            first = dataclasses.fields(obj)[0].name
            with self.assertRaises(dataclasses.FrozenInstanceError, msg=type(obj).__name__):
                setattr(obj, first, "changed")

    def test_value_classes_are_hashable(self):
        from iso8583_agent.facts import Fact, Pattern
        from iso8583_agent.validator import Finding, FindingKind, Side
        hash(Fact("A")); hash(Pattern("A")); hash(Finding(FindingKind.NO_RESPONSE, Side.TRACE)); hash(FIELD_SPECS[3])


class KnowledgeBaseTests(unittest.TestCase):
    def test_ten_failure_classes_numbered_1_to_10(self):
        self.assertEqual(sorted(int(c) for c in kb.FAILURE_CLASSES), list(range(1, 11)))
        self.assertEqual(set(kb.FAILURE_CLASSES), set(FailureClass))

    def test_autonomy_matches_proposal_table(self):
        def of(a):
            return {int(c) for c, i in kb.FAILURE_CLASSES.items() if kb.autonomy_of(c) == a}
        self.assertEqual(of(Autonomy.AUTONOMOUS), {1, 2, 3, 4, 5})
        self.assertEqual(of(Autonomy.ESCALATE_ONLY), {6, 7, 8})
        self.assertEqual(of(Autonomy.HIGH_RISK_APPROVAL), {9, 10})

    def test_escalate_only_classes_have_no_corrective_action(self):
        for c in (FailureClass.INSUFFICIENT_FUNDS, FailureClass.INVALID_PIN, FailureClass.EXPIRED_OR_RESTRICTED_CARD):
            self.assertEqual(kb.FAILURE_CLASSES[c].actions, (kb.ESCALATE,))

    def test_flows(self):
        self.assertEqual(kb.expected_response_mti("0200"), "0210")
        self.assertEqual(kb.expected_response_mti("0400"), "0410")
        self.assertEqual(kb.expected_response_mti("0800"), "0810")
        self.assertIsNone(kb.expected_response_mti("0300"))
        self.assertTrue(kb.is_request("0200"))
        self.assertFalse(kb.is_request("0210"))

    def test_every_supported_mti_has_mandatory_fields(self):
        self.assertEqual(set(kb.MANDATORY_FIELDS), set(kb.SUPPORTED_MTIS))
        self.assertEqual(kb.mandatory_fields("9999"), frozenset())

    def test_all_referenced_fields_exist_in_field_specs(self):
        referenced = set(kb.MAC_FIELDS)
        for fields in kb.MANDATORY_FIELDS.values():
            referenced |= fields
        for a, b in kb.FIELD_DEPENDENCIES:
            referenced |= {a, b}
        self.assertLessEqual(referenced, set(FIELD_SPECS))

    def test_responses_carry_a_response_code_requests_do_not(self):
        for mti in kb.RESPONSE_MTIS:
            self.assertIn(39, kb.MANDATORY_FIELDS[mti])
        for mti in kb.REQUEST_MTIS:
            self.assertNotIn(39, kb.MANDATORY_FIELDS[mti])

    def test_response_code_table(self):
        for code, info in kb.RESPONSE_CODES.items():
            self.assertEqual(code, info.code)
            self.assertEqual(len(code), 2)
            for c in info.classes:
                self.assertIn(c, kb.FAILURE_CLASSES)
        self.assertEqual(kb.RESPONSE_CODES["55"].classes, (FailureClass.INVALID_PIN,))
        self.assertEqual(kb.RESPONSE_CODES["00"].classes, ())
        self.assertGreater(len(kb.RESPONSE_CODES["05"].classes), 1)
        self.assertGreater(len(kb.RESPONSE_CODES["30"].classes), 1)

    def test_every_failure_class_has_a_response_code_pointing_at_it(self):
        covered = {c for i in kb.RESPONSE_CODES.values() for c in i.classes}
        for c in FailureClass:
            self.assertIn(c, covered, f"{c.name} has no response code pointing at it")

    def test_field90_layout_adds_up_to_42(self):
        self.assertEqual(FIELD_SPECS[90].length, 42)
        self.assertEqual(kb.FIELD90_ORIGINAL_MTI, slice(0, 4))
        self.assertEqual(kb.FIELD90_ORIGINAL_ACQUIRER.stop - kb.FIELD90_ORIGINAL_ACQUIRER.start, 11)

    def test_bin_table(self):
        self.assertTrue(kb.KNOWN_BIN_PREFIXES)
        for b in kb.KNOWN_BIN_PREFIXES:
            self.assertEqual(len(b), kb.BIN_LENGTH)
            self.assertTrue(b.isascii() and b.isdigit())

    def test_taxonomy_is_shared_not_duplicated(self):
        from iso8583_agent.taxonomy import FailureClass as T
        self.assertIs(FailureClass, T)


if __name__ == "__main__":
    unittest.main()
