import unittest
from iso8583_agent import knowledgebase as kb
from iso8583_agent.facts import Ctx, Derived
import json, pathlib
from iso8583_agent.signatures import SIGNATURES, Signature, build_signatures, code_weight
from iso8583_agent.facts import Pattern
from iso8583_agent.simulator_world import DEV_WORLD
from iso8583_agent.taxonomy import FailureClass
from iso8583_agent.validator import FindingKind
from tests.fixtures import REQ_0200, RESP_0210, trace, with_
from iso8583_agent.rules import run_rules_on_trace

VALID_NAMES = {k.value for k in FindingKind} | {d.value for d in Derived} | {c.value for c in Ctx}


class SignatureTable(unittest.TestCase):
    def test_ids_are_unique(self):
        ids = [s.id for s in SIGNATURES]
        self.assertEqual(len(ids), len(set(ids)))

    def test_weights_are_strictly_between_0_and_1(self):
        for s in SIGNATURES:
            self.assertTrue(0 < s.weight < 1, s.id)

    def test_every_pattern_names_a_real_finding_derived_or_context_fact(self):
        for s in SIGNATURES:
            for p in s.requires + s.forbids:
                self.assertIn(p.name, VALID_NAMES, f"{s.id}: {p.name}")
            self.assertTrue(s.requires, f"{s.id} has no requirements and would always fire")

    def test_every_failure_class_has_a_signature(self):
        self.assertEqual({s.cls for s in SIGNATURES}, set(FailureClass))

    def test_every_known_response_code_with_classes_has_one_signature_per_class(self):
        for code, info in kb.RESPONSE_CODES.items():
            got = sorted(int(s.cls) for s in SIGNATURES if s.id.startswith(f"CODE.{code}."))
            self.assertEqual(got, sorted(int(c) for c in info.classes), code)

    def test_code_weight_falls_with_ambiguity(self):
        self.assertGreater(code_weight(1), code_weight(2))
        self.assertGreater(code_weight(2), code_weight(3))
        self.assertEqual(code_weight(3), code_weight(5))

    def test_every_class_has_a_signature_that_needs_no_response_code(self):
        """Classes must be diagnosable from the request side alone where the fault is in the request."""
        no_code = {s.cls for s in SIGNATURES if not s.id.startswith("CODE.")}
        for c in (FailureClass.MALFORMED_FIELD, FailureClass.MISSING_MANDATORY_FIELD, FailureClass.SECURITY_MAC_FAILURE,
                  FailureClass.TIMEOUT, FailureClass.EXPIRED_OR_RESTRICTED_CARD, FailureClass.REVERSAL_PROBLEM,
                  FailureClass.ROUTING_FAILURE):
            self.assertIn(c, no_code, c.name)

    def test_the_agent_can_explain_every_dev_world_response_code(self):
        """Rules are designed on DEV: for each code the DEV switch emits for a class, that class is a hypothesis."""
        for cls, codes in DEV_WORLD.fault_response_codes.items():
            for code in codes:
                r = run_rules_on_trace(trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: code})))
                self.assertIn(cls, [h.cls for h in r.hypotheses], (cls.name, code))


GOLDEN = pathlib.Path(__file__).resolve().parent / "golden" / "signatures.json"


class GoldenSnapshot(unittest.TestCase):
    """Every id, class, weight and pattern is pinned. A deliberate change means running tests/update_golden.py
    and reviewing the diff; an accidental change fails here (automatic mutation showed half the weights were unpinned)."""

    def test_table_equals_the_golden_snapshot(self):
        import sys
        sys.path.insert(0, str(GOLDEN.parent.parent))
        from tests.update_golden import serialise
        self.assertEqual(serialise(SIGNATURES), json.loads(GOLDEN.read_text()),
                         "signature table changed: if intended, run `python tests/update_golden.py` and review the diff")

    def test_golden_file_has_one_row_per_signature(self):
        self.assertEqual(len(json.loads(GOLDEN.read_text())), len(SIGNATURES))

    def test_response_code_rows_use_code_weight(self):
        by_id = {s.id: s for s in SIGNATURES}
        for code, info in kb.RESPONSE_CODES.items():
            for cls in info.classes:
                self.assertEqual(by_id[f"CODE.{code}.{cls.name}"].weight, code_weight(len(info.classes)))

    def test_code_weight_values(self):
        self.assertEqual((code_weight(1), code_weight(2), code_weight(3), code_weight(9)), (0.85, 0.50, 0.35, 0.35))


class BuildSignatures(unittest.TestCase):
    def test_default_build_equals_the_module_table(self):
        self.assertEqual(build_signatures(), SIGNATURES)

    def test_table_follows_a_changed_belief_without_mutating_the_kb(self):
        before = dict(kb.RESPONSE_CODES)
        changed = {**kb.RESPONSE_CODES, "55": kb.ResponseCodeInfo("55", "Incorrect PIN", (FailureClass.INSUFFICIENT_FUNDS,))}
        table = build_signatures(changed)
        t = trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "55"}))
        from iso8583_agent.validator import validate
        from iso8583_agent.rules import run_rules
        r = run_rules(validate(t), signatures=table)
        self.assertEqual(r.top.cls, FailureClass.INSUFFICIENT_FUNDS)
        self.assertEqual(run_rules_on_trace(t).top.cls, FailureClass.INVALID_PIN)        # default table unchanged
        self.assertEqual(kb.RESPONSE_CODES, before)

    def test_a_new_code_belief_becomes_a_new_row(self):
        extra = {**kb.RESPONSE_CODES, "A0": kb.ResponseCodeInfo("A0", "MAC failure", (FailureClass.SECURITY_MAC_FAILURE,))}
        self.assertIn("CODE.A0.SECURITY_MAC_FAILURE", {s.id for s in build_signatures(extra)})
        self.assertNotIn("CODE.A0.SECURITY_MAC_FAILURE", {s.id for s in SIGNATURES})

    def test_weight_overrides(self):
        table = build_signatures(weights={"S4.silent_timeout": 0.5})
        self.assertEqual({s.id: s.weight for s in table}["S4.silent_timeout"], 0.5)
        self.assertEqual({s.id: s.weight for s in SIGNATURES}["S4.silent_timeout"], 0.75)
        self.assertEqual(len(table), len(SIGNATURES))

    def test_duplicate_row_ids_are_rejected(self):
        from unittest import mock
        from iso8583_agent import signatures as sg
        rows = sg._explicit_rows()
        with mock.patch.object(sg, "_explicit_rows", lambda: rows + [rows[0]]):
            with self.assertRaises(ValueError):
                build_signatures()

    def test_bad_overrides_are_rejected(self):
        with self.assertRaises(ValueError):
            build_signatures(weights={"NO.SUCH.ROW": 0.5})
        for w in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError, msg=str(w)):
                build_signatures(weights={"S4.silent_timeout": w})


class SignatureSemantics(unittest.TestCase):
    def test_probe_rows_match_probe_facts_explicitly_and_everything_else_defaults_to_original(self):
        for s in SIGNATURES:
            for p in s.requires + s.forbids:
                if p.name in ("ECHO_OK", "ECHO_FAILED"):
                    self.assertEqual(p.source, "probe", s.id)
                else:
                    self.assertEqual(p.source, "original", f"{s.id}: {p.name}")

    def test_signature_is_a_frozen_value(self):
        self.assertEqual(Signature("a", FailureClass.TIMEOUT, .5, (Pattern("X"),)),
                         Signature("a", FailureClass.TIMEOUT, .5, (Pattern("X"),)))


if __name__ == "__main__":
    unittest.main()
