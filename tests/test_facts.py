import dataclasses, unittest
from iso8583_agent.facts import NOVELTY_KINDS, Ctx, Derived, Fact, Pattern
from iso8583_agent.trace import Source
from iso8583_agent.validator import Finding, FindingKind as K, Side


class FactBasics(unittest.TestCase):
    def test_of_coerces_enums_to_plain_strings(self):
        f = Fact.of(K.RESPONSE_CODE, Side.RESPONSE, 39, "00", Source.PROBE)
        self.assertEqual((f.name, f.side, f.field, f.value, f.source), ("RESPONSE_CODE", "response", 39, "00", "probe"))
        self.assertIsInstance(f.name, str)
        self.assertNotIsInstance(f.name, K)

    def test_from_finding_keeps_every_field_including_source(self):
        fnd = Finding(K.STAN_MISMATCH, Side.TRACE, None, "000999", "detail text", Source.RETRY)
        self.assertEqual(Fact.from_finding(fnd), Fact("STAN_MISMATCH", "trace", None, "000999", "retry"))

    def test_from_finding_defaults_to_original(self):
        self.assertEqual(Fact.from_finding(Finding(K.NO_RESPONSE, Side.TRACE)).source, "original")

    def test_detail_text_is_not_part_of_identity(self):
        a = Fact.from_finding(Finding(K.NO_RESPONSE, Side.TRACE, detail="one"))
        b = Fact.from_finding(Finding(K.NO_RESPONSE, Side.TRACE, detail="two"))
        self.assertEqual(a, b)
        self.assertEqual(len({a, b}), 1)

    def test_facts_differing_only_by_source_are_different_facts(self):
        self.assertNotEqual(Fact("X", source="original"), Fact("X", source="probe"))
        self.assertEqual(len({Fact("X", source="original"), Fact("X", source="probe"), Fact("X")}), 3)

    def test_facts_are_immutable_and_hashable(self):
        f = Fact("X")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            f.value = "y"
        hash(f)

    def test_positional_construction_order(self):
        f = Fact("N", "request", 4, "v", "probe")
        self.assertEqual((f.name, f.side, f.field, f.value, f.source), ("N", "request", 4, "v", "probe"))


class FactOrderingAndText(unittest.TestCase):
    def test_sort_key_orders_by_name_side_field_value_source(self):
        ordered = [Fact("A"), Fact("A", "request"), Fact("A", "request", 2), Fact("A", "request", 2, "v"),
                   Fact("A", "request", 2, "v", "original"), Fact("A", "request", 2, "v", "probe"),
                   Fact("A", "request", 10), Fact("A", "response"), Fact("B")]
        self.assertEqual(sorted(reversed(ordered), key=lambda f: f.sort_key), ordered)

    def test_a_missing_field_sorts_before_field_zero(self):
        self.assertLess(Fact("A", "request", None).sort_key, Fact("A", "request", 0).sort_key)

    def test_str_shows_side_name_field_value(self):
        self.assertEqual(str(Fact("MISSING_MANDATORY_FIELD", "request", 4)), "request MISSING_MANDATORY_FIELD field=4")
        self.assertEqual(str(Fact("RESPONSE_CODE", "response", 39, "55")), "response RESPONSE_CODE field=39 value=55")
        self.assertEqual(str(Fact("SILENT")), "SILENT")

    def test_str_marks_non_original_sources_only(self):
        self.assertTrue(str(Fact("ECHO_OK", source="probe")).startswith("[probe] "))
        self.assertTrue(str(Fact("RETRY_FAILED", source="retry")).startswith("[retry] "))
        self.assertNotIn("[", str(Fact("SILENT", source="original")))

    def test_str_omits_value_only_when_it_is_none_not_when_empty(self):
        self.assertIn("value=", str(Fact("X", value="")))
        self.assertNotIn("value=", str(Fact("X", value=None)))

    def test_finding_str(self):
        f = Finding(K.RESPONSE_CODE, Side.RESPONSE, 39, "00", "Approved")
        self.assertEqual(str(f), "response RESPONSE_CODE field=39 value=00  (Approved)")
        p = Finding(K.NO_RESPONSE, Side.TRACE, source=Source.PROBE)
        self.assertEqual(str(p), "[probe] trace NO_RESPONSE")
        self.assertEqual(str(Finding(K.NO_RESPONSE, Side.TRACE, field=0)), "trace NO_RESPONSE field=0")   # field 0 is not 'absent'


class PatternMatching(unittest.TestCase):
    def test_none_means_any_and_a_value_means_exact(self):
        f = Fact("X", "request", 4, "v", "probe")
        self.assertTrue(Pattern("X").matches(f))
        for kw in ({"side": "request"}, {"field": 4}, {"value": "v"}, {"source": "probe"}):
            self.assertTrue(Pattern("X", **kw).matches(f), kw)
        for kw in ({"side": "response"}, {"field": 5}, {"value": "w"}, {"source": "original"}):
            self.assertFalse(Pattern("X", **kw).matches(f), kw)
        self.assertFalse(Pattern("Y").matches(f))

    def test_field_zero_is_a_real_filter_not_a_wildcard(self):
        self.assertFalse(Pattern("X", field=0).matches(Fact("X", field=4)))
        self.assertTrue(Pattern("X", field=0).matches(Fact("X", field=0)))

    def test_empty_value_is_a_real_filter_not_a_wildcard(self):
        self.assertFalse(Pattern("X", value="").matches(Fact("X", value="v")))

    def test_of_coerces_enums(self):
        p = Pattern.of(Derived.ECHO_OK, None, None, None, Source.PROBE)
        self.assertEqual((p.name, p.source), ("ECHO_OK", "probe"))

    def test_patterns_are_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Pattern("X").name = "Y"


class Vocabulary(unittest.TestCase):
    def test_novelty_kinds(self):
        self.assertEqual(NOVELTY_KINDS, {"KB_GAP", "FLOW_ANOMALY", "CONFLICTING_EVIDENCE"})

    def test_probe_vocabulary_exists(self):
        for n in ("ECHO_OK", "ECHO_FAILED", "RETRY_APPROVED", "RETRY_FAILED", "STILL_WAITING"):
            self.assertIn(n, Derived.__members__)
        self.assertEqual(Ctx.REQUEST_MTI.value, "REQUEST_MTI")


if __name__ == "__main__":
    unittest.main()
