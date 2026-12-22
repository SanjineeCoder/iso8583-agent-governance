import unittest
from iso8583_agent.parser import parse, build, encode_bitmap, decode_bitmap, ErrorCode as E
from tests.fixtures import REQ_0200 as GOOD_0200, with_


class KnownAnswerTests(unittest.TestCase):
    """Expected values written out by hand, independent of build()/encode_bitmap()."""

    def test_bitmap_primary(self):
        # bits 2,3,4,7 -> 0b01110010 = 0x72 ; bit 11 -> byte 2, 0b00100000 = 0x20
        self.assertEqual(encode_bitmap([2, 3, 4, 7, 11]), "7220000000000000")

    def test_bitmap_secondary(self):
        # byte0: bit1 (secondary flag) + bit2 -> 0xC0 ; secondary bit 70 = 6th bit of its byte 0 -> 0x04
        self.assertEqual(encode_bitmap([2, 70]), "C0000000000000000400000000000000")

    def test_literal_0210(self):
        raw = "0210" "2020000002000000" "000000" "000123" "00"   # fields 3, 11, 39
        m = parse(raw)
        self.assertTrue(m.ok)
        self.assertEqual(m.fields, {3: "000000", 11: "000123", 39: "00"})
        self.assertEqual(build("0210", {3: "000000", 11: "000123", 39: "00"}), raw)

    def test_literal_llvar(self):
        raw = "0200" "6000000000000000" "16" "4111111111111111" "000000"   # fields 2 (LLVAR), 3
        m = parse(raw)
        self.assertTrue(m.ok)
        self.assertEqual(m.get(2), "4111111111111111")
        self.assertEqual(build("0200", {2: "4111111111111111", 3: "000000"}), raw)


class ParserTests(unittest.TestCase):
    def test_bitmap_roundtrip(self):
        nums = [2, 3, 4, 7, 11]
        self.assertEqual(decode_bitmap(encode_bitmap(nums)), nums)

    def test_secondary_bitmap_decode(self):
        self.assertEqual(decode_bitmap(encode_bitmap([2, 70])), [1, 2, 70])

    def test_roundtrip_primary(self):
        m = parse(build("0200", GOOD_0200))
        self.assertTrue(m.ok)
        self.assertTrue(m.bitmap_ok)
        self.assertEqual(m.fields, GOOD_0200)
        self.assertEqual(m.trusted_fields, GOOD_0200)
        self.assertIsNone(m.suspect_from)

    def test_roundtrip_secondary(self):
        f = with_(GOOD_0200, {70: "001", 128: "0123456789ABCDEF"})
        m = parse(build("0200", f))
        self.assertTrue(m.ok)
        self.assertEqual(m.get(70), "001")
        self.assertEqual(m.get(128), "0123456789ABCDEF")

    def test_newly_added_fields_roundtrip(self):
        f = {3: "000000", 35: "4111111111111111=2512", 43: "A" * 40, 48: "x" * 150, 55: "9F2608" + "AB" * 8}
        m = parse(build("0200", f))
        self.assertTrue(m.ok)
        self.assertEqual(m.fields, f)

    def test_bad_charset_is_not_shift_evidence(self):
        m = parse(build("0200", with_(GOOD_0200, {4: "00000001000X"}), strict=False))
        self.assertIn(E.BAD_CHARSET, m.error_codes)
        self.assertIsNone(m.suspect_from)          # position unaffected, values still trusted
        self.assertEqual(m.get(11), "000123")

    def test_truncated_message(self):
        m = parse(build("0200", GOOD_0200)[:-5])
        self.assertFalse(m.ok)
        self.assertIn(E.TRUNCATED, m.error_codes)
        self.assertEqual(m.trusted_fields, {})

    def test_garbage_ascii_does_not_raise(self):
        for raw in ["", "abc", "0200", "0200ZZZZ", "0200" + "F" * 16, "0200" + "F" * 32]:
            parse(raw)


class BitmapOkTests(unittest.TestCase):
    def test_good_bitmap(self):
        m = parse(build("0210", {39: "00"}))
        self.assertTrue(m.bitmap_ok)
        self.assertEqual(m.bits, [39])

    def test_bad_mti_means_no_bitmap_ok(self):
        self.assertFalse(parse("garbage").bitmap_ok)

    def test_unreadable_primary_bitmap(self):
        m = parse("0200ZZZZZZZZZZZZZZZZ")
        self.assertEqual(m.mti, "0200")            # MTI is known...
        self.assertFalse(m.bitmap_ok)              # ...but presence of fields is not
        self.assertEqual(m.bits, [])
        self.assertEqual(m.error_codes, [E.BAD_BITMAP])

    def test_secondary_flagged_but_unreadable(self):
        m = parse("0200" "8000000000000000" "ZZ")
        self.assertFalse(m.bitmap_ok)
        self.assertEqual(m.bits, [])

    def test_short_bitmap(self):
        self.assertFalse(parse("0200" + "F" * 8).bitmap_ok)


class EdgeCases(unittest.TestCase):
    def test_truncated_secondary_bitmap_that_is_valid_hex(self):
        m = parse("0200" "8000000000000000" "0000")          # 4 of the 16 secondary chars, all valid hex
        self.assertEqual(m.error_codes, [E.BAD_BITMAP])
        self.assertFalse(m.bitmap_ok)

    def test_mti_only_message_is_a_bitmap_problem_not_an_mti_problem(self):
        m = parse("0200")
        self.assertEqual(m.mti, "0200")
        self.assertEqual(m.error_codes, [E.BAD_BITMAP])
        self.assertEqual(parse("020").error_codes, [E.BAD_MTI])
        self.assertIsNone(parse("020").mti)

    def test_ok_requires_no_errors_even_when_every_field_decoded(self):
        m = parse(build("0200", {4: "00000001000X"}, strict=False))
        self.assertTrue(m.complete)
        self.assertTrue(m.errors)
        self.assertFalse(m.ok)

    def test_parse_rejects_non_strings_with_a_clear_typeerror(self):
        for bad in (None, b"0200", 200, ["0200"]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                parse(bad)

    def test_repr_never_shows_values(self):
        m = parse(build("0200", GOOD_0200))
        r = repr(m)
        for secret in ("4111111111111111", "A1B2C3D4E5F60718", "0123456789ABCDEF", "TERM0001", "000000010000"):
            self.assertNotIn(secret, r)
        self.assertIn("mti='0200'", r)
        self.assertIn("<redacted>", r)

    def test_repr_of_a_trace_is_redacted_too(self):
        from iso8583_agent.trace import Trace
        t = Trace.from_raw(build("0200", GOOD_0200), build("0210", {3: "000000", 11: "000123", 37: "123456789012", 39: "00"}))
        for secret in ("4111111111111111", "A1B2C3D4E5F60718", "123456789012"):
            self.assertNotIn(secret, repr(t))

    def test_error_messages_never_quote_raw_message_bytes(self):
        raw = build("0200", {2: "4111111111111111", 3: "000000"}, strict=False, prefix_override={2: "9Z"})
        m = parse(raw)
        self.assertEqual(m.error_codes[0], E.BAD_LENGTH_PREFIX)
        self.assertNotIn("9Z", m.errors[0].message)
        self.assertNotIn("4111", " ".join(e.message for e in m.errors))


class LengthBoundsTests(unittest.TestCase):
    def test_below_min_is_locatable_not_shift_evidence(self):
        m = parse(build("0200", {2: "4111", 3: "000000"}, strict=False))
        self.assertEqual(m.error_codes, [E.LENGTH_BELOW_MIN])
        self.assertEqual(m.errors[0].field, 2)
        self.assertIsNone(m.suspect_from)
        self.assertEqual(m.get(2), "4111")
        self.assertEqual(m.get(3), "000000")       # later fields still trusted: prefix and data agree

    def test_empty_llvar_is_below_min(self):
        m = parse(build("0200", {2: "", 3: "000000"}, strict=False))
        self.assertEqual(m.error_codes, [E.LENGTH_BELOW_MIN])
        self.assertEqual(m.fields[2], "")

    def test_pan_12_digits_is_below_min_13_is_fine(self):
        self.assertEqual(parse(build("0200", {2: "1" * 12}, strict=False)).error_codes, [E.LENGTH_BELOW_MIN])
        self.assertTrue(parse(build("0200", {2: "1" * 13})).ok)

    def test_above_max_with_consistent_prefix_is_locatable_not_shift_evidence(self):
        m = parse(build("0200", {2: "1" * 20, 3: "000000"}, strict=False))
        self.assertEqual(m.error_codes, [E.LENGTH_EXCEEDS_MAX])
        self.assertFalse(m.misaligned)
        self.assertIsNone(m.suspect_from)
        self.assertEqual(m.get(3), "000000")

    def test_misaligned_property(self):
        self.assertFalse(parse(build("0210", {39: "00"})).misaligned)
        self.assertTrue(parse(build("0210", {39: "00"}) + "X").misaligned)                 # trailing data
        self.assertTrue(parse(build("0210", {39: "00"})[:-1]).misaligned)                  # truncated
        self.assertTrue(parse("0200" "6000000000000000" "XX" "4111111111111111").misaligned)   # bad prefix
        self.assertFalse(parse(build("0200", {3: "00000X"}, strict=False)).misaligned)     # charset alone: aligned
        self.assertFalse(parse("0200ZZZZZZZZZZZZZZZZ").misaligned)                         # bitmap problem is its own thing


class RegressionTests(unittest.TestCase):
    """One test per issue found in earlier reviews."""

    def test_unicode_digit_in_prefix_does_not_raise(self):
        raw = build("0200", {2: "4111111111111111", 3: "000000"})
        m = parse(raw[:20] + "\u00b2\u00b2" + raw[22:])
        self.assertEqual(m.error_codes[0], E.BAD_LENGTH_PREFIX)

    def test_unicode_digit_rejected_everywhere(self):
        self.assertEqual(parse("\u00b2\u00b2\u00b2\u00b2").error_codes, [E.BAD_MTI])
        m = parse(build("0200", {3: "00000\u00b2"}, strict=False))
        self.assertIn(E.BAD_CHARSET, m.error_codes)
        for raw in ["\u0663\u0663\u0663\u0663", "0200" + "\uff10" * 16]:
            parse(raw)

    def test_short_fixed_field_values_are_untrusted(self):
        raw = build("0210", {3: "00000", 11: "000123", 39: "00", 41: "TERM0001"}, strict=False)
        m = parse(raw)
        self.assertFalse(m.ok)
        self.assertIn(E.TRUNCATED, m.error_codes)
        self.assertIsNone(m.get(39))
        self.assertEqual(m.trusted_fields, {})
        self.assertEqual(m.bits, [3, 11, 39, 41])
        self.assertTrue(m.unparsed)

    def test_trailing_data_is_not_complete(self):
        m = parse(build("0210", {39: "00"}) + "JUNK")
        self.assertFalse(m.complete)
        self.assertFalse(m.ok)
        self.assertIn(E.TRAILING_DATA, m.error_codes)
        self.assertIsNone(m.get(39))

    def test_clean_message_is_complete(self):
        self.assertTrue(parse(build("0210", {39: "00"})).complete)

    def test_space_padded_alphanumeric_is_valid(self):
        m = parse(build("0210", {38: "AB12  ", 39: "00"}))
        self.assertTrue(m.ok)
        self.assertEqual(m.get(38), "AB12  ")

    def test_punctuation_in_alphanumeric_still_rejected(self):
        m = parse(build("0210", {38: "AB-12 ", 39: "00"}, strict=False))
        self.assertIn(E.BAD_CHARSET, m.error_codes)

    def test_unknown_field_injection_marks_rest_unparsed(self):
        raw = build("0200", {3: "000000", 99: "XX", 128: "0123456789ABCDEF"}, strict=False)
        m = parse(raw)
        self.assertEqual(m.error_codes, [E.UNKNOWN_FIELD])
        self.assertEqual(m.unparsed, [99, 128])
        self.assertEqual(m.trusted_fields, {3: "000000"})

    def test_error_codes_are_enum_but_compare_to_str(self):
        m = parse("abc")
        self.assertIsInstance(m.error_codes[0], E)
        self.assertEqual(m.error_codes[0], "BAD_MTI")


class BuilderStrictGuarantee(unittest.TestCase):
    def test_strict_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            build("0200", {3: "00000"})

    def test_strict_rejects_bad_charset(self):
        with self.assertRaises(ValueError):
            build("0200", {4: "ABCDEFGHIJKL"})
        with self.assertRaises(ValueError):
            build("0200", {52: "ZZZZZZZZZZZZZZZZ"})
        with self.assertRaises(ValueError):
            build("0210", {38: "AB-12 "})

    def test_strict_rejects_bad_mti(self):
        for mti in ("ABCD", "020", "02000", "\u00b2\u00b2\u00b2\u00b2", ""):
            with self.assertRaises(ValueError):
                build(mti, {3: "000000"})

    def test_nonstrict_allows_bad_mti(self):
        self.assertEqual(parse(build("ABCD", {3: "000000"}, strict=False)).error_codes, [E.BAD_MTI])

    def test_strict_rejects_length_outside_bounds(self):
        for pan in ("1" * 12, "1" * 20, ""):
            with self.assertRaises(ValueError):
                build("0200", {2: pan})

    def test_strict_rejects_unknown_and_out_of_range_fields(self):
        with self.assertRaises(ValueError):
            build("0200", {3: "000000", 99: "XX"})
        for n in (0, 1, 129):
            with self.assertRaises(ValueError):
                build("0200", {n: "X"}, strict=False)

    def test_non_string_values_raise_typeerror(self):
        with self.assertRaises(TypeError):
            build("0200", {3: 0})
        with self.assertRaises(TypeError):
            build(200, {3: "000000"}, strict=False)

    def test_llvar_over_99_needs_override(self):
        with self.assertRaises(ValueError):
            build("0200", {2: "1" * 100}, strict=False)


class PrefixOverrideTests(unittest.TestCase):
    PAN = {2: "4111111111111111", 3: "000000"}

    def test_requires_nonstrict(self):
        with self.assertRaises(ValueError):
            build("0200", self.PAN, prefix_override={2: "25"})

    def test_too_big(self):
        m = parse(build("0200", self.PAN, strict=False, prefix_override={2: "25"}))
        self.assertIn(E.LENGTH_EXCEEDS_MAX, m.error_codes)
        self.assertEqual(m.trusted_fields, {})

    def test_nonnumeric(self):
        m = parse(build("0200", self.PAN, strict=False, prefix_override={2: "XX"}))
        self.assertEqual(m.error_codes[0], E.BAD_LENGTH_PREFIX)

    def test_wrong_but_within_bounds_is_detected_not_silent(self):
        m = parse(build("0200", self.PAN, strict=False, prefix_override={2: "14"}))
        self.assertFalse(m.ok)

    def test_override_for_absent_field_is_an_error_not_a_noop(self):
        with self.assertRaises(ValueError):
            build("0200", {3: "000000"}, strict=False, prefix_override={2: "XX"})

    def test_override_on_fixed_field_rejected(self):
        with self.assertRaises(ValueError):
            build("0200", {3: "000000"}, strict=False, prefix_override={3: "06"})

    def test_override_on_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            build("0200", {3: "000000", 99: "XX"}, strict=False, prefix_override={99: "02"})


if __name__ == "__main__":
    unittest.main()
