import random, string, unittest
from datetime import date
from iso8583_agent.parser import build
from iso8583_agent.trace import Trace
from iso8583_agent.validator import validate, kinds, FindingKind as K, MISALIGNMENT_KINDS, Side
from tests.fixtures import (REQ_0200, RESP_0210, REQ_0400, RESP_0410, REQ_0800, RESP_0810,
                            trace, with_, without)


def find(findings, kind, **attrs):
    return [f for f in findings if f.kind == kind and all(getattr(f, k) == v for k, v in attrs.items())]


def misaligned(findings):
    return [f for f in findings if f.kind in MISALIGNMENT_KINDS]


def on(findings, side):
    return [f for f in findings if f.side == side]


class CleanTraces(unittest.TestCase):
    def test_clean_0200_only_reports_response_code(self):
        f = validate(trace("0200", REQ_0200, "0210", RESP_0210, elapsed=200))
        self.assertEqual(kinds(f), [K.RESPONSE_CODE])
        self.assertEqual(f[0].value, "00")

    def test_clean_0400(self):
        self.assertEqual(kinds(validate(trace("0400", REQ_0400, "0410", RESP_0410))), [K.RESPONSE_CODE])

    def test_clean_echo_needs_no_mac_and_no_pan(self):
        self.assertEqual(kinds(validate(trace("0800", REQ_0800, "0810", RESP_0810))), [K.RESPONSE_CODE])

    def test_deterministic(self):
        t = trace("0200", without(REQ_0200, 4), "0210", RESP_0210)
        self.assertEqual(validate(t), validate(t))

    def test_side_is_an_enum_that_compares_to_str(self):
        f = validate(trace("0200", without(REQ_0200, 4), "0210", RESP_0210))
        self.assertIsInstance(f[0].side, Side)
        self.assertEqual(f[0].side, "request")


class RequestChecks(unittest.TestCase):
    def test_missing_mandatory_field(self):
        f = validate(trace("0200", without(REQ_0200, 4, 49), "0210", RESP_0210))
        self.assertEqual(sorted(x.field for x in find(f, K.MISSING_MANDATORY_FIELD, side="request")), [4, 49])
        self.assertEqual(misaligned(f), [])

    def test_pin_without_security_control(self):
        d = find(validate(trace("0200", without(REQ_0200, 53), "0210", RESP_0210)), K.DEPENDENCY_VIOLATED)
        self.assertEqual((d[0].field, d[0].value), (52, "53"))

    def test_no_dependency_finding_when_pin_absent(self):
        f = validate(trace("0200", without(REQ_0200, 52, 53), "0210", RESP_0210))
        self.assertEqual(find(f, K.DEPENDENCY_VIOLATED), [])

    def test_mac_absent_on_financial_request(self):
        self.assertEqual(len(find(validate(trace("0200", without(REQ_0200, 64), "0210", RESP_0210)), K.MAC_ABSENT)), 1)

    def test_secondary_mac_counts(self):
        req = with_(without(REQ_0200, 64), {128: "0123456789ABCDEF"})
        self.assertEqual(find(validate(trace("0200", req, "0210", RESP_0210)), K.MAC_ABSENT), [])

    def test_charset_violation_is_locatable(self):
        t = trace("0200", with_(REQ_0200, {4: "00000001000X"}), "0210", RESP_0210, req_strict=False)
        f = validate(t)
        self.assertEqual(len(find(f, K.FIELD_CHARSET_VIOLATION, side="request", field=4)), 1)
        self.assertEqual(misaligned(f), [])

    def test_unreadable_length_prefix_is_misalignment_not_a_located_field_error(self):
        f = validate(trace("0200", REQ_0200, "0210", RESP_0210, req_prefix={2: "XX"}))
        m = find(f, K.MESSAGE_LENGTH_INCONSISTENT, side="request")
        self.assertEqual(len(m), 1)
        self.assertIsNone(m[0].field)                       # the cause might be upstream, so no location is claimed
        self.assertEqual(find(f, K.FIELD_LENGTH_VIOLATION), [])
        self.assertEqual(find(f, K.MISSING_MANDATORY_FIELD), [])   # presence still comes from the bitmap

    def test_short_fixed_field_is_truncated_with_no_location(self):
        f = validate(trace("0200", with_(REQ_0200, {3: "00000"}), "0210", RESP_0210, req_strict=False))
        m = find(f, K.MESSAGE_TRUNCATED, side="request")
        self.assertTrue(m)
        self.assertIsNone(m[0].field)
        self.assertEqual(find(f, K.MISSING_MANDATORY_FIELD), [])
        self.assertEqual(find(f, K.MAC_ABSENT), [])

    def test_long_fixed_field_is_trailing_data_a_different_kind(self):
        f = validate(trace("0200", with_(REQ_0200, {49: "5860"}), "0210", RESP_0210, req_strict=False))
        self.assertEqual(len(find(f, K.MESSAGE_TRAILING_DATA, side="request")), 1)
        self.assertEqual(find(f, K.MESSAGE_TRUNCATED), [])

    def test_unknown_field(self):
        f = validate(trace("0200", with_(REQ_0200, {99: "XX"}), "0210", RESP_0210, req_strict=False))
        self.assertEqual(len(find(f, K.UNKNOWN_FIELD, field=99)), 1)

    def test_unreadable_mti(self):
        f = validate(Trace.from_raw("garbage", None))
        self.assertEqual([x.kind for x in on(f, "request")], [K.MTI_UNREADABLE])

    def test_unsupported_mti(self):
        f = validate(Trace.from_raw(build("0300", {11: "000001"}), None))
        self.assertEqual(len(find(f, K.UNSUPPORTED_MTI, value="0300")), 1)
        self.assertEqual(find(f, K.MISSING_MANDATORY_FIELD), [])

    def test_response_mti_used_as_request(self):
        f = validate(Trace.from_raw(build("0210", RESP_0210), None))
        self.assertIn("response MTI", find(f, K.UNSUPPORTED_MTI)[0].detail)


class MislocationRegression(unittest.TestCase):
    """Found by the step 3 scenarios: one short fixed field used to be reported as length/charset
    violations at a LATER field (e.g. 32), which would have sent a repair to the wrong field."""

    def test_short_fixed_field_yields_no_per_field_findings(self):
        f = validate(trace("0200", with_(REQ_0200, {3: "00000"}), elapsed=30000, req_strict=False))
        self.assertEqual(find(f, K.FIELD_LENGTH_VIOLATION), [])
        self.assertEqual(find(f, K.FIELD_CHARSET_VIOLATION), [])
        self.assertEqual(len(find(f, K.MESSAGE_TRUNCATED, side="request")), 1)

    def test_every_shift_origin_in_a_clean_message_gives_no_per_field_findings(self):
        """Corrupt each fixed field in turn by one char (shorter and longer): never a per-field finding."""
        from iso8583_agent.protocol import FIELD_SPECS, FIXED
        for n, v in REQ_0200.items():
            if FIELD_SPECS[n].ftype != FIXED:
                continue
            for bad in (v[:-1], v + "0"):
                f = validate(trace("0200", with_(REQ_0200, {n: bad}), req_strict=False))
                req = on(f, "request")
                self.assertFalse([x for x in req if x.kind in (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION)], (n, bad))
                self.assertTrue([x for x in req if x.kind in MISALIGNMENT_KINDS], (n, bad))

    def test_overlong_value_with_consistent_prefix_is_a_locatable_length_violation(self):
        f = validate(trace("0200", with_(REQ_0200, {2: "1" * 20}), "0210", RESP_0210, req_strict=False))
        v = find(f, K.FIELD_LENGTH_VIOLATION, side="request")
        self.assertEqual([x.field for x in v], [2])
        self.assertEqual(misaligned(f), [])

    def test_genuine_charset_fault_in_an_aligned_message_stays_locatable(self):
        f = validate(trace("0200", with_(REQ_0200, {4: "00000001000X"}), req_strict=False))
        self.assertEqual([x.field for x in find(f, K.FIELD_CHARSET_VIOLATION)], [4])

    def test_missing_field_is_still_reported_in_a_misaligned_message(self):
        f = validate(trace("0200", with_(without(REQ_0200, 4), {3: "00000"}), req_strict=False))
        self.assertEqual([x.field for x in find(f, K.MISSING_MANDATORY_FIELD)], [4])     # bitmap-based: reliable
        self.assertTrue(misaligned(f))


class UnreadableBitmap(unittest.TestCase):
    """Presence of fields is unknowable without a bitmap, so no presence finding may be emitted."""

    def test_garbage_primary_bitmap_on_request(self):
        f = validate(Trace.from_raw("0200ZZZZZZZZZZZZZZZZ", None))
        self.assertEqual([x.kind for x in on(f, "request")], [K.BITMAP_UNREADABLE])

    def test_secondary_flagged_but_unreadable(self):
        f = validate(Trace.from_raw("0200" "8000000000000000" "ZZ", None))
        self.assertEqual([x.kind for x in on(f, "request")], [K.BITMAP_UNREADABLE])

    def test_garbage_bitmap_on_response(self):
        f = validate(Trace.from_raw(build("0200", REQ_0200), "0210ZZZZZZZZZZZZZZZZ"))
        self.assertEqual([x.kind for x in on(f, "response")], [K.BITMAP_UNREADABLE])
        self.assertEqual(find(f, K.MISSING_MANDATORY_FIELD), [])

    def test_unsupported_mti_with_garbage_bitmap(self):
        f = validate(Trace.from_raw("0300ZZZZZZZZZZZZZZZZ", None))
        self.assertEqual(sorted(x.kind.value for x in on(f, "request")),
                         sorted([K.UNSUPPORTED_MTI.value, K.BITMAP_UNREADABLE.value]))

    def test_truncated_bitmap(self):
        f = validate(Trace.from_raw("0400" + "F" * 6, None))
        self.assertEqual([x.kind for x in on(f, "request")], [K.BITMAP_UNREADABLE])


class LengthBounds(unittest.TestCase):
    def test_empty_mandatory_llvar_fields_are_flagged_not_treated_as_fine(self):
        t = trace("0200", with_(REQ_0200, {2: "", 32: ""}), "0210", RESP_0210, req_strict=False)
        f = validate(t)
        self.assertEqual(sorted(x.field for x in find(f, K.FIELD_LENGTH_VIOLATION, side="request")), [2, 32])
        self.assertEqual(find(f, K.MISSING_MANDATORY_FIELD), [])

    def test_pan_too_short(self):
        for pan in ("4", "1" * 12):
            f = validate(trace("0200", with_(REQ_0200, {2: pan}), "0210", RESP_0210, req_strict=False))
            self.assertEqual(len(find(f, K.FIELD_LENGTH_VIOLATION, field=2)), 1, pan)

    def test_a_six_digit_pan_is_too_short_but_its_bin_is_fully_known(self):
        f = validate(trace("0200", with_(REQ_0200, {2: "500000"}), "0210", RESP_0210, req_strict=False))
        self.assertEqual(len(find(f, K.FIELD_LENGTH_VIOLATION, field=2)), 1)
        self.assertEqual([(x.field, x.value) for x in find(f, K.UNKNOWN_BIN)], [(2, "500000")])
        f = validate(trace("0200", with_(REQ_0200, {2: "411111"}), "0210", RESP_0210, req_strict=False))
        self.assertEqual(find(f, K.UNKNOWN_BIN), [])

    def test_short_pan_is_not_judged_for_bin(self):
        f = validate(trace("0200", with_(REQ_0200, {2: "4"}), "0210", RESP_0210, req_strict=False))
        self.assertEqual(find(f, K.UNKNOWN_BIN), [])


class CardChecks(unittest.TestCase):
    TODAY = date(2026, 11, 25)

    def test_unknown_bin_reports_bin_only_never_the_pan(self):
        pan = "5000001111111111"
        f = validate(trace("0200", with_(REQ_0200, {2: pan}), "0210", RESP_0210))
        b = find(f, K.UNKNOWN_BIN)
        self.assertEqual((b[0].field, b[0].value), (2, "500000"))
        self.assertNotIn(pan, str(b[0]))
        self.assertNotIn(pan[6:], str(b[0]))

    def test_known_bins_are_quiet(self):
        for pan in ("4111111111111111", "4222221234567890", "5333331234567890"):
            f = validate(trace("0200", with_(REQ_0200, {2: pan}), "0210", RESP_0210))
            self.assertEqual(find(f, K.UNKNOWN_BIN), [], pan)

    def test_unknown_bin_on_reversal_too(self):
        f = validate(trace("0400", with_(REQ_0400, {2: "5000001111111111"}), "0410", RESP_0410))
        self.assertEqual(len(find(f, K.UNKNOWN_BIN)), 1)

    def test_untrusted_pan_is_not_judged(self):
        t = trace("0200", with_(REQ_0200, {3: "0000000"}), "0210", RESP_0210, req_strict=False)
        self.assertIn(2, t.request.fields)
        self.assertIsNone(t.request.get(2))
        self.assertEqual(find(validate(t), K.UNKNOWN_BIN), [])

    def test_expiry_cases(self):
        cases = {"2501": K.CARD_EXPIRED, "2610": K.CARD_EXPIRED, "2611": None, "2612": None, "2701": None,
                 "2613": K.EXPIRY_INVALID, "2600": K.EXPIRY_INVALID}
        for exp, expected in cases.items():
            f = validate(trace("0200", with_(REQ_0200, {14: exp}), "0210", RESP_0210), today=self.TODAY)
            got = [x.kind for x in f if x.kind in (K.CARD_EXPIRED, K.EXPIRY_INVALID)]
            self.assertEqual(got, [expected] if expected else [], exp)

    def test_expiry_past_check_is_skipped_without_a_reference_date(self):
        f = validate(trace("0200", with_(REQ_0200, {14: "2501"}), "0210", RESP_0210))
        self.assertEqual(find(f, K.CARD_EXPIRED), [])
        f = validate(trace("0200", with_(REQ_0200, {14: "2613"}), "0210", RESP_0210))
        self.assertEqual(len(find(f, K.EXPIRY_INVALID)), 1)          # month validity needs no date

    def test_no_expiry_field_no_expiry_finding(self):
        f = validate(trace("0200", REQ_0200, "0210", RESP_0210), today=self.TODAY)
        self.assertEqual([x for x in f if x.kind in (K.CARD_EXPIRED, K.EXPIRY_INVALID)], [])

    def test_non_numeric_expiry_is_a_charset_finding_only(self):
        t = trace("0200", with_(REQ_0200, {14: "26X1"}), "0210", RESP_0210, req_strict=False)
        f = validate(t, today=self.TODAY)
        self.assertEqual(len(find(f, K.FIELD_CHARSET_VIOLATION, field=14)), 1)
        self.assertEqual([x for x in f if x.kind in (K.CARD_EXPIRED, K.EXPIRY_INVALID)], [])


class ReversalChecks(unittest.TestCase):
    def test_original_mti_not_reversible(self):
        bad = with_(REQ_0400, {90: "0800" + REQ_0400[90][4:]})
        self.assertEqual(len(find(validate(trace("0400", bad, "0410", RESP_0410)), K.REVERSAL_INCONSISTENT, value="0800")), 1)

    def test_original_acquirer_mismatch(self):
        f = validate(trace("0400", with_(REQ_0400, {32: "999999"}), "0410", RESP_0410))
        self.assertEqual(len(find(f, K.REVERSAL_INCONSISTENT, field=90)), 1)

    def test_missing_field_90_is_only_a_missing_field(self):
        f = validate(trace("0400", without(REQ_0400, 90), "0410", RESP_0410))
        self.assertEqual(len(find(f, K.MISSING_MANDATORY_FIELD, field=90)), 1)
        self.assertEqual(find(f, K.REVERSAL_INCONSISTENT), [])

    def test_untrusted_garbage_field_90_is_not_judged(self):
        t = trace("0400", with_(REQ_0400, {49: "5860"}), "0410", RESP_0410, req_strict=False)
        self.assertIn(90, t.request.fields)
        self.assertIsNone(t.request.get(90))
        self.assertEqual(find(validate(t), K.REVERSAL_INCONSISTENT), [])


class FlowChecks(unittest.TestCase):
    def test_no_response(self):
        self.assertEqual(kinds(validate(trace("0200", REQ_0200))), [K.NO_RESPONSE])

    def test_wait_threshold(self):
        self.assertEqual(kinds(validate(trace("0200", REQ_0200, elapsed=30000))), [K.NO_RESPONSE, K.WAIT_EXCEEDED_TIMEOUT])
        self.assertEqual(kinds(validate(trace("0200", REQ_0200, elapsed=29999))), [K.NO_RESPONSE, K.WAIT_BELOW_TIMEOUT])
        self.assertEqual(kinds(validate(trace("0200", REQ_0200, elapsed=0))), [K.NO_RESPONSE, K.WAIT_BELOW_TIMEOUT])
        self.assertEqual(kinds(validate(trace("0200", REQ_0200, elapsed=None))), [K.NO_RESPONSE])      # unknown wait: no claim
        self.assertEqual(kinds(validate(trace("0200", REQ_0200, elapsed=5000), timeout_ms=4000)),
                         [K.NO_RESPONSE, K.WAIT_EXCEEDED_TIMEOUT])

    def test_short_wait_is_only_reported_when_nothing_came_back(self):
        f = validate(trace("0200", REQ_0200, "0210", RESP_0210, elapsed=100))
        self.assertEqual(kinds(f), [K.RESPONSE_CODE])

    def test_wait_findings_carry_the_elapsed_time(self):
        self.assertEqual(find(validate(trace("0200", REQ_0200, elapsed=250)), K.WAIT_BELOW_TIMEOUT)[0].value, "250")
        self.assertEqual(find(validate(trace("0200", REQ_0200, elapsed=31000)), K.WAIT_EXCEEDED_TIMEOUT)[0].value, "31000")

    def test_late_response_is_flagged_too(self):
        f = validate(trace("0200", REQ_0200, "0210", RESP_0210, elapsed=45000))
        self.assertIn(K.WAIT_EXCEEDED_TIMEOUT, kinds(f))

    def test_response_mti_mismatch(self):
        f = validate(trace("0200", REQ_0200, "0810", RESP_0810))
        self.assertEqual(len(find(f, K.RESPONSE_MTI_MISMATCH, value="0810")), 1)

    def test_stan_mismatch(self):
        f = validate(trace("0200", REQ_0200, "0210", with_(RESP_0210, {11: "000999"})))
        self.assertEqual(len(find(f, K.STAN_MISMATCH, value="000999")), 1)

    def test_response_missing_response_code(self):
        f = validate(trace("0200", REQ_0200, "0210", without(RESP_0210, 39)))
        self.assertEqual(len(find(f, K.MISSING_MANDATORY_FIELD, side="response", field=39)), 1)

    def test_known_response_code(self):
        c = find(validate(trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "51"}))), K.RESPONSE_CODE)[0]
        self.assertEqual((c.value, c.detail), ("51", "Insufficient funds"))

    def test_unknown_response_code(self):
        f = validate(trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: "ZZ"})))
        self.assertEqual(len(find(f, K.RESPONSE_CODE_UNKNOWN, value="ZZ")), 1)

    def test_response_code_unreadable_when_response_misaligned(self):
        t = trace("0200", REQ_0200, "0210", with_(RESP_0210, {3: "00000"}), resp_strict=False)
        f = validate(t)
        self.assertEqual(len(find(f, K.RESPONSE_CODE_UNREADABLE, field=39)), 1)
        self.assertEqual(find(f, K.RESPONSE_CODE), [])
        self.assertEqual(find(f, K.STAN_MISMATCH), [])

    def test_garbage_decoded_response_is_still_unreadable_and_no_false_stan_mismatch(self):
        t = trace("0200", REQ_0200, "0210", with_(RESP_0210, {3: "0000000"}), resp_strict=False)
        self.assertIn(39, t.response.fields)
        self.assertNotEqual(t.response.fields[39], "00")
        f = validate(t)
        self.assertEqual(len(find(f, K.RESPONSE_CODE_UNREADABLE, field=39)), 1)
        self.assertEqual(find(f, K.RESPONSE_CODE), [])
        self.assertEqual(find(f, K.STAN_MISMATCH), [])

    def test_garbled_response(self):
        f = validate(Trace.from_raw(build("0200", REQ_0200), "garbage"))
        self.assertEqual([x.kind for x in f], [K.MTI_UNREADABLE])
        self.assertEqual(f[0].side, "response")

    def test_trailing_newlines_do_not_degrade_a_clean_trace(self):
        t = Trace.from_raw(build("0200", REQ_0200) + "\r\n", build("0210", RESP_0210) + "\r\n")
        self.assertEqual(kinds(validate(t)), [K.RESPONSE_CODE])


class ValidateArguments(unittest.TestCase):
    def test_bad_timeout_rejected(self):
        t = trace("0200", REQ_0200)
        for bad in (0, -1, "5", True, 1.5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate(t, timeout_ms=bad)

    def test_smallest_valid_timeout_is_1(self):
        self.assertEqual(kinds(validate(trace("0200", REQ_0200, elapsed=1), timeout_ms=1)), [K.NO_RESPONSE, K.WAIT_EXCEEDED_TIMEOUT])


class SourceStamping(unittest.TestCase):
    def test_default_source_is_original(self):
        from iso8583_agent.trace import Source
        f = validate(trace("0200", without(REQ_0200, 4), "0210", RESP_0210))
        self.assertTrue(f and all(x.source == Source.ORIGINAL for x in f))

    def test_every_finding_is_stamped_with_its_traces_source(self):
        from iso8583_agent.trace import Source
        for src in (Source.PROBE, Source.RETRY):
            f = validate(trace("0200", without(REQ_0200, 4, 64), None, None, elapsed=30000, source=src))
            self.assertGreaterEqual(len(f), 4)
            self.assertTrue(all(x.source == src for x in f), src)

    def test_str_shows_non_original_sources_only(self):
        from iso8583_agent.trace import Source
        probe = validate(trace("0800", REQ_0800, "0810", RESP_0810, source=Source.PROBE))[0]
        orig = validate(trace("0800", REQ_0800, "0810", RESP_0810))[0]
        self.assertTrue(str(probe).startswith("[probe] response RESPONSE_CODE"))
        self.assertTrue(str(orig).startswith("response RESPONSE_CODE"))


class FindingShape(unittest.TestCase):
    """Field numbers and text on findings are part of the contract the rule engine and step 5 rely on."""

    def test_card_findings_name_field_14_and_pan_finding_names_field_2(self):
        today = date(2026, 11, 25)
        f = validate(trace("0200", with_(REQ_0200, {14: "2613"}), "0210", RESP_0210))
        self.assertEqual(find(f, K.EXPIRY_INVALID)[0].field, 14)
        f = validate(trace("0200", with_(REQ_0200, {14: "2501"}), "0210", RESP_0210), today=today)
        self.assertEqual((find(f, K.CARD_EXPIRED)[0].field, find(f, K.CARD_EXPIRED)[0].value), (14, "2501"))
        f = validate(trace("0200", with_(REQ_0200, {2: "5000001111111111"}), "0210", RESP_0210))
        self.assertEqual(find(f, K.UNKNOWN_BIN)[0].field, 2)

    def test_reversal_findings_name_field_90(self):
        bad = with_(REQ_0400, {90: "0800" + REQ_0400[90][4:]})
        self.assertEqual(find(validate(trace("0400", bad, "0410", RESP_0410)), K.REVERSAL_INCONSISTENT)[0].field, 90)
        f = validate(trace("0400", with_(REQ_0400, {32: "999999"}), "0410", RESP_0410))
        self.assertEqual(find(f, K.REVERSAL_INCONSISTENT)[0].field, 90)

    def test_stan_mismatch_reports_both_stans(self):
        f = find(validate(trace("0200", REQ_0200, "0210", with_(RESP_0210, {11: "000999"}))), K.STAN_MISMATCH)[0]
        self.assertEqual(f.value, "000999")
        self.assertIn("000123", f.detail)

    def test_str_formats(self):
        f = find(validate(trace("0200", without(REQ_0200, 4), "0210", RESP_0210)), K.MISSING_MANDATORY_FIELD)[0]
        self.assertTrue(str(f).startswith("request MISSING_MANDATORY_FIELD field=4"))
        c = find(validate(trace("0200", REQ_0200, "0210", RESP_0210)), K.RESPONSE_CODE)[0]
        self.assertIn("field=39 value=00", str(c))
        n = find(validate(trace("0200", REQ_0200)), K.NO_RESPONSE)[0]
        self.assertEqual(str(n), "trace NO_RESPONSE")


class Robustness(unittest.TestCase):
    PRESENCE_KINDS = {K.MISSING_MANDATORY_FIELD, K.MAC_ABSENT, K.DEPENDENCY_VIOLATED,
                      K.UNKNOWN_BIN, K.EXPIRY_INVALID, K.CARD_EXPIRED, K.REVERSAL_INCONSISTENT}

    def test_validate_never_raises_and_respects_trust_invariants_on_noise(self):
        random.seed(7)
        alphabet = string.printable + "\u00b2\u0663"
        base_req, base_resp = build("0200", REQ_0200), build("0210", RESP_0210)

        def mutate(s):
            r = random.random()
            if r < .3:
                return "".join(random.choice(alphabet) for _ in range(random.randint(0, 60)))
            i = random.randrange(len(s))
            if r < .6:
                return s[:i] + random.choice(alphabet) + s[i + 1:]
            return s[:i]

        for _ in range(5000):
            req = mutate(base_req) if random.random() < .6 else base_req
            resp = random.choice([None, "", mutate(base_resp), base_resp])
            t = Trace.from_raw(req, resp, random.choice([None, 10, 40000]))
            f = validate(t, today=date(2026, 11, 25))

            # no bitmap => no presence/semantic findings about that side
            if not t.request.bitmap_ok:
                self.assertFalse([x for x in on(f, "request") if x.kind in self.PRESENCE_KINDS], req)
            if t.response is not None and not t.response.bitmap_ok:
                self.assertFalse([x for x in on(f, "response") if x.kind == K.MISSING_MANDATORY_FIELD], resp)
            # per-field findings never come from a misaligned message
            for msg, side in ((t.request, "request"), (t.response, "response")):
                if msg is not None and msg.misaligned:
                    self.assertFalse([x for x in on(f, side) if x.kind in
                                      (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION)], (side, msg.raw))
            # a response code is reported iff the trusted value exists
            if t.response is not None and 39 in t.response.bits:
                has_value = t.response.get(39) is not None
                reported = find(f, K.RESPONSE_CODE) + find(f, K.RESPONSE_CODE_UNKNOWN)
                self.assertEqual(bool(reported), has_value, resp)
                self.assertEqual(bool(find(f, K.RESPONSE_CODE_UNREADABLE)), not has_value, resp)
            # STAN mismatch only from two trusted, different STANs
            if find(f, K.STAN_MISMATCH):
                self.assertIsNotNone(t.request.get(11))
                self.assertIsNotNone(t.response.get(11))
                self.assertNotEqual(t.request.get(11), t.response.get(11))


if __name__ == "__main__":
    unittest.main()
