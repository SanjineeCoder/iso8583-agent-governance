import random, unittest
from datetime import date
from iso8583_agent.features import FEATURES, STRUCTURE_PRECEDENCE, extract_features, validate_features
from iso8583_agent.knowledgebase import RESPONSE_CODES
from iso8583_agent.parser import build
from iso8583_agent.rules import run_rules_on_episode
from iso8583_agent.trace import Source, Trace
from tests.fixtures import (REQ_0200, REQ_0400, RESP_0210, RESP_0410, echo_probe, retry_trace, trace,
                            with_, without)
from tests.test_rules import random_trace

TODAY = date(2026, 11, 25)


def feats(*traces, today=None):
    traces = list(traces)
    return extract_features(traces, run_rules_on_episode(traces, today=today), today)


def resp(code, elapsed=200, **kw):
    return trace("0200", REQ_0200, "0210", with_(RESP_0210, {39: code}), elapsed=elapsed, **kw)


class Vocabulary(unittest.TestCase):
    def test_eleven_features(self):
        self.assertEqual(set(FEATURES), {"response", "late", "structure", "security", "card", "bin", "reversal",
                                         "anomaly", "fields", "echo", "retry"})

    def test_values_are_unique_and_each_feature_has_at_least_two(self):
        for name, values in FEATURES.items():
            self.assertEqual(len(values), len(set(values)), name)
            self.assertGreaterEqual(len(values), 2, name)

    def test_response_vocabulary_follows_the_knowledge_base(self):
        for code in RESPONSE_CODES:
            self.assertIn(f"CODE_{code}", FEATURES["response"])
        for extra in ("CODE_UNKNOWN", "UNREADABLE", "SILENT_EARLY", "SILENT_UNKNOWN_WAIT", "SILENT_TIMEOUT"):
            self.assertIn(extra, FEATURES["response"])

    def test_structure_precedence_uses_exactly_the_structure_values(self):
        self.assertEqual(set(STRUCTURE_PRECEDENCE), set(FEATURES["structure"]))
        self.assertEqual(STRUCTURE_PRECEDENCE[-1], "OK")

    def test_validate_features(self):
        validate_features({})
        validate_features({"response": None, "echo": "OK"})
        with self.assertRaises(ValueError):
            validate_features({"nonsense": "OK"})
        with self.assertRaises(ValueError):
            validate_features({"echo": "MAYBE"})
        with self.assertRaises(ValueError):
            validate_features({"response": "CODE_ZZ"})


class Response(unittest.TestCase):
    def test_silence_is_split_by_what_is_known_about_the_wait(self):
        self.assertEqual(feats(trace("0200", REQ_0200, elapsed=100))["response"], "SILENT_EARLY")
        self.assertEqual(feats(trace("0200", REQ_0200, elapsed=None))["response"], "SILENT_UNKNOWN_WAIT")
        self.assertEqual(feats(trace("0200", REQ_0200, elapsed=29999))["response"], "SILENT_EARLY")
        self.assertEqual(feats(trace("0200", REQ_0200, elapsed=30000))["response"], "SILENT_TIMEOUT")

    def test_known_codes(self):
        for code in RESPONSE_CODES:
            self.assertEqual(feats(resp(code))["response"], f"CODE_{code}")

    def test_unknown_code(self):
        for code in ("ZZ", "A0"):
            self.assertEqual(feats(resp(code))["response"], "CODE_UNKNOWN")

    def test_unreadable_responses(self):
        self.assertEqual(feats(Trace.from_raw(build("0200", REQ_0200), "garbage", 200))["response"], "UNREADABLE")
        self.assertEqual(feats(trace("0200", REQ_0200, "0210", without(RESP_0210, 39), elapsed=200))["response"], "UNREADABLE")
        broken = trace("0200", REQ_0200, "0210", with_(RESP_0210, {3: "0000000"}), resp_strict=False, elapsed=200)
        self.assertEqual(feats(broken)["response"], "UNREADABLE")          # code decoded as garbage is not trusted

    def test_a_probe_or_retry_response_never_becomes_the_original_response(self):
        f = feats(trace("0200", REQ_0200, elapsed=30000), echo_probe("51"), retry_trace("55"))
        self.assertEqual(f["response"], "SILENT_TIMEOUT")


class Late(unittest.TestCase):
    def test_late_and_on_time(self):
        self.assertEqual(feats(resp("00", elapsed=200))["late"], "ON_TIME")
        self.assertEqual(feats(resp("00", elapsed=29999))["late"], "ON_TIME")
        self.assertEqual(feats(resp("00", elapsed=30000))["late"], "LATE")

    def test_unobserved_without_a_response_or_without_a_known_wait(self):
        self.assertIsNone(feats(trace("0200", REQ_0200, elapsed=30000))["late"])
        self.assertIsNone(feats(resp("00", elapsed=None))["late"])


class Structure(unittest.TestCase):
    def s(self, req, **kw):
        return feats(trace("0200", req, "0210", RESP_0210, **kw))["structure"]

    def test_each_value(self):
        self.assertEqual(self.s(REQ_0200), "OK")
        self.assertEqual(self.s(with_(REQ_0200, {4: "00000001000X"}), req_strict=False), "FIELD_ERROR")
        self.assertEqual(self.s(with_(REQ_0200, {14: "2613"})), "FIELD_ERROR")
        self.assertEqual(self.s(with_(REQ_0200, {3: "00000"}), req_strict=False), "MISALIGNED")
        self.assertEqual(self.s(without(REQ_0200, 4)), "MISSING_FIELD")
        self.assertEqual(feats(Trace.from_raw(build("0300", {11: "000001"}), None, 30000))["structure"], "UNSUPPORTED_MTI")

    def test_unreadable_request_is_misaligned(self):
        self.assertEqual(feats(Trace.from_raw("garbage", None, 30000))["structure"], "MISALIGNED")
        self.assertEqual(feats(Trace.from_raw("0200ZZZZZZZZZZZZZZZZ", None, 30000))["structure"], "MISALIGNED")
        self.assertEqual(feats(trace("0200", REQ_0200, elapsed=30000, req_prefix={2: "XX"}))["structure"], "MISALIGNED")

    def test_precedence_follows_the_declared_order(self):
        unsupported_and_misaligned = Trace.from_raw(build("0300", {11: "000001"}) + "JUNK", None, 30000)
        self.assertEqual(feats(unsupported_and_misaligned)["structure"], "UNSUPPORTED_MTI")
        self.assertEqual(self.s(with_(without(REQ_0200, 4), {3: "00000"}), req_strict=False), "MISALIGNED")
        self.assertEqual(self.s(with_(without(REQ_0200, 4), {13: "11X5"}), req_strict=False), "MISSING_FIELD")


class Security(unittest.TestCase):
    def sec(self, req, **kw):
        return feats(trace("0200", req, **kw))["security"]

    def test_values(self):
        self.assertEqual(self.sec(REQ_0200), "OK")
        self.assertEqual(self.sec(without(REQ_0200, 53)), "SECURITY_DATA_MISSING")
        self.assertEqual(self.sec(without(REQ_0200, 64)), "SECURITY_DATA_MISSING")

    def test_several_security_findings_are_still_one_value(self):
        self.assertEqual(feats(trace("0200", without(REQ_0200, 53, 64)))["security"], self.sec(without(REQ_0200, 53)))

    def test_unobserved_when_the_bitmap_is_unreadable(self):
        self.assertIsNone(feats(Trace.from_raw("0200ZZZZZZZZZZZZZZZZ", None))["security"])
        self.assertIsNone(feats(Trace.from_raw("garbage", None))["security"])


class Card(unittest.TestCase):
    def c(self, req, today=TODAY):
        return feats(trace("0200", req, "0210", RESP_0210), today=today)["card"]

    def test_values(self):
        self.assertEqual(self.c(with_(REQ_0200, {14: "2612"})), "OK")
        self.assertEqual(self.c(with_(REQ_0200, {14: "2611"})), "OK")
        self.assertEqual(self.c(with_(REQ_0200, {14: "2610"})), "EXPIRED")

    def test_unobserved_without_an_expiry_or_a_reference_date_or_with_an_invalid_month(self):
        self.assertIsNone(self.c(REQ_0200))
        self.assertIsNone(self.c(with_(REQ_0200, {14: "2612"}), today=None))
        self.assertIsNone(self.c(with_(REQ_0200, {14: "2613"})))

    def test_expired_is_reported_even_without_a_reference_date_only_if_the_validator_saw_it(self):
        self.assertIsNone(self.c(with_(REQ_0200, {14: "2501"}), today=None))        # no date, so no expiry judgement


class Bin(unittest.TestCase):
    def b(self, req, **kw):
        return feats(trace("0200", req, "0210", RESP_0210, **kw))["bin"]

    def test_values(self):
        self.assertEqual(self.b(REQ_0200), "KNOWN")
        self.assertEqual(self.b(with_(REQ_0200, {2: "5000001111111111"})), "UNKNOWN")

    def test_unobserved_without_a_usable_pan(self):
        self.assertIsNone(self.b(without(REQ_0200, 2)))
        self.assertIsNone(self.b(with_(REQ_0200, {2: "4111"}), req_strict=False))           # too short to hold a BIN
        self.assertIsNone(self.b(with_(REQ_0200, {3: "00000"}), req_strict=False))          # misaligned: PAN untrusted

    def test_a_six_digit_pan_still_shows_its_bin(self):
        self.assertEqual(self.b(with_(REQ_0200, {2: "500000"}), req_strict=False), "UNKNOWN")


class Reversal(unittest.TestCase):
    def test_values(self):
        self.assertEqual(feats(trace("0400", REQ_0400, "0410", RESP_0410))["reversal"], "CONSISTENT")
        self.assertEqual(feats(trace("0400", with_(REQ_0400, {32: "999999"}), "0410", RESP_0410))["reversal"], "INCONSISTENT")

    def test_unobserved_for_other_mtis_or_without_field_90(self):
        self.assertIsNone(feats(trace("0200", REQ_0200, "0210", RESP_0210))["reversal"])
        self.assertIsNone(feats(trace("0400", without(REQ_0400, 90), "0410", RESP_0410))["reversal"])


class Anomaly(unittest.TestCase):
    def test_values(self):
        self.assertEqual(feats(resp("00"))["anomaly"], "NONE")
        self.assertEqual(feats(trace("0200", REQ_0200, "0210", with_(RESP_0210, {11: "000999"})))["anomaly"], "MISMATCH_OTHER")
        self.assertEqual(feats(trace("0400", REQ_0400, "0410", with_(RESP_0410, {11: "000999"})))["anomaly"], "MISMATCH_REVERSAL")

    def test_wrong_response_mti_is_an_anomaly(self):
        wrong = trace("0200", REQ_0200, "0810", {7: "1125143000", 11: "000123", 39: "00", 70: "301"})
        self.assertEqual(feats(wrong)["anomaly"], "MISMATCH_OTHER")

    def test_unobserved_when_silent_or_when_the_stans_cannot_be_compared(self):
        self.assertIsNone(feats(trace("0200", REQ_0200, elapsed=30000))["anomaly"])
        self.assertIsNone(feats(trace("0200", without(REQ_0200, 11), "0210", RESP_0210))["anomaly"])
        broken = trace("0200", REQ_0200, "0210", with_(RESP_0210, {3: "00000"}), resp_strict=False)
        self.assertIsNone(feats(broken)["anomaly"])


class Fields(unittest.TestCase):
    """Can the knowledge base read every field? An unknown field is novelty evidence the rules already saw."""

    def test_known_and_unknown(self):
        self.assertEqual(feats(resp("00"))["fields"], "KNOWN")
        unknown_req = trace("0200", with_(REQ_0200, {99: "XX"}), "0210", RESP_0210, req_strict=False)
        self.assertEqual(feats(unknown_req)["fields"], "UNKNOWN_FIELD")

    def test_an_unknown_field_in_the_response_counts_too(self):
        unknown_resp = trace("0200", REQ_0200, "0210", with_(RESP_0210, {99: "XX"}), resp_strict=False, elapsed=200)
        self.assertEqual(feats(unknown_resp)["fields"], "UNKNOWN_FIELD")

    def test_unobserved_when_the_bitmap_is_unreadable(self):
        self.assertIsNone(feats(Trace.from_raw("0200ZZZZZZZZZZZZZZZZ", None, 30000))["fields"])
        self.assertIsNone(feats(Trace.from_raw("garbage", None, 30000))["fields"])

    def test_an_unknown_field_in_a_probe_or_retry_is_not_the_originals(self):
        original = trace("0200", REQ_0200, "0210", RESP_0210, elapsed=200)
        for src in (Source.PROBE, Source.RETRY):
            other = trace("0200", with_(REQ_0200, {99: "XX"}), "0210", RESP_0210, source=src, req_strict=False)
            self.assertEqual(feats(original, other)["fields"], "KNOWN", src)


class EchoAndRetry(unittest.TestCase):
    def test_echo(self):
        base = trace("0200", REQ_0200, elapsed=30000)
        self.assertEqual(feats(base, echo_probe("00"))["echo"], "OK")
        for probe in (echo_probe("91"), echo_probe(answered=False)):
            self.assertEqual(feats(base, probe)["echo"], "FAILED")
        self.assertIsNone(feats(base)["echo"])

    def test_retry(self):
        base = trace("0200", REQ_0200, elapsed=30000)
        self.assertEqual(feats(base, retry_trace("00"))["retry"], "APPROVED")
        self.assertEqual(feats(base, retry_trace("91"))["retry"], "FAILED")
        self.assertIsNone(feats(base)["retry"])


class OtherExchangesNeverLeakIntoTheOriginal(unittest.TestCase):
    """Faults in a retry or probe request must not change the features of the original transaction."""
    FAULTY = {
        "unknown BIN": with_(REQ_0200, {2: "5000001111111111"}),
        "missing field": without(REQ_0200, 4),
        "no security control": without(REQ_0200, 53),
        "no MAC": without(REQ_0200, 64),
        "expired card": with_(REQ_0200, {14: "2501"}),
        "invalid expiry month": with_(REQ_0200, {14: "2613"}),
        "misaligned": with_(REQ_0200, {3: "00000"}),
        "charset": with_(REQ_0200, {4: "00000001000X"}),
    }

    def test_a_faulty_retry_changes_only_the_retry_feature(self):
        original = trace("0200", REQ_0200, "0210", RESP_0210, elapsed=200)
        base = feats(original, today=TODAY)
        for label, req in self.FAULTY.items():
            retry = trace("0200", req, "0210", with_(RESP_0210, {39: "91"}), source=Source.RETRY, req_strict=False)
            with_retry = feats(original, retry, today=TODAY)
            changed = {k for k in base if base[k] != with_retry[k]}
            self.assertEqual(changed, {"retry"}, label)

    def test_a_faulty_probe_request_cannot_change_the_original_either(self):
        original = trace("0200", REQ_0200, "0210", RESP_0210, elapsed=200)
        base = feats(original, today=TODAY)
        for label, req in self.FAULTY.items():
            probe = trace("0200", req, "0210", RESP_0210, source=Source.PROBE, req_strict=False)
            self.assertEqual(feats(original, probe, today=TODAY), base, label)

    def test_a_retry_that_is_a_reversal_does_not_make_the_original_a_reversal(self):
        original = trace("0200", REQ_0200, "0210", RESP_0210, elapsed=200)
        rev = trace("0400", with_(REQ_0400, {32: "999999"}), "0410", RESP_0410, source=Source.RETRY)
        self.assertIsNone(feats(original, rev)["reversal"])


class Episode(unittest.TestCase):
    def test_exactly_one_original_trace_is_required(self):
        t = trace("0200", REQ_0200, elapsed=30000)
        r = run_rules_on_episode([t])
        with self.assertRaises(ValueError):
            extract_features([], r)
        with self.assertRaises(ValueError):
            extract_features([echo_probe("00")], r)
        with self.assertRaises(ValueError):
            extract_features([t, trace("0200", REQ_0200, elapsed=1)], r)

    def test_keys_are_always_exactly_the_features(self):
        self.assertEqual(set(feats(trace("0200", REQ_0200, elapsed=30000))), set(FEATURES))


class Properties(unittest.TestCase):
    def test_random_traces_give_valid_features_and_consistent_observability(self):
        rng = random.Random(31)
        for _ in range(1500):
            t = random_trace(rng)
            f = feats(t, today=TODAY)
            validate_features(f)
            self.assertEqual(set(f), set(FEATURES))
            self.assertIsNotNone(f["response"])
            self.assertIsNotNone(f["structure"])
            if not t.request.bitmap_ok:
                self.assertIsNone(f["security"])
                self.assertEqual(f["structure"], "MISALIGNED")
            if t.response is None:
                self.assertIsNone(f["late"])
                self.assertIsNone(f["anomaly"])
                self.assertTrue(f["response"].startswith("SILENT_"))
            else:
                self.assertFalse(f["response"].startswith("SILENT_"))
            if t.request.mti != "0400":
                self.assertIsNone(f["reversal"])


if __name__ == "__main__":
    unittest.main()
