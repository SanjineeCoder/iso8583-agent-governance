import unittest
from iso8583_agent.parser import build, parse
from iso8583_agent.trace import Trace
from tests.fixtures import REQ_0200, RESP_0210

REQ = build("0200", {3: "000000", 11: "000123", 41: "TERM0001"})
RESP = build("0210", {3: "000000", 11: "000123", 39: "91"})
RESP_OTHER_STAN = build("0210", {3: "000000", 11: "000999", 39: "00"})


class TraceBehaviour(unittest.TestCase):
    def test_normal_trace(self):
        t = Trace.from_raw(REQ, RESP, elapsed_ms=180)
        self.assertFalse(t.no_response)
        self.assertEqual(t.response_code, "91")
        self.assertTrue(t.stan_matches())
        self.assertEqual(t.elapsed_ms, 180)

    def test_timeout_is_no_response_not_parse_error(self):
        for missing in (None, ""):
            t = Trace.from_raw(REQ, missing, elapsed_ms=30000)
            self.assertTrue(t.no_response)
            self.assertIsNone(t.response_code)
            self.assertIsNone(t.stan_matches())
            self.assertTrue(t.request.ok)

    def test_garbled_response_is_still_a_response(self):
        t = Trace.from_raw(REQ, "0210garbage")
        self.assertFalse(t.no_response)
        self.assertFalse(t.response.ok)

    def test_stan_mismatch(self):
        self.assertFalse(Trace.from_raw(REQ, RESP_OTHER_STAN).stan_matches())

    def test_stan_unknown_when_untrusted(self):
        broken = build("0210", {3: "00000", 11: "000123", 39: "00"}, strict=False)
        self.assertIsNone(Trace.from_raw(REQ, broken).stan_matches())

    def test_unknown_elapsed(self):
        self.assertIsNone(Trace.from_raw(REQ, RESP).elapsed_ms)


class SourceTests(unittest.TestCase):
    def test_default_source_is_original(self):
        from iso8583_agent.trace import Source
        self.assertEqual(Trace.from_raw(REQ).source, Source.ORIGINAL)

    def test_source_is_kept_by_from_raw_and_constructor(self):
        from iso8583_agent.trace import Source
        self.assertEqual(Trace.from_raw(REQ, None, 5, Source.PROBE).source, Source.PROBE)
        self.assertEqual(Trace(request=parse(REQ), source=Source.RETRY).source, Source.RETRY)

    def test_source_must_be_a_source(self):
        with self.assertRaises(TypeError):
            Trace.from_raw(REQ, None, None, "probe")
        with self.assertRaises(TypeError):
            Trace(request=parse(REQ), source="original")


class LineTerminators(unittest.TestCase):
    def test_trailing_newlines_are_normalised(self):
        for tail in ("\n", "\r\n", "\n\n"):
            t = Trace.from_raw(build("0200", REQ_0200) + tail, build("0210", RESP_0210) + tail)
            self.assertTrue(t.request.ok, repr(tail))
            self.assertTrue(t.response.ok, repr(tail))
            self.assertEqual(t.response_code, "00")

    def test_a_bare_newline_response_means_no_response(self):
        self.assertTrue(Trace.from_raw(REQ, "\r\n").no_response)

    def test_trailing_spaces_are_data_and_are_preserved(self):
        raw = build("0210", {3: "000000", 11: "000123", 37: "123456789012", 39: "00", 41: "TERM01  "})
        self.assertTrue(raw.endswith("  "))
        t = Trace.from_raw(REQ, raw)
        self.assertTrue(t.response.ok)
        self.assertEqual(t.response.get(41), "TERM01  ")

    def test_parse_itself_is_exact(self):
        self.assertFalse(parse(build("0210", {39: "00"}) + "\n").ok)     # normalisation is Trace's job only


class InputValidation(unittest.TestCase):
    def test_elapsed_must_be_int_or_none(self):
        for bad in ("30000", 1.5, True, [1]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                Trace.from_raw(REQ, None, bad)

    def test_elapsed_must_not_be_negative(self):
        with self.assertRaises(ValueError):
            Trace.from_raw(REQ, None, -5)
        self.assertEqual(Trace.from_raw(REQ, None, 0).elapsed_ms, 0)

    def test_raw_must_be_str(self):
        with self.assertRaises(TypeError):
            Trace.from_raw(None)
        with self.assertRaises(TypeError):
            Trace.from_raw(REQ.encode())
        with self.assertRaises(TypeError):
            Trace.from_raw(REQ, 123)

    def test_constructor_checks_types(self):
        with self.assertRaises(TypeError):
            Trace(request="0200...")
        with self.assertRaises(TypeError):
            Trace(request=parse(REQ), response="0210...")


if __name__ == "__main__":
    unittest.main()
