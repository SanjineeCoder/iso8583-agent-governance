"""Property tests with oracles written independently of the implementation (own alphabets, own
hard-coded mandatory sets), using seeded `random` so failures are reproducible."""
import random, unittest
from iso8583_agent.parser import build, parse, encode_bitmap, decode_bitmap
from iso8583_agent.protocol import FIELD_SPECS, FIXED
from iso8583_agent.trace import Trace
from iso8583_agent.validator import validate, FindingKind as K
from tests.fixtures import REQ_0200, RESP_0210

# independent copies of the alphabets (deliberately not imported from protocol.py)
ALPHABETS = {
    "n": "0123456789",
    "x": "0123456789ABCDEFabcdef",
    "an": "abcXYZ019 ",
    "ans": "".join(chr(c) for c in range(32, 127)),
}


def random_value(spec, rng):
    if spec.ftype == FIXED:
        n = spec.length
    else:
        n = rng.randint(spec.min_length, min(spec.length, 40))
    return "".join(rng.choice(ALPHABETS[spec.charset]) for _ in range(n))


class BuildParseProperties(unittest.TestCase):
    def test_strict_build_always_parses_clean_and_roundtrips(self):
        rng = random.Random(1234)
        numbers = sorted(FIELD_SPECS)
        for i in range(2000):
            mti = rng.choice(["0200", "0210", "0400", "0410", "0800", "0810", "0300"])
            chosen = rng.sample(numbers, rng.randint(0, 14))
            fields = {n: random_value(FIELD_SPECS[n], rng) for n in chosen}
            raw = build(mti, fields)                    # strict: must never raise for valid input
            m = parse(raw)
            self.assertTrue(m.ok, (i, raw, m.errors))
            self.assertTrue(m.bitmap_ok)
            self.assertEqual(m.mti, mti)
            self.assertEqual(m.fields, fields)
            self.assertEqual(m.bits, sorted(chosen))
            self.assertEqual(build(m.mti, m.fields), raw)

    def test_bitmap_property(self):
        rng = random.Random(99)
        for _ in range(1000):
            s = set(rng.sample(range(2, 129), rng.randint(0, 20)))
            h = encode_bitmap(s)
            self.assertEqual(len(h), 32 if any(n > 64 for n in s) else 16)
            expected = sorted(s | ({1} if any(n > 64 for n in s) else set()))
            self.assertEqual(decode_bitmap(h), expected)


MAND_0200 = {2, 3, 4, 7, 11, 12, 13, 32, 37, 41, 42, 49}
MAND_0210 = {3, 11, 37, 39}
KNOWN = {"00", "51", "55", "91"}


def sig(findings):
    return sorted((f.kind.value, f.side.value, f.field) for f in findings)


class ValidatorOracle(unittest.TestCase):
    def test_validator_matches_an_independent_oracle_on_random_traces(self):
        rng = random.Random(2024)
        for i in range(3000):
            expected = []
            # ---- request: drop some mandatory fields, maybe the security control field, maybe the MAC
            req = dict(REQ_0200)
            dropped = set(rng.sample(sorted(MAND_0200), rng.randint(0, 4)))
            for n in dropped:
                del req[n]
                expected.append((K.MISSING_MANDATORY_FIELD.value, "request", n))
            if rng.random() < .3:
                del req[53]
                expected.append((K.DEPENDENCY_VIOLATED.value, "request", 52))
            if rng.random() < .3:
                del req[64]
                expected.append((K.MAC_ABSENT.value, "request", None))
            raw_req = build("0200", req)

            # ---- response side
            elapsed = rng.choice([None, 0, 100, 29999, 30000, 90000])
            case = rng.choice(["none", "normal", "normal", "wrong_mti"])
            raw_resp = None
            if case == "none":
                expected.append((K.NO_RESPONSE.value, "trace", None))
                if elapsed is not None and elapsed < 30000:
                    expected.append((K.WAIT_BELOW_TIMEOUT.value, "trace", None))
            elif case == "normal":
                resp = dict(RESP_0210)
                code = rng.choice(["00", "51", "55", "91", "ZZ"])
                resp[39] = code
                drop_r = set(rng.sample(sorted(MAND_0210), rng.randint(0, 2)))
                altered = rng.random() < .3
                if altered:
                    resp[11] = "000999"
                for n in drop_r:
                    resp.pop(n, None)
                    expected.append((K.MISSING_MANDATORY_FIELD.value, "response", n))
                if 39 not in drop_r:
                    expected.append(((K.RESPONSE_CODE if code in KNOWN else K.RESPONSE_CODE_UNKNOWN).value, "response", 39))
                if altered and 11 not in drop_r and 11 not in dropped:   # can't compare with a missing STAN
                    expected.append((K.STAN_MISMATCH.value, "trace", None))
                raw_resp = build("0210", resp)
            else:
                resp = {7: "1125143000", 11: "000123", 39: "00", 70: "301"}
                expected.append((K.RESPONSE_MTI_MISMATCH.value, "response", None))
                expected.append((K.RESPONSE_CODE.value, "response", 39))
                raw_resp = build("0810", resp)
            if elapsed is not None and elapsed >= 30000:
                expected.append((K.WAIT_EXCEEDED_TIMEOUT.value, "trace", None))

            got = sig(validate(Trace.from_raw(raw_req, raw_resp, elapsed)))
            self.assertEqual(got, sorted(expected), (i, case, sorted(dropped)))


class CorruptBitmapProperty(unittest.TestCase):
    def test_any_nonhex_in_the_bitmap_gives_exactly_one_request_finding(self):
        rng = random.Random(5)
        raw = build("0200", REQ_0200)
        for _ in range(500):
            pos = rng.randrange(4, 20)
            bad = raw[:pos] + rng.choice("GZ!x \u00b2") + raw[pos + 1:]
            f = validate(Trace.from_raw(bad, None))
            req_side = [x.kind for x in f if x.side.value == "request"]
            self.assertEqual(req_side, [K.BITMAP_UNREADABLE], (pos, bad[:24]))


if __name__ == "__main__":
    unittest.main()
