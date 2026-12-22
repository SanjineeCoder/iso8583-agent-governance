"""The protocol spec table checked against a SEPARATELY WRITTEN list, plus known-answer messages for every
field. Build and parse both read protocol.FIELD_SPECS, so round-trips alone can never notice a wrong constant.
This list reflects the project's modelled wire format; fidelity to a real network spec is the user's to verify."""
import unittest
from iso8583_agent.parser import ErrorCode as E, build, parse
from iso8583_agent.protocol import FIELD_SPECS, FIXED, LLLVAR, LLVAR

# number: (type, length-or-max, charset, min)
GOLDEN = {
    2: (LLVAR, 19, "n", 13), 3: (FIXED, 6, "n", 6), 4: (FIXED, 12, "n", 12), 7: (FIXED, 10, "n", 10),
    11: (FIXED, 6, "n", 6), 12: (FIXED, 6, "n", 6), 13: (FIXED, 4, "n", 4), 14: (FIXED, 4, "n", 4),
    18: (FIXED, 4, "n", 4), 22: (FIXED, 3, "n", 3), 25: (FIXED, 2, "n", 2), 32: (LLVAR, 11, "n", 6),
    35: (LLVAR, 37, "ans", 13), 37: (FIXED, 12, "an", 12), 38: (FIXED, 6, "an", 6), 39: (FIXED, 2, "an", 2),
    41: (FIXED, 8, "ans", 8), 42: (FIXED, 15, "ans", 15), 43: (FIXED, 40, "ans", 40), 48: (LLLVAR, 999, "ans", 1),
    49: (FIXED, 3, "n", 3), 52: (FIXED, 16, "x", 16), 53: (FIXED, 16, "n", 16), 54: (LLLVAR, 120, "an", 1),
    55: (LLLVAR, 999, "x", 1), 60: (LLLVAR, 999, "ans", 1), 63: (LLLVAR, 999, "ans", 1), 64: (FIXED, 16, "x", 16),
    70: (FIXED, 3, "n", 3), 90: (FIXED, 42, "n", 42), 102: (LLVAR, 28, "ans", 1), 128: (FIXED, 16, "x", 16),
}
FILL = {"n": "7", "x": "A", "an": "Z", "ans": "~"}
OFFENDER = {"n": "A", "x": "G", "an": "-", "ans": "\x7f"}
WIDTH = {LLVAR: 2, LLLVAR: 3}


def bitmap_hex(numbers):
    """Independent bitmap writer used only to hand-assemble expected messages."""
    secondary = any(n > 64 for n in numbers)
    size = 128 if secondary else 64
    value = sum(1 << (size - n) for n in numbers) | ((1 << (size - 1)) if secondary else 0)
    return format(value, "0%dX" % (size // 4))


def raw_message(n, value):
    typ = GOLDEN[n][0]
    prefix = "" if typ == FIXED else str(len(value)).zfill(WIDTH[typ])
    return "0200" + bitmap_hex([n]) + prefix + value


class SpecTable(unittest.TestCase):
    def test_table_equals_the_golden_list(self):
        self.assertEqual(sorted(FIELD_SPECS), sorted(GOLDEN))
        for n, (typ, length, cs, mn) in GOLDEN.items():
            s = FIELD_SPECS[n]
            self.assertEqual((s.ftype, s.length, s.charset, s.min_length), (typ, length, cs, mn), n)


class KnownAnswersForEveryField(unittest.TestCase):
    def values(self, n):
        typ, length, cs, mn = GOLDEN[n]
        lengths = [length] if typ == FIXED else sorted({mn, (mn + length) // 2, length})
        return [FILL[cs] * k for k in lengths]

    def test_valid_values_parse_and_build_to_the_hand_assembled_message(self):
        for n in GOLDEN:
            for v in self.values(n):
                raw = raw_message(n, v)
                m = parse(raw)
                self.assertTrue(m.ok, (n, len(v), m.errors))
                self.assertEqual(m.fields, {n: v}, n)
                self.assertEqual(build("0200", {n: v}), raw, n)

    def test_each_field_has_the_right_bitmap_position(self):
        for n in GOLDEN:
            self.assertEqual(parse(raw_message(n, self.values(n)[0])).bits, [n])

    def test_a_character_outside_the_class_is_rejected_in_every_field(self):
        for n, (typ, length, cs, mn) in GOLDEN.items():
            v = self.values(n)[-1]
            bad = OFFENDER[cs] + v[1:]
            m = parse(raw_message(n, bad))
            self.assertEqual(m.error_codes, [E.BAD_CHARSET], n)
            with self.assertRaises(ValueError):
                build("0200", {n: bad})

    def test_variable_fields_one_over_max_and_one_under_min(self):
        for n, (typ, length, cs, mn) in GOLDEN.items():
            if typ == FIXED:
                continue
            if length + 1 < 10 ** WIDTH[typ]:
                over = FILL[cs] * (length + 1)
                self.assertEqual(parse(raw_message(n, over)).error_codes, [E.LENGTH_EXCEEDS_MAX], n)
                with self.assertRaises(ValueError):
                    build("0200", {n: over})
            under = FILL[cs] * (mn - 1)
            self.assertEqual(parse(raw_message(n, under)).error_codes, [E.LENGTH_BELOW_MIN], n)
            with self.assertRaises(ValueError):
                build("0200", {n: under})

    def test_fixed_fields_reject_one_char_more_or_less(self):
        for n, (typ, length, cs, mn) in GOLDEN.items():
            if typ != FIXED:
                continue
            for k in (length - 1, length + 1):
                with self.assertRaises(ValueError):
                    build("0200", {n: FILL[cs] * k})
                self.assertFalse(parse(raw_message(n, FILL[cs] * k)).ok, (n, k))


if __name__ == "__main__":
    unittest.main()
