"""Wire-protocol definitions shared by the parser, the builder and the simulator.

This is "the standard", not a belief about any switch: field layouts and character classes.
Wire format used in this project (a simplification we state in the report):
  - MTI: 4 ASCII digits
  - Bitmap: 16 hex chars (primary); +16 hex chars (secondary) if bit 1 is set
  - Fixed fields: exactly `length` ASCII chars
  - LLVAR / LLLVAR: 2 / 3 digit length prefix, then that many chars (min_length <= n <= length)
  - Binary fields (PIN block, MAC, EMV data) are carried as hex text, so 8 bytes = 16 chars

Character classes (ASCII only; Unicode look-alikes are rejected on purpose):
  n   digits 0-9                      x   hex digits
  an  letters, digits and space       ans printable ASCII (32-126)
Space is allowed in 'an' because real switches space-pad fields such as 37 and 38.
An empty string passes every character class; emptiness is caught by `min_length` instead.
"""
from dataclasses import dataclass
from types import MappingProxyType

FIXED, LLVAR, LLLVAR = "FIXED", "LLVAR", "LLLVAR"


@dataclass(frozen=True)
class FieldSpec:
    number: int
    name: str
    ftype: str        # FIXED | LLVAR | LLLVAR
    length: int       # exact length for FIXED, maximum length for LLVAR / LLLVAR
    charset: str      # 'n' | 'an' | 'ans' | 'x'
    min_length: int   # == length for FIXED; project convention for variable fields (>= 1)


def _s(num, name, ftype, length, charset, min_length=None):
    if ftype == FIXED:
        min_length = length
    elif min_length is None:
        min_length = 1
    return FieldSpec(num, name, ftype, length, charset, min_length)


FIELD_SPECS = MappingProxyType({s.number: s for s in [
    _s(2,   "PAN",                        LLVAR,  19,  "n", 13),
    _s(3,   "Processing code",            FIXED,  6,   "n"),
    _s(4,   "Amount, transaction",        FIXED,  12,  "n"),
    _s(7,   "Transmission date/time",     FIXED,  10,  "n"),
    _s(11,  "STAN",                       FIXED,  6,   "n"),
    _s(12,  "Local time",                 FIXED,  6,   "n"),
    _s(13,  "Local date",                 FIXED,  4,   "n"),
    _s(14,  "Expiry date (YYMM)",         FIXED,  4,   "n"),
    _s(18,  "Merchant category code",     FIXED,  4,   "n"),
    _s(22,  "POS entry mode",             FIXED,  3,   "n"),
    _s(25,  "POS condition code",         FIXED,  2,   "n"),
    _s(32,  "Acquiring institution ID",   LLVAR,  11,  "n", 6),
    _s(35,  "Track 2 data",               LLVAR,  37,  "ans", 13),
    _s(37,  "Retrieval reference number", FIXED,  12,  "an"),
    _s(38,  "Authorization ID response",  FIXED,  6,   "an"),
    _s(39,  "Response code",              FIXED,  2,   "an"),
    _s(41,  "Terminal ID",                FIXED,  8,   "ans"),
    _s(42,  "Merchant ID",                FIXED,  15,  "ans"),
    _s(43,  "Card acceptor name/location", FIXED, 40,  "ans"),
    _s(48,  "Additional data (private)",  LLLVAR, 999, "ans"),
    _s(49,  "Currency code",              FIXED,  3,   "n"),
    _s(52,  "PIN data",                   FIXED,  16,  "x"),
    _s(53,  "Security control info",      FIXED,  16,  "n"),
    _s(54,  "Additional amounts",         LLLVAR, 120, "an"),
    _s(55,  "ICC / EMV data",             LLLVAR, 999, "x"),
    _s(60,  "Private use 60",             LLLVAR, 999, "ans"),
    _s(63,  "Private use 63",             LLLVAR, 999, "ans"),
    _s(64,  "MAC",                        FIXED,  16,  "x"),
    _s(70,  "Network management code",    FIXED,  3,   "n"),
    _s(90,  "Original data elements",     FIXED,  42,  "n"),
    _s(102, "Account ID 1",               LLVAR,  28,  "ans"),
    _s(128, "MAC (secondary)",            FIXED,  16,  "x"),
]})

_DIGITS = frozenset("0123456789")
_HEX = frozenset("0123456789abcdefABCDEF")
_ALNUM = frozenset("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ")


def charset_ok(value: str, charset: str) -> bool:
    """True if every char of `value` is in the class. Empty string passes for every class."""
    if charset == "n":
        return all(c in _DIGITS for c in value)
    if charset == "x":
        return all(c in _HEX for c in value)
    if charset == "an":
        return all(c in _ALNUM for c in value)
    if charset == "ans":
        return all(32 <= ord(c) < 127 for c in value)
    raise ValueError(f"unknown charset {charset!r}")
