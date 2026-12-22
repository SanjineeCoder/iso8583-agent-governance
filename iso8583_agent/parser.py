"""Perception module: ISO 8583 parser (and a builder for the simulator).

Design rules
  * parse() never raises. A failed transaction is exactly the kind of input we expect to be broken,
    so problems are recorded in ParsedMessage.errors for the agent to reason over.
  * `bitmap_ok` says whether the bitmap was readable. Only then is `bits` (which fields are present)
    meaningful; with an unreadable bitmap NOTHING can be said about field presence.
  * Decoded field *values* are only trustworthy while the parse stays aligned. A wrong-length fixed
    field shifts every later field, and from raw bytes alone we cannot tell where the shift began.
    So on any shift-evidence error (SHIFT_EVIDENCE_CODES: TRUNCATED, TRAILING_DATA, BAD_LENGTH_PREFIX)
    no value is trusted (`suspect_from` = first field); use `trusted_fields` / `get()`, not `fields`.
    A genuinely truncated message is distrusted too: the conservative choice, stated in the report.
  * LENGTH_BELOW_MIN and LENGTH_EXCEEDS_MAX are NOT shift evidence by themselves: prefix and data agree,
    so the field is locatable. If a wrong prefix did cause a shift, TRUNCATED / TRAILING_DATA will say so.
  * Per-field errors (BAD_CHARSET, LENGTH_*) found in a MISALIGNED message are symptoms of the shift, not
    reliable locations; `ParsedMessage.misaligned` lets callers discard them (validator.py does).
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .protocol import FIELD_SPECS, FIXED, LLVAR, charset_ok


class ErrorCode(str, Enum):
    BAD_MTI = "BAD_MTI"
    BAD_BITMAP = "BAD_BITMAP"
    UNKNOWN_FIELD = "UNKNOWN_FIELD"
    BAD_LENGTH_PREFIX = "BAD_LENGTH_PREFIX"
    LENGTH_EXCEEDS_MAX = "LENGTH_EXCEEDS_MAX"
    LENGTH_BELOW_MIN = "LENGTH_BELOW_MIN"
    TRUNCATED = "TRUNCATED"
    BAD_CHARSET = "BAD_CHARSET"
    TRAILING_DATA = "TRAILING_DATA"


SHIFT_EVIDENCE_CODES = frozenset({ErrorCode.BAD_LENGTH_PREFIX, ErrorCode.TRUNCATED, ErrorCode.TRAILING_DATA})


@dataclass
class ParseError:
    code: ErrorCode
    message: str
    field: Optional[int] = None


@dataclass(repr=False)
class ParsedMessage:
    raw: str
    mti: Optional[str] = None
    bitmap_ok: bool = False                                # bitmap fully readable => `bits` is meaningful
    bits: List[int] = field(default_factory=list)          # fields flagged in the bitmap (reliable if bitmap_ok)
    fields: Dict[int, str] = field(default_factory=dict)   # everything decoded, trusted or not
    errors: List[ParseError] = field(default_factory=list)
    complete: bool = False       # True only if all flagged fields decoded AND no bytes left over
    unparsed: List[int] = field(default_factory=list)      # flagged in bitmap but not decoded
    suspect_from: Optional[int] = None   # values of fields >= this number are untrusted

    def __repr__(self) -> str:
        """Redacted on purpose: a real message holds the PAN, PIN block and MAC, and dataclass reprs end up in
        logs, tracebacks and stored cases. Only structure is shown, never values."""
        return (f"ParsedMessage(mti={self.mti!r}, bitmap_ok={self.bitmap_ok}, bits={self.bits}, "
                f"decoded={sorted(self.fields)}, errors={[e.code.value for e in self.errors]}, "
                f"complete={self.complete}, values=<redacted>)")

    @property
    def ok(self) -> bool:
        return self.complete and not self.errors

    @property
    def error_codes(self) -> List[ErrorCode]:
        return [e.code for e in self.errors]

    @property
    def misaligned(self) -> bool:
        """Some length went wrong somewhere, so field positions (and per-field errors) are unreliable."""
        return bool(set(self.error_codes) & SHIFT_EVIDENCE_CODES)

    @property
    def trusted_fields(self) -> Dict[int, str]:
        if self.suspect_from is None:
            return dict(self.fields)
        return {n: v for n, v in self.fields.items() if n < self.suspect_from}

    def get(self, n: int, default=None):
        """Value of field n, or default if absent OR untrusted."""
        return self.trusted_fields.get(n, default)


# ---------------------------------------------------------------- bitmap helpers
def decode_bitmap(hex_str: str) -> List[int]:
    """Hex bitmap -> sorted list of set bit numbers (1-based, MSB first)."""
    bits = []
    for i, ch in enumerate(hex_str):
        nibble = int(ch, 16)
        for j in range(4):
            if nibble & (8 >> j):
                bits.append(i * 4 + j + 1)
    return bits


def encode_bitmap(field_numbers) -> str:
    """Field numbers (2..128) -> hex bitmap. Adds the secondary bitmap if any field > 64."""
    nums = sorted(set(field_numbers))
    for n in nums:
        if not 2 <= n <= 128:
            raise ValueError(f"field number {n} cannot be placed in a bitmap (valid: 2..128)")
    secondary = any(n > 64 for n in nums)
    size = 128 if secondary else 64
    value = 0
    for n in nums:
        value |= 1 << (size - n)
    if secondary:
        value |= 1 << (size - 1)     # bit 1 announces the secondary bitmap
    return format(value, "0%dX" % (size // 4))


# ---------------------------------------------------------------- parser
def parse(raw: str) -> ParsedMessage:
    """Parse a raw message. Malformed *messages* never raise (they become errors); a non-str argument is a
    programming error and raises TypeError."""
    if not isinstance(raw, str):
        raise TypeError(f"raw must be a str, got {type(raw).__name__}")
    msg = ParsedMessage(raw=raw)
    _parse_into(msg)
    _finalize(msg)
    return msg


def _err(msg: ParsedMessage, code: ErrorCode, text: str, n: Optional[int] = None):
    msg.errors.append(ParseError(code, text, n))


def _parse_into(msg: ParsedMessage) -> None:
    raw = msg.raw

    if len(raw) < 4 or not charset_ok(raw[:4], "n"):
        _err(msg, ErrorCode.BAD_MTI, "MTI missing or not 4 ASCII digits")
        return
    msg.mti, pos = raw[:4], 4

    primary = raw[pos:pos + 16]
    if len(primary) < 16 or not charset_ok(primary, "x"):
        _err(msg, ErrorCode.BAD_BITMAP, "primary bitmap missing or not 16 hex chars")
        return
    bitmap_hex, pos = primary, pos + 16

    if int(primary[0], 16) & 0x8:
        secondary = raw[pos:pos + 16]
        if len(secondary) < 16 or not charset_ok(secondary, "x"):
            _err(msg, ErrorCode.BAD_BITMAP, "secondary bitmap flagged but missing/invalid")
            return
        bitmap_hex, pos = bitmap_hex + secondary, pos + 16

    msg.bitmap_ok = True
    msg.bits = [b for b in decode_bitmap(bitmap_hex) if b != 1]

    for n in msg.bits:
        spec = FIELD_SPECS.get(n)
        if spec is None:
            _err(msg, ErrorCode.UNKNOWN_FIELD,
                 f"field {n} is flagged in the bitmap but not in the knowledge base; cannot continue", n)
            return

        if spec.ftype == FIXED:
            length = spec.length
        else:
            width = 2 if spec.ftype == LLVAR else 3
            prefix = raw[pos:pos + width]
            if len(prefix) < width or not charset_ok(prefix, "n"):
                _err(msg, ErrorCode.BAD_LENGTH_PREFIX, f"field {n}: length prefix is missing or not {width} ASCII digits", n)
                return
            pos += width
            length = int(prefix)          # safe: prefix is ASCII digits only
            if length > spec.length:
                _err(msg, ErrorCode.LENGTH_EXCEEDS_MAX, f"field {n}: length {length} > max {spec.length}", n)
            elif length < spec.min_length:
                _err(msg, ErrorCode.LENGTH_BELOW_MIN, f"field {n}: length {length} < min {spec.min_length}", n)

        value = raw[pos:pos + length]
        if len(value) < length:
            _err(msg, ErrorCode.TRUNCATED, f"field {n}: need {length} chars, only {len(value)} left", n)
            return
        pos += length

        if not charset_ok(value, spec.charset):
            _err(msg, ErrorCode.BAD_CHARSET, f"field {n}: value violates charset '{spec.charset}'", n)
        msg.fields[n] = value

    if pos != len(raw):
        _err(msg, ErrorCode.TRAILING_DATA, f"{len(raw) - pos} unexpected chars after last field")
    else:
        msg.complete = True


def _finalize(msg: ParsedMessage) -> None:
    msg.unparsed = [b for b in msg.bits if b not in msg.fields]
    codes = set(msg.error_codes)
    if codes & SHIFT_EVIDENCE_CODES and msg.bits:
        msg.suspect_from = msg.bits[0]          # origin of the shift is unknowable: trust no values
    elif ErrorCode.UNKNOWN_FIELD in codes:
        # No shift evidence; the bitmap (not the byte offset) exposed the gap, so earlier values stand.
        msg.suspect_from = next(e.field for e in msg.errors if e.code == ErrorCode.UNKNOWN_FIELD)


# ---------------------------------------------------------------- builder
def build(mti: str, fields: Dict[int, str], strict: bool = True,
          prefix_override: Optional[Dict[int, str]] = None) -> str:
    """Build a raw message.

    strict=True   GUARANTEE: the output parses with no errors and round-trips. Wrong lengths, values
                  outside their character class, bad MTIs and fields outside the knowledge base all
                  raise ValueError.
    strict=False  the simulator's fault-injection mode: wrong values are written as given; fields not in
                  the knowledge base are written verbatim with no length prefix (UNKNOWN_FIELD faults).
    prefix_override  {field: text} replaces the computed LLVAR/LLLVAR length prefix with `text`
                  ('99', 'XX', ...) to inject length-prefix faults. It injects a fault, so it requires
                  strict=False, and every key must be a field present in `fields` (a fault that would
                  silently not be injected is an error).
    """
    prefix_override = dict(prefix_override or {})
    if prefix_override and strict:
        raise ValueError("prefix_override injects a fault and therefore requires strict=False")
    stray = sorted(set(prefix_override) - set(fields))
    if stray:
        raise ValueError(f"prefix_override names fields that are not in the message: {stray}")
    if not isinstance(mti, str):
        raise TypeError("mti must be a str")
    if strict and not (len(mti) == 4 and charset_ok(mti, "n")):
        raise ValueError(f"MTI {mti!r} is not 4 ASCII digits")
    for n, v in fields.items():
        if not isinstance(v, str):
            raise TypeError(f"field {n}: value must be a str, got {type(v).__name__}")

    parts = [mti, encode_bitmap(fields.keys())]   # raises ValueError for fields outside 2..128
    for n in sorted(fields):
        value = fields[n]
        spec = FIELD_SPECS.get(n)

        if spec is None:
            if strict:
                raise ValueError(f"field {n} is not in the knowledge base (use strict=False to inject it)")
            if n in prefix_override:
                raise ValueError(f"field {n}: prefix_override needs a known LLVAR/LLLVAR field")
            parts.append(value)
            continue

        if strict and not charset_ok(value, spec.charset):
            raise ValueError(f"field {n}: value violates charset '{spec.charset}'")

        if spec.ftype == FIXED:
            if n in prefix_override:
                raise ValueError(f"field {n} is FIXED and has no length prefix to override")
            if strict and len(value) != spec.length:
                raise ValueError(f"field {n}: expected {spec.length} chars, got {len(value)}")
            parts.append(value)
        else:
            width = 2 if spec.ftype == LLVAR else 3
            if strict and not spec.min_length <= len(value) <= spec.length:
                raise ValueError(f"field {n}: length {len(value)} outside {spec.min_length}..{spec.length}")
            if n in prefix_override:
                prefix = prefix_override[n]
            else:
                if len(value) >= 10 ** width:
                    raise ValueError(f"field {n}: length {len(value)} does not fit a {width}-digit prefix"
                                     " (use prefix_override to inject this fault)")
                prefix = str(len(value)).zfill(width)
            parts.append(prefix + value)
    return "".join(parts)
