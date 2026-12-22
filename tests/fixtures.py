"""Shared known-good messages for tests (and, later, the simulator's base messages)."""
from iso8583_agent.parser import build
from iso8583_agent.trace import Source, Trace

REQ_0200 = {
    2: "4111111111111111", 3: "000000", 4: "000000010000", 7: "1125143000", 11: "000123",
    12: "143000", 13: "1125", 18: "5411", 22: "051", 25: "00", 32: "123456",
    37: "123456789012", 41: "TERM0001", 42: "MERCHANT0000001", 49: "586",
    52: "A1B2C3D4E5F60718", 53: "2600000000000000", 64: "0123456789ABCDEF",
}
RESP_0210 = {3: "000000", 11: "000123", 37: "123456789012", 38: "A1B2C3", 39: "00"}

REQ_0400 = {
    2: "4111111111111111", 3: "000000", 4: "000000010000", 7: "1125143500", 11: "000124",
    32: "123456", 37: "123456789012", 41: "TERM0001", 42: "MERCHANT0000001", 49: "586",
    90: "0200" "000123" "1125143000" "00000123456" "00000000000", 64: "0123456789ABCDEF",
}
RESP_0410 = {3: "000000", 11: "000124", 37: "123456789012", 39: "00"}

REQ_0800 = {7: "1125143000", 11: "000200", 70: "301"}
RESP_0810 = {7: "1125143000", 11: "000200", 39: "00", 70: "301"}


def without(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def with_(d, updates):
    out = dict(d)
    out.update(updates)
    return out


def trace(req_mti, req, resp_mti=None, resp=None, elapsed=None,
          req_strict=True, resp_strict=True, req_prefix=None, source=Source.ORIGINAL):
    """Build a Trace. Faults need req_strict/resp_strict=False; req_prefix injects a length-prefix fault."""
    r = build(req_mti, req, strict=req_strict and not req_prefix, prefix_override=req_prefix)
    s = build(resp_mti, resp, strict=resp_strict) if resp_mti else None
    return Trace.from_raw(r, s, elapsed, source)


def echo_probe(code="00", answered=True, elapsed=40, source=Source.PROBE):
    """An echo test (0800/0810). answered=False models a probe that got no reply."""
    return trace("0800", REQ_0800, "0810" if answered else None, with_(RESP_0810, {39: code}) if answered else None,
                 elapsed=elapsed, source=source)


def retry_trace(code="00", answered=True, elapsed=60):
    return trace("0200", REQ_0200, "0210" if answered else None, with_(RESP_0210, {39: code}) if answered else None,
                 elapsed=elapsed, source=Source.RETRY)
