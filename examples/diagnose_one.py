"""Diagnose two sample failures end to end: parse -> validate -> rules -> features -> naive Bayes.

    make demo        (or: python examples/diagnose_one.py)

This is a DIAGNOSIS demo only. The acting loop (probe, repair, resend, learn) is step 5 and does not exist yet."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from iso8583_agent.bayes import expert_model          # noqa: E402
from iso8583_agent.diagnosis import diagnose          # noqa: E402
from iso8583_agent.parser import build                # noqa: E402
from iso8583_agent.trace import Source, Trace         # noqa: E402

# A synthetic 0200 purchase request (no real card data) and its 0210 reply.
REQUEST = {2: "4111111111111111", 3: "000000", 4: "000000010000", 7: "1125143000", 11: "000123", 12: "143000",
           13: "1125", 32: "123456", 37: "123456789012", 41: "TERM0001", 42: "MERCHANT0000001", 49: "586",
           52: "A1B2C3D4E5F60718", 53: "2600000000000000", 64: "0123456789ABCDEF"}
REPLY = {3: "000000", 11: "000123", 37: "123456789012", 38: "A1B2C3", 39: "55"}        # 55 = incorrect PIN
ECHO_REQUEST = {7: "1125143000", 11: "000200", 70: "301"}
ECHO_REPLY = {7: "1125143000", 11: "000200", 39: "91", 70: "301"}                       # 91 = switch inoperative


def show(title, traces, model):
    d = diagnose(traces, model)
    print(f"\n{title}")
    for cls, p in d.posterior.ranking[:3]:
        print(f"  {p:6.1%}  {cls.name}")
    print(f"  confident: {d.confident}   novel: {d.is_novel()}   rule engine's top: {d.rules.top.cls.name if d.rules.top else None}")


def main():
    model = expert_model()
    request = build("0200", REQUEST)
    show("1) request answered with response code 55",
         [Trace.from_raw(request, build("0210", REPLY), elapsed_ms=200)], model)

    silent = Trace.from_raw(request, None, elapsed_ms=30000)
    probe = Trace.from_raw(build("0800", ECHO_REQUEST), build("0810", ECHO_REPLY), elapsed_ms=150, source=Source.PROBE)
    show("2) request with no response after 30 s", [silent], model)
    show("   ...and the echo probe also fails (code 91)", [silent, probe], model)


if __name__ == "__main__":
    main()
