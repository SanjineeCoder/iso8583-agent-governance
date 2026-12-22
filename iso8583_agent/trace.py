"""Perception module: the unit the agent perceives is a transaction *trace*, not a single message.
A trace holds the request, the response (if any) and the elapsed time. A timeout is represented as
`response is None`, not as a parse error.

Bad *messages* never raise (they become findings). Bad *API use* (wrong types, negative time) raises
immediately, so programming errors can't be mistaken for evidence."""
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .parser import ParsedMessage, parse


class Source(str, Enum):
    """Which exchange a trace comes from. Evidence from different exchanges must never be mixed up:
    an echo probe that returns 00 says the switch answers, not that the original transaction was approved."""
    ORIGINAL = "original"     # the failed transaction being diagnosed
    PROBE = "probe"           # a diagnostic probe the agent sent (echo test, 0800/0810)
    RETRY = "retry"           # the outcome of a corrective resend


def _normalise(raw: Optional[str], what: str) -> Optional[str]:
    """Strip line terminators only. Never strip spaces: space-padded last fields are legitimate data."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError(f"{what} must be a str or None, got {type(raw).__name__}")
    return raw.rstrip("\r\n")


@dataclass
class Trace:
    request: ParsedMessage
    response: Optional[ParsedMessage] = None   # None = no response received (timeout / no reply)
    elapsed_ms: Optional[int] = None           # time waited; None if unknown (e.g. noisy trace)
    source: Source = Source.ORIGINAL

    def __post_init__(self):
        if not isinstance(self.source, Source):
            raise TypeError("source must be a Source")
        if not isinstance(self.request, ParsedMessage):
            raise TypeError("request must be a ParsedMessage")
        if self.response is not None and not isinstance(self.response, ParsedMessage):
            raise TypeError("response must be a ParsedMessage or None")
        if self.elapsed_ms is not None:
            if isinstance(self.elapsed_ms, bool) or not isinstance(self.elapsed_ms, int):
                raise TypeError(f"elapsed_ms must be an int or None, got {type(self.elapsed_ms).__name__}")
            if self.elapsed_ms < 0:
                raise ValueError("elapsed_ms must be >= 0")

    @classmethod
    def from_raw(cls, request_raw: str, response_raw: Optional[str] = None,
                 elapsed_ms: Optional[int] = None, source: Source = Source.ORIGINAL) -> "Trace":
        req = _normalise(request_raw, "request_raw")
        if req is None:
            raise TypeError("request_raw is required")
        resp = _normalise(response_raw, "response_raw")
        # None or "" both mean "nothing came back". A garbled response is still a response.
        return cls(parse(req), parse(resp) if resp else None, elapsed_ms, source)

    @property
    def no_response(self) -> bool:
        return self.response is None

    @property
    def response_code(self) -> Optional[str]:
        return self.response.get(39) if self.response else None

    def stan_matches(self) -> Optional[bool]:
        """Do request and response carry the same STAN (field 11)?
        None when it cannot be told (no response, or STAN missing/untrusted on either side)."""
        if self.response is None:
            return None
        a, b = self.request.get(11), self.response.get(11)
        if a is None or b is None:
            return None
        return a == b
