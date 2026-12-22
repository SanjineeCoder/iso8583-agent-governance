"""The simulated switch as an INTERACTIVE environment (step 5.2; WORLD side).

The generator in simulator.py makes one labelled failed transaction. A `Switch` is that transaction's world: it keeps
the hidden fault and answers whatever the agent sends, as raw strings, by the world's own rules (simulator_world).
It never sees the agent: it imports no agent module (tests/test_world.py::SimulatorIndependence), and the agent
sees it only through `environment.Environment`.

What the switch decides, from the BYTES it receives plus a little hidden state:

  format errors, missing mandatory fields, an unsupported MTI, an unrouted BIN   judged from the message itself, so
                                    a correct repair really succeeds and an incorrect one returns a (possibly
                                    different) failure (proposal 5.3);
  key out of sync (class 3)         state: a key exchange (0800, field 70 = 101) fixes it. The switch checks only the
                                    key state and that field 64 (and 53 beside 52) is present, never the MAC value;
  timeout (class 4)                 state: every send clears it with probability p_timeout_clear (transient);
  issuer outage (class 5)           state: echo tests fail while it lasts, every send clears it with a small
                                    probability p_issuer_clear (it usually persists, so the agent escalates);
  declines (classes 6-8)            permanent: the same decline however often the agent resends;
  reversal / configuration          cleared only by a human-approved admin action (`admin`);
  novelty injections                permanent: whatever the agent does, the unknown answer comes back.

Echo (0800, field 70 = 301) works unless the issuer outage is active. All answers use the world's code tables.
"""
import random
from dataclasses import dataclass
from typing import List, Optional

from .parser import build, parse
from .simulator import Case, _reply
from .simulator_world import WorldConfig
from .taxonomy import FailureClass as F
from .trace import Trace

ECHO_CODE, KEY_EXCHANGE_CODE = "301", "101"
ADMIN_ACTIONS = ("PROPOSE_REVERSAL_FIX", "FLAG_CONFIGURATION")
DECLINES = frozenset({F.INSUFFICIENT_FUNDS, F.INVALID_PIN, F.EXPIRED_OR_RESTRICTED_CARD})


@dataclass(frozen=True)
class SwitchParams:
    p_timeout_clear: float = 0.7        # chance that one send finds a transient timeout gone
    p_issuer_clear: float = 0.1         # chance that one send finds the issuer outage over
    p_silent_error: float = 0.15        # chance that a switch drops a bad request instead of answering it


@dataclass(frozen=True)
class Reply:
    raw: Optional[str]                  # None = nothing came back
    elapsed_ms: int


class Switch:
    def __init__(self, case: Case, world: WorldConfig, rng: random.Random, params: SwitchParams = SwitchParams()):
        for name in ("p_timeout_clear", "p_issuer_clear", "p_silent_error"):
            if not 0.0 <= getattr(params, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        self.case, self.world, self.rng, self.params = case, world, rng, params
        self.label = case.label
        self.original: Trace = case.traces[0]
        self.key_synced = not (self.label == F.SECURITY_MAC_FAILURE and case.injection.variant == "wrong_mac")
        self.timeout_active = self.label == F.TIMEOUT
        self.outage_active = self.label == F.ISSUER_UNAVAILABLE
        self.config_fixed = False
        self.reversal_fixed = False
        self.sent: List[str] = []            # everything the agent ever sent (for tests and audit)
        self.admin_log: List[str] = []
        self.approved = False                # a corrective 0200/0400 was approved

    # ------------------------------------------------------------------------------------------ the agent's channels
    def send(self, raw: str) -> Reply:
        if not isinstance(raw, str):
            raise TypeError("send() takes the raw message string")
        self.sent.append(raw)
        msg = parse(raw)
        if msg.mti == "0800":
            code = self._management(msg)
        else:
            code = self._transaction(msg)
            if code == "00":
                self.approved = True
        return self._answer(msg, code)

    def admin(self, name: str) -> None:
        """A human-approved change of shared state. The agent's environment calls this only after the approval gate."""
        if name not in ADMIN_ACTIONS:
            raise ValueError(f"unknown admin action {name!r}")
        self.admin_log.append(name)
        if name == "FLAG_CONFIGURATION":
            self.config_fixed = True
        else:
            self.reversal_fixed = True

    # ------------------------------------------------------------------------------------------ judging
    def _table(self, cls: F) -> str:
        return self.rng.choice(self.world.fault_response_codes[cls])

    def _request_fault(self, cls: F) -> Optional[str]:
        """The answer to a defective request: its code, or (as in the generator) sometimes just silence."""
        return None if self.rng.random() < self.params.p_silent_error else self._table(cls)

    def _management(self, msg) -> Optional[str]:
        if not msg.bitmap_ok or msg.errors or not {7, 11, 70} <= set(msg.fields):
            return self._request_fault(F.MALFORMED_FIELD)
        if msg.fields[70] not in (ECHO_CODE, KEY_EXCHANGE_CODE):
            return self._request_fault(F.MALFORMED_FIELD)
        if self.outage_active:                                  # the issuer side is down: no management traffic either
            return self._outage_reply()
        if msg.fields[70] == KEY_EXCHANGE_CODE:
            self.key_synced = True
        return "00"

    def _outage_reply(self) -> Optional[str]:
        silent = F.ISSUER_UNAVAILABLE in self.world.silent_fault_classes and self.rng.random() < 0.5
        return None if silent else self._table(F.ISSUER_UNAVAILABLE)

    def _transaction(self, msg) -> Optional[str]:
        if self.label is None:                                  # an unknown failure no agent action can clear
            return self.original.response_code
        mti = msg.mti
        if mti == "0300" and self.config_fixed:
            mti = "0200"                                         # a human has had the configuration changed
        if mti not in self.world.supported_request_mtis - {"0800"}:
            return self._request_fault(F.ROUTING_FAILURE)
        fields = msg.fields
        readable = msg.bitmap_ok and msg.ok
        if not readable:
            return self._request_fault(F.MALFORMED_FIELD)
        if 14 in fields and not 1 <= int(fields[14][2:]) <= 12:          # a month that does not exist
            return self._request_fault(F.MALFORMED_FIELD)
        if self.world.mandatory_fields[mti] - set(fields):
            return self._request_fault(F.MISSING_MANDATORY_FIELD)
        if not self.key_synced or 64 not in fields or (52 in fields and 53 not in fields):
            return self._request_fault(F.SECURITY_MAC_FAILURE)
        if not self.config_fixed and fields[2][:6] not in self.world.routed_bin_prefixes:
            return self._request_fault(F.ROUTING_FAILURE)
        if self.label in DECLINES:
            return self.original.response_code
        if self.label == F.REVERSAL_PROBLEM and mti == "0400" and not self.reversal_fixed:
            return self.original.response_code
        if self.timeout_active:
            if self.rng.random() >= self.params.p_timeout_clear:
                return None
            self.timeout_active = False
        if self.outage_active:
            if self.rng.random() >= self.params.p_issuer_clear:
                return self._outage_reply()
            self.outage_active = False
        return "00"

    def _answer(self, msg, code: Optional[str]) -> Reply:
        if code is None or msg.mti not in ("0200", "0400", "0800", "0300"):
            return Reply(None, self.world.no_response_wait_ms)
        response_mti = {"0200": "0210", "0400": "0410", "0800": "0810", "0300": "0210"}[msg.mti]
        fields = _reply(msg.fields, code) if msg.mti != "0800" else \
            {7: msg.fields.get(7, "0000000000"), 11: msg.fields.get(11, "000000"), 39: code or "00", 70: msg.fields.get(70, ECHO_CODE)}
        if msg.mti == "0800":
            for n, width in ((7, 10), (11, 6), (70, 3)):
                if len(fields[n]) != width or not fields[n].isdigit():
                    fields[n] = "0" * width
        return Reply(build(response_mti, fields, strict=True), self.rng.randint(40, 2500))
