"""Simulator world definitions (step 2.1): what the *switch actually does*, as opposed to what the
agent *believes* (knowledgebase.py).

INDEPENDENCE RULE (proposal 5.3: avoid "evaluating the rules on data shaped by the rules themselves"):
  * this module must NOT import knowledgebase, parser, trace or validator (enforced in tests/test_world.py);
  * agent modules must NOT import this module (also enforced);
  * the only shared pieces are protocol.py (wire format) and taxonomy.py (the label set).

Two worlds:
  DEV_WORLD   matches the agent's beliefs. Rules are designed and tuned against it.
  TEST_WORLD  deviates in ways the agent's KB does not know about (held-out variants): extra response
              codes, ambiguous reuse of known codes, a stricter switch, a BIN the agent doesn't know and
              one it wrongly believes is routable, a shorter client wait. Used only for final evaluation.
All codes and BINs here are synthetic and not claimed to match any real network.
"""
from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, Tuple

from .taxonomy import FailureClass as F


@dataclass(frozen=True)
class WorldConfig:
    name: str
    fault_response_codes: Dict[F, Tuple[str, ...]]   # codes the switch may emit when this fault is present
    silent_fault_classes: FrozenSet[F]               # faults that may produce NO response at all
    mandatory_fields: Dict[str, FrozenSet[int]]      # what the switch actually requires per MTI
    supported_request_mtis: FrozenSet[str]
    routed_bin_prefixes: FrozenSet[str]              # BINs the switch can actually route
    no_response_wait_ms: int                         # elapsed time reported when nothing comes back
    # Noise policy (proposal 5.3): noise may hide EVIDENCE, never create a fault. Dropping a mandatory
    # request field IS a class 2 fault, so noise may only drop fields outside every mandatory set.
    noise_droppable_request_fields: FrozenSet[int]
    noise_can_hide_elapsed: bool = True


_DEV_CODES = {
    F.MALFORMED_FIELD:            ("30", "13"),
    F.MISSING_MANDATORY_FIELD:    ("30",),
    F.SECURITY_MAC_FAILURE:       ("63",),
    F.TIMEOUT:                    ("68",),
    F.ISSUER_UNAVAILABLE:         ("91", "96"),
    F.INSUFFICIENT_FUNDS:         ("51",),
    F.INVALID_PIN:                ("55", "75"),
    F.EXPIRED_OR_RESTRICTED_CARD: ("54", "62"),
    F.REVERSAL_PROBLEM:           ("94",),
    F.ROUTING_FAILURE:            ("92",),
}

_DEV_MANDATORY = {
    "0200": frozenset({2, 3, 4, 7, 11, 12, 13, 32, 37, 41, 42, 49}),
    "0210": frozenset({3, 11, 37, 39}),
    "0400": frozenset({2, 3, 4, 7, 11, 32, 37, 41, 42, 49, 90}),
    "0410": frozenset({3, 11, 37, 39}),
    "0800": frozenset({7, 11, 70}),
    "0810": frozenset({7, 11, 39, 70}),
}

DEV_WORLD = WorldConfig(
    name="dev",
    fault_response_codes=_DEV_CODES,
    silent_fault_classes=frozenset({F.TIMEOUT, F.ISSUER_UNAVAILABLE}),   # deliberately similar (proposal 5.3)
    mandatory_fields=_DEV_MANDATORY,
    supported_request_mtis=frozenset({"0200", "0400", "0800"}),
    routed_bin_prefixes=frozenset({"411111", "422222", "533333"}),
    no_response_wait_ms=30_000,
    noise_droppable_request_fields=frozenset({14, 18, 22, 25}),
)

_TEST_CODES = {
    **_DEV_CODES,
    F.MALFORMED_FIELD:            _DEV_CODES[F.MALFORMED_FIELD] + ("12",),
    F.SECURITY_MAC_FAILURE:       _DEV_CODES[F.SECURITY_MAC_FAILURE] + ("A0",),        # unknown to the agent
    F.TIMEOUT:                    _DEV_CODES[F.TIMEOUT] + ("96",),                      # collides with issuer-unavailable
    F.INSUFFICIENT_FUNDS:         _DEV_CODES[F.INSUFFICIENT_FUNDS] + ("05",),           # generic decline
    F.INVALID_PIN:                _DEV_CODES[F.INVALID_PIN] + ("05",),
    F.EXPIRED_OR_RESTRICTED_CARD: _DEV_CODES[F.EXPIRED_OR_RESTRICTED_CARD] + ("05", "57"),
    F.ROUTING_FAILURE:            _DEV_CODES[F.ROUTING_FAILURE] + ("12", "14"),
}

TEST_WORLD = replace(
    DEV_WORLD,
    name="test",
    fault_response_codes=_TEST_CODES,
    # a stricter switch: also requires POS entry mode (22) and condition code (25) on 0200
    mandatory_fields={**_DEV_MANDATORY, "0200": _DEV_MANDATORY["0200"] | {22, 25}},
    # 544444 is routable though the agent has never seen it; 422222 is no longer routable though the agent believes it is
    routed_bin_prefixes=frozenset({"411111", "533333", "544444"}),
    no_response_wait_ms=20_000,                         # below the agent's 30 s threshold
    noise_droppable_request_fields=frozenset({14, 18}),
)

WORLDS = {w.name: w for w in (DEV_WORLD, TEST_WORLD)}
