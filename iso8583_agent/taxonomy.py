"""The ten failure classes (proposal section 3). This is the shared *label set*: the simulator labels
the faults it injects with it and the agent diagnoses into it. It carries no beliefs about behaviour."""
from enum import IntEnum


class FailureClass(IntEnum):
    MALFORMED_FIELD = 1
    MISSING_MANDATORY_FIELD = 2
    SECURITY_MAC_FAILURE = 3
    TIMEOUT = 4
    ISSUER_UNAVAILABLE = 5
    INSUFFICIENT_FUNDS = 6
    INVALID_PIN = 7
    EXPIRED_OR_RESTRICTED_CARD = 8
    REVERSAL_PROBLEM = 9
    ROUTING_FAILURE = 10
