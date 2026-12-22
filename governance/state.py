"""The agent's LEARNED STATE: everything that changes when it learns, as one unit that can be fingerprinted, copied and restored.

    model    the naive Bayes tables (outcome learning, engineer labels)
    policy   the probe policy's experience (the epsilon-greedy bandit's counts and mean gains)
    memory   the case memory (stored resolved cases), if the agent has one

Why all three. A change in ANY of them changes what the agent does. Measured on DEV stream 12: the model barely moved, but
the bandit learned that the echo probe "does not pay" for timeouts and stopped using it, and from then on the agent could no
longer tell a timeout from an issuer outage and handed both over as unexplained (83 of 700 cases, against 0 for the same
agent with a fresh policy). Versioning only the model would have missed it.
"""
from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import dataclass
from typing import Any, Optional

from iso8583_agent.agent import Agent
from iso8583_agent.bayes import NaiveBayes
from iso8583_agent.memory import CaseMemory
from iso8583_agent.policy import ProbePolicy

from .audit import AuditingPolicy, _canonical, model_fingerprint

_ALPHABET = "ghijklmnopqrstuvwxyz"       # letters only: never mistaken for card or key material (see audit.py)


def _letters(data: bytes, n: int = 16) -> str:
    x = int.from_bytes(hashlib.sha256(data).digest(), "big")
    return "".join(_ALPHABET[(x // 20 ** i) % 20] for i in range(n))


def inner_policy(agent: Agent) -> ProbePolicy:
    """The real policy, under the audit wrapper if there is one."""
    p = agent.policy
    return p.inner if isinstance(p, AuditingPolicy) else p


def _policy_state(policy: Any) -> str:
    """Every attribute of the policy except its random generator, as canonical text."""
    state = {k: repr(sorted(v.items(), key=repr)) if isinstance(v, dict) else repr(v)
             for k, v in sorted(vars(policy).items()) if not isinstance(v, random.Random)}
    return _canonical({"type": type(policy).__name__, "state": state})


def _memory_state(memory: Optional[CaseMemory]) -> str:
    return "none" if memory is None else repr(vars(memory))


def state_fingerprint(agent: Agent) -> str:
    """One short fingerprint of model, policy and memory together (letters g to z)."""
    text = _canonical({"model": model_fingerprint(agent.model), "policy": _policy_state(inner_policy(agent)),
                       "memory": _memory_state(agent.memory)})
    return _letters(text.encode("ascii"))


@dataclass(frozen=True)
class LearnedState:
    model: NaiveBayes
    policy: ProbePolicy
    memory: Optional[CaseMemory]
    fingerprint: str


def snapshot(agent: Agent) -> LearnedState:
    """A deep copy: later learning by the agent cannot change it."""
    return LearnedState(agent.model.copy(), copy.deepcopy(inner_policy(agent)), copy.deepcopy(agent.memory),
                        state_fingerprint(agent))


def restore(agent: Agent, state: LearnedState) -> None:
    """Put a copy of `state` back into the agent (a copy, so the snapshot itself stays reusable). The audit wrapper, if
    any, is kept and given the restored policy."""
    agent.model = state.model.copy()
    agent.memory = copy.deepcopy(state.memory)
    policy = copy.deepcopy(state.policy)
    if isinstance(agent.policy, AuditingPolicy):
        agent.policy.inner = policy
    else:
        agent.policy = policy
