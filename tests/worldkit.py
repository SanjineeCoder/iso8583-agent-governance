"""Helpers for tests that need a particular generated case or a switch around it."""
import random

from iso8583_agent.simulator import Params, generate_case
from iso8583_agent.simulator_world import DEV_WORLD
from iso8583_agent.switch import Switch, SwitchParams

QUIET = Params(p_noise=0.0, p_hide_elapsed=0.0, p_silent_request_fault=0.0)
SURE = SwitchParams(p_timeout_clear=1.0, p_issuer_clear=0.0, p_silent_error=0.0)


def make_case(cls, world=DEV_WORLD, variant=None, seed=1, params=QUIET):
    """The first generated case of `cls` (optionally of one variant) from a fixed seed: deterministic."""
    rng = random.Random(seed)
    for _ in range(500):
        case = generate_case(world, rng, cls, params)
        if variant is None or case.injection.variant == variant:
            return case
    raise AssertionError(f"no {cls.name} case with variant {variant!r}")


def make_switch(cls, world=DEV_WORLD, variant=None, seed=1, params=SURE, rng_seed=0):
    return Switch(make_case(cls, world, variant, seed), world, random.Random(rng_seed), params)
