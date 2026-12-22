"""Evaluation harness (step 6): the proposal's baselines, metrics and learning curve, measured on the simulated switch.

This module sits ABOVE both sides: it builds labelled cases from the world, runs systems against an interactive switch and
scores what comes back. It is the only module allowed to import the agent and the world together, and neither may import it.

Systems compared (proposal section 7):
  A  response-code lookup: the classes that the original response code is consistent with, nothing else. Diagnosis only.
  B  rules only: the rule engine's ranking on the original trace. Diagnosis only.
  C  the full agent with a fixed probe order, no learning, no memory (frozen).
  L  the learning agent: bandit probe policy, error-driven learning from verified outcomes, optionally case memory.
A and B take no actions, so resolution and steps are reported for C and L only.

Scoring rules, all inherited from earlier steps:
  * Accuracy is tie-aware: when classes tie, the credit is the exact probability that the true class lands in the top k under
    uniformly random tie-breaking (never class-number order, which would favour class 1).
  * Confusion counts are fractional for the same reason: a top tie group of three classes puts 1/3 on each.
  * Every comparison uses the SAME cases, in the same order, with the same switch randomness per case index.
  * Rates carry bootstrap 95% intervals over cases (seeded), and a learner-versus-frozen difference is a PAIRED difference.
  * Designer decisions (rules, weights, thresholds, probe costs, learning rule) are fixed before this module runs; nothing here
    changes them. Whatever is run on the TEST world is a measurement, never a tuning signal.

Honest scope: the generator and the agent's expert model share an author, so DEV numbers are an upper bound; TEST deviates in
held-out ways but is still a simulation. See PROGRESS.md for what the numbers can and cannot support."""
import argparse
import dataclasses
import json
import math
import pathlib
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .actions import ApprovalGate
from .agent import RESOLVED, VERIFIABLE, Agent
from .bayes import CLASSES, Posterior, expert_model
from .environment import Environment
from .knowledgebase import RESPONSE_CODES
from .memory import CaseMemory
from .metrics import expected_topk_credit, tie_groups
from .policy import FixedOrderPolicy, InfoGainPolicy
from .rules import run_rules_on_episode
from .simulator import Case, Params, generate_dataset, generate_novel_cases
from .simulator_world import DEV_WORLD, TEST_WORLD, WorldConfig
from .switch import Switch, SwitchParams
from .taxonomy import FailureClass as F
from .trace import Source, Trace

BOOTSTRAP = 1000                    # resamples for every interval
FLOOR = 1e-12                       # weight of a class that a lookup rules out (keeps the logarithm finite)
SYSTEMS = ("A", "B", "C", "L")
APPROVER = lambda action: True      # a human who always says yes (the other setting is no approver at all)


@dataclass(frozen=True)
class CaseResult:
    label: Optional[F]
    locatable: Optional[bool]                       # class 1 only: could the fault be located from the bytes?
    top1: float                                     # tie-aware credit
    top3: float
    top_group: Tuple[F, ...]                        # the best tie group (empty if the system named nothing)
    resolved: Optional[bool] = None                 # None for the systems that take no actions
    steps: Optional[int] = None
    novel: Optional[bool] = None
    blocked: int = 0
    learned: str = "nothing"


# ------------------------------------------------------------------------------------------------------ scoring one case
def original_trace(case: Case):
    return next(t for t in case.traces if t.source is Source.ORIGINAL)


def lookup_posterior(case: Case, view: Optional[Trace] = None) -> Posterior:
    """Baseline A: the classes the response code is consistent with, equally likely; silence means timeout; a code that
    names no class (approved, unreadable, unknown) leaves every class equally likely."""
    trace = view or original_trace(case)
    if trace.response is None:
        named: Tuple[F, ...] = (F.TIMEOUT,)
    else:
        info = RESPONSE_CODES.get(trace.response_code or "")
        named = info.classes if info else ()
    named = named or tuple(CLASSES)
    return Posterior.from_logw({c: math.log(1.0 if c in named else FLOOR) for c in CLASSES})


def _from_posterior(case: Case, post: Posterior, **extra: Any) -> CaseResult:
    label = case.label
    if label is None:
        raise ValueError("accuracy needs a labelled case")
    return CaseResult(label, case.injection.locatable, post.topk_credit(label, 1), post.topk_credit(label, 3),
                      tuple(post.tie_groups()[0]), **extra)


def score_lookup(case: Case, view: Optional[Trace] = None) -> CaseResult:
    return _from_posterior(case, lookup_posterior(case, view))


def score_rules(case: Case, view: Optional[Trace] = None) -> CaseResult:
    result = run_rules_on_episode([view or original_trace(case)], case.today)
    label = case.label
    if label is None:
        raise ValueError("accuracy needs a labelled case")
    groups = tie_groups(result)
    return CaseResult(label, case.injection.locatable, expected_topk_credit(result, label, 1),
                      expected_topk_credit(result, label, 3), tuple(groups[0]) if groups else ())


def lose_reply(trace: Trace) -> Trace:
    """The original exchange as a log that lost the reply: request only, no response, no elapsed time. Evidence is hidden, and
    the case's own label and the switch's behaviour are untouched (only what the agent is shown changes)."""
    return dataclasses.replace(trace, response=None, elapsed_ms=None)


def score_agent(agent: Agent, case: Case, world: WorldConfig, index: int, seed: int, approve: bool,
                view: Optional[Trace] = None, feedback: bool = False) -> CaseResult:
    """`view`: what the agent is shown as the original exchange (the switch still behaves according to the real case).
    `feedback`: an engineer tells the agent the true class of every case it handed over."""
    switch = Switch(case, world, random.Random(seed * 1_000_003 + index), SwitchParams())
    env = Environment(switch, ApprovalGate(APPROVER if approve else None))
    if view is not None:
        env.original = view
    report = agent.handle(env)
    learned = report.learned
    if feedback and case.label is not None and agent.learn_from_engineer(report, case.label):
        learned = "taught"
    return _from_posterior(case, report.posterior, resolved=report.outcome == RESOLVED, steps=report.steps,
                           novel=report.novel, blocked=len(report.blocked), learned=learned)


# ------------------------------------------------------------------------------------------------------ the systems
def make_system(name: str, today, memory: bool = False, seed: int = 0) -> Optional[Agent]:
    """C is the frozen agent with a fixed probe order. L learns (bandit policy, outcome learning), with case memory if asked."""
    if name == "C":
        return Agent(expert_model(), None, FixedOrderPolicy(), learn=False, today=today)
    if name == "L":
        return Agent(expert_model(), CaseMemory() if memory else None, InfoGainPolicy(random.Random(seed)), learn=True, today=today)
    return None


def run_system(name: str, cases: Sequence[Case], world: WorldConfig, seed: int, approve: bool, memory: bool = False,
               feedback: bool = False, views: Optional[Sequence[Optional[Trace]]] = None) -> List[CaseResult]:
    shown: Sequence[Optional[Trace]] = views if views is not None else [None] * len(cases)
    if name == "A":
        return [score_lookup(c, v) for c, v in zip(cases, shown)]
    if name == "B":
        return [score_rules(c, v) for c, v in zip(cases, shown)]
    agent = make_system(name, cases[0].today, memory, seed)
    assert agent is not None
    return [score_agent(agent, c, world, i, seed, approve, v, feedback) for i, (c, v) in enumerate(zip(cases, shown))]


# ------------------------------------------------------------------------------------------------------ statistics
def bootstrap_ci(values: Sequence[float], rng: random.Random, resamples: int = BOOTSTRAP) -> Tuple[float, float, float]:
    """(mean, low, high): the mean and a 95% percentile interval over resampled cases."""
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    mean = sum(values) / n
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return mean, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def paired_difference(a: Sequence[float], b: Sequence[float], rng: random.Random, resamples: int = BOOTSTRAP) -> Tuple[float, float, float]:
    """Mean of a - b over the same cases, with a 95% interval over resampled cases."""
    if len(a) != len(b):
        raise ValueError("a paired difference needs the same cases")
    return bootstrap_ci([x - y for x, y in zip(a, b)], rng, resamples)


def _good(r: CaseResult) -> float:
    """A good outcome: the case was resolved, or handed over with the right cause named (tie-aware)."""
    return 1.0 if r.resolved else r.top1


def _interval(values: Sequence[float], rng: random.Random) -> Dict[str, float]:
    mean, low, high = bootstrap_ci(values, rng)
    return {"mean": mean, "low": low, "high": high}


def confusion(results: Sequence[CaseResult]) -> Dict[str, Dict[str, float]]:
    """True class -> predicted class -> fractional count. A top tie group of k classes puts 1/k on each; no answer is 'NONE'."""
    matrix: Dict[str, Dict[str, float]] = {c.name: {} for c in CLASSES}
    for r in results:
        assert r.label is not None
        row = matrix[r.label.name]
        guesses = [c.name for c in r.top_group] or ["NONE"]
        for g in guesses:
            row[g] = row.get(g, 0.0) + 1.0 / len(guesses)
    return matrix


def per_class(results: Sequence[CaseResult]) -> Dict[str, Dict[str, Any]]:
    matrix = confusion(results)
    predicted: Dict[str, float] = {}
    for row in matrix.values():
        for g, mass in row.items():
            predicted[g] = predicted.get(g, 0.0) + mass
    out: Dict[str, Dict[str, Any]] = {}
    for c in CLASSES:
        support = sum(matrix[c.name].values())
        hit = matrix[c.name].get(c.name, 0.0)
        mine = [r for r in results if r.label is c]
        acted = [r for r in mine if r.resolved is not None]
        out[c.name] = {"support": int(round(support)),
                       "recall": hit / support if support else None,
                       "precision": hit / predicted[c.name] if predicted.get(c.name) else None,
                       "resolved": (sum(bool(r.resolved) for r in acted) / len(acted)) if acted else None}
    return out


def summarize(results: Sequence[CaseResult], rng: random.Random) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(results), "top1": _interval([r.top1 for r in results], rng),
                           "top3": _interval([r.top3 for r in results], rng)}
    acted = [r for r in results if r.resolved is not None]
    if acted:
        out["resolution"] = _interval([float(bool(r.resolved)) for r in acted], rng)
        fixable = [r for r in acted if r.label in VERIFIABLE]
        handed = [r for r in acted if r.label not in VERIFIABLE]
        if fixable:
            out["fixable_resolution"] = _interval([float(bool(r.resolved)) for r in fixable], rng)
        if handed:                                      # classes only a person can fix: the right outcome is a handover naming the cause
            out["handover"] = _interval([0.0 if r.resolved else r.top1 for r in handed], rng)
        out["good_outcome"] = _interval([_good(r) for r in acted], rng)
        out["steps"] = sum(r.steps or 0 for r in acted) / len(acted)
        out["escalated"] = sum(not r.resolved for r in acted) / len(acted)
        out["novel"] = sum(bool(r.novel) for r in acted) / len(acted)
        out["blocked"] = sum(r.blocked for r in acted) / len(acted)
        located = [r for r in acted if r.label is F.MALFORMED_FIELD]
        out["class1_by_locatable"] = {str(k): sum(bool(r.resolved) for r in located if r.locatable is k) / max(1, sum(r.locatable is k for r in located))
                                      for k in (True, False)}
    out["per_class"] = per_class(results)
    out["confusion"] = confusion(results)
    return out


# ------------------------------------------------------------------------------------------------------ the experiments
def systems_table(world: WorldConfig, n: int, seed: int, approve: bool) -> Dict[str, Any]:
    """A, B, C and L on one labelled stream. Rates are over all ten classes (balanced), so the share of fixable classes
    (1 to 4, 9 and 10) bounds the resolution rate."""
    cases = generate_dataset(world, n, seed)
    rng = random.Random(seed)
    table: Dict[str, Any] = {}
    for name in SYSTEMS:
        table[name] = summarize(run_system(name, cases, world, seed, approve), rng)
    table["L+memory"] = summarize(run_system("L", cases, world, seed, approve, memory=True), rng)
    table["L+feedback"] = summarize(run_system("L", cases, world, seed, approve, feedback=True), rng)
    return table


def learning_curve(world: WorldConfig, n: int, seeds: Sequence[int], window: int, approve: bool) -> Dict[str, Any]:
    """One stream per seed; the frozen copy and the learners see the same cases in the same order. Per window: resolution,
    top-1 and steps, averaged over seeds. Totals: paired learner-minus-frozen differences over all cases of all seeds."""
    names = {"frozen": ("C", False, False), "learner": ("L", False, False), "learner+memory": ("L", True, False),
             "learner+feedback": ("L", False, True)}
    per: Dict[str, List[CaseResult]] = {k: [] for k in names}
    for s in seeds:
        cases = generate_dataset(world, n, s)
        for label, (system, memory, feedback) in names.items():
            if label == "frozen":                               # the frozen copy of the LEARNER: same bandit policy, learning off
                agent = Agent(expert_model(), None, InfoGainPolicy(random.Random(s)), learn=False, today=cases[0].today)
                per[label] += [score_agent(agent, c, world, i, s, approve) for i, c in enumerate(cases)]
            else:
                per[label] += run_system(system, cases, world, s, approve, memory, feedback)
    curve: Dict[str, Any] = {}
    for label, res in per.items():
        rows = []
        for start in range(0, n, window):
            block = [r for k in range(len(seeds)) for r in res[k * n + start: k * n + start + window]]
            rows.append({"from": start, "resolution": sum(bool(r.resolved) for r in block) / len(block),
                         "top1": sum(r.top1 for r in block) / len(block), "good": sum(_good(r) for r in block) / len(block),
                         "steps": sum(r.steps or 0 for r in block) / len(block)})
        curve[label] = rows
    rng = random.Random(sum(seeds))
    diffs: Dict[str, Any] = {}
    for label in ("learner", "learner+memory", "learner+feedback"):
        diffs[label] = {
            "resolution": dict(zip(("mean", "low", "high"), paired_difference([float(bool(r.resolved)) for r in per[label]],
                                                                               [float(bool(r.resolved)) for r in per["frozen"]], rng))),
            "top1": dict(zip(("mean", "low", "high"), paired_difference([r.top1 for r in per[label]], [r.top1 for r in per["frozen"]], rng))),
            "good": dict(zip(("mean", "low", "high"), paired_difference([_good(r) for r in per[label]], [_good(r) for r in per["frozen"]], rng))),
            "steps": dict(zip(("mean", "low", "high"), paired_difference([float(r.steps or 0) for r in per[label]],
                                                                         [float(r.steps or 0) for r in per["frozen"]], rng)))}
    return {"n": n, "seeds": list(seeds), "window": window, "curve": curve, "learner_minus_frozen": diffs}


def drift(before: WorldConfig, after: WorldConfig, n: int, at: int, seeds: Sequence[int], window: int, approve: bool) -> Dict[str, Any]:
    """The optional drift test: one stream whose world changes at case `at` (here DEV becomes TEST, so response codes, routing and the wait
    time change under the agent). Three agents see the same stream: a frozen one, the outcome learner and the learner with engineer
    feedback. Reported per window, and as the paired difference to the frozen agent over the cases AFTER the change."""
    if not 0 < at < n or at % window or n % window:
        raise ValueError("the change must fall on a window boundary inside the stream")
    names = {"frozen": (False, False), "learner": (True, False), "learner+feedback": (True, True)}
    per: Dict[str, List[CaseResult]] = {k: [] for k in names}
    for s in seeds:
        cases = list(generate_dataset(before, at, s)) + list(generate_dataset(after, n - at, s + 100))
        worlds = [before] * at + [after] * (n - at)
        for label, (learn, feedback) in names.items():
            agent = Agent(expert_model(), None, InfoGainPolicy(random.Random(s)), learn=learn, today=cases[0].today)
            per[label] += [score_agent(agent, c, worlds[i], i, s, approve, None, feedback) for i, c in enumerate(cases)]
    curve: Dict[str, Any] = {}
    for label, res in per.items():
        rows = []
        for start in range(0, n, window):
            block = [r for k in range(len(seeds)) for r in res[k * n + start: k * n + start + window]]
            rows.append({"from": start, "good": sum(_good(r) for r in block) / len(block), "top1": sum(r.top1 for r in block) / len(block),
                         "resolution": sum(bool(r.resolved) for r in block) / len(block)})
        curve[label] = rows
    after_idx = [k * n + i for k in range(len(seeds)) for i in range(at, n)]
    rng = random.Random(sum(seeds) + at)
    diffs = {label: {m: dict(zip(("mean", "low", "high"), paired_difference([f(per[label][i]) for i in after_idx], [f(per["frozen"][i]) for i in after_idx], rng)))
                     for m, f in (("good", _good), ("top1", lambda r: r.top1), ("resolution", lambda r: float(bool(r.resolved))))}
             for label in ("learner", "learner+feedback")}
    return {"n": n, "at": at, "window": window, "seeds": list(seeds), "before": before.name, "after": after.name, "curve": curve, "after_minus_frozen": diffs}


ROBUSTNESS_KINDS = ("fields", "elapsed", "reply")


def robustness(world: WorldConfig, n: int, seed: int, rates: Sequence[float], approve: bool, kind: str = "fields") -> Dict[str, Any]:
    """Accuracy and outcomes as evidence goes missing, three ways:
    fields   each droppable optional request field is dropped with chance p. The world lets noise drop only fields no class
             depends on, so a flat result is expected (dropping a mandatory field would be a class 2 fault, not noise).
    elapsed  the recorded elapsed time is unknown with chance p (latency separates a slow reply from an instant one).
    reply    the log lost the whole reply with chance p: the agent is shown a request with no response and no time, while the
             switch still behaves according to the real case. This is the severe one; probes are how the agent can recover."""
    if kind not in ROBUSTNESS_KINDS:
        raise ValueError(f"unknown robustness kind {kind!r}")
    rows = []
    for p in rates:
        params = Params(p_drop_each=p) if kind == "fields" else Params(p_hide_elapsed=p) if kind == "elapsed" else Params()
        cases = generate_dataset(world, n, seed, params)
        rng = random.Random(seed * 7919 + int(p * 1000))
        views = [lose_reply(original_trace(c)) if kind == "reply" and rng.random() < p else None for c in cases]
        row: Dict[str, Any] = {"p_missing": p}
        for name in ("A", "B", "C"):
            res = run_system(name, cases, world, seed, approve, views=views)
            row[name] = {"top1": sum(r.top1 for r in res) / n}
            if name == "C":
                row[name]["resolution"] = sum(bool(r.resolved) for r in res) / n
                row[name]["good"] = sum(_good(r) for r in res) / n
        rows.append(row)
    return {"n": n, "kind": kind, "rows": rows}


def novelty(world: WorldConfig, n: int, seed: int, approve: bool) -> Dict[str, Any]:
    """The frozen agent: how often does it call an ordinary case novel (false alarm), and how often a novelty injection?"""
    ordinary = generate_dataset(world, n, seed)
    injected = generate_novel_cases(world, n, seed)
    agent = Agent(expert_model(), None, FixedOrderPolicy(), learn=False, today=ordinary[0].today)

    def share_called_novel(cases: Sequence[Case]) -> float:
        called = 0
        for i, c in enumerate(cases):
            env = Environment(Switch(c, world, random.Random(i), SwitchParams()), ApprovalGate(APPROVER if approve else None))
            called += bool(agent.handle(env).novel)
        return called / len(cases)

    return {"n": n, "false_alarm": share_called_novel(ordinary), "detection": share_called_novel(injected)}


@dataclass(frozen=True)
class Config:
    n: int = 600                              # cases per table
    stream: int = 1000                        # cases per learning-curve stream
    stream_seeds: Tuple[int, ...] = (3001, 3002, 3003, 3004, 3005)       # fresh seeds, not used during development (1001-1005 and 2001
                                                                         # were looked at before the feedback learner was designed: retired)
    table_seed: int = 4001
    window: int = 100
    rates: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    drift_n: int = 1000                       # cases in the drift stream
    drift_at: int = 400                       # the world changes (DEV to TEST) before this case


def run_all(config: Config = Config(), worlds: Sequence[WorldConfig] = (DEV_WORLD, TEST_WORLD),
            progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    say = progress or (lambda s: None)
    out: Dict[str, Any] = {"config": {"n": config.n, "stream": config.stream, "stream_seeds": list(config.stream_seeds),
                                      "table_seed": config.table_seed, "window": config.window, "rates": list(config.rates),
                                      "drift_n": config.drift_n, "drift_at": config.drift_at}, "worlds": {}}
    for world in worlds:
        res: Dict[str, Any] = {}
        for approve in (True, False):
            key = "approver_yes" if approve else "approver_none"
            say(f"{world.name}: systems ({key})")
            res[key] = systems_table(world, config.n, config.table_seed, approve)
        say(f"{world.name}: learning curve")
        res["learning_curve"] = learning_curve(world, config.stream, config.stream_seeds, config.window, True)
        for kind in ROBUSTNESS_KINDS:
            say(f"{world.name}: robustness ({kind})")
            res["robustness_" + kind] = robustness(world, config.n, config.table_seed, config.rates, True, kind)
        say(f"{world.name}: novelty")
        res["novelty"] = novelty(world, config.n, config.table_seed, True)
        out["worlds"][world.name] = res
    say("drift: DEV becomes TEST mid-stream")
    out["drift"] = drift(DEV_WORLD, TEST_WORLD, config.drift_n, config.drift_at, config.stream_seeds, config.window, True)
    return out


# ------------------------------------------------------------------------------------------------------ the report
def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _ci(d: Dict[str, float]) -> str:
    return f"{100 * d['mean']:.1f}% [{100 * d['low']:.1f}, {100 * d['high']:.1f}]"


def format_report(results: Dict[str, Any]) -> str:
    cfg = results["config"]
    lines = ["# Evaluation results", "",
             f"Generated by `python -m iso8583_agent.evaluate`. {cfg['n']} cases per table, learning-curve streams of {cfg['stream']} cases "
             f"over seeds {cfg['stream_seeds']}. Brackets are bootstrap 95% intervals over cases.", "",
             "A = response-code lookup, B = rules only (both diagnose only), C = full agent with a fixed probe order and no learning, "
             "L = learning agent (bandit policy, outcome learning), L+memory adds case memory. Classes are balanced, so the share of "
             "classes with a fix (1 to 4, 9, 10) bounds the plain resolution rate. So three more columns: **resolved (fixable classes)** is resolution over the "
             "fixable classes only; **handed over right** is, over the other classes (5 to 8, which only a person can fix), the share that ended escalated with the "
             "right cause named (a case that resolved itself counts 0 here); **good outcome** is resolved, or escalated with the right cause (tie-aware credit).", ""]
    for world, res in results["worlds"].items():
        lines += [f"## {world.upper()} world", ""]
        for key, title in (("approver_yes", "A human approves every high-risk action"), ("approver_none", "No approver (autonomous actions only)")):
            lines += [f"### Systems: {title}", "", "| system | top-1 | top-3 | resolved | resolved (fixable classes) | handed over right (other classes) | good outcome | steps | escalated | novel |", "|---|---|---|---|---|---|---|---|---|---|"]
            for name, s in res[key].items():
                acts = "resolution" in s
                lines.append(f"| {name} | {_ci(s['top1'])} | {_ci(s['top3'])} | {_ci(s['resolution'])} | {_ci(s['fixable_resolution'])} | {_ci(s['handover'])} | "
                             f"{_ci(s['good_outcome'])} | {s['steps']:.2f} | {_pct(s['escalated'])} | {_pct(s['novel'])} |" if acts else
                             f"| {name} | {_ci(s['top1'])} | {_ci(s['top3'])} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            lines.append("")
        c = res["approver_yes"]["C"]
        lines += ["### Per class, agent C (human approves)", "", "| class | support | recall | precision | resolved |", "|---|---|---|---|---|"]
        for name, v in c["per_class"].items():
            lines.append(f"| {name} | {v['support']} | {_pct(v['recall'])} | {_pct(v['precision'])} | {_pct(v['resolved'])} |")
        lines += ["", f"Class 1 resolved by whether the faulty field can be located: {c['class1_by_locatable']}", ""]
        lc = res["learning_curve"]
        cols = ("frozen", "learner", "learner+memory", "learner+feedback")
        lines += [f"### Learning curve ({lc['n']} cases per stream, {len(lc['seeds'])} streams, windows of {lc['window']}): good outcome (resolved, or handed over with the right cause)", "",
                  "| from case | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for i, row in enumerate(lc["curve"]["frozen"]):
            lines.append(f"| {row['from']} | " + " | ".join(_pct(lc["curve"][c][i]["good"]) for c in cols) + " |")
        d = lc["learner_minus_frozen"]
        lines += ["", "Paired difference over all cases (each learner minus the frozen copy of the same agent):", ""]
        for label, v in d.items():
            lines.append(f"* {label}: good outcome {_ci(v['good'])}, resolution {_ci(v['resolution'])}, top-1 {_ci(v['top1'])}, steps per case "
                         f"{v['steps']['mean']:+.2f} [{v['steps']['low']:+.2f}, {v['steps']['high']:+.2f}]")
        for kind, title, note in (
                ("fields", "optional request fields missing",
                 "The world's noise policy lets noise drop only fields that no class depends on (14, 18, 22, 25), because dropping a mandatory field would be a "
                 "class 2 fault, not noise. A flat table is therefore expected: it shows that losing irrelevant fields costs nothing."),
                ("elapsed", "elapsed time unknown", "Latency separates a slow reply from an instant one; the recorded time is hidden with chance p."),
                ("reply", "reply lost from the log",
                 "With chance p the agent is shown the request only (no reply, no time) while the switch still behaves according to the real case. "
                 "The severe test: a lost reply looks like a timeout, and only probing can tell otherwise.")):
            lines += ["", f"### Robustness: {title}", "", note, "",
                      "| p(missing) | A top-1 | B top-1 | C top-1 | C resolved | C good outcome |", "|---|---|---|---|---|---|"]
            for row in res["robustness_" + kind]["rows"]:
                lines.append(f"| {row['p_missing']:.1f} | {_pct(row['A']['top1'])} | {_pct(row['B']['top1'])} | {_pct(row['C']['top1'])} | "
                             f"{_pct(row['C']['resolution'])} | {_pct(row['C']['good'])} |")
        nv = res["novelty"]
        lines += ["", f"### Novelty (frozen agent): ordinary cases called novel {_pct(nv['false_alarm'])}, novelty injections called novel {_pct(nv['detection'])}.", ""]
    dr = results["drift"]
    dcols = ("frozen", "learner", "learner+feedback")
    lines += [f"## Drift: the {dr['before'].upper()} world becomes the {dr['after'].upper()} world at case {dr['at']}", "",
              f"One stream of {dr['n']} cases per seed ({len(dr['seeds'])} seeds), windows of {dr['window']}. Good outcome per window:", "",
              "| from case | " + " | ".join(dcols) + " |", "|---|" + "---|" * len(dcols)]
    for i, row in enumerate(dr["curve"]["frozen"]):
        mark = " (change)" if row["from"] == dr["at"] else ""
        lines.append(f"| {row['from']}{mark} | " + " | ".join(_pct(dr["curve"][c][i]["good"]) for c in dcols) + " |")
    lines += ["", "Paired difference to the frozen agent over the cases after the change:", ""]
    for label, v in dr["after_minus_frozen"].items():
        lines.append(f"* {label}: good outcome {_ci(v['good'])}, top-1 {_ci(v['top1'])}, resolution {_ci(v['resolution'])}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation and write results/evaluation.json and results/REPORT.md")
    parser.add_argument("--quick", action="store_true", help="small sizes, for a smoke run")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    config = Config(n=120, stream=200, stream_seeds=(3001, 3002), window=50, rates=(0.0, 0.3), drift_n=200, drift_at=100) if args.quick else Config()
    started = time.time()
    results = run_all(config, progress=lambda s: print(f"[{time.time() - started:5.0f}s] {s}", flush=True))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(results, indent=1))
    (out / "REPORT.md").write_text(format_report(results))
    print(f"wrote {out / 'evaluation.json'} and {out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
