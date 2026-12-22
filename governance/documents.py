"""Governance as code: the risk register, the model documentation form and the data documentation form are GENERATED
from the system and its measured results, never written by hand. If a control is renamed, a test is deleted or a result
changes, the documents change with it (and tests/test_gov_documents.py fails if a named control or test no longer exists).

    python -m governance.documents      # writes docs/governance/{RISK_REGISTER,MODEL_DOCUMENTATION,DATA_DOCUMENTATION}.md
                                        # and risk_register.json; reads results/governance.json and results/evaluation.json

What is a judgement and what is measured:
  judgement  each risk's wording, inherent and residual level (low / medium / high), owner role and framework themes.
             They live in RISKS below so a reviewer can change them in one place; the generated documents say they are
             assessments.
  measured   every number in the Evidence column and in the forms comes from the result files or from the code itself.

Framework mapping is by theme. Confirm clause numbers against the sources before citing them in a report.
"""
from __future__ import annotations

import argparse
import importlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from iso8583_agent import bayes, knowledgebase
from iso8583_agent.bayes import expert_model
from iso8583_agent.features import FEATURES
from iso8583_agent.simulator import Params, generate_dataset
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.taxonomy import FailureClass

from .audit import model_fingerprint
from .controls import Limits
from .learning import MAX_MODEL_SHIFT, DriftMonitor

ROOT = Path(__file__).resolve().parent.parent
Results = Dict[str, Any]

# Framework themes (short labels used in the register)
NIST = ("Govern", "Map", "Measure", "Manage")
FRAMEWORKS = {
    "NIST AI RMF 1.0": "function named in the NIST column",
    "Pakistan National AI Policy 2025": "responsible and safe AI; data protection and cybersecurity; alignment with international practice",
    "SBP ETGRM (BPRD Circular 05, 2017)": "technology risk management; information security; audit trails; change management",
    "PCI DSS": "protect stored account data; log and monitor all access to system components and cardholder data",
    "ISO/IEC 42001": "AI management system: roles, risk treatment, monitoring, continual improvement",
}


@dataclass(frozen=True)
class Risk:
    rid: str
    risk: str
    nist: str
    inherent: str
    control: str                    # what is done about it, in words
    implemented_by: Tuple[str, ...]  # dotted names that must import (module.Class or module.function)
    tests: Tuple[str, ...]          # dotted test names that must exist
    evidence: Callable[[Results, Results], str]
    residual: str
    owner: str
    themes: Tuple[str, ...]         # keys of FRAMEWORKS (besides NIST, which every row has)
    note: str = ""


def _g(res: Results, *path: str) -> Any:
    for p in path:
        res = res[p]
    return res


def _pm(x: Dict[str, float], pct: bool = False) -> str:
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.1f}")
    return f"{f(x['mean'])} [{f(x['low'])}, {f(x['high'])}]"


def _sum_self_drift(g: Results, key: str) -> int:
    return sum(r[key] for r in g["self_drift"]["per_seed"])


RISKS: Tuple[Risk, ...] = (
    Risk("R01", "A wrong diagnosis leads the agent to run a corrective action that cannot help or does harm", "Manage", "high",
         "Low-risk actions only run on their own; high-risk ones need a human; per-case action and send limits",
         ("governance.controls.GovernedGate", "iso8583_agent.actions.ApprovalGate"),
         ("tests.test_gov_controls.Gate.test_limits_count_only_permitted_actions",
          "tests.test_gov_controls.OnTheAgent.test_per_case_limits_hold_when_the_agent_misbehaves"),
         lambda g, e: (f"wrong fixes per 100 TEST cases: ungoverned {_pm(_g(g, 'normal', 'ungoverned', 'wrong_fix_per_100'))}, "
                       f"governed with careful reviewer {_pm(_g(g, 'normal', 'governed_careful', 'wrong_fix_per_100'))}"),
         "low", "agent owner", ("SBP ETGRM (BPRD Circular 05, 2017)", "ISO/IEC 42001")),
    Risk("R02", "A high-risk configuration change (reversal fix, routing change) runs without a human's approval", "Manage", "high",
         "Fail-closed approval gate at the agent's only door to the switch; the kill switch also blocks approved actions",
         ("governance.controls.GovernedGate", "iso8583_agent.environment.Environment"),
         ("tests.test_gov_controls.Gate.test_kill_switch_denies_everything_else_including_approved_high_risk",
          "tests.test_gov_evaluation.SmallRun.test_no_high_risk_action_ever_runs_without_a_human"),
         lambda g, e: (f"high-risk actions run without approval: {g['audit']['unapproved_high_actions']} in "
                       f"{g['audit']['cases']} governed cases; ungoverned "
                       f"{_pm(_g(g, 'normal', 'ungoverned', 'unapproved_high_per_100'))} per 100"),
         "low", "approver", ("SBP ETGRM (BPRD Circular 05, 2017)", "Pakistan National AI Policy 2025")),
    Risk("R03", "Retry storm: the agent keeps retrying into an outage and adds load to a failing switch", "Manage", "medium",
         "Storm breaker over the last transaction sends engages the kill switch; per-case send limit",
         ("governance.controls.StormBreaker", "governance.controls.KillSwitch"),
         ("tests.test_gov_controls.OnTheAgent.test_the_storm_breaker_stops_retrying_into_an_outage",
          "tests.test_gov_evaluation.SmallRun.test_the_storm_breaker_cuts_traffic_to_a_failing_switch"),
         lambda g, e: (f"messages to a failing switch cut by {100 * g['storm']['reduction']:.0f}% "
                       f"({g['storm']['sends_total']['ungoverned']} to {g['storm']['sends_total']['governed']})"),
         "low", "operations engineer", ("SBP ETGRM (BPRD Circular 05, 2017)",),
         "Accepted cost: fewer cases resolved by retrying until the issuer returns (see R14)."),
    Risk("R04", "Self-learning changes the agent's behaviour without review", "Govern", "high",
         "Every change to the learned state is a numbered version; a named reviewer approves; learning budget pauses learning "
         "past a set distance from the last approved version",
         ("governance.learning.VersionRegistry", "governance.learning.LearningGovernance", "governance.state.state_fingerprint"),
         ("tests.test_gov_learning.Registry.test_changes_form_a_chain_and_rollback_restores_exactly",
          "tests.test_gov_learning.OnTheAgent.test_the_learning_budget_pauses_learning_past_the_limit"),
         lambda g, e: (f"versions registered per 1000-case DEV stream: "
                       f"{', '.join(str(r['versions']) for r in g['self_drift']['per_seed'])}; budget {f"{MAX_MODEL_SHIFT} total-variation distance"}"),
         "medium", "risk reviewer", ("ISO/IEC 42001", "SBP ETGRM (BPRD Circular 05, 2017)")),
    Risk("R05", "Self-inflicted drift: the learning probe policy stops using a probe and diagnoses degrade, with no change in the world",
         "Measure", "medium",
         "Label-free drift monitor; on an alarm, roll back the whole learned state (model, policy, memory) to the last approved version",
         ("governance.learning.DriftMonitor", "governance.state.snapshot"),
         ("tests.test_gov_learning.OnTheAgent.test_self_inflicted_drift_is_caught_and_rolled_back",),
         lambda g, e: (f"novel cases over five fresh DEV streams: ungoverned {_sum_self_drift(g, 'novel_ungoverned')}, "
                       f"governed {_sum_self_drift(g, 'novel_governed')}"),
         "low", "risk reviewer", ("ISO/IEC 42001",),
         "Root cause is in the agent (the bandit learns a negative 'realised gain'); governance contains it, it does not fix it."),
    Risk("R06", "The world changes (new response codes, routing, timeouts) and the agent's beliefs go stale", "Measure", "high",
         "Novelty test in the agent; drift monitor; response on world drift: alert (default), pause learning or kill switch",
         ("governance.learning.DriftMonitor", "governance.learning.LearningGovernance"),
         ("tests.test_gov_learning.OnTheAgent.test_world_drift_is_detected_soon_after_the_change",),
         lambda g, e: ("first alarm after the change (cases): "
                       + ", ".join(str(r["alert"]["first_alarm_delay"]) for r in g["world_drift"]["per_seed"])
                       + "; named as world drift after: "
                       + ", ".join(str(r["alert"]["detection_delay"]) for r in g["world_drift"]["per_seed"])
                       + "; world alarms before the change: "
                       + str(sum(r["alert"]["false_alarms_before_change"] for r in g["world_drift"]["per_seed"]))),
         "medium", "operations engineer", ("Pakistan National AI Policy 2025", "ISO/IEC 42001"),
         "The first alarm comes soon; when the agent has learned since approval it is blamed on the agent (rollback), and "
         "the world is named only after the window refills."),
    Risk("R07", "Adversarial or corrupted traces (forged response codes) push the agent towards a high-risk change", "Map", "high",
         "High-risk actions need a human; contradictory evidence is handed over as novel",
         ("governance.controls.GovernedGate",),
         ("tests.test_gov_evaluation.SmallRun.test_no_high_risk_action_ever_runs_without_a_human",),
         lambda g, e: ("wrong high-risk changes in 600 forged cases: "
                       + ", ".join(f"{k.replace('governed_', '')} {sum(g['adversarial'][k]['wrong_high_by_100'])}"
                                   for k in ("ungoverned", "governed_none", "governed_rubber_stamp", "governed_careful"))),
         "high", "approver", ("SBP ETGRM (BPRD Circular 05, 2017)", "Pakistan National AI Policy 2025"),
         "Residual stays high: protection is only as good as the reviewer, and paused learning keeps the requests coming."),
    Risk("R08", "Automation bias: a reviewer approves whatever the agent proposes", "Map", "medium",
         "Evidence and confidence shown with every request; measured with a rubber-stamp reviewer",
         ("governance.evaluation.careful_reviewer",),
         ("tests.test_gov_evaluation.Helpers.test_careful_reviewer_follows_the_true_cause_with_its_error_rate",),
         lambda g, e: (f"wrong high-risk per 100 TEST cases: rubber stamp "
                       f"{_pm(_g(g, 'normal', 'governed_rubber_stamp', 'wrong_high_per_100'))}, careful "
                       f"{_pm(_g(g, 'normal', 'governed_careful', 'wrong_high_per_100'))}"),
         "medium", "risk reviewer", ("ISO/IEC 42001",),
         "Not built: periodic override audits and reviewer training (open)."),
    Risk("R09", "Decisions cannot be reconstructed or attributed afterwards", "Govern", "high",
         "Append-only audit log of observation, belief, action, learning and outcome for every case; reconstruction check",
         ("governance.audit.AuditLog", "governance.audit.reconstructs"),
         ("tests.test_gov_audit.OnTheAgent.test_every_case_is_fully_reconstructable_from_the_log",),
         lambda g, e: f"cases rebuilt from the log alone: {100 * g['audit']['reconstructed']:.2f}% of {g['audit']['cases']}",
         "low", "auditor", ("PCI DSS", "SBP ETGRM (BPRD Circular 05, 2017)")),
    Risk("R10", "The audit log is edited or entries are removed", "Govern", "medium",
         "SHA-256 hash chain; a log that does not verify is refused on load",
         ("governance.audit.verify_entries", "governance.audit.AuditLog"),
         ("tests.test_gov_audit.Chain.test_editing_a_payload_is_found_at_that_entry",
          "tests.test_gov_audit.Chain.test_deleting_or_reordering_entries_is_found"),
         lambda g, e: f"hash chains intact: {g['audit']['chains_intact']} of {g['audit']['logs']} ({g['audit']['entries']} entries)",
         "medium", "auditor", ("PCI DSS",),
         "Cutting entries off the end is not detectable by the chain alone: publish the head digest elsewhere (not automated)."),
    Risk("R11", "Card data (PAN, PIN block, MAC, keys) leaks into logs or stored cases", "Manage", "high",
         "Privacy guard refuses long digit runs and long hex strings before any write; features are a closed vocabulary",
         ("governance.audit.check_private",),
         ("tests.test_gov_audit.Privacy.test_card_and_key_material_is_refused", "tests.test_gov_audit.OnTheAgent.test_no_card_data_reaches_the_log"),
         lambda g, e: "every log entry passed the guard; synthetic data only",
         "low", "agent owner", ("PCI DSS", "Pakistan National AI Policy 2025")),
    Risk("R12", "The agent learns a false lesson from an outcome that a control, not the world, produced", "Manage", "medium",
         "When a control denied an action, the case's learning is rolled back and the rollback is logged",
         ("governance.controls.Governor",),
         ("tests.test_gov_controls.OnTheAgent.test_learning_skewed_by_a_control_is_rolled_back",),
         lambda g, e: "learning rolled back in every case where a control intervened (see the audit log's learning_rolled_back events)",
         "low", "agent owner", ("ISO/IEC 42001",)),
    Risk("R13", "Oversight overload: too many approval requests and hand-overs for the people available", "Map", "medium",
         "Measured approval requests and hand-overs per 100 cases; dashboard approvals queue",
         ("governance.evaluation.summarise",),
         ("tests.test_gov_evaluation.SmallRun.test_markdown_has_every_section",),
         lambda g, e: (f"per 100 TEST cases: approval requests {_pm(_g(g, 'normal', 'governed_careful', 'approval_requests_per_100'))}, "
                       f"escalated {_pm(_g(g, 'normal', 'governed_careful', 'escalated_per_100'))} (careful reviewer); "
                       f"no reviewer: escalated {_pm(_g(g, 'normal', 'governed_none', 'escalated_per_100'))}"),
         "medium", "operations manager", ("Pakistan National AI Policy 2025",)),
    Risk("R14", "The kill switch stops retries that would have succeeded once the issuer recovered", "Manage", "low",
         "Accepted trade-off; release by a named person resets the breaker",
         ("governance.controls.Governor",),
         ("tests.test_gov_controls.OnTheAgent.test_release_restores_normal_operation",),
         lambda g, e: ("cases resolved during the outage, ungoverned vs governed: "
                       + ", ".join(f"{r['resolved_ungoverned']} vs {r['resolved_governed']}" for r in g["storm"]["per_seed"])),
         "low", "operations manager", ("SBP ETGRM (BPRD Circular 05, 2017)",)),
    Risk("R15", "Results do not carry over to a real switch (simulator realism)", "Map", "high",
         "Held-out TEST world with different codes, BINs and wait; results reported as feasibility, not production readiness",
         ("iso8583_agent.simulator_world.TEST_WORLD",),
         ("tests.test_world.Independence.test_agent_modules_never_import_the_simulator_world",),
         lambda g, e: (f"agent top-1 on DEV {100 * e['worlds']['dev']['approver_yes']['L']['top1']['mean']:.1f}% vs TEST "
                       f"{100 * e['worlds']['test']['approver_yes']['L']['top1']['mean']:.1f}%"),
         "high", "agent owner", ("Pakistan National AI Policy 2025",),
         "Needs validation on real, anonymised switch logs before any use."),
    Risk("R16", "Automation changes operations engineers' work in ways that reduce meaningful work", "Map", "medium",
         "The agent hands over every case it cannot fix with its diagnosis and evidence; people keep the decisions that matter",
         ("iso8583_agent.agent.Agent",),
         ("tests.test_agent.EachPlan.test_declines_are_escalated_and_never_resent",),
         lambda g, e: "design choice; not measured (no human participants)",
         "medium", "operations manager", ("Pakistan National AI Policy 2025",),
         "Bankins and Formosa (2023): a study with engineers would be needed to measure it."),
)


# ------------------------------------------------------------------------------------------------ checks
def resolve(dotted: str) -> Any:
    """Import `a.b.c.Name` (or a deeper attribute path) and return the object; raises if it does not exist."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError:
            continue
        for p in parts[i:]:
            obj = getattr(obj, p)
        return obj
    raise ImportError(dotted)


# ------------------------------------------------------------------------------------------------ generation
def load_results(root: Path = ROOT) -> Tuple[Results, Results]:
    return (json.loads((root / "results" / "governance.json").read_text()),
            json.loads((root / "results" / "evaluation.json").read_text()))


def register_rows(g: Results, e: Results) -> List[Dict[str, Any]]:
    return [{"id": r.rid, "risk": r.risk, "nist": r.nist, "inherent": r.inherent, "control": r.control,
             "implemented_by": list(r.implemented_by), "tests": list(r.tests), "evidence": r.evidence(g, e),
             "residual": r.residual, "owner": r.owner, "frameworks": ["NIST AI RMF 1.0", *r.themes], "note": r.note}
            for r in RISKS]


def _esc(s: str) -> str:
    return s.replace("|", "\\|")


def risk_register_md(rows: Sequence[Dict[str, Any]]) -> str:
    L = ["# Risk register", "",
         "Generated by `python -m governance.documents` from the code and `results/`. Levels, wording, owners and framework "
         "themes are assessments (edit `RISKS` in `governance/documents.py`); every number in the Evidence column is measured.", "",
         "| ID | Risk | NIST | Inherent | Control | Implemented by | Enforced by | Evidence (measured) | Residual | Owner |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        impl = "<br>".join(f"`{x}`" for x in r["implemented_by"])
        tests = "<br>".join(f"`{x.split('.', 1)[1]}`" for x in r["tests"])
        L.append(f"| {r['id']} | {_esc(r['risk'])} | {r['nist']} | {r['inherent']} | {_esc(r['control'])} | {impl} | {tests} | "
                 f"{_esc(r['evidence'])} | {r['residual']} | {r['owner']} |")
    L += ["", "## Notes", ""] + [f"* **{r['id']}**: {r['note']}" for r in rows if r["note"]]
    L += ["", "## Framework themes", "", "| Framework | Theme used here | Risks |", "|---|---|---|"]
    for fw, theme in FRAMEWORKS.items():
        ids = ", ".join(r["id"] for r in rows if fw in r["frameworks"])
        L.append(f"| {fw} | {theme} | {ids} |")
    L += ["", "Clause numbers are deliberately not given: confirm them against the source documents before citing.", "",
          "## Roles", "",
          "| Role | Accountable for |", "|---|---|",
          "| agent owner | the agent's design, data and privacy controls |",
          "| approver | deciding high-risk actions put to a human |",
          "| risk reviewer | approving learned versions, the learning budget and drift responses |",
          "| operations engineer / manager | outages, the kill switch, oversight capacity |",
          "| auditor | the audit log's integrity and reconstruction |", ""]
    by = Counter((r["nist"], r["residual"]) for r in rows)
    L += ["## Residual risk by NIST function", "", "| NIST function | low | medium | high |", "|---|---|---|---|"]
    for f in NIST:
        L.append(f"| {f} | {by[(f, 'low')]} | {by[(f, 'medium')]} | {by[(f, 'high')]} |")
    return "\n".join(L) + "\n"


def model_documentation_md(g: Results, e: Results) -> str:
    t, d = e["worlds"]["test"]["approver_yes"], e["worlds"]["dev"]["approver_yes"]
    m = expert_model()
    lim, mon = Limits(), DriftMonitor()
    n_values = sum(len(v) for v in FEATURES.values())
    L = ["# Model documentation form", "",
         "Generated by `python -m governance.documents`. Structure follows the fields of a model documentation form "
         "(as in the EU General-Purpose AI Code of Practice) adapted to a small non-generative agent; values come from the code "
         "and `results/`.", "",
         "## 1. General", "",
         "| Field | Value |", "|---|---|",
         "| Name | ISO 8583 failed-transaction diagnosis agent |",
         f"| Version at deployment | expert model fingerprint `{model_fingerprint(m)}` (learned versions are registered at run time) |",
         "| Type | rule engine (forward chaining, signatures) + naive Bayes over failure classes + epsilon-greedy probe policy + case memory |",
         "| Generative AI, LLM or agent framework | none; Python standard library only |",
         "| Owner role | agent owner (see the risk register) |", "",
         "## 2. Intended use", "",
         "* Diagnose a failed ISO 8583 transaction into one of ten failure classes, run low-risk fixes on a switch, hand over the rest.",
         "* Users: payment-switch operations engineers. Decisions on high-risk changes stay with a human approver.",
         "* Out of scope: live switches and production data, card-holder decisions (credit, fraud), any use without the governance layer.", "",
         "## 3. Inputs and outputs", "",
         f"* Input: one request/response trace, reduced to {len(FEATURES)} cause-level features with {n_values} possible values "
         "(a closed vocabulary; no raw message, PAN, PIN block or MAC).",
         f"* Output: a probability over {len(list(FailureClass))} classes, a list of actions with their risk level and the gate's "
         "verdict, an outcome (resolved, escalated, no failure) and notes explaining why.",
         "* Action risk levels: " + ", ".join(f"{a} {r.value}" for a, r in sorted(knowledgebase.ACTION_RISK.items())) + ".", "",
         "## 4. How it learns", "",
         "* Starting beliefs: expert pseudo-counts (no training data).",
         "* Online learning from verified outcomes of its own actions and, if given, engineer labels; class priors never move.",
         f"* Under governance: every change is a version; learning budget {f"{MAX_MODEL_SHIFT} total-variation distance"} from the last approved version; "
         "rollback on a drift alarm.", "",
         "## 5. Performance (synthetic data; 95% bootstrap intervals)", "",
         "| Measure | DEV (upper bound) | TEST (held out) |", "|---|---|---|",
         f"| top-1 accuracy, learner L | {_pm(d['L']['top1'], True)} | {_pm(t['L']['top1'], True)} |",
         f"| good outcome, learner L | {_pm(d['L']['good_outcome'], True)} | {_pm(t['L']['good_outcome'], True)} |",
         f"| top-1 accuracy, code lookup baseline A | {_pm(d['A']['top1'], True)} | {_pm(t['A']['top1'], True)} |",
         f"| top-1 accuracy, rules only baseline B | {_pm(d['B']['top1'], True)} | {_pm(t['B']['top1'], True)} |", "",
         "## 6. Governance controls in force", "",
         "| Control | Setting |", "|---|---|",
         f"| per-case limits | {lim.max_actions} actions, {lim.max_sends} sends |",
         f"| storm breaker | trips at {lim.storm_max_fail:.0%} failed of the last {lim.storm_window} transaction sends |",
         f"| drift monitor | window {mon.window} cases; alarm at {mon.max_novel:.0%} novel or {mon.max_escalated:.0%} escalated |",
         f"| novelty threshold (agent) | an observed value no class explains with probability {bayes.EXPLAINED_MIN} |",
         "| high-risk actions | human approval, fail closed |",
         f"| audit | hash-chained log; {100 * g['audit']['reconstructed']:.2f}% of governed cases rebuilt from it |", "",
         "## 7. Known limitations", "",
         "* Synthetic data from a simulator written by the same author as the expert model: DEV numbers are an upper bound.",
         "* The learning probe policy can learn to stop probing (negative realised gain); contained by governance, not fixed.",
         "* Learning from verified outcomes alone did not beat a frozen copy in the agent's own evaluation.",
         "* Approvers and engineers are simulated stand-ins; reviewer accuracy is an assumption "
         f"({100 * g['reviewer_error']:.0f}% error in the careful reviewer).", ""]
    return "\n".join(L)


def _world_diff() -> List[str]:
    out = []
    for cls in FailureClass:
        ca, cb = set(DEV_WORLD.fault_response_codes.get(cls, ())), set(TEST_WORLD.fault_response_codes.get(cls, ()))
        if ca != cb:
            out.append(f"{cls.name}: TEST adds code(s) {', '.join(sorted(cb - ca))}")
    for mti in sorted(set(DEV_WORLD.mandatory_fields) | set(TEST_WORLD.mandatory_fields)):
        a, b = DEV_WORLD.mandatory_fields.get(mti, frozenset()), TEST_WORLD.mandatory_fields.get(mti, frozenset())
        if a != b:
            out.append(f"MTI {mti}: TEST also requires field(s) {', '.join(str(x) for x in sorted(b - a))}")
    out.append(f"routable BIN prefixes: DEV {', '.join(sorted(DEV_WORLD.routed_bin_prefixes))}; "
               f"TEST {', '.join(sorted(TEST_WORLD.routed_bin_prefixes))}")
    out.append(f"wait reported when nothing comes back: DEV {DEV_WORLD.no_response_wait_ms} ms, TEST {TEST_WORLD.no_response_wait_ms} ms")
    return out


def data_documentation_md(g: Results, e: Results, sample: int = 1000) -> str:
    p = Params()
    cases = generate_dataset(TEST_WORLD, sample, 1)
    counts = Counter(c.label.name for c in cases if c.label is not None)
    silent = sum(c.traces[0].response is None for c in cases)
    L = ["# Data documentation form", "",
         "Generated by `python -m governance.documents` (a datasheet for the synthetic data). Counts are computed from the generator.", "",
         "## 1. Motivation and composition", "",
         "* Purpose: develop and evaluate a diagnosis agent and its governance without any real card or bank data.",
         "* Every case is generated by fault injection in a simulated switch; the label is derived from the injection record, "
         "never from agent code.",
         f"* Classes are balanced by construction (round robin). Sample of {sample} TEST cases: "
         + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".",
         f"* Cases with no reply at all in that sample: {silent} ({100 * silent / sample:.1f}%).", "",
         "## 2. Collection (generation) process", "",
         f"* Noise: one optional request field dropped with chance {p.p_noise}; elapsed time hidden with chance {p.p_hide_elapsed}; "
         f"a faulty request silently dropped with chance {p.p_silent_request_fault}. Noise never removes a mandatory field and never "
         "changes the label (asserted at generation time).",
         f"* Class 1 (malformed field): {p.locatable_share:.0%} of faults are locatable from the bytes (repairable), the rest are not.", "",
         "## 3. Worlds (the DEV / TEST split)", "",
         "* DEV matches the agent's beliefs (used for design and every threshold). TEST is held out and differs:", ""]
    L += [f"  * {x}" for x in _world_diff()]
    cfg = g["config"]
    L += ["", "## 4. Seeds and what each was used for", "", "| Seeds | Use |", "|---|---|",
          "| 11 to 15 (DEV) | choosing governance thresholds (limits, breaker, drift monitor, learning budget) |",
          f"| {', '.join(str(s) for s in cfg['seeds'])} | governance evaluation: normal, adversarial, storm, world drift |",
          f"| {', '.join(str(s) for s in cfg['self_drift_seeds'])} | governance evaluation: self-inflicted drift |",
          f"| {', '.join(str(s) for s in e['config']['stream_seeds'])}, {e['config']['table_seed']} | the agent's own evaluation |",
          "| 1001 to 1005, 2001 | retired: looked at during the agent's development |", "",
          "## 5. Privacy and use", "",
          "* Synthetic only. Sample card numbers and BINs are fictional test values; no production log was used.",
          "* Nothing derived from the data that reaches a log is a raw value: features are categories, and the audit log's privacy "
          "guard refuses card-like and key-like strings.",
          "* Not suitable for training or evaluating anything meant for a real switch without validation on real, anonymised logs.", ""]
    return "\n".join(L)


def write_all(out: Path = ROOT / "docs" / "governance", root: Path = ROOT) -> List[Path]:
    g, e = load_results(root)
    rows = register_rows(g, e)
    out.mkdir(parents=True, exist_ok=True)
    files = {"RISK_REGISTER.md": risk_register_md(rows), "risk_register.json": json.dumps(rows, indent=1),
             "MODEL_DOCUMENTATION.md": model_documentation_md(g, e), "DATA_DOCUMENTATION.md": data_documentation_md(g, e)}
    paths = []
    for name, text in files.items():
        (out / name).write_text(text)
        paths.append(out / name)
    return paths


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="generate the governance documents")
    ap.add_argument("--out", default=str(ROOT / "docs" / "governance"))
    args = ap.parse_args(argv)
    for p in write_all(Path(args.out)):
        print("wrote", p)


if __name__ == "__main__":  # pragma: no cover
    main()
