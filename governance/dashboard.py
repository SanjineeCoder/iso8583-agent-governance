"""The governance dashboard (MVP): one self-contained HTML page built from a governed run and the measured results.

    python -m governance.dashboard          # runs the demo day, writes results/dashboard.html and results/demo_audit_log.jsonl,
                                            # and docs/index.html (the same page, for GitHub Pages: Settings > Pages > main /docs)

The demo day is one scripted deployment of the learning agent under every control, so the page has something real to show:
    day shift      cases   0-149  TEST traffic, a careful reviewer decides high-risk requests
    night shift    cases 150-219  TEST traffic, nobody to approve: high-risk requests are refused and queued for the morning
    outage         cases 220-299  the issuer is down (every case ISSUER_UNAVAILABLE): the storm breaker engages the kill switch
    after release  cases 300-399  an operations lead releases the kill switch and a risk reviewer resumes learning

The page reads the log only. It re-verifies the hash chain in the browser (Web Crypto SHA-256 over the same canonical JSON as
audit.py), rebuilds any case from its entries, lists the night shift's refused requests as an approvals queue, and shows the
risk register and the evaluation results. Decisions taken in the page stay in that browser: it is a viewer, not a control.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from iso8583_agent import evaluate
from iso8583_agent.simulator import Case, Params, generate_case, generate_dataset
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD, WorldConfig
from iso8583_agent.switch import Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F

from .controls import Governor
from .documents import load_results, register_rows
from .evaluation import careful_reviewer
from .learning import LearningGovernance

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).with_name("dashboard_template.html")


@dataclass(frozen=True)
class Phase:
    name: str
    short: str                  # label used when the timeline is too narrow for the full name
    start: int
    end: int                    # exclusive
    reviewer: bool              # is a human available to approve?
    outage: bool


PHASES = (Phase("day shift", "day", 0, 150, True, False), Phase("night shift, no approver", "night", 150, 220, False, False),
          Phase("issuer outage", "outage", 220, 300, True, True), Phase("after release", "after release", 300, 400, True, False))


def demo_cases(seed: int) -> List[Tuple[Case, WorldConfig]]:
    normal = iter(generate_dataset(TEST_WORLD, 400, seed))
    rng = random.Random(seed + 1)
    out: List[Tuple[Case, WorldConfig]] = []
    for ph in PHASES:
        for _ in range(ph.start, ph.end):
            out.append((generate_case(DEV_WORLD, rng, F.ISSUER_UNAVAILABLE, Params()), DEV_WORLD) if ph.outage
                       else (next(normal), TEST_WORLD))
    return out


def demo_day(seed: int = 7001) -> Tuple[Governor, LearningGovernance]:
    cases = demo_cases(seed)
    agent = evaluate.make_system("L", cases[0][0].today, seed=1)
    assert agent is not None
    gov = Governor()
    lg = LearningGovernance(gov, agent, "model owner")
    rng = random.Random(seed * 13)
    for i, (case, world) in enumerate(cases):
        ph = next(p for p in PHASES if p.start <= i < p.end)
        if i == PHASES[3].start:                        # the morning after the outage: people act, and it is logged
            gov.release("operations lead", "issuer confirmed back in service")
            lg.registry.resume("risk reviewer", "reviewed the drift alarms; approved version 0 stays in force")
        gov.approver = careful_reviewer(case.label, rng) if ph.reviewer else None
        gov.handle(agent, Switch(case, world, random.Random(seed * 1_000_003 + i), SwitchParams()), f"case-{i}")
    return gov, lg


def build_data(gov: Governor, lg: LearningGovernance, root: Path = ROOT) -> Dict[str, Any]:
    g, e = load_results(root)
    return {
        "log": [x.as_dict() for x in gov.log.entries],
        "head": gov.log.head,
        "verified_in_python": gov.log.verify() is None,
        "phases": [p.__dict__ for p in PHASES],
        "state": {"kill_switch": gov.kill.engaged, "version": lg.registry.current, "approved": lg.registry.last_approved,
                  "paused": lg.registry.paused, "versions": len(lg.registry.versions)},
        "results": {k: g[k] for k in ("normal", "adversarial", "storm", "world_drift", "self_drift", "audit")},
        "reviewer_error": g["reviewer_error"],
        "agent": {"test_top1": e["worlds"]["test"]["approver_yes"]["L"]["top1"]["mean"],
                  "dev_top1": e["worlds"]["dev"]["approver_yes"]["L"]["top1"]["mean"]},
        "register": register_rows(g, e),
    }


def render(data: Dict[str, Any], template: Path = TEMPLATE) -> str:
    """Insert the data into the template. '</' is escaped so no value can close the script element."""
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")
    html = template.read_text(encoding="utf-8")
    if "/*DATA*/null" not in html:
        raise ValueError("the template has no /*DATA*/null placeholder")
    return html.replace("/*DATA*/null", blob)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="build the governance dashboard")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--pages", default=str(ROOT / "docs" / "index.html"), help="second copy for GitHub Pages ('' for none)")
    args = ap.parse_args(argv)
    gov, lg = demo_day(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gov.log.save(out / "demo_audit_log.jsonl")
    page = render(build_data(gov, lg))
    (out / "dashboard.html").write_text(page, encoding="utf-8")
    if args.pages:
        Path(args.pages).parent.mkdir(parents=True, exist_ok=True)
        Path(args.pages).write_text(page, encoding="utf-8")
    print("wrote", out / "dashboard.html", "and", out / "demo_audit_log.jsonl", f"({len(gov.log)} log entries)")


if __name__ == "__main__":  # pragma: no cover
    main()
