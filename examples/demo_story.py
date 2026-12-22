"""A scripted walkthrough of the whole agent, in four acts, narrated from what the agent actually reports.

    make demo-story        (or: python examples/demo_story.py)

  1. One failure through the full loop: evidence, belief, probes, repair, resend.
  2. The approval gate: the same high-risk fix with a human and without one.
  3. A code the agent has never seen: a frozen agent hands over; a learning agent tries once, learns it, and recognises it next time.
  4. What one engineer's label does to the agent's belief about a generic decline (a small shift, shown as it is).

Every line is read from the agent's `Report`; nothing here is scripted output. All data is synthetic."""
import pathlib
import random
import sys
from typing import List, Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from iso8583_agent import evaluate                                        # noqa: E402
from iso8583_agent.actions import ApprovalGate                            # noqa: E402
from iso8583_agent.agent import Agent, Report                             # noqa: E402
from iso8583_agent.environment import Environment                         # noqa: E402
from iso8583_agent.simulator import Case, generate_dataset                # noqa: E402
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD, WorldConfig  # noqa: E402
from iso8583_agent.switch import Switch, SwitchParams                     # noqa: E402
from iso8583_agent.taxonomy import FailureClass as F                      # noqa: E402


def handle(agent: Agent, case: Case, world: WorldConfig, index: int, approve: bool = True) -> Report:
    env = Environment(Switch(case, world, random.Random(index), SwitchParams()), ApprovalGate(evaluate.APPROVER if approve else None))
    return agent.handle(env)


def pick(cases: List[Case], cls: F, nth: int = 0, code: Optional[str] = None):
    found = [(i, c) for i, c in enumerate(cases) if c.label is cls and (code is None or c.traces[0].response_code == code)]
    return found[nth]


def show(report: Report, title: str) -> None:
    ranked = ", ".join(f"{cls.name} {p:.0%}" for cls, p in report.ranking)
    ran = [name for name, executed in report.actions if executed]
    print(f"  {title}")
    print(f"    belief: {ranked}")
    print(f"    evidence: {', '.join(f'{k}={v}' for k, v in report.features) or 'none'}")
    print(f"    probes: {list(report.probes) or 'none'}   actions run: {ran or 'none'}   blocked: {list(report.blocked) or 'none'}")
    print(f"    outcome: {report.outcome.upper()} in {report.steps} step(s)   novel: {report.novel}   trial: {report.trial}   learned: {report.learned}")
    for note in report.notes:
        print(f"    note: {note}")


def main() -> None:
    dev = generate_dataset(DEV_WORLD, 300, 77)
    test = generate_dataset(TEST_WORLD, 600, 77)

    print("ACT 1: one failure, the whole loop (a request with a mandatory field missing)")
    i, case = pick(dev, F.MISSING_MANDATORY_FIELD)
    show(handle(evaluate.make_system("L", case.today, seed=1), case, DEV_WORLD, i), "the agent diagnoses it, repairs the request and resends")

    print("\nACT 2: the approval gate (a reversal problem needs a configuration fix, which is high risk)")
    i, case = pick(dev, F.REVERSAL_PROBLEM)
    show(handle(evaluate.make_system("L", case.today, seed=1), case, DEV_WORLD, i, approve=True), "with a human who approves")
    show(handle(evaluate.make_system("L", case.today, seed=1), case, DEV_WORLD, i, approve=False), "with nobody to approve: the fix is refused and the case is handed over")

    print("\nACT 3: a response code the agent has never seen (a MAC failure answered with A0 in the TEST world)")
    first, second = pick(test, F.SECURITY_MAC_FAILURE, 0, "A0"), pick(test, F.SECURITY_MAC_FAILURE, 1, "A0")
    frozen, learner = evaluate.make_system("C", first[1].today), evaluate.make_system("L", first[1].today, seed=1)
    show(handle(frozen, first[1], TEST_WORLD, first[0]), "frozen agent, first case: it cannot explain the code, so it hands over")
    show(handle(learner, first[1], TEST_WORLD, first[0]), "learning agent, first case: one bounded trial on what it does understand")
    show(handle(learner, second[1], TEST_WORLD, second[0]), "learning agent, a second case with the same code")

    print("\nACT 4: one engineer label on a generic decline (code 05, TEST world); watch how little a single label moves the belief")
    i, case = pick(test, F.INVALID_PIN, 0, "05")
    taught = evaluate.make_system("L", case.today, seed=1)
    before = handle(taught, case, TEST_WORLD, i)
    show(before, "learning agent, before any label")
    learned = taught.learn_from_engineer(before, case.label) if case.label else False
    print(f"    the engineer says it was {case.label.name if case.label else '?'}: agent learned from it: {learned}")
    j, again = pick(test, F.INVALID_PIN, 1, "05")
    show(handle(taught, again, TEST_WORLD, j), "the next generic decline")


if __name__ == "__main__":
    main()
