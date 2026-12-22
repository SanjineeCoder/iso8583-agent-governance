# AGENTS.md — start here

Entry point for anyone (human or AI) working on this repository. It answers five questions; the files it points to
hold the detail. **Read `PROGRESS.md` before you change anything.**

## 1. What is this system?

A course project (Agentic AI): an **autonomous, self-learning agent that diagnoses failed ISO 8583 payment
transactions**, resolves them on a *simulated* payment switch where it is safe to do so, and improves from the
outcomes of its own actions. Given a request/response trace (possibly incomplete or noisy) it must pick the most
likely root cause among **ten failure classes**, act (probe, repair, resend; high-risk actions only with human
approval), observe the result, and learn. The full requirements are in [`docs/proposal.pdf`](docs/proposal.pdf)
(sections 2, 3, 5 and 9 matter most).

Two things define it: **everything is written in core Python** (no LLM, no Generative AI service, no agent
framework; standard library only), and **all data is synthetic** (no real card numbers, logs or bank data).

## 2. How is it organized?

One package, `iso8583_agent/`, in strict layers (low to high): wire format and labels (`protocol`, `taxonomy`), the agent's
beliefs (`knowledgebase`), perception (`parser`, `trace`, `validator`), reasoning (`facts`, `signatures`, `rules`,
`features`, `bayes`, `diagnosis`), threshold measurement (`calibration`) and action (`actions` with the risk table and
approval gate, `environment`, the agent's only door to the switch). The simulator side (`simulator_world`, `simulator`,
`switch`) is deliberately separate and must stay independent of the agent.

- Layers, dependency rule, data flow, design decisions and the modules still to build: [`iso8583_agent/ARCHITECTURE.md`](iso8583_agent/ARCHITECTURE.md)
- MUST / MUST NOT rules, each with the test that enforces it: [`iso8583_agent/CONSTRAINTS.md`](iso8583_agent/CONSTRAINTS.md)
- How the tests are organized: [`tests/README.md`](tests/README.md)
- Longer explanations of the rule engine, the Bayes layer and the step 5 preconditions: [`README.md`](README.md)

## 3. How do I run it?

The agent loop is `iso8583_agent/agent.py` (`Agent.handle(Environment)`); `evaluate.py` is the harness that measures it. Two demos and the evaluation run from the Makefile:

```
make setup      # once: creates .venv and installs the dev tools (the package itself needs nothing)
make demo       # diagnoses two sample failures: parse -> validate -> rules -> features -> naive Bayes
make demo-agent # runs the whole agent (probe, repair, resend, escalate) on five synthetic failures and narrates it
make demo-story # four-act walkthrough: one full loop, the approval gate, learning an unseen MAC code, one engineer label
jupyter notebook notebooks/iso8583_agent_demo.ipynb   # the same story as a notebook, with charts (needs jupyter and matplotlib, both optional)
make evaluate   # baselines A/B/C and the learner on both worlds, writes results/REPORT.md (~2 min; ARGS=--quick for 5 s)
```

Library entry points: `parser.parse` / `parser.build`, `trace.Trace.from_raw`, `validator.validate`,
`rules.run_rules_on_episode`, `diagnosis.diagnose(traces, bayes.expert_model())`. See `examples/diagnose_one.py` and `examples/demo_agent.py`.

## 4. How do I verify it?

```
make check      # lint + type check + tests with 100% branch coverage (~1 min). Must pass before work counts as done.
make test       # tests only (~10 s)
make lint       # the three parts of `make check`, separately:
make typecheck  #   pyflakes, mypy,
make coverage   #   and tests under branch coverage (fails below 100%)
make mutate     # plants ~120 deliberate bugs, one at a time; every one must be caught (~4 min). Run after changing logic.
make mutate-auto START=0 END=130   # automatic mutation of a slice of the code (see tests/README.md)
make golden     # regenerate tests/golden/*.json — ONLY after a deliberate change to a weight or belief; review the diff
make calibrate  # re-choose the confidence/novelty thresholds from DEV data (writes golden/calibration.json); then copy them into the code
make help       # every command
```

Definition of done for a change: `make check` passes; new logic has tests and survives `make mutate`; `PROGRESS.md`
is updated; no rule in `CONSTRAINTS.md` is broken.

## 5. Where are we now?

Every proposal module is built; the final evaluation run and the report remain. Built (proposal modules): `parser`, `knowledgebase`,
`rules`, `bayes` (with measured thresholds, `calibration`), `simulator` (case generator plus the interactive `switch`), `environment` (the agent's only door to the switch), `policy` (which probe next), `memory` (resolved cases, neighbours' opinion) and `agent` (the loop that uses them, one case per call) and `evaluate` (baselines, learning curve, per-class results, robustness). Not built yet (no such module exists): none. The next step (step 6 onward) is running the final evaluation and writing the report.

[`PROGRESS.md`](PROGRESS.md) has the detail: what is done, in progress, blocked or waiting on a decision, and next,
mapped to the proposal's objectives and timeline. `tests/test_harness.py::Status` fails if the lists above stop
being true, so update both files together.

## 6. Governance layer (AI Governance course project)

`governance/` wraps the agent from the outside and never edits `iso8583_agent/`: an append-only hash-chained audit log
(`audit.py`), a kill switch, per-case limits and a retry-storm breaker (`controls.py`), versioned learned state with approval,
rollback, a learning budget and a label-free drift monitor (`state.py`, `learning.py`), the governed-versus-ungoverned
evaluation (`evaluation.py`), the documents generated from code and results (`documents.py`) and the dashboard (`dashboard.py`). Standard library only, like the agent. Thresholds were chosen on DEV seeds 11 to 15 only.

```
make gov-check     # lint + type check + the governance tests with 100% branch coverage (~40 s)
make gov-evaluate  # governed versus ungoverned agent; writes results/governance.json and results/GOVERNANCE_REPORT.md (~90 s)
make gov-docs      # risk register, model and data documentation forms, generated into docs/governance/
make gov-dashboard # the demo day and the dashboard: results/dashboard.html (open it in a browser)
make report        # dashboard screenshots, then the IEEE report: report/IEEE_ISO8583_Governance_Report.pdf
jupyter notebook notebooks/governance_demo.ipynb   # the governance story with charts
```

## Hard rules (the short list; the full list is in CONSTRAINTS.md)

1. Standard library only inside `iso8583_agent/`. No LLM, GenAI API or agent framework. Ever.
2. The agent never imports `simulator_world`, and `simulator_world` never imports agent code (they share only
   `protocol` and `taxonomy`). Never tune rules, weights or thresholds on the TEST world.
3. `parse()` never raises on a string; values read after a misalignment are never trusted; unobserved evidence is
   `None`, never guessed.
4. Evidence from a probe or retry is never the original transaction's evidence (`Source` tagging).
5. No raw message, PAN, PIN block, MAC or field value in any `repr`, finding or feature.
6. Golden files change only via `make golden` (or `make calibrate` for `calibration.json`), with the diff reviewed.

## Working agreements

- If a test fails, fix the code unless the test is wrong, and say why in the commit message. Never weaken a test to
  make it pass.
- Hand-derive expected values in tests where you can; do not copy the program's output into the assertion.
- When the proposal is ambiguous, write the question under *Blocked / needs a decision* in `PROGRESS.md`; do not
  silently choose.
