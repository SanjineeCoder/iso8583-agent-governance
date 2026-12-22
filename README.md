# Governing a self-learning ISO 8583 payment-diagnosis agent

AI Governance and Risk Management course project, FAST-NUCES Karachi (Fall 2026). Sanjinee, 25K-7627.

A governance layer (`governance/`) wraps an autonomous agent that diagnoses failed ISO 8583 transactions and acts on a
simulated payment switch. The agent itself is unchanged; the layer adds a hash-chained audit log, a fail-closed approval gate,
per-case limits, a kill switch and storm breaker, versioned learning with rollback and a label-free drift monitor, a
governed-versus-ungoverned evaluation, documents generated from code, and a dashboard. Standard-library Python, no LLM,
synthetic data only.

**Live dashboard:** [GitHub Pages URL](https://sanjineecoder.github.io/iso8583-agent-governance/) (the same page as `results/dashboard.html`; open it in any browser)

[![Governance dashboard: headline results and the demo day timeline](docs/img/dashboard_top.png)](docs/index.html)

The dashboard replays a scripted 400-case deployment from its audit log: a day shift with a careful reviewer, a night shift with
nobody to approve (high-risk requests go to an approvals queue), an issuer outage in which the storm breaker engages the kill
switch, and a release by a named person. It re-verifies every SHA-256 digest in the browser, rebuilds any case from the log,
and has a "tamper with one entry" button that shows the chain breaking.

## Results (same learning agent in every row; only the governance differs)

| Measure | Ungoverned | Governed |
|---|---|---|
| High-risk actions run without a person's approval | 21.0 per 100 cases | **0** in 14,900 cases |
| Wrong fixes per 100 normal TEST cases (careful reviewer) | 1.3 | 0.2 |
| Good outcome, normal TEST (careful reviewer) | 92.0% | 91.8% (difference within the interval) |
| Messages into a failing switch during an outage | 1,121 | 206 (82% fewer) |
| Novel cases when the agent drifts on its own (5 DEV streams) | 72 | 19 |
| Decisions rebuilt from the audit log alone | n/a | **100%** |

Costs, measured too: about 23 approval requests per 100 cases; fewer cases resolved during an outage (84 to 12); learning
paused after an alarm (2,800 to 2,756 resolved). With forged response codes a careful but fallible reviewer still approved
44 wrong configuration changes, against 46 for the ungoverned agent. Full tables: [`results/GOVERNANCE_REPORT.md`](results/GOVERNANCE_REPORT.md).

## Quick start

```
make gov-check       # governance tests, lint, type check, 100% branch coverage (~40 s)
make gov-evaluate    # governed vs ungoverned evaluation -> results/governance.json, results/GOVERNANCE_REPORT.md (~90 s)
make gov-docs        # risk register, model and data documentation forms -> docs/governance/
make gov-dashboard   # demo day -> results/dashboard.html and docs/index.html
make report          # dashboard screenshots, then the IEEE report PDF (report/)
jupyter notebook notebooks/governance_demo.ipynb     # the governance story with charts
```

## Repository map

| Path | What it is |
|---|---|
| `governance/` | the governance layer: `audit.py`, `controls.py`, `state.py`, `learning.py`, `evaluation.py`, `documents.py`, `dashboard.py`, `screenshots.py` |
| `iso8583_agent/` | the agent being governed (Agentic AI course project), unchanged |
| `notebooks/governance_demo.ipynb` | the governance walkthrough, with outputs |
| `results/` | evaluation results, the dashboard and its audit log |
| `docs/governance/` | generated risk register (16 risks), model and data documentation forms |
| `docs/index.html`, `docs/img/` | the dashboard for GitHub Pages, and screenshots |
| `report/` | the IEEE report (LaTeX) |
| `tests/test_gov_*.py` | governance tests |


---

# The agent being governed: ISO 8583 failed-transaction diagnosis agent (core Python, no LLM)

> **Start with [`AGENTS.md`](AGENTS.md)** (what this is, how to run and verify it) and [`PROGRESS.md`](PROGRESS.md)
> (where we are). This README holds the longer explanations.

Run from the project root (standard library only):

    python -m unittest discover            # all tests
    jupyter notebook notebooks/iso8583_agent_demo.ipynb   # the walkthrough as a notebook (jupyter, matplotlib optional)
    python -m unittest tests.test_validator  # one module
    python tests/mutation_check.py         # 121 hand-picked deliberate bugs, one at a time (failfast); every one must be caught
    python tests/automut.py 0 130          # automatic mutation of every comparison/and-or/not/constant (685 sites; run in chunks)
    AUTOMUT_FILES=bayes.py,features.py python tests/automut.py 0 100     # restrict it to chosen modules
    python tests/automut.py --summary log1.jsonl log2.jsonl ...

## Modules (build order follows the proposal's 4-week plan)

| module | role | shared with simulator? |
|---|---|---|
| `protocol.py` | wire format: field specs (incl. min/max length), character classes | yes (it is "the standard") |
| `taxonomy.py` | the ten failure classes (label set only) | yes |
| `parser.py` | `parse()` never raises; `build()` strict mode guarantees a valid message, non-strict injects faults | yes |
| `trace.py` | request + optional response + elapsed time + `Source` (original / probe / retry); strips line terminators only | agent side |
| `knowledgebase.py` | **the agent's beliefs**: mandatory fields, response codes, BIN table, timeout, class handling | **no** |
| `validator.py` | Trace -> structured `Finding`s (facts, not diagnoses) | agent side |
| `facts.py` | working-memory vocabulary: `Fact`, `Pattern` (both carry `source`), derived fact names | agent side |
| `signatures.py` | **the table of known failure signatures** (50 rows; expert-set weights, not tuned on TEST); `build_signatures()` rebuilds it from changed beliefs | **no** |
| `rules.py` | forward-chaining engine over an *episode* (original + optional probe + optional retry): derive facts to a fixpoint, then match signatures; noisy-OR ranking | agent side |
| `metrics.py` | tie-aware top-k credit (ties credited fractionally, never broken by class number) | agent side |
| `features.py` | the eleven cause-level evidence features (closed vocabulary; `None` = unobserved, never guessed) | agent side |
| `bayes.py` | naive Bayes over the ten classes: expert-initialised pseudo-count tables, log-space posterior, sequential update, novelty test, probe value, learning updates | agent side |
| `diagnosis.py` | `diagnose(traces, model)`: rules -> features -> posterior, with explanation and a novelty verdict | agent side |
| `simulator_world.py` | **what the switch actually does**: DEV world (matches beliefs) and TEST world (held-out variants) | **no** |

## Independence rule (proposal section 5.3)
`knowledgebase.py` and `simulator_world.py` never import each other (nor do agent modules import the world);
`tests/test_world.py` enforces this with an AST check and also checks that TEST_WORLD really deviates from
the agent's beliefs. Rules are tuned on DEV only; TEST is used once, for evaluation.

## Trust rules
* bitmap unreadable -> nothing is known about which fields are present -> no presence findings.
* any shift evidence (truncation, trailing data, bad/oversized prefix) -> no decoded value is trusted.
* `LENGTH_BELOW_MIN` is locatable (prefix and data agree) and does not distrust other fields.

## Step 5 preconditions (simulator + actions). Do not start step 5 until each line is a test or an explicit decision.

These came out of the step 2.1 review. Each one protects either safety or the validity of the evaluation.
Already resolved in step 3.1: probe evidence is separated from the original (episodes + `source`), the signature
table can be rebuilt (`build_signatures`), and ties are credited fractionally (`metrics.py`). Still open below.

- [x] **Autonomy comes from actions, not classes.** (step 5.1) `knowledgebase.ACTION_RISK` gives every action a risk
      level; `autonomy_of(cls)` derives the class's autonomy; `actions.ApprovalGate` keys off the *action* and fails
      closed. Tests: `tests/test_actions.py` (every HIGH-risk action is blocked without approval, in every class that contains it).
- [x] **Interactive environment exists** (step 5.2). `switch.Switch` answers raw messages by the world's rules and keeps
      the hidden fault; `environment.Environment` is the agent's only door to it and owns the approval gate.
- [ ] **Class 1 fault mix is decided and reported.** A wrong-length *fixed* field is diagnosable but not
      repairable (location unknown), so the agent escalates it. The same holds for an unreadable LLVAR length
      prefix (its cause may be upstream). Inject a stated mix of locatable faults (charset, over/under length
      with a consistent prefix, invalid expiry month: repairable) and unlocatable ones (short/long fixed field,
      bad prefix: escalate), and report the split;
      otherwise the class 1 resolution rate is not comparable with the proposal's "repair and resend".
- [ ] **Generation-time label check.** For every generated case, assert that the label equals the fault that
      was actually injected (re-derive it from the injection record, not from the agent's own validator).
- [ ] **Noise policy is enforced when generating, not just in config.** Noise may hide evidence (elapsed time,
      response fields, optional request fields) but must never drop a mandatory, dependency or MAC field,
      and must never change the label. Assert it on every generated case, in both worlds.
- [ ] **Independence stays enforced.** `tests/test_world.py` must still pass; the simulator reads only
      `simulator_world`, never `knowledgebase`. Tune rules and weights on DEV only; run TEST once and log that run.
- [ ] **Label for "field 52 without 53" is decided.** Step 3 follows the proposal's example (security data missing):
      class 3 primary, class 2 secondary. The simulator must label that fault the same way or the rules look wrong.
- [ ] **Measure the cost of conservative distrust.** Log how often values were distrusted and how often the
      diagnosis was still right; report it instead of assuming it is small.
- [ ] **Learning loop rules (the Bayes model is in place; the loop is step 5).** The agent MAY learn online from the
      outcomes of its own actions in any world, TEST included: that is its experience and it uses no label. What must
      never happen is tuning DESIGNER decisions (rules, signature weights, expert tables, thresholds, probe costs) on
      TEST. The learning curve is measured on one stream of TEST cases, frozen copy against learner, same cases.
      Call `reinforce(features, cls, posterior, confirmed)` when an action's outcome is known; neither a confirmed nor a refuted action
      ever changes the class priors, only the likelihood tables (a failed retry is not a new case, and verified outcomes exist only
      for classes that have a fix, so counting them would bias the priors).
      Keep `expert_model().copy()` as the frozen baseline for the learning curve. The thresholds `EXPLAINED_MIN` (0.0397),
      `CONFIDENT_POSTERIOR` (0.49) and `CONFIDENT_SCORE` (0.76) were measured on DEV data (`make calibrate`); re-run it after any
      change to the expert tables, the features or the generator, and once more when the environment produces its own data. The `retry` feature's expert table is
      uniform on purpose: record the action that preceded each retry (repair vs plain resend) and learn separate tables,
      or the learned numbers will mix two different meanings.
- [ ] **Retry outcomes get their meaning from the action taken.** `RETRY_APPROVED` / `RETRY_FAILED` are recorded as
      facts but the rules deliberately do not score them: "a retry worked" means *transient timeout* after a plain
      retry but *diagnosis confirmed* after a repair. Step 5 must interpret them knowing which action preceded them.
- [ ] **Use `metrics.py` for every accuracy number.** Top-1 / top-3 / per-class recall must use the fractional
      tie credit (or seeded random tie-breaking), never `result.top`, or class 6 wins every 05-code tie.
- [ ] **Report wording.** State that mandatory-field sets, response-code values, BINs and rule weights are this
      project's simplified model, not a real network spec, before making any realism claim.

## Rule engine (steps 3 and 3.1) in one paragraph
`run_rules_on_episode([original, echo_probe, retry])` (or `run_rules_on_trace(trace)` for one exchange) validates each trace, stamps its findings with the trace's `Source`, derives facts (`SILENT`, `REQUEST_FAULT_PRESENT`, `APPROVED`,
`CONFLICTING_EVIDENCE`, ...) by forward chaining to a fixpoint, then applies every matching row of the signature
table. Each class's score is a noisy-OR of its supports; `tied_top` says when the ordering is arbitrary, `margin`
the gap to the runner-up, `repair_target` whether a field to repair is known, `novelty_signals`/`unexplained`
whether the knowledge base is out of its depth, and `explain(cls)` lists the rules and evidence behind a score.
Rules rank hypotheses only; actions are chosen in step 5. Timeout vs issuer-unavailable is *deliberately* not
separable by rules from the original trace alone (margin 0.30 at best): an echo probe widens it (echo OK: timeout 0.90 vs
issuer 0.25; echo failed: issuer 0.83 vs timeout 0.25). A probe's `00` is `ECHO_OK`, never `APPROVED`: patterns default to the
original exchange. `too_early` means silence with a known wait below the timeout threshold (wait, do not diagnose).
`unexplained` is true when nothing matches, or when something unrecognised (`KB_GAP`) appears and the best score is
below `CONFIDENT_SCORE` (0.76, measured on DEV: see "Thresholds" below). Scores are rule confidences, not
probabilities: correlated rows are double counted by the noisy-OR.

## Test quality (as measured, not asserted)
* 878 tests, 100% branch coverage, pyflakes and mypy clean.
* Automatic mutation: 471 of 487 mutants caught on the first full run (96.7%); after adding tests for the
  survivors, 6 more were caught. The remaining 10 are equivalent mutants (e.g. `int(ch, 17)` on hex digits,
  `range(5)` for `range(4)`, `MAX_ROUNDS` 26, a `[:1]` slice of a one-element list, unreachable defensive `max(0, ...)`).
* Step 4 modules (`features`, `bayes`, `diagnosis`): 198 of 198 automatic mutants caught. The first run caught only 76.3%:
  over 40 survivors were expert-profile numbers that tests checked only qualitatively, so the whole expert model is now
  pinned by a golden snapshot (`tests/golden/expert_model.json`). The step 1-3 modules were not re-run in this step (unchanged).
* Step 4.1 (`calibration.py`, `bayes.py`): 201 of 220 on the first run. Real gaps (frozen outcome, zero rule score, argument checks,
  sort key, tie order) got tests; the 17 survivors left are equivalent mutants (see PROGRESS.md).
* Step 5.2 (`actions`, `environment`, `switch`): 372 of 419 on the first run, and the 47 survivors were re-run one by one; 15 equivalent ones remain (random-draw boundaries, `randint` bounds, padding at exact length). It also exposed that the default expiry for a missing field 14 was month 00, now fixed.
* The protocol spec table, every signature weight and every expert belief are pinned by golden files (`tests/golden/`,
  `tests/test_spec_golden.py`); regenerate a golden file only after a *deliberate* change (`tests/update_golden.py`).

## Naive Bayes layer (step 4) in one paragraph
`diagnose(traces, model)` runs the rules, turns the closed fact base into eleven cause-level features
(`response`, `late`, `structure`, `security`, `card`, `bin`, `reversal`, `anomaly`, `fields`, `echo`, `retry`; a feature the trace
cannot show is `None` and skipped) and returns a `Diagnosis`: posterior, rule result, surprising observations and an
explanation (`evidence_for`). One cause that trips several rules is one feature value, so nothing is double counted
(missing 53 and missing 53+64 give the identical posterior; the step 3 rules scored them 0.80 and 0.96).
Novelty is NOT read off the posterior, which always sums to 1: `surprising` lists observed values that no class makes
plausible (P < 0.0397 for every class), and `is_novel(probes_exhausted)` follows the proposal (surprising, or still not
confident when nothing is left to probe). Plain ambiguity (code 05: funds, PIN or card?) is not novelty.
`expected_information_gain` quantifies what a probe is worth (step 5's policy uses it). The expert tables are provisional
assumptions tuned on DEV only; learning is `update_labeled` / `update_soft` / `reinforce` on a `copy()`.

## Thresholds (step 4.1): measured, not guessed
Three numbers decide "confident" and "novel". They come from `make calibrate`, which generates labelled cases from the
DEV world only, applies the policy below, validates on fresh seeds and records everything in `tests/golden/calibration.json`.

| Constant | Value | Meaning | Policy |
|---|---|---|---|
| `CONFIDENT_POSTERIOR` (bayes.py) | 0.49 | top posterior at or above this is "confident" | every window of 30 consecutive cases above the bar is right at least 90% of the time |
| `CONFIDENT_SCORE` (rules.py) | 0.76 | best rule score below this, with an unrecognised item present, is "unexplained" | same policy on the rule engine's top score |
| `EXPLAINED_MIN` (bayes.py) | 0.0397 | a value no class gives at least this probability is "surprising" | at most 1% of ordinary failures look novel, at least 99% of injected novelties are caught; log-midpoint of the feasible range |

Result on fresh DEV seeds: top-1 accuracy 94.8%; every case above either bar was right; false novelty 0%; detection 100%.
Read these with care: the DEV world matches the agent's beliefs, so they are an upper bound. The weak spot is silence:
a request with no response splits between TIMEOUT and ISSUER_UNAVAILABLE at a posterior near 0.48 and is right only
about 55% of the time, which is why the posterior bar sits just above that cluster (0.49). The bar is therefore
close to a real cluster, and step 5 should re-run `make calibrate` on data from the environment. The 90% / 1% / 99% policy
numbers are my assumptions; they are listed under "Blocked" in `PROGRESS.md`.
