# Progress

Last updated: 2026-12-11, after step 5.3 (probe policy), step 5.2 (interactive switch and environment), the review fixes, step 5.1 (action risk and approval gate) and step 4.1 (measured thresholds) on top of step 4 and the documentation harness.
Update this file in the same change as the work it describes.

## Summary

The **perception and reasoning half is built and heavily tested**: parser, validator, knowledge base, rule engine with
signatures, eleven cause-level features, naive Bayes with learning updates, novelty test, probe value, tie-aware metrics.
The **acting half is mostly missing**: there is a labelled-case generator (step 5a), but no environment that answers
probes and actions, no actions or approval gate, no policy, no case memory, no agent loop, no evaluation harness.
Those are the proposal's weeks 2-4 deliverables that remain, and the environment and agent loop are now the critical path.

## Done

| Step | What | Where |
|---|---|---|
| 1, 1.1 | Wire format, parser/builder, strict-build guarantee, trust model, `Trace` | `protocol.py`, `parser.py`, `trace.py` |
| 2, 2.1 | Knowledge base, validator, BIN and expiry checks, agent/world split, property and mutation tooling | `knowledgebase.py`, `validator.py`, `simulator_world.py`, `tests/` |
| 3 | Forward-chaining rule engine, 50 signatures, noisy-OR ranking | `facts.py`, `signatures.py`, `rules.py` |
| 3.1 | Probe/retry evidence kept separate (`Source`), `too_early`, stronger `unexplained`, `build_signatures`, tie-aware metrics, golden files | same, plus `metrics.py` |
| 4 | Eleven cause-level features, naive Bayes, novelty by surprise, probe value, learning updates, `diagnose()` | `features.py`, `bayes.py`, `diagnosis.py` |
| 6 | `evaluate.py` (harness): baselines A (code lookup), B (rules), C (frozen agent, fixed probes) and the learner L on identical cases, bootstrap 95% CIs, paired differences, learning curve versus a frozen copy, per-class precision and recall with confusion matrices, robustness versus missing fields, novelty detection; `examples/demo_agent.py` (`make demo-agent`); `examples/demo_story.py` (`make demo-story`); `notebooks/iso8583_agent_demo.ipynb` (the same story with charts, outputs included); the drift test; `make evaluate` writes `results/` | `evaluate.py`, `tests/test_evaluate.py`, `examples/demo_agent.py` |
| 5.5 | `agent.py`: the loop (diagnose, memory, policy probes, plan from the knowledge base, gate, verified-outcome learning, report); `Bayes.reinforce` no longer touches class priors | `agent.py`, `bayes.py` |
| 5.4 | `memory.py`: stores derived features, confirmed class and steps (probe features dropped, closed vocabulary only); neighbours gated on the same response, Jaccard-ranked; the neighbours' distribution is mixed into the posterior (weight at most 50%, needs 3 neighbours, smoothed) | `memory.py` |
| 5.3 | `policy.py`: probe value = expected information gain per cost (echo 1.0, retry 2.0), epsilon-greedy bandit over realised gain per cost with shrinkage toward the model, fixed-order baseline C, stop rules (confident, none left, below 0.01 bits per cost) | `policy.py` |
| 5.2 | Interactive `switch` (hidden fault, key state, transient timeout, outage, permanent declines, approved fixes) and `environment` (the only door; owns the gate); review fixes: read-only knowledge tables, per-action field rules, refutation no longer moves priors, `no_failure`, tie-aware Bayes top-k, missing-fields noise knob | `switch.py`, `environment.py`, `actions.py`, `bayes.py`, `diagnosis.py` |
| 5.1 | Per-action risk (`ACTION_RISK`), class autonomy derived (`autonomy_of`), `Action`, fail-closed `ApprovalGate` with audit log | `knowledgebase.py`, `actions.py` |
| 4.1 | Labelled-case generator (DEV/TEST), `fields` feature, measured confidence and novelty thresholds replacing the provisional 0.60 | `simulator.py`, `calibration.py`, `tests/calibrate.py`, `golden/calibration.json` |
| 5a | Labelled-case generator for any world (all ten classes, novelty injections, noise policy, generation-time checks) | `simulator.py` |
| harness | `AGENTS.md`, architecture, constraints, this file, `Makefile`, runnable demo, doc-rot tests | root, `docs/`, `examples/` |

## Proposal traceability

| Proposal item | Status | Notes |
|---|---|---|
| Obj 1. Parser from scratch (MTI, bitmaps, fixed/LLVAR/LLLVAR) | **done** | simplified wire format (hex-text bitmaps and binary fields); say so in the report |
| Obj 2. Model-based utility-driven agent loop (perceive, reason, act, learn) | **built** | `agent.py` ties diagnosis, memory, policy, environment and learning together; evaluated by `evaluate.py` |
| Obj 3. Simulated switch that answers probes and actions | **done** | `simulator_world.py`, `simulator.py` (cases) and `switch.py` (interactive); a correct plan resolves each class as the proposal says |
| Obj 4. Rule engine + naive Bayes ranking hypotheses | **done** | `diagnose()` returns both |
| Obj 5. Self-automation: low-risk auto, high-risk with approval | **partial** | per-action risk and a fail-closed approval gate exist (`actions.py`); `environment.py` executes them through the gate |
| Obj 6. Self-learning from outcomes and stored cases | **partial** | `update_labeled`, `update_soft`, `reinforce` exist; the bandit probe policy (`policy.py`) exists but is not wired to outcomes yet; case memory (`memory.py`) exists but nothing stores or consults it yet |
| Obj 7. Evaluate against baselines incl. a frozen copy | **built** | `evaluate.py` runs A, B, C and the learner with intervals; frozen copy of the learner for the learning curve; final run is `make evaluate` (results/) |

| Proposal module (section 6) | Status |
|---|---|
| parser, knowledgebase, rules, bayes | built |
| simulator | partial (generator built; environment not) |
| evaluate | built (`evaluate.py`; baselines, learning curve, per-class, robustness, novelty) |
| policy | built (not yet used by an agent loop) |
| memory | built (not yet used by an agent loop) |
| agent | built (`Agent.handle`); demo `make demo-agent`; evaluated by `evaluate.py` |

| Timeline (section 8) | Status |
|---|---|
| Week 1: parser, validator, KB, simulator | parser/validator/KB done; simulator generator done (labelled single-exchange cases) |
| Week 2: rules, naive Bayes, responsive environment, end-to-end diagnosis loop | done (rules, Bayes, environment, agent loop) |
| Week 3: actions with risk levels and approval, outcome learning, bandit, memory | done |
| Week 4: evaluation (learning curve, resolution rate, baselines), report, demo | done: `evaluate.py` with drift test, report (Claude Doc), `make demo-agent`, `make demo-story`; open decisions remain (see Blocked) |

## In progress

Nothing. Everything in the proposal is built; what remains is the open decisions below.

## Blocked / needs a decision

1. **Label for "field 52 without 53".** The rules follow the proposal's example (security data missing): class 3 primary,
   class 2 secondary. The simulator must label that fault the same way. Confirm.
2. **Check the knowledge against your real switch spec.** Mandatory-field sets, response-code meanings and the BIN table
   are this project's simplified model. Please review them before the report claims any realism.
3. **Field 49 (currency).** Modelled numeric; the 1987 standard, as I recall it, allows alphanumeric. Confirm against your spec.
4. **Proposal attachment.** The "updated proposal" uploaded on 2026-12-06 is byte-identical to the earlier one
   (same MD5). Confirm no change was intended.
5. **Which actions are high-risk.** The proposal gives autonomy per class; its text also says each action has a risk
   level. Plan: derive class autonomy from per-action risk and keep the proposal's table as the expected result.
   **Decided 2026-12-21:** key exchange (class 3) stays autonomous, as in the proposal. The report must say that a
   production bank would probably gate it behind approval (one-line change to `ACTION_RISK`).
6. **Demo format** (terminal run, notebook, scripted walkthrough). Two terminal walkthroughs exist (`make demo-agent`, `make demo-story`) and a notebook (`notebooks/iso8583_agent_demo.ipynb`, requested 2026-12-21); slides are not built.
8. **Robustness sweep:** decided 2026-12-21 (item 1): three sweeps, including a lost-reply log; the fields and elapsed sweeps are flat and say so.
9. **Learning result:** decided 2026-12-21 (item 1): engineer feedback added (`Agent.learn_from_engineer`), measured, reported as a small gain.
7. **Reliability policy numbers.** "Confident" means 90% precision over every window of 30 cases; novelty allows 1% false
   alarms and requires 99% detection. These are my assumptions (`calibration.py`). Confirm or give your own.

## Next (step 5), in order

Preconditions: the checklist in [`README.md`](README.md) ("Step 5 preconditions") must be satisfied, test by test.

1. (done in part, step 5a) Simulator generator: label equals injected fault and noise obeys the policy, both asserted at generation time.
   Still to decide and report: the class 1 locatable/unlocatable mix (`Params.locatable_share`, default 0.5).
2. (done, step 5.2) Environment: answers probes and retries with stochastic outcomes (a transient timeout clears with probability 0.7 per send, an issuer outage with 0.1).
3. (done, steps 5.1 and 5.2) Actions with risk levels, the approval gate and their execution. Still to do: the diagnosis report.
4. (done, step 5.3) `policy.py`: probe choice by `expected_information_gain` per unit cost, then an epsilon-greedy bandit. Still to do: the agent loop must call `learn` with the realised gain after each probe, and must NOT let a resend after a repair enter the diagnostic episode as a `retry` observation (its meaning is 'the repair worked', not 'the transaction was transient').
5. (done, step 5.4) `memory.py`: resolved cases as derived features and outcomes (never raw messages); the neighbours' opinion mixed into the posterior. Still to do in the agent loop: store a case only when an outcome confirmed its class (never from an oracle label), consult the memory once before the first probe, and use an empty memory in the frozen baseline.
6. (done, steps 5.5 and 6) `agent.py`, then `evaluate.py`: Baselines A, B, C, the learning curve (learner vs `expert_model().copy()`),
   resolution rate, per-class precision and recall, robustness against missing fields, optional drift test (all built).
7. (done) Report (a Claude Doc) and live demo: `make demo-story` (four acts: one full loop, the approval gate, learning an unseen MAC code, one engineer label), narrated from `Report` data.

## Findings from building the loop (step 5.5, measured, not tuned on TEST)

Three pitfalls showed up when the learner ran on 600 TEST cases; each was fixed on principle and is pinned by a test.
1. Counting verified outcomes in the class priors drove the priors of outages and declines (which can never be verified) to
   0.003 each. `reinforce` now never touches the priors.
2. Learning from every confirmation sharpened only the classes that have a fix and turned outage cases into timeouts (outage
   accuracy 1.00 to 0.70 on DEV). Confirmations are now learned only when the agent was not already confident, or on a trial.
3. A configuration fix on a request that got no reply is not verified by a successful retry (a timeout clears by itself).

What the numbers say today (600 cases, one stream, approver says yes, `Agent.handle`; indicative, the real comparison is the
evaluation step): the frozen agent (baseline C) resolves 0.59 on DEV and 0.52 on TEST. On TEST the learner resolves many more MAC
failures (63 to 110 of 120) because one trial on the held-out code teaches it the code, but it loses some timeouts, so the net gain
is small and mixed. Claim a learning benefit only from `evaluate.py`'s paired learner-minus-frozen intervals on the fresh seeds.

Honesty note: the two learning-rule fixes above were motivated by diagnostics that included a TEST stream (seed 3) and a DEV stream. They are structural (selection bias in what can be verified), not parameter fits, but the learner numbers are therefore not a clean held-out estimate of the learning design. The final evaluation uses seeds never used in development (1001 to 1005 and 2001). DEV numbers are an upper bound: the generator and the expert model share an author.
Memory, as built, did not help in this simulation (it only holds verified classes, so it leans towards fixable ones).

## Results of the final evaluation (step 6; `results/REPORT.md`, `make evaluate`)

Balanced classes, 600 cases per table, 5 streams of 1000 for the learning curve, bootstrap 95% intervals, human approves. Seeds 3001 to 3005
and 4001. **Seeds 1001 to 1005 and 2001 are retired**: their results were looked at before the feedback learner and the robustness sweeps
were designed, so they no longer count as fresh. Numbers below are DEV (an upper bound: generator and expert model share an author) and TEST.

* **Diagnosis, top-1:** DEV A 83.5%, B 94.8%, C 99.8%; TEST A 65.3%, B 80.6%, C 90.5% [88.2, 92.7].
* **Outcomes, agent C (plain resolution is capped by the class mix, so three fairer numbers are reported):** resolution over fixable classes
  (1 to 4, 9, 10) DEV 90.8%, TEST 80.3%; handed over with the right cause (classes 5 to 8) DEV 94.2%, TEST 83.8%; good outcome (resolved or
  right hand-over) DEV 99.8%, TEST 93.7% [91.7, 95.5]. Plain resolution: DEV 56.8%, TEST 50.2%. Without an approver fixable-class
  resolution drops to 57.5% on DEV and 44.7% on TEST, about 33 to 36 points (classes 9 and 10 need a person): that is the cost of the gate, a bound, since the approver is a stand-in.
* **Learning, paired against a frozen copy of the same agent (TEST):**
  * outcome-only learner: good outcome -1.7% [-2.2, -1.2], top-1 -0.9% [-1.3, -0.5]. It is WORSE. Verified outcomes only ever teach the fixable classes.
  * learner + case memory: good outcome -3.0% [-3.6, -2.4]. Worse still; memory as built does not help.
  * **learner + engineer feedback** (an engineer names the true class of every handed-over case; error-driven, priors untouched): top-1 +1.2% [+0.6, +1.7],
    resolution +1.6% [+0.9, +2.3], good outcome -0.2% [-0.7, +0.3]. The harm is gone and there is a small gain in diagnosis and resolution, but NO
    measurable gain in good outcome. On DEV nothing is gained (the agent is already right).
  Honest reading: learning from the agent's own verified outcomes does not help and slightly hurts; labels from engineers repair that and give a
  small, real gain on the held-out codes; the claim "the agent improves from experience" is supported only in that weak sense.
* **Robustness, three sweeps (p from 0.0 to 0.5):** optional request fields missing and elapsed time unknown are FLAT for every system (the
  world lets noise drop only fields no class depends on, and the agent copes with losing the timing). Reply lost from the log is the real test:
  at p = 0.5 C top-1 falls from 99.8% to 84.3% on DEV and from 90.5% to 77.7% on TEST while A falls to 48% and 39% and B to 76% and 68%, and the full agent keeps a 5 to 8 point lead over rules alone on DEV (9 to 10 on TEST) at every loss rate. This does not isolate probing from the other differences between C and B.
* **Drift (DEV becomes TEST at case 400 of 1000, 5 seeds, `make evaluate`):** good outcome falls for every agent from about 99% to 89% in the
  first window after the change, then settles near 93 to 95%, the TEST level. Paired against the frozen agent over the 600 cases after the change:
  outcome-only learner good -0.4% [-0.9, 0.0], top-1 +0.1% [-0.3, +0.5]; learner + feedback good -0.4% [-1.1, +0.3], top-1 +0.8% [0.0, +1.7],
  resolution +1.5% [+0.5, +2.5]. Only the feedback agent's resolution gain excludes zero. Reading: the change costs about 6 points and learning does
  not win it back within 600 cases; a longer or gradual drift is untested.
* **Novelty:** false alarms 0.0% on DEV, 15.5% on TEST (held-out codes look new); detection 100% in both.
* Correction: an earlier note here said hiding the elapsed time cannot reach agent C because it measures latency live. That was wrong:
  `Switch.original` is the recorded case trace, so a hidden elapsed time does reach C. It is flat because the agent copes, not by construction.
* Honesty: the learning-rule fixes (priors untouched, error-driven learning, `_checked`) were motivated by diagnostics on a TEST stream (seed 3) and a
  DEV stream. They are structural (selection bias), not parameter fits. The engineer-feedback design was chosen before it was measured, and it is
  evaluated on seeds that were not used to design it. Still open: the approver and the engineer are stand-ins that always answer, and a real
  engineer's labels would be late and sometimes wrong.

## Known limitations (stated, not hidden)

- Rule scores double count correlated rows (Baseline B only); the Bayes layer fixes this with per-cause features.
- Every expert table and signature weight is a provisional assumption tuned on DEV only. The three thresholds
  (`CONFIDENT_POSTERIOR` 0.49, `CONFIDENT_SCORE` 0.76, `EXPLAINED_MIN` 0.0397) are measured on DEV, so they are an upper
  bound; `make calibrate` must be re-run on environment data in step 5.
- Silence is the weak spot: no response splits between TIMEOUT and ISSUER_UNAVAILABLE about 50/50 until an echo probe
  is sent. The posterior bar (0.49) sits just above that cluster (about 0.48).
- The `retry` feature's table is uniform on purpose: what a retry means depends on the action before it.
- Distrusting every value of a misaligned message is conservative; its cost is unmeasured.
- The switch checks the key state and that the MAC field is present, never the MAC value; a repair knows only the FORMAT of a
  field (a PAN is padded, a month clamped), not the true value. The report must say both.
- DEV is easy: 8 of 10 classes have 100% recall on DEV, and the code 05 ambiguity appears only in TEST, so the learning curve
  will mostly show fewer steps, and accuracy gains only on timeout versus issuer-unavailable and on the TEST deviations.
- A wrong-length fixed field is diagnosable but not repairable (its location is unknowable from the bytes).
- On the TEST world the agent is expected to be worse: a timeout answered with `96` looks like an unavailable issuer,
  and a MAC failure answered with `A0` is flagged as novel.

## Quality snapshot (as of the last update; run `make check` for the truth)

878 tests; 100% branch coverage (2477 statements, 800 branches); pyflakes and mypy clean (24 files). Final pass (step 6): the whole curated list was re-run in one go, 194 of 195 caught in the first pass and the one with a stale anchor (it targeted a changed signature) was repaired and caught; the new drift mutants (6) are caught. Automatic mutation on `evaluate.py` (161 sites, serial): 140 killed, 21 survive; the ones inspected are equivalent (seed offsets, an index into `cases`, defaults, flags, `<` versus `<=` on a random draw, a zero-length dataset that raises anyway), none proven. The first run on 115 sites killed 101; two gaps were closed with tests. Curated mutation check: 142 of 142 (134 verified in full at step 4.1, the 8 new action and gate mutants individually at step 5.1) caught, plus about 31 newer mutants for calibration, actions, switch and environment that were each run individually and caught (the whole curated list was not re-run in one go after them; only `--match harness`, 17 of 17, was) (17 of them plant documentation and Makefile decay). Automatic mutation:
core modules 471 of 487 on the first run (10 equivalent mutants remain after targeted tests), Bayes layer 198 of 198,
step 4.1 (`calibration.py` + `bayes.py`, 220 sites) 201 of 220 on the first run; the real gaps were closed with tests and 17 survivors remain that are
equivalent (rounding digits under the 1e-9 tolerance, boundary equalities the tolerance absorbs, one unreachable default); the full 220 were not re-run after the fixes, each fix was checked on its own mutant.
Step 5.2 (`actions.py`, `environment.py`, `switch.py`, 419 sites): 372 of 419 on a first parallel run; each of the 47 was then re-run on its own, which showed that 26 were killed (the parallel run is not fully reliable) and 21 survived. After one more test (the resend fallback), 15 survivors remain, all equivalent: comparisons against a continuous random draw (`<` vs `<=`), the `randint(40, 2500)` bounds, `strict=True` on a reply whose fields are already valid, and padding a value whose length already equals the minimum. `policy.py` (42 sites, run serially): 36 of 42 on the first run; tests for the pinned constants, frozen choices and default seed killed 5 more, the remaining survivor is equivalent (`random() < epsilon` versus `<=`). Three curated policy mutants (shrinkage, confidence stop, cost) are caught. `memory.py` (54 sites): 52 of 54 on the first run; the two survivors (argument checks) got tests and are now caught. Three curated memory mutants (response gate, mixing instead of multiplying, smoothing) are caught. Its first test run also exposed a design flaw, fixed before delivery: plain Jaccard similarity let funds declines influence a timeout case, so neighbours must now show the same response. `agent.py` (97 sites): 88 of 97 on the first run; two dead assignments were removed, the rest got tests, and the one survivor left is equivalent (`and` versus `or` in the list of blocked actions: an action that is permitted but does not run cannot be issued by this agent). Five curated agent and Bayes mutants (confident confirmations learned, non-diagnostic exchange as evidence, refutation counted as confirmation, configuration fix verified by silence, priors moved by outcomes) are caught. The same run exposed a real defect, now fixed: the default for a missing expiry date was `0000`, a month that does not exist.
