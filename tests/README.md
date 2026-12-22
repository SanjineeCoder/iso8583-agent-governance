# Tests

Run everything from the project root: `make test` (~10 s) or `make check` (adds lint, types and 100% branch coverage; ~1 min).
One module: `python -m unittest tests.test_validator`. One test: `python -m unittest tests.test_validator.CardChecks`.

## Layout

| File | What it covers |
|---|---|
| `test_parser.py`, `test_trace.py`, `test_validator.py` | perception: known-answer messages, edge cases, every finding kind |
| `test_knowledgebase.py`, `test_spec_golden.py`, `test_signatures.py` | the agent's beliefs and the protocol spec, including golden snapshots |
| `test_facts.py`, `test_rules.py`, `test_episode.py` | the rule engine, probes and retries, `too_early`, `unexplained` |
| `test_features.py`, `test_bayes.py`, `test_diagnosis.py` | the Bayes layer, features, learning updates, novelty, end-to-end scenarios |
| `test_metrics.py` | tie-aware accuracy credit |
| `test_simulator.py`, `test_calibration.py` | the case generator (labels, noise, mixes) and the threshold calibration |
| `test_actions.py`, `test_switch.py`, `test_environment.py` | risk and the approval gate; the interactive switch rule by rule; the environment and a correct plan per class in both worlds |
| `test_policy.py` | probe values, the bandit's exact shrinkage arithmetic, exploration rate, stopping rules, the fixed-order baseline |
| `test_memory.py` | what may be stored, the response gate, exact neighbour distribution and mixing arithmetic, the 50% cap |
| `test_evaluate.py` | the baselines' scoring, bootstrap and paired intervals, confusion and per-class arithmetic, same-cases-for-every-system, the learning curve against a hand-run frozen agent, robustness, novelty, report and `main` |
| `test_agent.py` | each class's plan against the switch, the gate, novelty and trials, error-driven learning, evidence versus outcome |
| `test_world.py` | agent/simulator independence and TEST-world deviation (the evaluation-validity guard) |
| `test_properties.py` | property tests against oracles written independently of the code (own alphabets, own sets) |
| `test_immutability.py` | frozen value objects |
| `test_gov_audit.py` | governance: hash chain and tamper detection, privacy guard, case reconstruction, auditing changes nothing |
| `test_gov_controls.py` | governance: kill switch, per-case limits, storm breaker, rollback of learning a control skewed |
| `test_gov_learning.py` | governance: learned-state fingerprint, version registry, learning budget, drift monitor and its response |
| `test_gov_documents.py` | governance: every control and test named in the risk register exists; documents quote the measured results |
| `test_gov_dashboard.py` | governance: the demo day shows every control; the page carries the log safely |
| `test_gov_evaluation.py` | governance: the governed-versus-ungoverned harness on a small configuration |
| `test_harness.py` | the documentation harness itself: files exist, layering holds, constraints name real tests |
| `worldkit.py` | a deterministic generated case and a switch around it (`make_case`, `make_switch`) |
| `fixtures.py` | known-good messages and helpers (`trace`, `echo_probe`, `retry_trace`, `with_`, `without`) |
| `golden/` | pinned snapshots: `signatures.json`, `expert_model.json`, `calibration.json` |

## Tools (not tests)

| Script | Use | Cost |
|---|---|---|
| `mutation_check.py` (`make mutate`) | ~120 hand-picked deliberate bugs (code, documentation, Makefile); every one must be caught; `--match harness` runs only the documentation ones | ~4 min |
| `automut.py` (`make mutate-auto START=0 END=130`) | mutates every comparison, and/or, not and constant, in chunks; `--summary` totals logs; `AUTOMUT_FILES=a.py,b.py` restricts it | ~4 min per 130 sites |
| `update_golden.py` (`make golden`) | regenerates `golden/signatures.json` and `golden/expert_model.json` | instant |
| `calibrate.py` (`make calibrate`) | fits the three thresholds on DEV data, validates on fresh seeds, writes `golden/calibration.json`; `test_calibration.py` replays it | ~5 s |

## Conventions

- Hand-derive expected numbers (see `test_bayes.py::ExpertTables`); do not paste the program's output into an assertion.
- Faults need `req_strict=False` / `resp_strict=False` in `fixtures.trace`; `req_prefix` injects a length-prefix fault.
- A short fixed field truncates the end of the message and decodes nothing useful; an over-long one leaves trailing
  bytes and decodes *garbage values*. Test the second when you need untrusted-but-present values.
- Run `make mutate` after changing logic. A surviving mutant is a missing test or an equivalent mutant; say which.
- Golden files change only through `make golden`, with the diff reviewed.
