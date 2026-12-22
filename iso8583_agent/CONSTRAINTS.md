# Constraints — MUST / MUST NOT

Rules for code in `iso8583_agent/`. Each line names what enforces it. **Convention** means no test enforces it yet:
you are the check. `tests/test_harness.py::Constraints` verifies that every enforcing test named here exists.

## Scope and data
- MUST use only the Python standard library in `iso8583_agent/`. MUST NOT import an LLM / Generative AI SDK, an agent
  framework or any third-party package. Enforced by `tests/test_harness.py::StdlibOnly`.
- MUST use synthetic data only. MUST NOT commit real card numbers, production logs or bank data. The sample PAN
  `4111111111111111` and the test BINs are fictional. Convention.

## Parsing and trust
- `parse()` MUST return a `ParsedMessage` for any `str`; it MUST NOT raise. A non-`str` raises `TypeError`.
  Enforced by `tests/test_parser.py::ParserTests`, `tests/test_parser.py::EdgeCases`, `tests/test_validator.py::Robustness`.
- `build(strict=True)` MUST produce a message that parses with no errors. Faults are injected only with `strict=False`
  (and `prefix_override` requires it). Enforced by `tests/test_properties.py::BuildParseProperties`,
  `tests/test_parser.py::BuilderStrictGuarantee`, `tests/test_parser.py::PrefixOverrideTests`.
- MUST NOT read a decoded value after misalignment: use `ParsedMessage.get()` / `trusted_fields`, never `.fields`.
  Field presence MUST come from `bits`, and only if `bitmap_ok`. Enforced by `tests/test_parser.py::RegressionTests`,
  `tests/test_validator.py::UnreadableBitmap`.
- MUST NOT emit per-field findings (length, charset) from a misaligned message; they would mislocate a repair.
  Enforced by `tests/test_validator.py::MislocationRegression`.
- `Trace.from_raw` MUST strip line terminators only, never spaces (a space-padded last field is data).
  Enforced by `tests/test_trace.py::LineTerminators`.
- Value objects (`Finding`, `Fact`, `Pattern`, `Signature`, `Support`, `Hypothesis`, `Derivation`, `FieldSpec`,
  `ResponseCodeInfo`, `FailureClassInfo`, `WorldConfig`, `Diagnosis`) MUST be immutable.
  Enforced by `tests/test_immutability.py::Frozen`.

## Privacy
- MUST NOT put the raw message, a field value, a PAN, a PIN block or a MAC in any `repr`, `Finding`, `Fact` or feature.
  `UNKNOWN_BIN` reports the 6-digit BIN only; features are categories from a closed vocabulary.
  Enforced by `tests/test_parser.py::EdgeCases` (repr), `tests/test_validator.py::CardChecks`,
  `tests/test_features.py::Properties`.
- Case memory MUST store only closed-vocabulary feature values, a class and a step count, never raw messages; it MUST mix its
  opinion into the posterior and MUST NOT multiply it in (double counting), and a case MUST be stored only when an outcome
  confirmed its class. Enforced by `tests/test_memory.py::WhatIsStored`, `::Blending` (the last point is the agent loop's duty).

## Evidence and reasoning
- Findings and facts MUST carry their `Source`. A probe's or retry's evidence MUST NOT be read as the original
  transaction's. Enforced by `tests/test_episode.py::ProbeIsNotTheOriginal`,
  `tests/test_features.py::OtherExchangesNeverLeakIntoTheOriginal`.
- Evidence the trace cannot show MUST be `None`; it MUST NOT be guessed as "OK". Enforced by
  `tests/test_features.py::Properties`, `tests/test_features.py::Bin`, `tests/test_features.py::Card`.
- MUST NOT count one cause twice: one underlying fault is one feature value. Enforced by
  `tests/test_diagnosis.py::DoubleCountingIsGone`.
- MUST judge novelty by `surprising` observations (and exhausted probes), not by the posterior alone.
  Enforced by `tests/test_diagnosis.py::Novelty`, `tests/test_bayes.py::Novelty`.
- Rule scores MUST NOT be presented as probabilities. Convention (documented in `rules.py` and `signatures.py`).
- Learning MUST happen on `NaiveBayes.copy()`; the frozen baseline MUST stay untouched.
  Enforced by `tests/test_bayes.py::Learning`.

## Evaluation validity
- The agent MUST NOT import `simulator_world`; `simulator_world` MUST import only `protocol` and `taxonomy`.
  Enforced by `tests/test_world.py::Independence`.
- The world-side `simulator` and `switch` MUST NOT import any agent module, and no agent module may import them
  (the `switch` reaches the agent only as raw strings through `Environment`).
  Enforced by `tests/test_world.py::SimulatorIndependence`, `tests/test_world.py::EveryAgentModuleIsGuarded`.
- `TEST_WORLD` MUST deviate from the agent's beliefs in the held-out ways; `DEV_WORLD` MUST match them.
  Enforced by `tests/test_world.py::TestWorldDeviates`, `tests/test_world.py::DevWorldMatchesAgentBeliefs`.
- Noise MUST NOT drop a mandatory, dependency or MAC field (it may hide evidence, never create a fault).
  Enforced by `tests/test_world.py::NoisePolicy` (config); generation-time enforcement is a step 5 precondition.
- MUST NOT tune rules, weights, thresholds or expert tables on the TEST world. Convention.
- Accuracy MUST be computed with the tie-aware credit in `metrics.py`, never from `result.top`, or class 6 wins every
  tie by class number. Enforced by `tests/test_metrics.py::WhyCreditExists` (the credit itself); its use is convention.
- Golden files (`tests/golden/*.json`) MUST change only through `make golden` (`calibration.json`: `make calibrate`), with the diff reviewed.
  Enforced by `tests/test_signatures.py::GoldenSnapshot`, `tests/test_bayes.py::GoldenExpertModel`,
  `tests/test_spec_golden.py::SpecTable`.

## Safety
- High-risk actions MUST NOT run without explicit human approval, in every class that contains them; the gate keys off
  the action's risk level, not the class, and fails closed (no approver, a crashing approver, or any answer but `True`
  is a refusal). Enforced by `tests/test_actions.py::Gate`.
- Risk MUST be stored per action (`knowledgebase.ACTION_RISK`), never per class; class autonomy is derived.
  Enforced by `tests/test_actions.py::RiskTable`.
- Nothing may act on the switch except `Environment.execute`, which asks the approval gate itself; a `Decision` is a record,
  not a credential. Enforced by `tests/test_environment.py::TheGateIsBinding`, `tests/test_world.py::SimulatorIndependence`.
- The knowledge tables (`ACTION_RISK`, `FAILURE_CLASSES`, `RESPONSE_CODES`, `EXPECTED_FLOWS`, `MANDATORY_FIELDS`,
  `FIELD_SPECS`) MUST be read-only mappings. Enforced by `tests/test_actions.py::RiskTable`.
- A refuted action MUST NOT change the class priors. Enforced by `tests/test_bayes.py::Learning`.

- A probe MUST be a known low-risk action with a known feature and a positive cost; the policy MUST NOT choose among actions
  that fix or hand over. Probe costs, epsilon, shrinkage strength and the stop floor MUST NOT be tuned on the TEST world
  (convention). Enforced by `tests/test_policy.py::Probes`.

- The agent MUST NOT let the resend after a repair enter the diagnosis as evidence, MUST NOT update class priors from
  outcomes, MUST NOT retry a decline, and MUST end every case resolved or escalated. Enforced by
  `tests/test_agent.py::EvidenceAndOutcomes`, `::Learning`, `::EachPlan`, `::EveryCaseEndsOneWayOrTheOther`.

- Engineer feedback MUST NOT move the class priors, MUST NOT be applied to a case the agent resolved or to a frozen agent, and MUST NOT
  teach what the agent already named confidently. Enforced by `tests/test_agent.py::EngineerFeedback`.
- `evaluate` MUST NOT be imported by any module; it MUST use fresh seeds for reported numbers and the same cases for every
  system. Enforced by `tests/test_world.py` (harness checks) and `tests/test_evaluate.py::Reports`, `::Systems`.

## Testing
- Tests MUST NOT contain vacuous assertions (`or True`, `and False`, `eval`). Enforced by
  `tests/test_harness.py::NoJunkAssertions`.
- New logic MUST come with tests that fail when the logic is broken: add a mutant to `tests/mutation_check.py` and
  run `make mutate`. Convention.
- The layering in `ARCHITECTURE.md` MUST hold. Enforced by `tests/test_harness.py::Layering`.
