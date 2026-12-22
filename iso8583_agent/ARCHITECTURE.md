# Architecture

Decisions for the `iso8583_agent` package. The "why" is recorded so a change can be judged against it.
The dependency rule below is enforced by `tests/test_harness.py::Layering`.

## Layers (a module may import only from a strictly lower layer)

```
 12 evaluate         the HARNESS above both sides: baselines A/B/C, learner, bootstrap intervals, learning curve, robustness (the only module that imports agent AND world)
 11 agent            the loop: perceive, reason (memory, probes), act through the environment, learn from verified outcomes, report
 10 calibration      chooses the confidence and novelty thresholds from data handed in from outside (method only)   policy   which probe next: information gain per cost + epsilon-greedy bandit
 9  diagnosis        traces -> Diagnosis (rules + features + posterior + novelty + explanation)   memory   resolved cases (derived features only); neighbours' opinion mixed into the posterior
 8  bayes            naive Bayes over the ten classes; learning updates; probe value
 7  features         eleven cause-level evidence features          metrics   tie-aware accuracy credit
 6  rules            forward-chaining engine over an episode (original + probe + retry)
 5  signatures       table of known failure signatures (the knowledge-base "signatures")
 4  facts            working-memory vocabulary: Fact, Pattern, derived fact names      switch   the interactive SWITCH (world side)
 3  validator        Trace -> structured Findings (facts observed, never diagnoses)   simulator   labelled-case GENERATOR (world side)   environment   the agent's only door to the switch (owns the approval gate)
 2  trace            request + optional response + elapsed time + Source (original / probe / retry)      actions   Action, risk gate, approval log
 1  parser           ISO 8583 parse() / build()      knowledgebase   the AGENT'S BELIEFS      simulator_world   the WORLD
 0  protocol         wire format, field specs        taxonomy        the ten failure classes (labels only)
```

`simulator_world` sits at layer 1 but may import **only** layer 0 (`protocol`, `taxonomy`). It must never see
`knowledgebase` or anything above it: the agent's beliefs and the world's behaviour have to be able to disagree,
otherwise the evaluation is circular (proposal 5.3).

`simulator` is also WORLD SIDE: it may import only `protocol`, `taxonomy`, `simulator_world`, `parser` and `trace`
(shared infrastructure), never the agent's beliefs or reasoning. It labels every case from its own injection record and
asserts the world's rules (noise policy, response-code table, the fault is really in the bytes) at generation time.

## Data flow of one diagnosis

```
raw strings --Trace.from_raw--> Trace(source) --validate--> Findings --run_rules_on_episode--> facts + hypotheses
   --extract_features--> {response, late, structure, security, card, bin, reversal, anomaly, fields, echo, retry}
   --NaiveBayes.posterior--> posterior --> Diagnosis (+ surprising observations, is_novel, evidence_for)
```

## Proposal modules (section 6) against the code

| Proposal module | Code | Status |
|---|---|---|
| parser | `protocol.py`, `parser.py`, `trace.py`, `validator.py` | built |
| knowledgebase | `knowledgebase.py`, `signatures.py` | built |
| rules | `facts.py`, `rules.py` | built |
| bayes | `features.py`, `bayes.py`, `diagnosis.py` | built |
| simulator | `simulator_world.py` (DEV and TEST configs, noise policy), `simulator.py` (labelled-case generator with generation-time checks), `switch.py` (the interactive switch) | **built** |
| environment | `environment.py` (the agent's only door to the switch; owns the approval gate) | **built** |
| evaluate | `metrics.py` (tie-aware credit) | partial |
| actions (part of the agent) | `actions.py`, risk table in `knowledgebase.py` | **built**: risk per action, fail-closed approval gate; nothing executes actions yet |
| policy | `policy.py` (information gain per cost, epsilon-greedy bandit over realised gain, fixed-order baseline C) | **built**; nothing calls it yet |
| memory | `memory.py` (case memory: derived features and confirmed class, neighbours gated on the same response, mixed into the posterior) | **built**; nothing calls it yet |
| evaluate | `evaluate.py` (harness: baselines A, B, C and the learner on identical cases, bootstrap CIs, learning curve versus a frozen copy, per-class results, robustness, novelty) | **built** |
| agent | `agent.py` (one case per call; plans from the knowledge base; error-driven learning from verified outcomes; bounded trial on unknown codes) | **built** |

## Key decisions

1. **The parser never raises on a string; faults become data.** A failed transaction is exactly the input we expect to
   be broken. Errors are recorded in `ParsedMessage.errors`; non-`str` input is API misuse and raises `TypeError`.
2. **Trust model.** Field *presence* comes from the bitmap and is reliable only if `bitmap_ok`. Decoded *values* are
   trustworthy only while the byte stream is aligned; any shift evidence (truncation, trailing data, unreadable length
   prefix) distrusts every value (`suspect_from`), because the origin of a shift cannot be found from bytes alone.
   Per-field findings from a misaligned message are dropped: they are symptoms, not locations, and acting on them
   would repair the wrong field.
3. **The validator reports facts, not diagnoses.** Diagnosis happens in the rules and the Bayes layer.
4. **Exchanges are separate.** Every finding carries the `Source` of its exchange. Signatures match the original by
   default; probe and retry outcomes enter only through derived facts (`ECHO_OK`, `ECHO_FAILED`, `RETRY_*`). A probe's
   `00` is never an approval of the original. Retry outcomes are recorded but not scored by the rules, because what a
   retry means depends on the action before it (step 5).
5. **Rules rank; they do not give probabilities.** Signature weights combine by noisy-OR and double count correlated
   rows. They exist for Baseline B and for explanation. Calibrated belief lives in the Bayes layer.
6. **One feature per cause.** One underlying fault that trips several rules is one value of one feature, so naive Bayes
   does not count it twice. A feature the trace cannot show is `None` (skipped), never guessed.
7. **Expert-initialised tables, learned afterwards.** `expert_model()` turns the knowledge base plus expert profiles
   into Dirichlet pseudo-counts. The frozen baseline is `expert_model().copy()`; the learner is a copy that receives
   `update_labeled` / `update_soft` / `reinforce`. Every expert number is a provisional assumption tuned on DEV only.
8. **Novelty is not the posterior.** A naive Bayes posterior sums to 1 even for evidence nothing explains.
   `surprising` lists observed values that no class makes plausible; `is_novel(probes_exhausted)` follows the
   proposal. Plain ambiguity (code 05: funds, PIN or card?) is not novelty.
9. **Beliefs are pinned.** Signature weights, the expert model and the protocol spec table are golden files. A change
   is deliberate (`make golden`, reviewed) or it is a bug.
10. **Agent and simulator are independent** (see layering above). DEV matches the agent's beliefs (rules are tuned on
    it); TEST deviates (held-out codes, a stricter switch, a stale BIN table, a shorter wait) and is used once.

11. **Risk belongs to the action, not the class.** `ACTION_RISK` is the single source; `autonomy_of(cls)` is derived. The gate
    (`actions.ApprovalGate`) fails closed and logs every decision.

12. **The switch is a world; the environment is the agent's door.** `Switch` holds the hidden fault and answers raw strings by
    the world's rules (format, mandatory fields, key state, BIN routing, transient timeout, issuer outage, permanent declines,
    human-approved fixes). `Environment.execute` calls the approval gate first and is the only caller of the switch, so the
    gate is binding. Key-exchange traces are not diagnostic (the rules would read their 00 as an echo). The switch checks
    key state and field presence, never the MAC value; repairs know the FORMAT only (stated in the report).

13. **The policy chooses probes, not fixes.** Only two actions produce new diagnostic evidence, `ECHO_TEST` (feature `echo`,
    cost 1.0) and `RETRY` (feature `retry`, cost 2.0, because it re-submits a customer transaction). `policy.py` scores each
    eligible probe as the model's expected entropy drop divided by its cost and blends in what the probe really delivered in
    the same situation (mean realised gain per cost for the current best class, shrinkage strength 5), with an epsilon of 0.1
    for random exploration. It stops when the posterior is confident, no probe is left, or the best value is under 0.01
    bits per cost. Costs, epsilon, shrinkage and the floor are designer constants, never tuned on TEST. Baseline C is the
    same stopping rule with a fixed probe order and no learning.

14. **Memory is mixed in, not multiplied in.** The neighbours were chosen because they look like the new case, and the likelihoods
    already read how it looks; a product would count the evidence twice. `final = (1 - w) * posterior + w * neighbours` with
    `w = S / (S + 10)` (S = summed similarity of at most 10 neighbours) caps the memory at half of the belief, needs at least
    3 neighbours to speak, and smooths so no class is ruled out. Neighbours must show the same `response`: plain Jaccard
    similarity let funds declines pull a timeout case, because most features read "nothing wrong" in every case. The memory
    holds feature values from the closed vocabulary, a class and a step count, nothing else; probe features are dropped.

15. **The agent learns only from verified outcomes, and only from surprises.** A corrective send the switch approved confirms the
    class, one it rejected refutes it, a hand-over teaches nothing. Three measured pitfalls shaped this (details in PROGRESS.md):
    class priors are never updated from outcomes (only fixable classes can be verified, which drove the priors of outages and
    declines to 0.003); confirmations of cases the agent was already confident about are not learned (they sharpened only the
    fixable classes and turned outages into timeouts); and a fix to shared configuration on a request that got no reply is not
    verified by a successful retry (a transient timeout clears by itself). The resend after a repair is an outcome, never a
    `retry` observation. A learning agent makes one bounded trial on a new response code when the rest of the evidence names an
    autonomous, verifiable class; a frozen agent hands over.

16. **The evaluation is a harness above both sides.** `evaluate` is the only module allowed to import the agent and the world
    together, and nothing imports it. Every system sees the same cases in the same order (switch RNG seeded per case
    index), so differences are paired. Intervals are bootstrap over cases. Baselines A and B only diagnose; C is the frozen
    agent with the fixed probe order; the learning curve compares the learner with a frozen copy of itself. Final numbers use
    seeds not used during development; DEV numbers are an upper bound because the generator and the expert model share an author.

17. **Engineer feedback is the unbiased label.** Verified outcomes can only teach classes that have a fix, which in measurement made the
    learner worse than a frozen copy. `Agent.learn_from_engineer(report, truth)` takes the true class of a handed-over case: error-driven (nothing
    learned when the agent was already right and confident), likelihood tables only, never the class priors (handed-over cases are a biased
    sample too). The harness plays the engineer; the agent never sees a label otherwise. `Report.features` carries the derived evidence for it.

## Step 5 history: interfaces the code was built against

- **`simulator` / `environment`:** generate labelled cases from `DEV_WORLD` / `TEST_WORLD`; answer probes (`Source.PROBE`)
  and actions (`Source.RETRY`) with stochastic outcomes. Must assert at generation time that every label equals the
  injected fault and that noise obeys `noise_droppable_request_fields`.
- **`policy`, `memory`, `agent`:** built (decisions 13 to 15).
- **`evaluate`:** built (decision 16). Baselines A (code lookup), B (rules only: `run_rules_on_trace`), C (full agent, fixed probe order, no
  learning); accuracy via `metrics.py` only.
