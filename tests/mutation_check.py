"""Mutation check: apply one small deliberate bug at a time to a COPY of the project and confirm the
test suite fails. A surviving mutant means a behaviour that no test pins down.

    python tests/mutation_check.py          (from the project root; exit code 1 if any mutant survives)
"""
import pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAL = "iso8583_agent/calibration.py"
AC = "iso8583_agent/actions.py"
SW = "iso8583_agent/switch.py"
EN = "iso8583_agent/environment.py"
PO = "iso8583_agent/policy.py"
ME = "iso8583_agent/memory.py"
AG = "iso8583_agent/agent.py"
EV = "iso8583_agent/evaluate.py"
SM = "iso8583_agent/simulator.py"
P, T, V, K, PR, W, R, S, M_, B_, FE, DG = ("iso8583_agent/parser.py", "iso8583_agent/trace.py", "iso8583_agent/validator.py",
                     "iso8583_agent/knowledgebase.py", "iso8583_agent/protocol.py", "iso8583_agent/simulator_world.py", "iso8583_agent/rules.py", "iso8583_agent/signatures.py", "iso8583_agent/metrics.py",
                         "iso8583_agent/bayes.py", "iso8583_agent/features.py", "iso8583_agent/diagnosis.py")

MUTANTS = [
    # --- parser
    (P, "    msg.bitmap_ok = True\n", "    msg.bitmap_ok = False\n", "bitmap_ok never set"),
    (P, "elif length < spec.min_length:", "elif length < 0:", "min-length check disabled"),
    (P, "if codes & SHIFT_EVIDENCE_CODES and msg.bits:", "if False and msg.bits:", "never distrust values after shift evidence"),
    (P, "if pos != len(raw):", "if pos > len(raw):", "trailing data not detected"),
    (P, "if n < self.suspect_from}", "if n <= self.suspect_from}", "trust boundary off by one"),
    (P, "if len(primary) < 16 or not charset_ok(primary, \"x\"):", "if len(primary) < 16:", "bitmap hex check removed"),
    (P, "if prefix_override and strict:", "if False:", "prefix_override allowed with strict"),
    (P, "stray = sorted(set(prefix_override) - set(fields))", "stray = []", "stray prefix_override ignored"),
    (P, "if strict and not charset_ok(value, spec.charset):", "if False:", "strict build skips charset"),
    (P, "if strict and not (len(mti) == 4 and charset_ok(mti, \"n\")):", "if False:", "strict build skips MTI check"),
    (P, "if not 2 <= n <= 128:", "if False:", "bitmap range unchecked"),
    (P, "if strict and not spec.min_length <= len(value) <= spec.length:", "if strict and not len(value) <= spec.length:", "strict build skips min length"),
    # --- protocol
    (PR, "        return all(c in _DIGITS for c in value)", "        return value.isdigit()", "unicode digits accepted"),
    (PR, "return all(c in _ALNUM for c in value)", "return all(c.isalnum() or c == ' ' for c in value)", "unicode letters accepted in 'an'"),
    # --- trace
    (T, "return raw.rstrip(\"\\r\\n\")", "return raw.rstrip()", "trailing spaces stripped"),
    (T, "return raw.rstrip(\"\\r\\n\")", "return raw", "no newline normalisation"),
    (T, "if self.elapsed_ms < 0:", "if False:", "negative elapsed accepted"),
    (T, "if isinstance(self.elapsed_ms, bool) or not isinstance(self.elapsed_ms, int):", "if False:", "elapsed type unchecked"),
    (T, "        return a == b\n", "        return True\n", "stan_matches always true"),
    # --- validator
    (V, "    if not msg.bitmap_ok or msg.mti is None:\n        return []\n    return [Finding(FindingKind.MISSING_MANDATORY_FIELD", "    return [Finding(FindingKind.MISSING_MANDATORY_FIELD", "mandatory check ignores bitmap_ok"),
    (V, "    if not req.bitmap_ok:\n        return []\n    out = []\n    present", "    out = []\n    present", "semantics ignore bitmap_ok"),
    (V, "(EXPIRY_YEAR_BASE + yy, mm) < (today.year, today.month)", "(EXPIRY_YEAR_BASE + yy, mm) <= (today.year, today.month)", "expiry off by one month"),
    (V, "if not 1 <= mm <= 12:", "if not 1 <= mm <= 13:", "month 13 accepted"),
    (V, "if bin_ not in KNOWN_BIN_PREFIXES:", "if False:", "BIN check disabled"),
    (V, "trace.elapsed_ms >= timeout_ms:", "trace.elapsed_ms > timeout_ms:", "timeout boundary"),
    (V, "field = None if kind in MISALIGNMENT_KINDS else e.field", "field = e.field", "misalignment gets a fake location"),
    (V, "any(f in present for f in MAC_FIELDS)", "any(f in present for f in (64,))", "secondary MAC ignored"),
    (V, "if orig_mti not in REVERSIBLE_ORIGINAL_MTIS:", "if False:", "reversal MTI check disabled"),
    (V, "or timeout_ms <= 0:", "or False:", "timeout lower bound removed"),
    (V, "    if resp.mti in RESPONSE_MTIS:\n        out += _mandatory(resp, Side.RESPONSE)\n", "", "response mandatory check removed"),
    (V, "        if code is None:\n", "        if False:\n", "unreadable response code never reported"),
    (V, "if trace.stan_matches() is False:", "if trace.response.fields.get(11) != trace.request.fields.get(11):", "STAN compare uses untrusted values"),
    (V, "f90 = req.get(90)", "f90 = req.fields.get(90)", "reversal check uses untrusted field 90"),
    (V, "code = resp.get(39)", "code = resp.fields.get(39)", "response code read from untrusted values"),
    # --- knowledge base
    (K, "FIELD_DEPENDENCIES: Tuple[Tuple[int, int], ...] = ((52, 53),)", "FIELD_DEPENDENCIES: Tuple[Tuple[int, int], ...] = ()", "52->53 dependency removed"),
    (K, "TIMEOUT_THRESHOLD_MS = 30_000", "TIMEOUT_THRESHOLD_MS = 31_000", "timeout threshold changed"),
    (K, "frozenset({2, 3, 4, 7, 11, 12, 13, 32, 37, 41, 42, 49}),", "frozenset({2, 3, 4, 7, 11, 12, 13, 32, 37, 41, 42}),", "0200 mandatory set loses field 49"),
    (K, 'KNOWN_BIN_PREFIXES: FrozenSet[str] = frozenset({"411111", "422222", "533333"})', 'KNOWN_BIN_PREFIXES: FrozenSet[str] = frozenset({"411111", "422222"})', "BIN table loses an entry"),
    (K, 'ResponseCodeInfo("55", "Incorrect PIN",                              (_F.INVALID_PIN,)),', 'ResponseCodeInfo("55", "Incorrect PIN",                              (_F.INSUFFICIENT_FUNDS,)),', "code 55 points at wrong class"),
    # --- misalignment handling (found by the step 3 scenarios)
    (P, "return bool(set(self.error_codes) & SHIFT_EVIDENCE_CODES)", "return False", "misaligned property always false"),
    (P, "SHIFT_EVIDENCE_CODES = frozenset({ErrorCode.BAD_LENGTH_PREFIX, ErrorCode.TRUNCATED, ErrorCode.TRAILING_DATA})",
        "SHIFT_EVIDENCE_CODES = frozenset({ErrorCode.BAD_LENGTH_PREFIX, ErrorCode.TRUNCATED})", "trailing data not shift evidence"),
    (V, "if msg.misaligned and e.code in _FIELD_LEVEL_CODES:", "if False:", "symptom findings kept from misaligned messages"),
    (V, "ErrorCode.BAD_LENGTH_PREFIX: FindingKind.MESSAGE_LENGTH_INCONSISTENT,", "ErrorCode.BAD_LENGTH_PREFIX: FindingKind.FIELD_LENGTH_VIOLATION,", "bad prefix reported as a located field error"),
    (V, "_FIELD_LEVEL_CODES = frozenset({ErrorCode.BAD_CHARSET, ErrorCode.LENGTH_BELOW_MIN, ErrorCode.LENGTH_EXCEEDS_MAX})",
        "_FIELD_LEVEL_CODES = frozenset({ErrorCode.BAD_CHARSET, ErrorCode.LENGTH_BELOW_MIN})", "over-max symptom leaks from misaligned message"),
    (V, "_FIELD_LEVEL_CODES = frozenset({ErrorCode.BAD_CHARSET, ErrorCode.LENGTH_BELOW_MIN, ErrorCode.LENGTH_EXCEEDS_MAX})",
        "_FIELD_LEVEL_CODES = frozenset({ErrorCode.LENGTH_BELOW_MIN, ErrorCode.LENGTH_EXCEEDS_MAX})", "charset symptom leaks from misaligned message"),
    # --- rule engine
    (R, "return 1.0 - prod(1.0 - w for w in weights)", "return max(weights, default=0.0)", "noisy-OR replaced by max"),
    (R, "hypotheses.sort(key=lambda h: (-round(h.score, 9), int(h.cls)))", "hypotheses.sort(key=lambda h: (-round(h.score, 9), -int(h.cls)))", "tie-break reversed"),
    (R, "        if any(pattern.matches(f) for f in facts):\n            return None", "        if False:\n            return None", "forbids ignored"),
    (R, "        if not hits:\n            return None", "        if False:\n            return None", "requires ignored"),
    (R, "if fact not in memory and fact not in new:", "if fact not in new:", "forward chaining re-derives known facts"),
    (R, 'Derived.APPROVED, [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE) if f.value == "00"]', 'Derived.APPROVED, [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE) if f.value == "01"]', "APPROVED matches wrong code"),
    (R, 'Derived.DECLINED, [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE) if f.value != "00"]', 'Derived.DECLINED, [f for f in _select(facts, [K.RESPONSE_CODE], Side.RESPONSE) if f.value == "00"]', "DECLINED inverted"),
    (R, "if approved and fault else []", "if approved or fault else []", "conflict needs only one side"),
    (R, "_LOCATABLE_KINDS = (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION, K.MISSING_MANDATORY_FIELD, K.EXPIRY_INVALID)",
        "_LOCATABLE_KINDS = (K.FIELD_LENGTH_VIOLATION, K.FIELD_CHARSET_VIOLATION, K.MISSING_MANDATORY_FIELD)", "expiry month not locatable"),
    (R, "K.MISSING_MANDATORY_FIELD, K.DEPENDENCY_VIOLATED, K.MAC_ABSENT, K.UNSUPPORTED_MTI,", "K.MISSING_MANDATORY_FIELD, K.DEPENDENCY_VIOLATED, K.MAC_ABSENT,", "unsupported MTI not a request fault"),
    (R, "K.MTI_UNREADABLE, K.BITMAP_UNREADABLE, K.MISSING_MANDATORY_FIELD, K.RESPONSE_CODE_UNREADABLE)", "K.MTI_UNREADABLE, K.BITMAP_UNREADABLE, K.RESPONSE_CODE_UNREADABLE)", "response missing a field not 'garbled'"),
    (R, "self.hypotheses[0].score - (self.hypotheses[1].score if len(self.hypotheses) > 1 else 0.0)", "self.hypotheses[0].score + (self.hypotheses[1].score if len(self.hypotheses) > 1 else 0.0)", "margin sign"),
    (R, 'return "mixed" if loc and unloc else "locatable" if loc else "unlocatable" if unloc else None', 'return "mixed" if loc and unloc else "unlocatable" if loc else "locatable" if unloc else None', "repair_target swapped"),
    (R, "return self._has(Derived.APPROVED) and not self.hypotheses", "return self._has(Derived.APPROVED)", "no_failure ignores hypotheses"),
    (R, "            return not self._has(Derived.APPROVED)", "            return True", "unexplained ignores approval"),
    (R, "        initial.add(Fact.of(key, value=value, source=Source.ORIGINAL))", "        pass", "context facts dropped"),
    (R, "            context.append(Fact.of(Ctx.REQUEST_MTI, value=t.request.mti, source=t.source))", "            pass", "request MTI context not supplied"),
    (R, "best = round(self.hypotheses[0].score, 9)", "best = self.hypotheses[0].score + 1", "tied_top always empty"),
    (R, "return sorted((f for f in self.facts if f.name in NOVELTY_KINDS), key=lambda f: f.sort_key)", "return []", "novelty signals dropped"),
    # --- signature table
    (S, "return {1: 0.85, 2: 0.50}.get(n_classes, 0.35)", "return {1: 0.50, 2: 0.50}.get(n_classes, 0.35)", "single-class code weight lowered"),
    (S, '_sig("S4.silent_timeout", F.TIMEOUT, 0.75,', '_sig("S4.silent_timeout", F.TIMEOUT, 0.45,', "timeout weight lowered"),
    (S, "[silent, exceeded], [fault, echo_failed],", "[silent, exceeded], [echo_failed],", "silent-timeout ignores a faulty request"),
    (S, '_sig("S3.dependency", F.SECURITY_MAC_FAILURE, 0.80,', '_sig("S3.dependency", F.SECURITY_MAC_FAILURE, 0.30,', "dependency -> class 3 weakened"),
    (S, '[_p(K.MISSING_MANDATORY_FIELD, REQ)],', '[_p(K.MISSING_MANDATORY_FIELD)],', "class 2 signature not side-specific"),
    (S, '_p(Ctx.REQUEST_MTI, value="0400")', '_p(Ctx.REQUEST_MTI, value="0200")', "STAN rule fires for wrong MTI"),
    (S, '_sig("S10.bin", F.ROUTING_FAILURE, 0.50,', '_sig("S10.bin", F.ROUTING_FAILURE, 0.90,', "unknown BIN overweighted"),
    (S, '_sig("S4.late", F.TIMEOUT, 0.50, [exceeded], [silent],', '_sig("S4.late", F.TIMEOUT, 0.50, [exceeded], [],', "late-response rule also fires on silence"),
    # --- source tagging, probes, episodes, metrics (step 3.1)
    (R, "Fact.of(Derived.SILENT, source=Source.ORIGINAL)", "Fact.of(Derived.SILENT)", "SILENT carries no source"),
    (R, "        initial.add(Fact.of(key, value=value, source=Source.ORIGINAL))", "        initial.add(Fact.of(key, value=value))", "low-level context facts carry no source"),
    (R, "def _select(facts, names=None, side=None, source=Source.ORIGINAL):", "def _select(facts, names=None, side=None, source=None):", "derive rules read every source (probe leaks into original)"),
    (R, 'if f.value == "0800")', 'if f.value == "0200")', "any probe counts as an echo"),
    (R, "    if sources.count(Source.ORIGINAL) != 1:", "    if False:", "episode without exactly one original accepted"),
    (R, "    if repeated:", "    if False:", "repeated sources accepted"),
    (R, "return has_gap and round(self.hypotheses[0].score, 9) < CONFIDENT_SCORE", "return has_gap or round(self.hypotheses[0].score, 9) < CONFIDENT_SCORE", "unexplained: weak OR gap"),
    (R, "        return \"ok\", tuple(ok)", "        return \"failed\", tuple(ok)", "an answered 00 counts as failed"),
    (S, "def _p(name, side=None, field=None, value=None, source=Source.ORIGINAL):", "def _p(name, side=None, field=None, value=None, source=None):", "signature patterns match any source"),
    (V, "return [replace(f, source=trace.source) for f in findings]", "return findings", "findings not stamped with their source"),
    (T, "        if not isinstance(self.source, Source):", "        if False:", "trace source type unchecked"),
    (M_, "    if k < 1:", "    if False:", "top-k accepts k < 1"),
    (M_, "        group = group[:]\n        rng.shuffle(group)", "        group = group[:]", "random tie-break does not shuffle"),
    (P, "    if not isinstance(raw, str):", "    if False:", "parse accepts non-str"),
    # --- naive Bayes layer (step 4)
    (B_, "math.log(prior[c]) + self.log_likelihood(c, features) for c in CLASSES", "0.0 + self.log_likelihood(c, features) for c in CLASSES", "posterior ignores the prior"),
    (B_, "{c: post.logw[c] + self.log_likelihood(c, features) for c in CLASSES}", "{c: self.log_likelihood(c, features) for c in CLASSES}", "sequential update forgets earlier evidence"),
    (B_, "for f, v in features.items() if v is not None)", "for f, v in features.items())", "unobserved features are not skipped"),
    (B_, "return max(self.likelihood(c, feature, value) for c in CLASSES)", "return min(self.likelihood(c, feature, value) for c in CLASSES)", "explained needs every class"),
    (B_, "others = {c: p for c, p in posterior.probs.items() if c != cls}", "others = {c: p for c, p in posterior.probs.items()}", "refuted class still receives the counts"),
    (B_, "        if confirmed:\n            self.update_labeled(features, cls, weight, count_prior=False)\n            return", "        if False:\n            self.update_labeled(features, cls, weight, count_prior=False)\n            return", "confirmation is not learned"),
    (B_, "return {v: sum(post.probs[c] * self.likelihood(c, feature, v) for c in CLASSES) for v in FEATURES[feature]}", "return {v: sum(self.likelihood(c, feature, v) for c in CLASSES) / 10 for v in FEATURES[feature]}", "predictive ignores the posterior"),
    (B_, "return round(self.top_prob, 9) >= CONFIDENT_POSTERIOR", "return round(self.top_prob, 9) > CONFIDENT_POSTERIOR", "confidence bar exclusive"),
    (B_, "            if self.prior_counts[c] <= 0:", "            if False:", "non-positive prior counts accepted"),
    (FE, "return any(f.name == (name.value if hasattr(name, \"value\") else name) and f.source == ORIGINAL.value", "return any(f.name == (name.value if hasattr(name, \"value\") else name)", "features read probe/retry findings as the original"),
    (FE, "        elif resp.get(11) is not None and req.get(11) is not None:", "        elif True:", "anomaly NONE claimed without comparable STANs"),
    (FE, "late = \"LATE\" if has(K.WAIT_EXCEEDED_TIMEOUT) else \"ON_TIME\"", "late = \"ON_TIME\"", "late never reported"),
    (FE, "    if req.bitmap_ok:\n        security =", "    if True:\n        security =", "security guessed when the bitmap is unreadable"),
    (FE, "    elif today is not None and req.get(14) is not None and not has(K.EXPIRY_INVALID, \"request\"):", "    elif req.get(14) is not None and not has(K.EXPIRY_INVALID, \"request\"):", "card OK claimed without a reference date"),
    (DG, "return bool(self.surprising) or (probes_exhausted and not self.confident)", "return bool(self.surprising) and (probes_exhausted and not self.confident)", "novelty needs both conditions"),
    (DG, "rules = run_rules_on_episode(traces, today=today, timeout_ms=timeout_ms)", "rules = run_rules_on_episode(traces, timeout_ms=timeout_ms)", "diagnose drops the reference date"),
    # --- documentation harness (each must make tests/test_harness.py or another test fail)
    ("iso8583_agent/ARCHITECTURE.md", " 9  diagnosis        traces", " 9  dgnosis          traces", "harness: diagram misnames a module"),
    ("iso8583_agent/ARCHITECTURE.md", " 8  bayes            naive Bayes", " 7  bayes            naive Bayes", "harness: diagram puts a module on the wrong layer"),
    ("AGENTS.md", "## 4. How do I verify it?", "## 4. How do I check it?", "harness: a question heading is renamed"),
    ("AGENTS.md", "make lint       # the three parts", "make lnt        # the three parts", "harness: a Makefile target is undocumented"),
    ("AGENTS.md", "Built (proposal modules): `parser`,", "Built (proposal modules): `reporting`, `parser`,", "harness: AGENTS claims an unbuilt module is built"),
    ("AGENTS.md", "Not built yet (no such module exists): none.", "Not built yet (no such module exists): `parser`.", "harness: AGENTS says a built module is not built"),
    ("AGENTS.md", "[`PROGRESS.md`](PROGRESS.md) has the detail", "[`PROGRESS.md`](PROGRESSS.md) has the detail", "harness: a markdown link is broken"),
    ("iso8583_agent/CONSTRAINTS.md", "`tests/test_world.py::Independence`", "`tests/test_world.py::Independance`", "harness: a constraint names a test class that does not exist"),
    ("iso8583_agent/CONSTRAINTS.md", "Enforced by `tests/test_trace.py::LineTerminators`.", "Always do this.", "harness: a rule declares no enforcement"),
    ("Makefile", ".PHONY: help setup", ".PHONY: extra help setup", "harness: a Makefile target is declared but not defined"),
    ("Makefile", "test:  ## run the whole test suite (~10 s)\n\t$(PY) -m unittest discover", "test:  ## run the whole test suite (~10 s)\n    $(PY) -m unittest discover", "harness: a Makefile recipe indented with spaces"),
    ("requirements-dev.txt", "coverage==7.17.5", "coverage", "harness: a dev requirement is unpinned"),
    ("PROGRESS.md", "Last updated: 2026-12-21", "Last updated: soon", "harness: PROGRESS has no date"),
    ("examples/diagnose_one.py", 'REPLY = {3: "000000", 11: "000123", 37: "123456789012", 38: "A1B2C3", 39: "55"}', 'REPLY = {3: "000000", 11: "000123", 37: "123456789012", 38: "A1B2C3", 39: "51"}', "harness: the demo no longer reaches its documented result"),
    ("tests/test_facts.py", 'self.assertEqual(Fact.from_finding(Finding(K.NO_RESPONSE, Side.TRACE)).source, "original")', 'self.assertEqual(Fact.from_finding(Finding(K.NO_RESPONSE, Side.TRACE)).source, "original") or True', "harness: a vacuous assertion is added"),
    ("iso8583_agent/taxonomy.py", "from enum import IntEnum", "from enum import IntEnum\nfrom . import protocol  # noqa", "harness: a same-layer import is added"),
    ("iso8583_agent/taxonomy.py", "from enum import IntEnum", "from enum import IntEnum\nimport coverage  # noqa", "harness: a third-party import is added"),
    # --- interactive switch, environment, review fixes (step 5.2)
    (SW, "        if not self.key_synced or 64 not in fields or (52 in fields and 53 not in fields):", "        if 64 not in fields or (52 in fields and 53 not in fields):", "switch: key state ignored"),
    (SW, "not 1 <= int(fields[14][2:]) <= 12", "not 1 <= int(fields[14][2:]) <= 13", "switch: month 13 accepted"),
    (SW, "if not self.config_fixed and fields[2][:6] not in self.world.routed_bin_prefixes:", "if fields[2][:6] not in self.world.routed_bin_prefixes:", "switch: a configuration change does not fix routing"),
    (SW, "self.label == F.REVERSAL_PROBLEM and mti == \"0400\" and not self.reversal_fixed", "self.label == F.REVERSAL_PROBLEM and mti == \"0400\" and False", "switch: reversal problem cleared without the fix"),
    (SW, "            self.key_synced = True\n        return \"00\"", "        return \"00\"", "switch: key exchange does not sync the key"),
    (SW, "        if self.outage_active:                                  # the issuer side is down: no management traffic either\n            return self._outage_reply()", "", "switch: echo works during an outage"),
    (SW, "        if self.label in DECLINES:\n            return self.original.response_code", "        if self.label in DECLINES:\n            return \"00\"", "switch: a decline is cleared by a resend"),
    (SW, "            self.timeout_active = False\n", "", "switch: a cleared timeout comes back"),
    (SW, "            if code == \"00\":\n                self.approved = True", "            self.approved = True", "switch: any answer counts as approved"),
    (SW, "if self.label is None:                                  # an unknown failure no agent action can clear", "if False:", "switch: unknown failures can be cleared"),
    (AG, "                if trial or not confident_before:", "                if True:", "agent: confirmations of confident cases are learned"),
    (AG, "if not (result.executed and result.diagnostic and result.trace is not None):", "if not (result.executed and result.trace is not None):", "agent: a non-diagnostic exchange becomes evidence"),
    (AG, "self.model.reinforce(d.features, cls, post, confirmed=False)", "self.model.reinforce(d.features, cls, post, confirmed=True)", "agent: a refutation is counted as a confirmation"),
    (AG, "if verified is not None and cls in ADMIN_FIXES and original.response is None:", "if False:", "agent: configuration fixes verified by silence"),
    (EV, "InfoGainPolicy(random.Random(s)), learn=False", "InfoGainPolicy(random.Random(s)), learn=True", "evaluate: the frozen copy learns"),
    (EV, "seed * 1_000_003 + index", "seed * 1_000_003", "evaluate: every case reuses one switch seed"),
    (EV, "means[int(0.975 * resamples) - 1]", "means[int(0.5 * resamples)]", "evaluate: the interval's upper end is the median"),
    (EV, "[0.0 if r.resolved else r.top1 for r in handed]", "[r.top1 for r in handed]", "evaluate: a self-cleared case counts as a right handover"),
    (EV, "r.label in VERIFIABLE]", "r.label not in VERIFIABLE]", "evaluate: fixable and other classes swapped"),
    (EV, "return 1.0 if r.resolved else r.top1", "return 1.0 if r.resolved else 0.0", "evaluate: a right handover is not a good outcome"),
    (AG, "if report.posterior.top is truth and report.posterior.confident:", "if report.posterior.top is truth:", "agent: engineer feedback skips an unsure right answer"),
    (AG, "self.model.reinforce(dict(report.features), truth, report.posterior, confirmed=True)", "self.model.reinforce(dict(report.features), truth, report.posterior, confirmed=False)", "agent: engineer feedback refutes instead of teaching"),
    (AG, "if not self.learn or report.outcome != ESCALATED or not report.features:", "if not self.learn or not report.features:", "agent: engineer feedback on resolved cases"),
    (EV, "dataclasses.replace(trace, response=None, elapsed_ms=None)", "dataclasses.replace(trace, response=None)", "evaluate: the lost reply keeps its elapsed time"),
    (EV, "        env.original = view\n", "        pass\n", "evaluate: the agent is not shown the degraded view"),
    (EV, "params = Params(p_drop_each=p) if kind == \"fields\" else Params(p_hide_elapsed=p) if kind == \"elapsed\" else Params()", "params = Params(p_drop_each=p)", "evaluate: every robustness kind drops fields"),
    (EV, 'cases = list(generate_dataset(before, at, s)) + list(generate_dataset(after, n - at, s + 100))', 'cases = list(generate_dataset(before, at, s)) + list(generate_dataset(before, n - at, s + 100))', "drift: the world never changes"),
    (EV, 'worlds = [before] * at + [after] * (n - at)', 'worlds = [before] * n', "drift: the switch stays in the old world"),
    (EV, '"frozen": (False, False)', '"frozen": (True, False)', "drift: the frozen agent learns"),
    (EV, '"learner": (True, False)', '"learner": (True, True)', "drift: the plain learner gets engineer feedback"),
    (EV, 'after_idx = [k * n + i for k in range(len(seeds)) for i in range(at, n)]', 'after_idx = [k * n + i for k in range(len(seeds)) for i in range(0, n)]', "drift: the paired difference includes the cases before the change"),
    (EV, 'if not 0 < at < n or at % window or n % window:', 'if not 0 < at < n:', "drift: a change off a window boundary is accepted"),
    ("iso8583_agent/bayes.py", "            self.update_labeled(features, cls, weight, count_prior=False)\n            return", "            self.update_labeled(features, cls, weight)\n            return", "bayes: confirmed outcomes move the class priors"),
    (ME, "if symptom is None or dict(c.features).get(GATE_FEATURE) == symptom]", "]", "memory: neighbours need not show the same response"),
    (ME, "mixed = {c: (1.0 - w) * post.probs[c] + w * dist[c] for c in CLASSES}", "mixed = {c: post.probs[c] * dist[c] for c in CLASSES}", "memory: opinion multiplied in (double counting)"),
    (ME, "raw = {c: self.smoothing for c in CLASSES}", "raw = {c: 0.0 for c in CLASSES}", "memory: no smoothing"),
    (PO, "        return (self.prior_strength * model_value(model, post, probe) + n * mean) / (self.prior_strength + n)", "        return (self.prior_strength * model_value(model, post, probe) + n * mean) / self.prior_strength", "policy: experience is not shrunk"),
    (PO, "        if post.confident:\n            return None\n        todo = eligible(self.probes, features, tried)\n        if not todo:\n            return None\n        if self.rng", "        todo = eligible(self.probes, features, tried)\n        if not todo:\n            return None\n        if self.rng", "policy: probes even when confident"),
    (PO, "    return model.expected_information_gain(post, probe.feature) / probe.cost", "    return model.expected_information_gain(post, probe.feature)", "policy: cost ignored"),
    (EN, "        decision = self._gate.authorize(action)\n        if not decision.permitted:", "        decision = self._gate.authorize(action)\n        if False:", "environment: a refused action still runs"),
    (EN, "editable = req.bitmap_ok and not req.misaligned and not req.unparsed and req.mti is not None", "editable = req.bitmap_ok and req.ok and req.mti is not None", "environment: local faults not repairable"),
    (EN, "editable = req.bitmap_ok and not req.misaligned and not req.unparsed and req.mti is not None", "editable = req.bitmap_ok and req.mti is not None", "environment: misaligned messages are edited"),
    (EN, "return StepResult(action, d, True, \"key exchange sent\", self._exchange(self._management(KEY_EXCHANGE_CODE), Source.PROBE), False)", "return StepResult(action, d, True, \"key exchange sent\", self._exchange(self._management(KEY_EXCHANGE_CODE), Source.PROBE), True)", "environment: key exchange enters the diagnosis"),
    (EN, "self._stan += 1", "pass", "environment: every probe has the same STAN"),
    (AC, "    if len(v) < spec.min_length:", "    if len(v) < 0:", "repair: short values not padded"),
    (AC, "left = spec.charset == \"n\" and spec.ftype == FIXED", "left = spec.charset == \"n\"", "repair: a PAN is padded on the left"),
    (AC, "if self.name in ACTIONS_NEEDING_FIELD and self.field is None:", "if False:", "action: a repair without a field"),
    (AC, "if self.name not in ACTIONS_NEEDING_FIELD and self.field is not None:", "if False:", "action: a field on an action that takes none"),
    (B_, "self.update_soft(features, others, weight, count_prior=False)", "self.update_soft(features, others, weight)", "bayes: a refuted action moves the priors"),
    (B_, "        if count_prior:\n            self.prior_counts[cls] += weight", "        self.prior_counts[cls] += weight", "bayes: count_prior ignored"),
    (DG, "        if self.no_failure:\n            return False\n", "", "diagnosis: an approved transaction is novel"),
    (B_, "        placed = sum(len(g) for g in groups[:at])", "        placed = 0", "bayes: tie credit ignores better classes"),
    (SM, "dropped = tuple(n for n in candidates if rng.random() < p.p_drop_each)", "dropped = tuple(n for n in candidates[:1] if rng.random() < p.p_drop_each)", "simulator: the sweep drops at most one field"),
    # --- actions and the approval gate (step 5.1)
    (AC, "elif self._approver is None:", "elif False:", "gate: no approver treated as approval"),
    (AC, "if answer is True \\", "if answer:  \\", "gate: any truthy answer approves"),
    (AC, "if action.risk is not Risk.HIGH:", "if action.risk is Risk.INFORM:", "gate: low risk actions need approval"),
    (AC, "except Exception as exc:", "except KeyError as exc:", "gate: a crashing approver is not a refusal"),
    (AC, "        self._log.append(d)\n", "", "gate: decisions not logged"),
    (K, "if Risk.HIGH in risks:", "if Risk.INFORM in risks:", "autonomy: wrong risk makes a class need approval"),
    (K, "ESCALATE: Risk.INFORM, PROPOSE_REVERSAL_FIX: Risk.HIGH,", "ESCALATE: Risk.INFORM, PROPOSE_REVERSAL_FIX: Risk.LOW,", "autonomy: reversal fix no longer high risk"),
    (AC, "not 2 <= self.field <= 128", "not 1 <= self.field <= 128", "action: field 1 accepted"),
    # --- calibration (step 4.1)
    (CAL, "key=lambda p: (p[0], p[1]))", "key=lambda p: (p[1], p[1]))", "calibration: equal-score cases are sorted by credit alone"),
    (CAL, "if round(score, 9) >= bar - TOL]", "if round(score, 9) > bar + TOL]", "calibration: a score exactly at the bar is excluded"),
    (CAL, "    if len(kept) < window:\n        return False", "    if len(kept) < 1:\n        return False", "calibration: too few cases accepted"),
    (CAL, "if false <= max_false + TOL and found >= min_detect - TOL:", "if false <= max_false + TOL and found > min_detect:", "calibration: detection target off by one"),
    (CAL, "if false <= max_false + TOL and found >= min_detect - TOL:", "if false < max_false and found >= min_detect - TOL:", "calibration: false-novelty limit off by one"),
    (CAL, "return float(f\"{math.sqrt(ok[0] * ok[-1]):.3g}\")", "return float(f\"{ok[0]:.3g}\")", "calibration: novelty bar sits on the edge of the feasible range"),
    (CAL, "ordered = sorted(((round(sc, 9), cr) for sc, cr in pairs)", "ordered = sorted(((round(sc, 9), 1.0) for sc, cr in pairs)", "calibration: credit ignored"),
    (B_, "return round(self.top_prob, 9) >= CONFIDENT_POSTERIOR", "return self.top_prob >= CONFIDENT_POSTERIOR", "bayes: float noise at the confidence bar"),
    (R, "return has_gap and round(self.hypotheses[0].score, 9) < CONFIDENT_SCORE", "return has_gap and self.hypotheses[0].score < CONFIDENT_SCORE", "rules: float noise at the rule confidence bar"),
    (B_, "return round(self.best_explanation(feature, value), 9) >= eps", "return self.best_explanation(feature, value) > eps", "bayes: a value exactly at the novelty bar is surprising"),
    (B_, "EXPLAINED_MIN = 0.0397 ", "EXPLAINED_MIN = 0.04 ", "bayes: novelty bar changed without recalibrating"),
    (R, "CONFIDENT_SCORE = 0.76 ", "CONFIDENT_SCORE = 0.75 ", "rules: rule bar changed without recalibrating"),
    (B_, "CONFIDENT_POSTERIOR = 0.49 ", "CONFIDENT_POSTERIOR = 0.48 ", "bayes: posterior bar changed without recalibrating"),
    # --- simulator world
    (W, "no_response_wait_ms=20_000,", "no_response_wait_ms=30_000,", "test world no longer waits less than the agent"),
    (W, '_DEV_CODES[F.SECURITY_MAC_FAILURE] + ("A0",)', '_DEV_CODES[F.SECURITY_MAC_FAILURE]', "held-out code removed from test world"),
]


def run_suite(cwd):
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-f"], cwd=cwd, capture_output=True, text=True)
    return r.returncode


def main():
    match = sys.argv[sys.argv.index("--match") + 1] if "--match" in sys.argv else None
    jobs = [m for m in MUTANTS if match is None or match in m[3]]
    survivors, bad_anchor = [], []
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp) / "proj"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", "*.zip", ".git"))
        if run_suite(work) != 0:
            print("baseline suite fails; fix that first"); return 2
        for rel, old, new, label in jobs:
            path = work / rel
            original = path.read_text()
            if original.count(old) != 1:
                bad_anchor.append((label, original.count(old))); continue
            path.write_text(original.replace(old, new))
            try:
                killed = run_suite(work) != 0
            finally:
                path.write_text(original)
            print(("killed   " if killed else "SURVIVED ") + label)
            if not killed:
                survivors.append(label)
    print(f"\n{len(jobs) - len(survivors) - len(bad_anchor)} killed, {len(survivors)} survived, {len(bad_anchor)} bad anchors")
    for label, n in bad_anchor:
        print(f"  bad anchor ({n} matches): {label}")
    for s in survivors:
        print("  survivor:", s)
    return 1 if survivors or bad_anchor else 0


if __name__ == "__main__":
    sys.exit(main())
