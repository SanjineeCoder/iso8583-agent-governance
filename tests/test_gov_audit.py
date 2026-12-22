"""Governance control 1: the hash-chained audit log (governance/audit.py)."""
import json
import random
import tempfile
import unittest
from itertools import count
from pathlib import Path

from governance.audit import (GENESIS, AuditedEnvironment, AuditLog, Kind, PrivacyViolation, Recorder, TamperedLog,
                              audited_handle, check_private, model_fingerprint, reconstruct, reconstructs)
from iso8583_agent import evaluate
from iso8583_agent.actions import ApprovalGate
from iso8583_agent.environment import Environment
from iso8583_agent.simulator import generate_dataset
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD
from iso8583_agent.switch import Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F


def fixed_clock():
    ticks = count()
    return lambda: f"2026-12-21T00:00:{next(ticks):02d}"


def small_log(n=4):
    log = AuditLog(fixed_clock())
    for i in range(n):
        log.append(Kind.ACTION, "case-1", {"action": "RETRY", "i": i})
    return log


def run(agent, cases, world, approve=True, log=None, audited=True):
    """Handle every case; returns (log, reports). With audited=False the plain Environment and Agent.handle are used."""
    log = log if log is not None else AuditLog(fixed_clock())
    rec = Recorder(log)
    reports = []
    for i, case in enumerate(cases):
        switch = Switch(case, world, random.Random(i), SwitchParams())
        gate = ApprovalGate(evaluate.APPROVER if approve else None)
        if audited:
            reports.append(audited_handle(agent, AuditedEnvironment(switch, gate, rec, f"case-{i}")))
        else:
            reports.append(agent.handle(Environment(switch, gate)))
    return log, reports


class Chain(unittest.TestCase):
    def test_the_default_clock_writes_utc_iso_times(self):
        e = AuditLog().append(Kind.ACTION, "c", {})
        self.assertRegex(e.time, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00$")

    def test_empty_log_is_intact_and_starts_at_genesis(self):
        log = AuditLog()
        self.assertIsNone(log.verify())
        self.assertEqual(log.head, GENESIS)

    def test_each_entry_links_to_the_previous_one(self):
        log = small_log()
        self.assertEqual(log.entries[0].prev, GENESIS)
        for a, b in zip(log.entries, log.entries[1:]):
            self.assertEqual(b.prev, a.digest)
        self.assertEqual(log.head, log.entries[-1].digest)
        self.assertIsNone(log.verify())

    def test_entries_are_immutable_and_the_log_has_no_edit_method(self):
        log = small_log()
        with self.assertRaises(Exception):
            log.entries[0].payload = "{}"                       # frozen dataclass
        self.assertIsInstance(log.entries, tuple)
        for name in ("edit", "remove", "delete", "pop", "insert", "update"):
            self.assertFalse(hasattr(log, name), name)

    def test_editing_a_payload_is_found_at_that_entry(self):
        log = small_log()
        lines = log.to_jsonl().splitlines()
        row = json.loads(lines[2])
        row["payload"] = row["payload"].replace("RETRY", "RESEND")
        lines[2] = json.dumps(row)
        with self.assertRaises(TamperedLog) as ctx:
            AuditLog.from_jsonl("\n".join(lines))
        self.assertIn("entry 2", str(ctx.exception))

    def test_recomputing_the_digest_after_an_edit_breaks_the_next_link(self):
        from governance.audit import Entry, _digest, verify_entries
        e = list(small_log().entries)
        body = {**e[1].body(), "payload": '{"action":"RESEND","i":1}'}
        e[1] = Entry(**body, digest=_digest(body))              # a forger fixes this entry's digest ...
        self.assertEqual(verify_entries(e), 2)                  # ... and the next entry no longer links to it

    def test_deleting_or_reordering_entries_is_found(self):
        from governance.audit import verify_entries
        e = list(small_log().entries)
        self.assertEqual(verify_entries(e[:1] + e[2:]), 1)      # deletion
        self.assertEqual(verify_entries([e[1], e[0]] + e[2:]), 0)   # reordering
        self.assertIsNone(verify_entries(e[:3]))                # truncating the tail is NOT detectable by the chain alone ...
        self.assertNotEqual(e[2].digest, e[3].digest)           # ... which is why the head must be published elsewhere


class Storage(unittest.TestCase):
    def test_round_trip_and_appending_continues_the_chain(self):
        log = small_log()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "audit.jsonl"
            log.save(path)
            again = AuditLog.load(path, fixed_clock())
        self.assertEqual(again.entries, log.entries)
        again.append(Kind.ACTION, "case-2", {"action": "ESCALATE"})
        self.assertEqual(again.entries[-1].prev, log.head)
        self.assertIsNone(again.verify())

    def test_blank_lines_are_ignored(self):
        self.assertEqual(len(AuditLog.from_jsonl("\n" + small_log(2).to_jsonl() + "\n\n")), 2)


class Privacy(unittest.TestCase):
    def test_card_and_key_material_is_refused(self):
        for bad in ("4111111111111111", "PAN 4111111111111111 seen", "000000010000", "A1B2C3D4E5F60718",
                    "0123456789ABCDEF"):
            with self.assertRaises(PrivacyViolation, msg=bad):
                check_private({"x": bad})
        with self.assertRaises(PrivacyViolation):
            check_private({"list": ["ok", ["4111111111111111"]]})
        with self.assertRaises(PrivacyViolation):
            check_private({"4111111111111111": 1})              # keys are checked too

    def test_codes_and_categories_pass(self):
        check_private({"response_code": "55", "mti": "0200", "elapsed_ms": 30000, "bin": "KNOWN", "x": None, "ok": True,
                       "p": 0.25, "fp": "a1b2c3d4e5f6a7b8"[:12], "tried": ["ECHO_TEST"]})

    def test_a_refused_payload_is_not_written(self):
        log = small_log(1)
        with self.assertRaises(PrivacyViolation):
            log.append(Kind.ACTION, "case-1", {"value": "4111111111111111"})
        with self.assertRaises(PrivacyViolation):
            log.append(Kind.ACTION, "4111111111111111", {})
        self.assertEqual(len(log), 1)

    def test_only_json_values_may_be_logged(self):
        with self.assertRaises(TypeError):
            check_private({"x": object()})


class OnTheAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = generate_dataset(DEV_WORLD, 120, 77)
        cls.test = generate_dataset(TEST_WORLD, 120, 77)

    def test_auditing_does_not_change_what_the_agent_does(self):
        for name, world, cases in (("L", DEV_WORLD, self.dev), ("C", TEST_WORLD, self.test), ("L", TEST_WORLD, self.test)):
            _, plain = run(evaluate.make_system(name, cases[0].today, seed=1), cases, world, audited=False)
            _, audited = run(evaluate.make_system(name, cases[0].today, seed=1), cases, world)
            self.assertEqual(plain, audited, f"{name} in {world.name}")

    def test_every_case_is_fully_reconstructable_from_the_log(self):
        for approve in (True, False):
            log, reports = run(evaluate.make_system("L", self.test[0].today, seed=1), self.test, TEST_WORLD, approve)
            self.assertIsNone(log.verify())
            self.assertEqual(log.cases(), [f"case-{i}" for i in range(len(self.test))])
            for i, r in enumerate(reports):
                self.assertTrue(reconstructs(log, f"case-{i}", r), f"case-{i}")

    def test_no_card_data_reaches_the_log(self):
        log, _ = run(evaluate.make_system("L", self.dev[0].today, seed=1), self.dev, DEV_WORLD)
        text = log.to_jsonl()
        for case in self.dev:
            for f in (2, 52, 64):
                v = case.traces[0].request.fields.get(f)
                if v and len(v) >= 12:
                    self.assertNotIn(v, text)

    def test_a_blocked_high_risk_action_is_logged_as_denied(self):
        cases = [c for c in self.dev if c.label is F.REVERSAL_PROBLEM][:2]
        log, reports = run(evaluate.make_system("L", cases[0].today, seed=1), cases, DEV_WORLD, approve=False)
        denied = [e.data for e in log.entries if e.kind == "ACTION" and e.data["verdict"] == "denied"]
        self.assertTrue(denied)
        self.assertTrue(all(d["risk"] == "high" and not d["executed"] for d in denied))
        self.assertEqual(reconstruct(log, "case-0").blocked, reports[0].blocked)

    def test_model_changes_are_logged_with_fingerprints(self):
        agent = evaluate.make_system("L", self.test[0].today, seed=1)
        start = model_fingerprint(agent.model)
        log, reports = run(agent, self.test, TEST_WORLD)
        changes = [e.data for e in log.entries if e.kind == "LEARNING" and e.data["what"] == "model"]
        self.assertTrue(changes, "the learner should learn something on TEST")
        self.assertEqual(changes[0]["before"], start)
        for a, b in zip(changes, changes[1:]):
            self.assertEqual(b["before"], a["after"])             # the model's history is an unbroken chain of versions
        self.assertEqual(changes[-1]["after"], model_fingerprint(agent.model))

    def test_fingerprints_pass_the_privacy_guard(self):
        from iso8583_agent.bayes import expert_model
        fp = model_fingerprint(expert_model())
        self.assertRegex(fp, r"^[g-z]{16}$")
        check_private({"fp": fp})
        self.assertEqual(fp, model_fingerprint(expert_model().copy()))

    def test_the_frozen_agent_never_logs_a_model_change(self):
        log, _ = run(evaluate.make_system("C", self.test[0].today), self.test, TEST_WORLD)
        self.assertFalse([e for e in log.entries if e.kind == "LEARNING"])

    def test_a_missing_closing_entry_or_a_changed_action_fails_reconstruction(self):
        log, reports = run(evaluate.make_system("C", self.dev[0].today), self.dev[:3], DEV_WORLD)
        partial = AuditLog(fixed_clock())
        for e in log.entries:
            if not (e.case == "case-0" and e.kind == "CASE_CLOSED"):
                partial.append(Kind(e.kind), e.case, e.data)
        self.assertFalse(reconstructs(partial, "case-0", reports[0]))
        self.assertTrue(reconstructs(partial, "case-1", reports[1]))
        other = reports[1].__class__(**{**reports[1].__dict__, "actions": (("RETRY", True),)})
        self.assertFalse(reconstructs(log, "case-1", other))

    def test_attaching_twice_keeps_one_wrapper(self):
        from governance.audit import AuditingPolicy, attach
        agent = evaluate.make_system("L", self.dev[0].today, seed=1)
        r1, r2 = Recorder(AuditLog()), Recorder(AuditLog())
        attach(agent, r1)
        attach(agent, r2)
        self.assertIsInstance(agent.policy, AuditingPolicy)
        self.assertNotIsInstance(agent.policy.inner, AuditingPolicy)
        self.assertIs(agent.policy.recorder, r2)


if __name__ == "__main__":
    unittest.main()
