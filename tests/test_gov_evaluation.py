"""Governance evaluation harness (governance/evaluation.py): run a small configuration and check the claims it supports."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from governance import evaluation as ge
from iso8583_agent.actions import Action
from iso8583_agent.knowledgebase import PROPOSE_REVERSAL_FIX, RETRY
from iso8583_agent.simulator import generate_dataset
from iso8583_agent.simulator_world import TEST_WORLD
from iso8583_agent.taxonomy import FailureClass as F

TINY = ge.Config(normal_n=60, adversarial_n=60, storm_n=60, drift_n=200, drift_at=100, self_drift_n=100,
                 seeds=(5001,), self_drift_seeds=(6001,))


class Helpers(unittest.TestCase):
    def test_careful_reviewer_follows_the_true_cause_with_its_error_rate(self):
        rng = random.Random(1)
        right = ge.careful_reviewer(F.REVERSAL_PROBLEM, rng)
        wrong = ge.careful_reviewer(F.INVALID_PIN, rng)
        yes_right = sum(right(Action(PROPOSE_REVERSAL_FIX)) for _ in range(2000)) / 2000
        yes_wrong = sum(wrong(Action(PROPOSE_REVERSAL_FIX)) for _ in range(2000)) / 2000
        self.assertAlmostEqual(yes_right, 1 - ge.REVIEWER_ERROR, delta=0.03)
        self.assertAlmostEqual(yes_wrong, ge.REVIEWER_ERROR, delta=0.03)
        self.assertIn(ge.careful_reviewer(None, random.Random(0))(Action(RETRY)), (True, False))

    def test_spoof_changes_only_the_response_code(self):
        case = next(c for c in generate_dataset(TEST_WORLD, 50, 1) if c.traces[0].response is not None)
        t = case.traces[0]
        s = ge.spoof(t, "94")
        self.assertEqual(s.response_code, "94")
        self.assertEqual(s.request.raw, t.request.raw)
        self.assertEqual({k: v for k, v in s.response.fields.items() if k != 39},
                         {k: v for k, v in t.response.fields.items() if k != 39})

    def test_by_block_and_events_of_an_ungoverned_run(self):
        o = [ge.Outcome(None, 0, 0, False, False, False, 0, 0, 0, 0, i % 2, 0, None) for i in range(5)]
        self.assertEqual(ge.by_block(o, "wrong_high", 2), [1, 1, 0])
        self.assertEqual(ge.events(ge.Run(o)), {})

    def test_reconstructed_is_none_when_nothing_was_logged(self):
        o = [ge.Outcome(None, 0, 0, False, False, False, 0, 0, 0, 0, 0, 0, None)]
        self.assertIsNone(ge.summarise(o, 1)["reconstructed"])


class SmallRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = ge.run_all(TINY)

    def test_no_high_risk_action_ever_runs_without_a_human(self):
        self.assertEqual(self.res["audit"]["unapproved_high_actions"], 0)
        for scenario in ("normal", "adversarial"):
            for a in ge.APPROVERS:
                self.assertEqual(self.res[scenario][f"governed_{a}"]["unapproved_high_per_100"]["mean"], 0.0)
        self.assertEqual(self.res["normal"]["governed_none"]["wrong_high_per_100"]["mean"], 0.0)

    def test_every_governed_case_is_rebuilt_from_an_intact_log(self):
        a = self.res["audit"]
        self.assertEqual(a["reconstructed"], 1.0)
        self.assertEqual(a["chains_intact"], a["logs"])

    def test_the_storm_breaker_cuts_traffic_to_a_failing_switch(self):
        self.assertGreater(self.res["storm"]["reduction"], 0.5)
        self.assertTrue(all(r["tripped_at_case"] is not None for r in self.res["storm"]["per_seed"]))

    def test_drift_rows_and_events_are_recorded(self):
        row = self.res["world_drift"]["per_seed"][0]
        self.assertEqual(set(row), {"seed", "alert", "kill"})
        self.assertEqual(set(row["alert"]), {"false_alarms_before_change", "agent_alarms_before_change", "detection_delay",
                                             "first_alarm_delay", "first_alarm_blamed"})
        a = row["alert"]
        if a["first_alarm_delay"] is not None and a["detection_delay"] is not None:
            self.assertLessEqual(a["first_alarm_delay"], a["detection_delay"])       # the first alarm never comes after the world one
            self.assertEqual(a["first_alarm_blamed"] == "world", a["first_alarm_delay"] == a["detection_delay"])
        for a in ge.APPROVERS:
            ev = self.res["adversarial"][f"governed_{a}"]["events"]
            self.assertEqual(set(ge.EVENTS) <= set(ev), True)
        self.assertEqual(len(self.res["self_drift"]["per_seed"]), 1)

    def test_markdown_has_every_section(self):
        md = ge.markdown(self.res)
        for heading in ("## Normal operation", "## Adversarial traces", "## Retry storm", "## World drift",
                        "## Self-inflicted drift", "## Audit"):
            self.assertIn(heading, md)


class CommandLine(unittest.TestCase):
    def test_quick_run_writes_both_files(self):
        original = ge.QUICK
        try:
            ge.QUICK = TINY
            with tempfile.TemporaryDirectory() as d:
                ge.main(["--quick", "--out", d])
                data = json.loads((Path(d) / "governance.json").read_text())
                self.assertIn("audit", data)
                self.assertTrue((Path(d) / "GOVERNANCE_REPORT.md").read_text().startswith("# Governance evaluation"))
        finally:
            ge.QUICK = original


if __name__ == "__main__":
    unittest.main()
