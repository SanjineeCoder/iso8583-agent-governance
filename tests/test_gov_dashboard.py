"""The governance dashboard builder (governance/dashboard.py): the demo day shows every control, and the page carries it safely."""
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from governance import dashboard as gdb


class DemoDay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gov, cls.lg = gdb.demo_day()
        cls.events = Counter(e.data["event"] for e in cls.gov.log.entries if e.kind == "GOVERNANCE")

    def test_phases_cover_the_day_without_gaps(self):
        self.assertEqual(gdb.PHASES[0].start, 0)
        self.assertTrue(all(len(p.short) <= len(p.name) for p in gdb.PHASES))
        for a, b in zip(gdb.PHASES, gdb.PHASES[1:]):
            self.assertEqual(a.end, b.start)
        self.assertEqual(len(self.gov.log.cases()), gdb.PHASES[-1].end)

    def test_every_control_shows_up(self):
        for event in ("kill_switch_engaged", "kill_switch_released", "drift_alarm", "learning_resumed", "version_registered"):
            self.assertGreater(self.events[event], 0, event)
        engaged = next(e for e in self.gov.log.entries if e.kind == "GOVERNANCE" and e.data["event"] == "kill_switch_engaged")
        outage = next(p for p in gdb.PHASES if p.outage)
        self.assertTrue(outage.start <= int(engaged.case.split("-")[1]) < outage.end)
        self.assertEqual(engaged.data["by"], "storm breaker")

    def test_night_shift_requests_are_refused_and_queued(self):
        night = next(p for p in gdb.PHASES if not p.reviewer)
        refused = [e for e in self.gov.log.entries if e.kind == "ACTION" and e.data["gate_reason"] == "high risk and no approver"]
        self.assertTrue(refused)
        self.assertTrue(all(night.start <= int(e.case.split("-")[1]) < night.end for e in refused))
        self.assertFalse([e for e in self.gov.log.entries if e.kind == "ACTION" and e.data["risk"] == "high"
                          and e.data["executed"] and e.data["verdict"] != "approved"])

    def test_human_actions_between_cases_belong_to_no_case(self):
        released = [e for e in self.gov.log.entries if e.kind == "GOVERNANCE" and e.data["event"] in ("kill_switch_released", "learning_resumed")]
        self.assertTrue(released and all(e.case == "" for e in released))

    def test_the_data_and_the_page(self):
        data = gdb.build_data(self.gov, self.lg)
        self.assertTrue(data["verified_in_python"])
        self.assertEqual(len(data["log"]), len(self.gov.log))
        self.assertEqual(data["head"], self.gov.log.head)
        html = gdb.render(data)
        self.assertNotIn("/*DATA*/null", html)
        blob = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
        self.assertEqual(json.loads(blob.replace("<\\/", "</"))["head"], data["head"])


class Rendering(unittest.TestCase):
    def test_a_value_cannot_close_the_script_element(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "t.html"
            t.write_text('<script id="data" type="application/json">/*DATA*/null</script>')
            out = gdb.render({"x": "</script><b>"}, t)
            self.assertEqual(out.count("</script>"), 1)

    def test_a_template_without_the_placeholder_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "t.html"
            t.write_text("<html></html>")
            with self.assertRaises(ValueError):
                gdb.render({}, t)

    def test_main_writes_the_page_and_a_verifiable_log(self):
        from governance.audit import AuditLog
        with tempfile.TemporaryDirectory() as d:
            gdb.main(["--out", d, "--pages", str(Path(d) / "pages" / "index.html")])
            self.assertTrue((Path(d) / "dashboard.html").read_text().startswith("<!DOCTYPE html>"))
            self.assertEqual((Path(d) / "pages" / "index.html").read_text(), (Path(d) / "dashboard.html").read_text())
            gdb.main(["--out", d, "--pages", ""])
            self.assertIsNone(AuditLog.load(Path(d) / "demo_audit_log.jsonl").verify())


if __name__ == "__main__":
    unittest.main()
