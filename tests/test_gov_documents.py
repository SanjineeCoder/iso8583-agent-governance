"""Governance as code (governance/documents.py): the documents stay true to the code and the results."""
import json
import tempfile
import unittest
from pathlib import Path

from governance import documents as gd


class RegisterPointsAtRealThings(unittest.TestCase):
    def test_every_control_named_in_the_register_exists(self):
        for r in gd.RISKS:
            for dotted in r.implemented_by:
                self.assertIsNotNone(gd.resolve(dotted), f"{r.rid}: {dotted}")

    def test_every_test_named_in_the_register_exists(self):
        loader = unittest.TestLoader()
        for r in gd.RISKS:
            self.assertTrue(r.tests, r.rid)
            for name in r.tests:
                suite = loader.loadTestsFromName(name)
                self.assertEqual(suite.countTestCases(), 1, f"{r.rid}: {name}")
                self.assertFalse(any("FailedTest" in type(t).__name__ for t in suite), f"{r.rid}: {name}")

    def test_resolve_refuses_names_that_do_not_exist(self):
        with self.assertRaises(AttributeError):
            gd.resolve("governance.controls.NoSuchControl")
        with self.assertRaises(ImportError):
            gd.resolve("nosuchpackage.thing")

    def test_rows_are_well_formed(self):
        ids = [r.rid for r in gd.RISKS]
        self.assertEqual(len(ids), len(set(ids)))
        for r in gd.RISKS:
            self.assertIn(r.nist, gd.NIST)
            self.assertIn(r.inherent, ("low", "medium", "high"))
            self.assertIn(r.residual, ("low", "medium", "high"))
            for t in r.themes:
                self.assertIn(t, gd.FRAMEWORKS)
        self.assertEqual({r.nist for r in gd.RISKS}, set(gd.NIST))     # every NIST function is covered


class DocumentsMatchTheResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.e = gd.load_results()
        cls.rows = gd.register_rows(cls.g, cls.e)

    def test_evidence_quotes_the_measured_numbers(self):
        ev = {r["id"]: r["evidence"] for r in self.rows}
        self.assertIn(f"{self.g['audit']['unapproved_high_actions']} in {self.g['audit']['cases']}", ev["R02"])
        self.assertIn(f"{100 * self.g['storm']['reduction']:.0f}%", ev["R03"])
        self.assertIn(f"{100 * self.g['audit']['reconstructed']:.2f}%", ev["R09"])
        self.assertIn(str(sum(self.g["adversarial"]["ungoverned"]["wrong_high_by_100"])), ev["R07"])

    def test_markdown_documents_have_their_sections(self):
        reg = gd.risk_register_md(self.rows)
        for rid in (r.rid for r in gd.RISKS):
            self.assertIn(f"| {rid} |", reg)
        self.assertIn("## Residual risk by NIST function", reg)
        model = gd.model_documentation_md(self.g, self.e)
        self.assertIn(f"{100 * self.e['worlds']['test']['approver_yes']['L']['top1']['mean']:.1f}%", model)
        data = gd.data_documentation_md(self.g, self.e, sample=100)
        self.assertIn("SECURITY_MAC_FAILURE: TEST adds code(s) A0", data)
        self.assertIn("10, ", data.split("Sample of 100 TEST cases:")[1])          # balanced: 10 per class

    def test_write_all_and_main_write_four_files(self):
        with tempfile.TemporaryDirectory() as d:
            paths = gd.write_all(Path(d))
            self.assertEqual(sorted(p.name for p in paths),
                             ["DATA_DOCUMENTATION.md", "MODEL_DOCUMENTATION.md", "RISK_REGISTER.md", "risk_register.json"])
            self.assertEqual(len(json.loads((Path(d) / "risk_register.json").read_text())), len(gd.RISKS))
            gd.main(["--out", d])


if __name__ == "__main__":
    unittest.main()
