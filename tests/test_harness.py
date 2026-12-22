"""The documentation harness must stay true. These tests fail when AGENTS.md, ARCHITECTURE.md, CONSTRAINTS.md,
PROGRESS.md or the Makefile drift from the code (a new module nobody documented, a rule naming a test that no longer
exists, a broken link, an upward import)."""
import ast, pathlib, re, shutil, subprocess, sys, unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG = ROOT / "iso8583_agent"

# The layering documented in ARCHITECTURE.md: a module may import only from a STRICTLY lower layer.
LAYER = {"protocol": 0, "taxonomy": 0, "knowledgebase": 1, "parser": 1, "simulator_world": 1, "trace": 2, "actions": 2, "environment": 3, "switch": 4,
         "validator": 3, "simulator": 3, "facts": 4, "signatures": 5, "rules": 6, "features": 7, "metrics": 7, "bayes": 8, "diagnosis": 9,
         "calibration": 10, "policy": 10, "memory": 9, "agent": 11, "evaluate": 12}

HARNESS_FILES = ["AGENTS.md", "PROGRESS.md", "Makefile", "requirements-dev.txt", "iso8583_agent/ARCHITECTURE.md",
                 "iso8583_agent/CONSTRAINTS.md", "tests/README.md", "docs/proposal.pdf", "examples/diagnose_one.py"]
DOCS = ["AGENTS.md", "PROGRESS.md", "README.md", "iso8583_agent/ARCHITECTURE.md", "iso8583_agent/CONSTRAINTS.md",
        "tests/README.md"]


def read(rel):
    return (ROOT / rel).read_text()


def modules():
    return sorted(p.stem for p in PKG.glob("*.py") if p.stem != "__init__")


def internal_imports(module):
    out = set()
    for node in ast.walk(ast.parse((PKG / f"{module}.py").read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if node.module:
                out.add(node.module.split(".")[0])
            else:
                out.update(a.name for a in node.names)
    return out


def section(text, heading):
    """Body of the '## heading' section (up to the next '## ')."""
    m = re.search(rf"^## {re.escape(heading)}.*?\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1) if m else None


class RequiredFiles(unittest.TestCase):
    def test_every_harness_file_exists_and_is_not_empty(self):
        for rel in HARNESS_FILES:
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"missing {rel}")
            self.assertGreater(p.stat().st_size, 50 if rel == "requirements-dev.txt" else 200, f"{rel} is suspiciously small")

    def test_the_proposal_is_a_real_pdf(self):
        self.assertEqual((ROOT / "docs/proposal.pdf").read_bytes()[:5], b"%PDF-")


class FiveQuestions(unittest.TestCase):
    """AGENTS.md is the entry point: a newcomer must be able to answer these five questions from it."""
    HEADINGS = ["1. What is this system?", "2. How is it organized?", "3. How do I run it?", "4. How do I verify it?",
                "5. Where are we now?"]

    def test_all_five_questions_have_a_substantial_answer_in_order(self):
        text = read("AGENTS.md")
        positions = [text.find(f"## {h}") for h in self.HEADINGS]
        self.assertTrue(all(p >= 0 for p in positions), positions)
        self.assertEqual(positions, sorted(positions))
        for h in self.HEADINGS:
            body = section(text, h)
            self.assertGreaterEqual(len([l for l in body.splitlines() if l.strip()]), 3, h)

    def test_the_answer_to_how_do_I_run_it_names_a_command_that_exists(self):
        run = section(read("AGENTS.md"), "3. How do I run it?")
        for target in re.findall(r"^make (\w[\w-]*)", run, re.M):
            self.assertIn(target, makefile_targets())

    def test_the_hard_rules_and_working_agreements_are_present(self):
        text = read("AGENTS.md")
        self.assertIn("## Hard rules", text)
        self.assertIn("## Working agreements", text)
        self.assertIn("standard library", text.lower())
        self.assertIn("simulator_world", text)

    def test_where_are_we_now_points_at_progress(self):
        self.assertIn("PROGRESS.md", section(read("AGENTS.md"), "5. Where are we now?"))


def makefile_targets():
    m = re.search(r"^\.PHONY:(.*)$", read("Makefile"), re.M)
    return m.group(1).split()


class Makefile(unittest.TestCase):
    def test_every_phony_target_is_defined_with_a_help_line(self):
        text = read("Makefile")
        for t in makefile_targets():
            self.assertRegex(text, rf"(?m)^{re.escape(t)}:.*## .+", t)

    def test_every_target_is_documented_for_the_reader(self):
        docs = read("AGENTS.md") + read("tests/README.md")
        for t in makefile_targets():
            self.assertRegex(docs, rf"make {re.escape(t)}\b", f"make {t} is not documented")

    def test_recipes_use_tabs(self):
        for line in read("Makefile").splitlines():
            if line.startswith("    ") and not line.strip().startswith("#"):
                self.fail(f"recipe line indented with spaces: {line!r}")

    @unittest.skipUnless(shutil.which("make"), "make is not installed")
    def test_make_help_lists_every_command(self):
        out = subprocess.run(["make", "help"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        for t in makefile_targets():
            self.assertIn(f"make {t}", out.stdout)

    def test_the_dev_requirements_are_pinned(self):
        lines = [l for l in read("requirements-dev.txt").splitlines() if l and not l.startswith("#")]
        self.assertGreaterEqual(len(lines), 3)
        for l in lines:
            self.assertRegex(l, r"^[A-Za-z0-9_.-]+==\d+(\.\d+)*$")


class Layering(unittest.TestCase):
    def test_every_module_is_in_the_layer_table_and_nothing_stale_remains(self):
        self.assertEqual(set(modules()), set(LAYER), "add new modules to LAYER here and to ARCHITECTURE.md")

    def test_imports_only_go_to_strictly_lower_layers(self):
        for m in modules():
            for dep in internal_imports(m):
                self.assertLess(LAYER[dep], LAYER[m], f"{m} (layer {LAYER[m]}) imports {dep} (layer {LAYER[dep]})")

    def test_the_world_sees_only_the_shared_vocabulary(self):
        self.assertLessEqual(internal_imports("simulator_world"), {"protocol", "taxonomy"})

    def test_the_architecture_diagram_names_every_module(self):
        text = read("iso8583_agent/ARCHITECTURE.md")
        for m in modules():
            self.assertIn(m, text, f"ARCHITECTURE.md does not mention {m}")

    def test_the_architecture_diagram_agrees_with_the_layer_numbers(self):
        text = read("iso8583_agent/ARCHITECTURE.md")
        for m, layer in LAYER.items():
            row = re.search(rf"^\s*{layer}\s+(.*)$", text, re.M)
            self.assertIsNotNone(row, f"no diagram row for layer {layer}")
            self.assertIn(m, row.group(1), f"{m} is not on the layer-{layer} row of the diagram")


class StdlibOnly(unittest.TestCase):
    def test_the_package_imports_nothing_outside_the_standard_library(self):
        stdlib = getattr(sys, "stdlib_module_names", None)
        if stdlib is None:
            self.skipTest("needs Python 3.10+")
        for m in modules():
            for node in ast.walk(ast.parse((PKG / f"{m}.py").read_text())):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                for n in names:
                    self.assertIn(n, stdlib, f"{m} imports {n}, which is not in the standard library")


class Constraints(unittest.TestCase):
    TEXT = read("iso8583_agent/CONSTRAINTS.md")

    def test_every_enforcing_test_named_in_constraints_exists(self):
        refs = re.findall(r"`?(tests/[\w/]+\.py)(?:::(\w+))?`?", self.TEXT)
        self.assertGreater(len(refs), 15)
        for path, cls in refs:
            p = ROOT / path
            self.assertTrue(p.is_file(), f"{path} does not exist")
            if cls:
                self.assertRegex(p.read_text(), rf"(?m)^class {cls}\b", f"{path} has no class {cls}")

    def test_every_rule_declares_how_it_is_enforced(self):
        bullets, current = [], None
        for line in self.TEXT.splitlines():
            if line.startswith("- "):
                current = [line]
                bullets.append(current)
            elif line.startswith("  ") and current is not None:
                current.append(line)
            else:
                current = None
        self.assertGreater(len(bullets), 15)
        for b in bullets:
            joined = " ".join(b)
            self.assertTrue(any(k in joined for k in ("Enforced by", "Convention", "Not yet implemented")),
                            f"rule without a declared enforcement: {joined[:90]}")

    def test_the_short_list_in_agents_md_does_not_contradict_the_full_list(self):
        for phrase in ("standard library", "simulator_world", "never raises", "Source", "repr", "make golden"):
            self.assertIn(phrase.lower(), (read("AGENTS.md") + self.TEXT).lower())


class Status(unittest.TestCase):
    """The build status stated in AGENTS.md (question 5) must match the files that exist."""

    def lists(self):
        body = section(read("AGENTS.md"), "5. Where are we now?")
        built = re.search(r"Built \(proposal modules\):(.*?)\.\s+Not built", body, re.S)
        missing = re.search(r"Not built yet \(no such module exists\):(.*?)\.\s+The next step", body, re.S)
        self.assertTrue(built and missing, "AGENTS.md question 5 must keep the Built / Not built yet lists")
        return re.findall(r"`(\w+)`", built.group(1)), re.findall(r"`(\w+)`", missing.group(1))

    def test_modules_listed_as_built_exist_and_those_listed_as_not_built_do_not(self):
        built, missing = self.lists()
        self.assertGreaterEqual(len(built), 4)
        self.assertGreaterEqual(len(missing), 0)                          # the list shrinks as modules are built; this only guards the parsing
        for name in built:
            self.assertTrue((PKG / f"{name}.py").exists(), f"AGENTS.md says {name} is built but {name}.py does not exist")
        for name in missing:
            self.assertFalse((PKG / f"{name}.py").exists(), f"{name}.py now exists: update AGENTS.md and PROGRESS.md")

    def test_the_not_built_list_matches_progress(self):
        _, missing = self.lists()
        progress = read("PROGRESS.md")
        for name in missing:
            self.assertIn(name, progress, name)


class Progress(unittest.TestCase):
    def test_required_sections_and_a_dated_header(self):
        text = read("PROGRESS.md")
        self.assertRegex(text, r"Last updated: \d{4}-\d{2}-\d{2}")
        for h in ("Summary", "Done", "In progress", "Blocked / needs a decision", "Next (step 5)", "Known limitations"):
            self.assertIsNotNone(section(text, h), f"PROGRESS.md has no '## {h}' section")

    def test_every_proposal_module_has_a_status(self):
        text = read("PROGRESS.md")
        for name in ("parser", "knowledgebase", "rules", "bayes", "policy", "memory", "environment", "simulator", "agent", "evaluate"):
            self.assertIn(name, text, name)

    def test_the_step_5_checklist_that_progress_points_to_exists(self):
        self.assertIn("Step 5 preconditions", read("README.md"))

    def test_progress_does_not_claim_a_module_that_does_not_exist(self):
        done = section(read("PROGRESS.md"), "Done")
        for f in re.findall(r"`(\w+)\.py`", done):
            self.assertTrue((PKG / f"{f}.py").exists() or (ROOT / "tests" / f"{f}.py").exists(), f"{f}.py")


class Links(unittest.TestCase):
    def test_every_relative_markdown_link_resolves(self):
        checked = 0
        for rel in DOCS:
            base = (ROOT / rel).parent
            for target in re.findall(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", read(rel)):
                if re.match(r"[a-z]+://", target):
                    continue
                checked += 1
                self.assertTrue((base / target).exists(), f"{rel} links to missing {target}")
        self.assertGreater(checked, 8)


class NoJunkAssertions(unittest.TestCase):
    PATTERNS = [r"\bor True\b", r"\band False\b", r"\beval\(", r"assertTrue\(True\)", r"assertEqual\(1, 1\)", r"assertFalse\(False\)"]

    def test_no_vacuous_assertions_in_the_tests(self):
        for p in sorted((ROOT / "tests").glob("test_*.py")):
            for n, line in enumerate(p.read_text().splitlines(), 1):
                for pat in self.PATTERNS:
                    self.assertIsNone(re.search(pat, line), f"{p.name}:{n}: {line.strip()}")


class Example(unittest.TestCase):
    def test_the_demo_runs_and_reaches_the_expected_diagnoses(self):
        out = subprocess.run([sys.executable, "examples/diagnose_one.py"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertRegex(out.stdout, r"96\.\d%\s+INVALID_PIN")
        self.assertIn("ISSUER_UNAVAILABLE", out.stdout)
        self.assertNotIn("Traceback", out.stdout + out.stderr)

    def run_demo(self, name):
        out = subprocess.run([sys.executable, f"examples/{name}"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("Traceback", out.stdout + out.stderr)
        return out.stdout

    def test_the_story_demo_tells_all_four_acts_from_the_reports(self):
        out = self.run_demo("demo_story.py")
        for act in ("ACT 1", "ACT 2", "ACT 3", "ACT 4"):
            self.assertIn(act, out)
        self.assertIn("blocked: ['PROPOSE_REVERSAL_FIX']", out)        # the gate refused the fix with no approver
        self.assertIn("trial: True", out)                              # the learner tried the unseen code once
        self.assertIn("learned: confirmed", out)
        self.assertNotRegex(out, r"\b\d{13,19}\b")                    # no card-number-like digits are ever printed

    def test_the_notebook_runs_every_code_cell_without_error(self):
        import contextlib, io, json, os
        os.environ.setdefault("MPLBACKEND", "Agg")
        nb = json.loads((ROOT / "notebooks" / "iso8583_agent_demo.ipynb").read_text())
        space = {"__name__": "notebook"}
        out = io.StringIO()
        cwd = os.getcwd()
        os.chdir(ROOT / "notebooks")                                    # as Jupyter opens it
        try:
            with contextlib.redirect_stdout(out):
                for cell in nb["cells"]:
                    if cell["cell_type"] == "code":
                        exec(compile("".join(cell["source"]), "<notebook cell>", "exec"), space)
        finally:
            os.chdir(cwd)
        self.assertIn("ESCALATED", out.getvalue())
        self.assertIn("learned: confirmed", out.getvalue())
        self.assertNotRegex(out.getvalue(), r"\b\d{13,19}\b")           # no card-number-like digits are printed

    def test_the_agent_demo_runs(self):
        self.assertIn("RESOLVED", self.run_demo("demo_agent.py").upper())


if __name__ == "__main__":
    unittest.main()
