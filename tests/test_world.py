"""The agent's beliefs (knowledgebase) and the simulator's world must stay independent, and the
test world must deviate from the agent's beliefs in the intended, held-out ways."""
import ast, pathlib, unittest
from iso8583_agent import knowledgebase as kb
from iso8583_agent.simulator_world import DEV_WORLD, TEST_WORLD, WORLDS, WorldConfig
from iso8583_agent.taxonomy import FailureClass

PKG = pathlib.Path(__file__).resolve().parent.parent / "iso8583_agent"
AGENT_MODULES = ["parser", "trace", "validator", "knowledgebase", "protocol", "taxonomy", "facts", "signatures", "rules", "metrics",
                 "features", "bayes", "diagnosis", "calibration", "actions", "environment", "policy", "memory", "agent"]


def imported_modules(name):
    tree = ast.parse((PKG / f"{name}.py").read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:                              # relative: `from .x import y` / `from . import x`
                if node.module:
                    found.add(node.module.split(".")[0])
                else:
                    found.update(a.name for a in node.names)
            elif node.module:
                found.add(node.module.split(".")[-1])
        elif isinstance(node, ast.Import):
            found.update(a.name.split(".")[-1] for a in node.names)
    return found


class Independence(unittest.TestCase):
    def test_agent_modules_never_import_the_simulator_world(self):
        for m in AGENT_MODULES:
            self.assertNotIn("simulator_world", imported_modules(m), m)

    def test_simulator_world_imports_only_protocol_and_taxonomy(self):
        imports = imported_modules("simulator_world")
        for forbidden in ("knowledgebase", "parser", "trace", "validator", "facts", "signatures", "rules", "metrics"):
            self.assertNotIn(forbidden, imports)
        internal = {"protocol", "taxonomy", "knowledgebase", "parser", "trace", "validator", "facts", "signatures", "rules", "metrics", "simulator_world"}
        self.assertLessEqual(imports & internal, {"protocol", "taxonomy"})

    def test_the_checker_itself_detects_imports(self):
        self.assertIn("protocol", imported_modules("parser"))       # guards against a vacuous AST helper
        self.assertIn("taxonomy", imported_modules("simulator_world"))


class EveryAgentModuleIsGuarded(unittest.TestCase):
    """The guard list once fell silently behind the code; a new module must be classified as world side or agent side."""
    WORLD_SIDE = {"simulator_world", "simulator", "switch"}
    HARNESS = {"evaluate"}                          # the only module that may see both sides, and nobody may import it

    def test_every_module_is_on_exactly_one_side(self):
        modules = {p.stem for p in PKG.glob("*.py") if p.stem != "__init__"}
        self.assertEqual(modules - self.WORLD_SIDE - self.HARNESS, set(AGENT_MODULES), "classify the new module in AGENT_MODULES")
        self.assertEqual(len(AGENT_MODULES), len(set(AGENT_MODULES)))
        self.assertFalse(self.HARNESS & (self.WORLD_SIDE | set(AGENT_MODULES)))

    def test_nothing_imports_the_harness_and_it_really_does_see_both_sides(self):
        modules = {p.stem for p in PKG.glob("*.py") if p.stem != "__init__"}
        for m in modules - self.HARNESS:
            self.assertNotIn("evaluate", imported_modules(m), m)
        seen = imported_modules("evaluate")
        self.assertTrue({"agent", "simulator", "switch", "simulator_world"} <= seen)


class SimulatorIndependence(unittest.TestCase):
    """The case generator is world side: it labels from its own injection record, never from the agent's reasoning."""
    ALLOWED = {"protocol", "taxonomy", "simulator_world", "parser", "trace"}
    AGENT_SIDE = {"knowledgebase", "validator", "facts", "signatures", "rules", "features", "bayes", "diagnosis", "metrics",
                  "calibration", "actions", "environment"}
    INTERNAL = AGENT_SIDE | {"protocol", "taxonomy", "parser", "trace", "simulator_world", "simulator", "switch"}

    def test_the_generator_and_the_switch_import_nothing_from_the_agent_side(self):
        for module, allowed in (("simulator", self.ALLOWED), ("switch", self.ALLOWED | {"simulator"})):
            imports = imported_modules(module)
            self.assertFalse(imports & self.AGENT_SIDE, (module, imports & self.AGENT_SIDE))
            self.assertLessEqual(imports & self.INTERNAL, allowed, module)

    def test_no_agent_module_imports_the_generator_or_the_switch(self):
        for m in AGENT_MODULES:
            for world_module in ("simulator", "switch", "simulator_world"):
                self.assertNotIn(world_module, imported_modules(m), (m, world_module))

    def test_the_checker_sees_the_generators_and_the_switchs_real_imports(self):
        self.assertTrue({"parser", "trace", "simulator_world", "taxonomy"} <= imported_modules("simulator"))
        self.assertTrue({"parser", "simulator", "simulator_world", "taxonomy", "trace"} <= imported_modules("switch"))


class DevWorldMatchesAgentBeliefs(unittest.TestCase):
    """Rules are designed against DEV; it must therefore be consistent with what the agent believes."""

    def test_every_dev_fault_code_is_known_and_points_at_its_class(self):
        for cls, codes in DEV_WORLD.fault_response_codes.items():
            for code in codes:
                self.assertIn(code, kb.RESPONSE_CODES, code)
                self.assertIn(cls, kb.RESPONSE_CODES[code].classes, (cls, code))

    def test_dev_covers_all_ten_classes(self):
        self.assertEqual(set(DEV_WORLD.fault_response_codes), set(FailureClass))

    def test_dev_mandatory_fields_bins_and_wait_match(self):
        self.assertEqual(DEV_WORLD.mandatory_fields, dict(kb.MANDATORY_FIELDS))
        self.assertEqual(DEV_WORLD.routed_bin_prefixes, kb.KNOWN_BIN_PREFIXES)
        self.assertEqual(DEV_WORLD.no_response_wait_ms, kb.TIMEOUT_THRESHOLD_MS)
        self.assertEqual(DEV_WORLD.supported_request_mtis, kb.REQUEST_MTIS)


class TestWorldDeviates(unittest.TestCase):
    """If any of these stop being true the evaluation silently becomes circular."""

    def test_has_response_codes_the_agent_has_never_seen(self):
        emitted = {c for codes in TEST_WORLD.fault_response_codes.values() for c in codes}
        self.assertTrue(emitted - set(kb.RESPONSE_CODES))

    def test_reuses_known_codes_for_classes_the_agent_does_not_associate_with_them(self):
        mismatches = [(cls, c) for cls, codes in TEST_WORLD.fault_response_codes.items() for c in codes
                      if c in kb.RESPONSE_CODES and cls not in kb.RESPONSE_CODES[c].classes]
        self.assertTrue(mismatches, "expected ambiguous reuse of known codes")

    def test_demands_fields_the_agent_does_not_think_are_mandatory(self):
        extra = TEST_WORLD.mandatory_fields["0200"] - kb.MANDATORY_FIELDS["0200"]
        self.assertTrue(extra)

    def test_routes_a_bin_the_agent_lacks_and_not_one_the_agent_trusts(self):
        self.assertTrue(TEST_WORLD.routed_bin_prefixes - kb.KNOWN_BIN_PREFIXES)
        self.assertTrue(kb.KNOWN_BIN_PREFIXES - TEST_WORLD.routed_bin_prefixes)

    def test_client_gives_up_before_the_agents_timeout_threshold(self):
        self.assertLess(TEST_WORLD.no_response_wait_ms, kb.TIMEOUT_THRESHOLD_MS)

    def test_timeout_collides_with_issuer_unavailable_in_the_test_world(self):
        t = set(TEST_WORLD.fault_response_codes[FailureClass.TIMEOUT])
        i = set(TEST_WORLD.fault_response_codes[FailureClass.ISSUER_UNAVAILABLE])
        self.assertTrue(t & i)


class NoisePolicy(unittest.TestCase):
    def test_noise_never_drops_a_mandatory_field_in_its_own_world(self):
        for w in WORLDS.values():
            for mti, mandatory in w.mandatory_fields.items():
                self.assertFalse(w.noise_droppable_request_fields & mandatory, (w.name, mti))

    def test_noise_never_drops_a_field_the_agent_believes_mandatory_either(self):
        for w in WORLDS.values():
            for mandatory in kb.MANDATORY_FIELDS.values():
                self.assertFalse(w.noise_droppable_request_fields & mandatory, w.name)

    def test_noise_does_not_drop_dependency_or_mac_fields(self):
        protected = set(kb.MAC_FIELDS) | {f for pair in kb.FIELD_DEPENDENCIES for f in pair}
        for w in WORLDS.values():
            self.assertFalse(w.noise_droppable_request_fields & protected)


class WorldSanity(unittest.TestCase):
    def test_worlds_are_registered_and_distinct(self):
        self.assertEqual(set(WORLDS), {"dev", "test"})
        self.assertNotEqual(DEV_WORLD, TEST_WORLD)
        self.assertIsInstance(DEV_WORLD, WorldConfig)

    def test_silent_classes_are_the_deliberately_similar_pair(self):
        self.assertEqual(DEV_WORLD.silent_fault_classes,
                         frozenset({FailureClass.TIMEOUT, FailureClass.ISSUER_UNAVAILABLE}))

    def test_codes_are_two_chars(self):
        for w in WORLDS.values():
            for codes in w.fault_response_codes.values():
                for c in codes:
                    self.assertEqual(len(c), 2)


if __name__ == "__main__":
    unittest.main()
