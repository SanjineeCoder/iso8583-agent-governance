"""The shared value objects are frozen: knowledge, signatures and results must not be edited in place."""
import dataclasses, unittest
from iso8583_agent import knowledgebase as kb
from iso8583_agent.bayes import expert_model
from iso8583_agent.diagnosis import Diagnosis
from iso8583_agent.facts import Fact, Pattern
from iso8583_agent.protocol import FIELD_SPECS
from iso8583_agent.rules import DERIVE_RULES, Derivation, Hypothesis, Support, run_rules
from iso8583_agent.signatures import SIGNATURES
from iso8583_agent.simulator_world import DEV_WORLD
from iso8583_agent.taxonomy import FailureClass as F
from iso8583_agent.validator import Finding, FindingKind as K, Side


class Frozen(unittest.TestCase):
    def check(self, obj, attr, value="x"):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            setattr(obj, attr, value)

    def test_value_objects(self):
        self.check(Finding(K.NO_RESPONSE, Side.TRACE), "detail")
        self.check(Fact("A"), "name")
        self.check(Pattern("A"), "name")
        self.check(SIGNATURES[0], "weight", 0.5)
        self.check(Support("id", F.TIMEOUT, 0.5, ()), "weight", 0.1)
        self.check(Hypothesis(F.TIMEOUT, 0.5, ()), "score", 0.1)
        self.check(Derivation("r", ()), "rule_id")
        self.check(DERIVE_RULES[0], "id")
        self.check(FIELD_SPECS[2], "length", 99)
        self.check(kb.RESPONSE_CODES["55"], "meaning")
        self.check(kb.FAILURE_CLASSES[F.TIMEOUT], "name")
        self.check(DEV_WORLD, "name")
        self.check(Diagnosis({}, expert_model().posterior({}), run_rules([]), ()), "surprising", ())

    def test_value_objects_are_hashable_where_they_are_set_members_or_keys(self):
        for obj in (Finding(K.NO_RESPONSE, Side.TRACE), Fact("A"), Pattern("A"), SIGNATURES[0], FIELD_SPECS[2]):
            hash(obj)

    def test_signature_tuple_cannot_be_appended_to(self):
        self.assertIsInstance(SIGNATURES, tuple)
        self.assertIsInstance(DERIVE_RULES, tuple)


if __name__ == "__main__":
    unittest.main()
