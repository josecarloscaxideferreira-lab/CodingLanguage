import copy
import itertools
import json
import unittest
from pathlib import Path
from ulai_equivalence import expressions_equivalent

CORPUS = Path(__file__).with_name("ulai_0_1_seed20_serialized.json")

class TestULAISeedEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(CORPUS.read_text())
        cls.pairs = [(t["A"], t["B"]) for t in cls.data["tests"]]
        cls.expressions = [e for pair in cls.pairs for e in pair]

    def test_all_20_seed_pairs_are_non_equivalent(self):
        self.assertEqual(len(self.pairs), 20)
        self.assertTrue(all(not expressions_equivalent(a, b).equivalent for a, b in self.pairs))

    def test_all_40_expressions_are_reflexive(self):
        self.assertTrue(all(expressions_equivalent(e, e).equivalent for e in self.expressions))

    def test_comparison_is_symmetric_for_all_distinct_pairs(self):
        for i, a in enumerate(self.expressions):
            for b in self.expressions[i + 1:]:
                self.assertEqual(expressions_equivalent(a, b).equivalent,
                                 expressions_equivalent(b, a).equivalent)

    def test_transitivity_over_all_seed_expression_triples(self):
        # For this exact structural comparator, transitivity should hold for
        # every triple in the 40-expression seed set.
        for a, b, c in itertools.product(self.expressions, repeat=3):
            if (expressions_equivalent(a, b).equivalent and
                    expressions_equivalent(b, c).equivalent):
                self.assertTrue(expressions_equivalent(a, c).equivalent)

    def test_json_round_trip_preserves_all_asts(self):
        clone = json.loads(json.dumps(self.data, sort_keys=True))
        clone_exprs = [e for t in clone["tests"] for e in (t["A"], t["B"])]
        self.assertTrue(all(expressions_equivalent(a, b).equivalent
                            for a, b in zip(self.expressions, clone_exprs)))

    def test_object_key_order_is_ignored(self):
        atom = {"type": "atomic", "predicate": "ul:Open",
                "args": [{"kind": "entity", "id": "ul:door_1"}]}
        reordered = {"args": atom["args"], "predicate": atom["predicate"], "type": atom["type"]}
        self.assertTrue(expressions_equivalent(atom, reordered).equivalent)

    def test_alpha_renaming_is_not_performed(self):
        a = {"type": "quantified", "op": "ForAll",
             "var": {"name": "x", "domain": "ul:Person"},
             "body": {"type": "atomic", "predicate": "ul:Human",
                      "args": [{"kind": "variable", "name": "x"}]}}
        b = copy.deepcopy(a)
        b["var"]["name"] = "y"
        b["body"]["args"][0]["name"] = "y"
        self.assertFalse(expressions_equivalent(a, b).equivalent)

    def test_double_negation_is_not_eliminated(self):
        atom = {"type": "atomic", "predicate": "ul:Open",
                "args": [{"kind": "entity", "id": "ul:door_1"}]}
        double_not = {"type": "unary", "op": "Not",
                      "arg": {"type": "unary", "op": "Not", "arg": atom}}
        self.assertFalse(expressions_equivalent(atom, double_not).equivalent)

    def test_and_operand_order_is_not_normalized(self):
        p = {"type": "atomic", "predicate": "ul:Open", "args": []}
        q = {"type": "atomic", "predicate": "ul:Locked", "args": []}
        self.assertFalse(expressions_equivalent(
            {"type": "binary", "op": "And", "left": p, "right": q},
            {"type": "binary", "op": "And", "left": q, "right": p}).equivalent)

    def test_different_extra_fields_are_not_silently_ignored(self):
        atom = {"type": "atomic", "predicate": "ul:Open", "args": [], "extension": "a"}
        changed = dict(atom, extension="b")
        self.assertFalse(expressions_equivalent(atom, changed).equivalent)

    def test_missing_fields_are_not_silently_ignored(self):
        full = {"type": "atomic", "predicate": "ul:Open", "args": []}
        incomplete = {"type": "atomic", "predicate": "ul:Open"}
        self.assertFalse(expressions_equivalent(full, incomplete).equivalent)

if __name__ == "__main__":
    unittest.main(verbosity=2)
