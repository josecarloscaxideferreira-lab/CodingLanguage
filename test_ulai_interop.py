"""Tests for the independent-peer ULAI 0.1 structural round-trip."""
import copy
import json
import unittest
from pathlib import Path

from ulai_equivalence import expressions_equivalent
from ulai_peer import exchange, loss_report

CORPUS = Path(__file__).with_name("ulai_0_1_seed20_serialized.json")


class TestIndependentPeerRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        cls.expressions = [
            expression
            for contrast in cls.corpus["tests"]
            for expression in (contrast["A"], contrast["B"])
        ]

    def test_seed_corpus_has_twenty_frozen_contrasts(self):
        self.assertEqual(len(self.corpus["tests"]), 20)

    def test_all_forty_asts_survive_independent_peer_round_trip(self):
        self.assertEqual(len(self.expressions), 40)
        for index, source in enumerate(self.expressions):
            with self.subTest(expression=index):
                reconstructed, report = exchange(source)
                self.assertTrue(expressions_equivalent(source, reconstructed).equivalent)
                self.assertEqual(report["preserved"], [
                    "complete AST structure and all JSON values"
                ])
                self.assertEqual(report["transformed"], [])
                self.assertEqual(report["omitted"], [])
                self.assertEqual(report["unresolved"], [])

    def test_all_twenty_seed_distinctions_survive_exchange(self):
        for contrast in self.corpus["tests"]:
            with self.subTest(contrast=contrast["id"]):
                a, report_a = exchange(contrast["A"])
                b, report_b = exchange(contrast["B"])
                self.assertEqual(report_a["unresolved"], [])
                self.assertEqual(report_b["unresolved"], [])
                self.assertFalse(expressions_equivalent(a, b).equivalent)

    def test_mutated_reconstruction_is_reported_as_unresolved(self):
        source = copy.deepcopy(self.expressions[0])
        reconstructed = copy.deepcopy(source)
        reconstructed["arg"]["agent"] = "ul:other_agent"
        # The peer's public loss-report contract is exercised against a
        # deliberately changed reconstruction using its independent checker.
        report = loss_report(source, reconstructed)
        self.assertEqual(report["preserved"], [])
        self.assertEqual(report["transformed"], [])
        self.assertEqual(report["omitted"], [])
        self.assertEqual(report["unresolved"], [
            "structural difference at $.arg.agent"
        ])

    def test_json_transport_round_trip(self):
        for source in self.expressions:
            wire = json.dumps(source, ensure_ascii=False)
            received = json.loads(wire)
            reconstructed, report = exchange(received)
            self.assertTrue(expressions_equivalent(source, reconstructed).equivalent)
            self.assertEqual(report["unresolved"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
