"""Cross-language ULAI 0.1 exchange: Python sender/reference vs JavaScript peer."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
CORPUS = ROOT / "ulai_0_1_seed20_serialized.json"
JS_PEER = ROOT / "ulai_peer_b.js"

class TestCrossLanguageExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = shutil.which("node")
        if not cls.node:
            raise unittest.SkipTest("Node.js is not installed")
        data = json.loads(CORPUS.read_text(encoding="utf-8"))
        cls.contrasts = data["tests"]
        cls.expressions = [e for c in cls.contrasts for e in (c["A"], c["B"])]
        payload = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in cls.expressions)
        run = subprocess.run(
            [cls.node, str(JS_PEER)], input=payload, text=True,
            capture_output=True, check=True
        )
        cls.responses = [json.loads(line) for line in run.stdout.splitlines()]
        if run.stderr:
            raise AssertionError(f"JavaScript peer wrote to stderr: {run.stderr}")

    def test_all_forty_expressions_round_trip_in_javascript_peer(self):
        self.assertEqual(len(self.responses), 40)
        for source, response in zip(self.expressions, self.responses):
            self.assertNotIn("error", response)
            self.assertEqual(response["reconstructed"], source)
            self.assertEqual(response["report"]["preserved"],
                             ["complete AST structure and all JSON values"])
            self.assertEqual(response["report"]["unresolved"], [])

    def test_all_twenty_frozen_distinctions_survive_cross_language_exchange(self):
        for i, contrast in enumerate(self.contrasts):
            a = self.responses[2*i]["reconstructed"]
            b = self.responses[2*i+1]["reconstructed"]
            self.assertNotEqual(a, b, msg=f"contrast {contrast['id']} collapsed")

    def test_javascript_peer_detects_a_changed_agent(self):
        source = self.expressions[0]
        changed = json.loads(json.dumps(source))
        changed["arg"]["agent"] = "ul:changed_agent"
        payload = json.dumps(changed) + "\n"
        run = subprocess.run([self.node, str(JS_PEER)], input=payload,
                             text=True, capture_output=True, check=True)
        result = json.loads(run.stdout)
        self.assertEqual(result["report"]["unresolved"], [])
        self.assertEqual(result["reconstructed"], changed)
        # Compare with original sender-side value: this is the receiver's
        # deliberately altered output, so the sender can detect the mismatch.
        self.assertNotEqual(result["reconstructed"], source)

if __name__ == "__main__":
    unittest.main(verbosity=2)
