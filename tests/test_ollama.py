import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from never_solve_twice.fixtures import load_fixture_set
from never_solve_twice.solver import OllamaSolver

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def reply(content, in_tokens=100, out_tokens=50):
    return {
        "content": content,
        "thinking": "",
        "prompt_eval_count": in_tokens,
        "eval_count": out_tokens,
    }


def valid_answer(fixture):
    payload = fixture.as_stored_payload()
    return json.dumps(
        {
            "signature_terms": list(payload["signature_terms"]),
            "preconditions": payload["preconditions"],
            "fix": payload["fix"],
        }
    )


class FakeChat:
    def __init__(self, replies):
        self._replies = list(replies)
        self.seen = []

    def __call__(self, messages):
        self.seen.append(messages)
        return self._replies.pop(0)


class OllamaSolverTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = load_fixture_set(FIXTURE_DIR)
        self.npm = next(
            f for f in self.fixtures if f.id == "npm-eresolve-peer-conflict"
        )

    def test_valid_proposal_solves_with_provider_counts(self):
        chat = FakeChat([reply(valid_answer(self.npm), 321, 210)])
        solver = OllamaSolver(chat_fn=chat)
        solution = solver.solve(self.npm.failure_text(), self.npm.state)
        self.assertIsNotNone(solution)
        self.assertEqual(solution.fix["summary"], self.npm.fix.summary)
        self.assertEqual(
            solution.proposal["preconditions"],
            [p.as_dict() for p in self.npm.preconditions],
        )
        totals = solver.usage_totals()
        self.assertEqual(totals["input_tokens"], 321)
        self.assertEqual(totals["output_tokens"], 210)
        self.assertEqual(totals["calls"], 1)
        self.assertEqual(solver.last_solve_report["outcome"], "solved")

    def test_invalid_json_is_fed_back_and_retried(self):
        chat = FakeChat(
            [reply("not json at all", 90, 10), reply(valid_answer(self.npm), 300, 200)]
        )
        solver = OllamaSolver(chat_fn=chat)
        solution = solver.solve(self.npm.failure_text(), self.npm.state)
        self.assertIsNotNone(solution)
        attempts = solver.last_solve_report["attempts"]
        self.assertEqual([a["outcome"] for a in attempts], ["rejected", "accepted"])
        self.assertIn("rejected", chat.seen[1][1]["content"])
        totals = solver.usage_totals()
        self.assertEqual(totals["input_tokens"], 390)
        self.assertEqual(totals["output_tokens"], 210)

    def test_failing_precondition_is_fed_back(self):
        payload = self.npm.as_stored_payload()
        bad = json.loads(valid_answer(self.npm))
        for precondition in bad["preconditions"]:
            if precondition["kind"] == "package_major":
                precondition["major"] = 18
        chat = FakeChat(
            [reply(json.dumps(bad), 300, 200), reply(valid_answer(self.npm), 300, 200)]
        )
        solver = OllamaSolver(chat_fn=chat)
        solution = solver.solve(self.npm.failure_text(), self.npm.state)
        self.assertIsNotNone(solution)
        attempts = solver.last_solve_report["attempts"]
        self.assertEqual(attempts[0]["outcome"], "verify-failed")
        self.assertIn("package_major", attempts[0]["detail"])
        self.assertEqual(payload["preconditions"][0]["major"], 19)

    def test_declared_unsolvable_stops_and_files_the_shape(self):
        chat = FakeChat([reply(json.dumps({"unsolvable": "no state to fix from"}))])
        solver = OllamaSolver(chat_fn=chat)
        solution = solver.solve(self.npm.failure_text(), self.npm.state)
        self.assertIsNone(solution)
        report = solver.last_solve_report
        self.assertEqual(report["outcome"], "unsolved")
        self.assertIn("declared the failure unsolvable", report["failure_shape"])
        self.assertEqual(len(chat.seen), 1)

    def test_exhausted_attempts_return_none_with_a_report(self):
        chat = FakeChat([reply("still not json", 10, 5)] * 3)
        solver = OllamaSolver(chat_fn=chat)
        solution = solver.solve(self.npm.failure_text(), self.npm.state)
        self.assertIsNone(solution)
        self.assertEqual(len(solver.last_solve_report["attempts"]), 3)
        self.assertEqual(solver.usage_totals()["calls"], 3)

    def test_reset_usage_zeroes_the_totals(self):
        chat = FakeChat([reply(valid_answer(self.npm))])
        solver = OllamaSolver(chat_fn=chat)
        solver.solve(self.npm.failure_text(), self.npm.state)
        solver.reset_usage()
        totals = solver.usage_totals()
        self.assertEqual(
            (totals["input_tokens"], totals["output_tokens"], totals["calls"]),
            (0, 0, 0),
        )


if __name__ == "__main__":
    unittest.main()
