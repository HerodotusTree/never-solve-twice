import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from never_solve_twice.fixtures import load_fixture_set
from never_solve_twice.solver import DeterministicSolver

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = load_fixture_set(FIXTURE_DIR)
        self.solver = DeterministicSolver(self.fixtures)

    def test_solves_each_fixture_from_its_own_presentation(self):
        for fixture in self.fixtures:
            solution = self.solver.solve(fixture.failure_text(), fixture.state)
            self.assertIsNotNone(solution, fixture.id)
            self.assertEqual(solution.fixture_id, fixture.id)
            self.assertEqual(solution.fix["summary"], fixture.fix.summary)

    def test_unrelated_failure_is_unsolved(self):
        solution = self.solver.solve(
            "segmentation fault in module frobnicate", {"packages": {}, "env": {}, "files": {}}
        )
        self.assertIsNone(solution)

    def test_preconditions_gate_the_match(self):
        # Signature matches the npm fixture, but react is 18, not 19:
        # the stored fix does not apply, and the solver must say so.
        npm = next(f for f in self.fixtures if f.id == "npm-eresolve-peer-conflict")
        state = {
            "packages": {"react": "18.3.1", "@testing-library/react": "15.0.0"},
            "env": {},
            "files": dict(npm.state["files"]),
        }
        solution = self.solver.solve(npm.failure_text(), state)
        self.assertIsNone(solution)

    def test_derivation_is_deterministic(self):
        fixture = self.fixtures[0]
        first = self.solver.solve(fixture.failure_text(), fixture.state)
        second = self.solver.solve(fixture.failure_text(), fixture.state)
        self.assertEqual(first.derivation, second.derivation)
        self.assertEqual(first.work_text, second.work_text)

    def test_solver_states_what_it_is(self):
        self.assertIn("deterministic", DeterministicSolver.description)
        self.assertIn("no model", DeterministicSolver.description)


if __name__ == "__main__":
    unittest.main()
