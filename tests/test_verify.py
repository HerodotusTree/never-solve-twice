import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from never_solve_twice.fixtures import load_fixture_set
from never_solve_twice.verify import check_precondition, verify_fix

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def all_kinds_payload():
    return {
        "signature_terms": ["boom"],
        "preconditions": [
            {"kind": "package_major", "package": "react", "major": 19},
            {"kind": "package_present", "package": "react"},
            {"kind": "env_present", "name": "PORT"},
            {"kind": "env_absent", "name": "NOPE"},
            {"kind": "env_equals", "name": "PORT", "value": "8080"},
            {"kind": "file_contains", "path": "a.txt", "needle": "hello"},
            {"kind": "file_equals", "path": "b.txt", "value": "exact"},
            {"kind": "state_equals", "key": "service", "value": "billing-api"},
        ],
    }


def all_kinds_state():
    return {
        "packages": {"react": "19.2.0"},
        "env": {"PORT": "8080"},
        "files": {"a.txt": "well hello there", "b.txt": "exact"},
        "service": "billing-api",
    }


class VerifyTests(unittest.TestCase):
    def test_all_kinds_pass_on_matching_state(self):
        result = verify_fix(all_kinds_payload(), "boom happened", all_kinds_state())
        self.assertTrue(result.passed)
        self.assertEqual(len(result.checks), 8)
        self.assertEqual(result.misses, [])

    def test_signature_miss_fails_and_is_named(self):
        result = verify_fix(all_kinds_payload(), "a different failure", all_kinds_state())
        self.assertFalse(result.signature_ok)
        self.assertFalse(result.passed)
        self.assertIn("boom", result.signature_missing)

    def test_each_precondition_miss_is_named(self):
        state = all_kinds_state()
        state["packages"]["react"] = "18.0.0"
        result = verify_fix(all_kinds_payload(), "boom", state)
        self.assertFalse(result.passed)
        miss_kinds = [m.split(":")[0] for m in result.misses]
        self.assertIn("package_major", miss_kinds)

    def test_missing_package_is_a_miss_not_an_error(self):
        result = check_precondition(
            {"kind": "package_major", "package": "ghost", "major": 1},
            {"packages": {}},
        )
        self.assertFalse(result.ok)
        self.assertIn("not present", result.detail)

    def test_env_absent_fails_when_variable_is_set(self):
        result = check_precondition(
            {"kind": "env_absent", "name": "PORT"}, {"env": {"PORT": "8080"}}
        )
        self.assertFalse(result.ok)

    def test_unknown_kind_is_a_miss_not_an_error(self):
        result = check_precondition({"kind": "vibes"}, {})
        self.assertFalse(result.ok)
        self.assertIn("unknown", result.detail)

    def test_frozen_fixtures_verify_against_their_own_state(self):
        for fixture in load_fixture_set(FIXTURE_DIR):
            result = verify_fix(
                fixture.as_stored_payload(), fixture.failure_text(), fixture.state
            )
            self.assertTrue(result.passed, fixture.id)

    def test_frozen_fixture_fails_against_another_fixtures_state(self):
        fixtures = {f.id: f for f in load_fixture_set(FIXTURE_DIR)}
        npm = fixtures["npm-eresolve-peer-conflict"]
        env = fixtures["missing-env-stripe-key"]
        result = verify_fix(npm.as_stored_payload(), npm.failure_text(), env.state)
        self.assertFalse(result.passed)


if __name__ == "__main__":
    unittest.main()
