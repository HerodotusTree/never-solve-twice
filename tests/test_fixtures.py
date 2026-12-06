import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from never_solve_twice.fixtures import (
    FixtureError,
    fixture_from_dict,
    load_fixture_set,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"
EXPECTED_IDS = {
    "npm-eresolve-peer-conflict",
    "missing-env-stripe-key",
    "drifting-golden-invoice",
}


def minimal_raw():
    return {
        "id": "toy",
        "title": "toy failure",
        "failure": {
            "signature": "boom",
            "signature_terms": ["boom"],
            "log_excerpt": "boom happened",
        },
        "state": {"packages": {}, "env": {}, "files": {}},
        "preconditions": [{"kind": "env_absent", "name": "X"}],
        "fix": {
            "summary": "fix it",
            "actions": [{"kind": "note"}],
            "resulting_state": {"packages": {}, "env": {}, "files": {}},
        },
    }


class FixtureSetTests(unittest.TestCase):
    def test_frozen_set_loads_with_expected_ids(self):
        fixtures = load_fixture_set(FIXTURE_DIR)
        self.assertEqual({f.id for f in fixtures}, EXPECTED_IDS)

    def test_set_is_in_id_order(self):
        fixtures = load_fixture_set(FIXTURE_DIR)
        self.assertEqual([f.id for f in fixtures], sorted(f.id for f in fixtures))

    def test_every_fixture_has_preconditions_and_a_fix(self):
        for fixture in load_fixture_set(FIXTURE_DIR):
            self.assertTrue(fixture.preconditions)
            self.assertTrue(fixture.fix.actions)
            self.assertTrue(fixture.signature_terms)

    def test_stored_payload_round_trips(self):
        for fixture in load_fixture_set(FIXTURE_DIR):
            payload = fixture.as_stored_payload()
            self.assertEqual(payload["fixture_id"], fixture.id)
            self.assertEqual(
                json.loads(json.dumps(payload))["preconditions"][0]["kind"],
                fixture.preconditions[0].kind,
            )


class FixtureValidationTests(unittest.TestCase):
    def test_minimal_fixture_parses(self):
        fixture = fixture_from_dict(minimal_raw())
        self.assertEqual(fixture.id, "toy")

    def test_missing_key_is_named(self):
        raw = minimal_raw()
        del raw["fix"]
        with self.assertRaises(FixtureError) as caught:
            fixture_from_dict(raw)
        self.assertIn("'fix'", str(caught.exception))

    def test_unknown_precondition_kind_is_named(self):
        raw = minimal_raw()
        raw["preconditions"] = [{"kind": "vibes", "name": "X"}]
        with self.assertRaises(FixtureError) as caught:
            fixture_from_dict(raw)
        self.assertIn("vibes", str(caught.exception))

    def test_missing_precondition_field_is_named(self):
        raw = minimal_raw()
        raw["preconditions"] = [{"kind": "package_major", "package": "react"}]
        with self.assertRaises(FixtureError) as caught:
            fixture_from_dict(raw)
        self.assertIn("major", str(caught.exception))

    def test_empty_signature_terms_rejected(self):
        raw = minimal_raw()
        raw["failure"]["signature_terms"] = []
        with self.assertRaises(FixtureError):
            fixture_from_dict(raw)


if __name__ == "__main__":
    unittest.main()
