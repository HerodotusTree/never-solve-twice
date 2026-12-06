"""Frozen failure fixtures: loading and validation.

A fixture is data, not code. It carries one build/test failure exactly as it
was met (signature, signature terms, log excerpt), the state the failure
occurred in, the preconditions a fix depends on as checked quantities, and
the verified fix with the state it produces.

State is a flat dict of sections: "packages" (name -> version string),
"env" (name -> value), "files" (path -> full text), plus scalar keys such
as "service". The verify step (verify.py) evaluates preconditions against a
state of exactly this shape.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class FixtureError(ValueError):
    """A fixture file is malformed. The message names the exact problem."""


# Precondition kinds and the fields each requires beyond "kind".
PRECONDITION_FIELDS = {
    "package_major": ("package", "major"),
    "package_present": ("package",),
    "env_present": ("name",),
    "env_absent": ("name",),
    "env_equals": ("name", "value"),
    "file_contains": ("path", "needle"),
    "file_equals": ("path", "value"),
    "state_equals": ("key", "value"),
}


@dataclass(frozen=True)
class Precondition:
    kind: str
    fields: dict
    describe: str = ""

    def as_dict(self) -> dict:
        out = {"kind": self.kind}
        out.update(self.fields)
        if self.describe:
            out["describe"] = self.describe
        return out

    @classmethod
    def from_dict(cls, raw, where: str) -> "Precondition":
        if not isinstance(raw, dict):
            raise FixtureError(f"{where}: precondition must be an object")
        kind = raw.get("kind")
        if kind not in PRECONDITION_FIELDS:
            raise FixtureError(f"{where}: unknown precondition kind {kind!r}")
        fields = {}
        for name in PRECONDITION_FIELDS[kind]:
            if name not in raw:
                raise FixtureError(
                    f"{where}: precondition {kind!r} is missing field {name!r}"
                )
            fields[name] = raw[name]
        return cls(kind=kind, fields=fields, describe=str(raw.get("describe", "")))


@dataclass(frozen=True)
class Fix:
    summary: str
    actions: tuple
    resulting_state: dict

    def as_dict(self) -> dict:
        return {
            "summary": self.summary,
            "actions": [dict(a) for a in self.actions],
            "resulting_state": self.resulting_state,
        }


@dataclass(frozen=True)
class Fixture:
    id: str
    title: str
    signature: str
    signature_terms: tuple
    log_excerpt: str
    state: dict
    preconditions: tuple
    fix: Fix

    def failure_text(self) -> str:
        """The text a failure presents as: signature plus the log it arrived in."""
        return f"{self.signature}\n{self.log_excerpt}"

    def as_stored_payload(self) -> dict:
        """The structured payload filed to memory with a stored fix."""
        return {
            "kind": "failure_fix",
            "fixture_id": self.id,
            "title": self.title,
            "signature": self.signature,
            "signature_terms": list(self.signature_terms),
            "preconditions": [p.as_dict() for p in self.preconditions],
            "fix": self.fix.as_dict(),
        }


def _require(raw: dict, name: str, where: str):
    if name not in raw:
        raise FixtureError(f"{where}: missing required key {name!r}")
    return raw[name]


def fixture_from_dict(raw, where: str = "fixture") -> Fixture:
    if not isinstance(raw, dict):
        raise FixtureError(f"{where}: fixture must be a JSON object")
    fixture_id = _require(raw, "id", where)
    title = _require(raw, "title", where)
    failure = _require(raw, "failure", where)
    state = _require(raw, "state", where)
    preconditions_raw = _require(raw, "preconditions", where)
    fix_raw = _require(raw, "fix", where)
    if not isinstance(failure, dict):
        raise FixtureError(f"{where}: 'failure' must be an object")
    signature = _require(failure, "signature", f"{where}.failure")
    terms = _require(failure, "signature_terms", f"{where}.failure")
    if not isinstance(terms, list) or not terms or not all(
        isinstance(t, str) and t for t in terms
    ):
        raise FixtureError(
            f"{where}.failure: 'signature_terms' must be a non-empty list of strings"
        )
    log_excerpt = str(failure.get("log_excerpt", ""))
    if not isinstance(state, dict):
        raise FixtureError(f"{where}: 'state' must be an object")
    if not isinstance(preconditions_raw, list) or not preconditions_raw:
        raise FixtureError(f"{where}: 'preconditions' must be a non-empty list")
    preconditions = tuple(
        Precondition.from_dict(p, f"{where}.preconditions[{i}]")
        for i, p in enumerate(preconditions_raw)
    )
    if not isinstance(fix_raw, dict):
        raise FixtureError(f"{where}: 'fix' must be an object")
    summary = _require(fix_raw, "summary", f"{where}.fix")
    actions = _require(fix_raw, "actions", f"{where}.fix")
    resulting_state = _require(fix_raw, "resulting_state", f"{where}.fix")
    if not isinstance(actions, list) or not actions:
        raise FixtureError(f"{where}.fix: 'actions' must be a non-empty list")
    if not isinstance(resulting_state, dict):
        raise FixtureError(f"{where}.fix: 'resulting_state' must be an object")
    fix = Fix(
        summary=str(summary),
        actions=tuple(dict(a) for a in actions),
        resulting_state=resulting_state,
    )
    return Fixture(
        id=str(fixture_id),
        title=str(title),
        signature=str(signature),
        signature_terms=tuple(terms),
        log_excerpt=log_excerpt,
        state=state,
        preconditions=preconditions,
        fix=fix,
    )


def load_fixture(path) -> Fixture:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FixtureError(f"{path}: cannot load fixture: {error}") from None
    return fixture_from_dict(raw, where=str(path))


def load_fixture_set(directory) -> list:
    """All fixtures in a directory, in fixture-id order. Deterministic."""
    directory = Path(directory)
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise FixtureError(f"{directory}: no fixture files found")
    fixtures = [load_fixture(p) for p in paths]
    ids = [f.id for f in fixtures]
    if len(set(ids)) != len(ids):
        raise FixtureError(f"{directory}: duplicate fixture ids in {ids}")
    return sorted(fixtures, key=lambda f: f.id)
