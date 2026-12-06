"""The verify step: a recalled fix is checked, never trusted.

Before a stored fix is applied, two things are proven against the current
state, as data:

1. The failure signature still matches -- every stored signature term
   appears in the failure as it presents now.
2. Every precondition the fix depends on holds in the current state.

Each precondition is one checked quantity with a concrete found-vs-expected
detail. The remainder of unchecked preconditions is zero by construction:
the checks list covers the stored preconditions one for one, and a miss is
named, never smoothed over. Any miss fails the verification, and the caller
falls back to solving fresh and files the stale entry as a gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def _major(version) -> int | None:
    text = str(version).strip().lstrip("^~v>=< ")
    digits = ""
    for char in text:
        if char.isdigit():
            digits += char
        else:
            break
    return int(digits) if digits else None


def _dig(state: dict, dotted: str):
    node = state
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None, False
        node = node[part]
    return node, True


@dataclass(frozen=True)
class CheckResult:
    precondition: dict
    ok: bool
    detail: str

    def as_dict(self) -> dict:
        return {
            "precondition": self.precondition,
            "ok": self.ok,
            "detail": self.detail,
        }


@dataclass
class Verification:
    signature_ok: bool
    signature_missing: list
    checks: list

    @property
    def passed(self) -> bool:
        return self.signature_ok and all(check.ok for check in self.checks)

    @property
    def misses(self) -> list:
        out = []
        if not self.signature_ok:
            out.append(
                "signature terms missing from the current failure: "
                + ", ".join(self.signature_missing)
            )
        out.extend(
            f"{check.precondition.get('kind')}: {check.detail}"
            for check in self.checks
            if not check.ok
        )
        return out

    def as_dict(self) -> dict:
        return {
            "signature_ok": self.signature_ok,
            "signature_missing": list(self.signature_missing),
            "checks": [check.as_dict() for check in self.checks],
            "passed": self.passed,
            "misses": self.misses,
        }


def check_signature(stored_terms, presented_text: str):
    """Every stored term must appear in the presented failure text."""
    haystack = presented_text.lower()
    missing = [t for t in stored_terms if t.lower() not in haystack]
    return (not missing), missing


def check_precondition(precondition: dict, state: dict) -> CheckResult:
    kind = precondition.get("kind")
    fields = {k: v for k, v in precondition.items() if k not in ("kind", "describe")}

    def done(ok, detail):
        return CheckResult(precondition=precondition, ok=ok, detail=detail)

    if kind == "package_major":
        version = state.get("packages", {}).get(fields["package"])
        if version is None:
            return done(False, f"package {fields['package']} is not present")
        found = _major(version)
        return done(
            found == fields["major"],
            f"package {fields['package']} is {version} (major {found}), "
            f"expected major {fields['major']}",
        )
    if kind == "package_present":
        present = fields["package"] in state.get("packages", {})
        return done(present, f"package {fields['package']} present: {present}")
    if kind == "env_present":
        present = fields["name"] in state.get("env", {})
        return done(present, f"env {fields['name']} present: {present}")
    if kind == "env_absent":
        present = fields["name"] in state.get("env", {})
        return done(not present, f"env {fields['name']} present: {present}, expected absent")
    if kind == "env_equals":
        found = state.get("env", {}).get(fields["name"])
        return done(
            found == fields["value"],
            f"env {fields['name']} is {found!r}, expected {fields['value']!r}",
        )
    if kind == "file_contains":
        text = state.get("files", {}).get(fields["path"])
        if text is None:
            return done(False, f"file {fields['path']} is not present")
        found = fields["needle"] in text
        return done(found, f"file {fields['path']} contains {fields['needle']!r}: {found}")
    if kind == "file_equals":
        found = state.get("files", {}).get(fields["path"])
        return done(
            found == fields["value"],
            f"file {fields['path']} equals the expected content: {found == fields['value']}",
        )
    if kind == "state_equals":
        found, present = _dig(state, fields["key"])
        if not present:
            return done(False, f"state key {fields['key']} is not present")
        return done(
            found == fields["value"],
            f"state {fields['key']} is {found!r}, expected {fields['value']!r}",
        )
    return done(False, f"unknown precondition kind {kind!r}")


def verify_fix(stored_payload: dict, presented_text: str, state: dict) -> Verification:
    """Verify a stored fix payload against the current failure and state."""
    signature_ok, missing = check_signature(
        stored_payload.get("signature_terms", []), presented_text
    )
    checks = [
        check_precondition(precondition, state)
        for precondition in stored_payload.get("preconditions", [])
    ]
    return Verification(
        signature_ok=signature_ok, signature_missing=missing, checks=checks
    )
