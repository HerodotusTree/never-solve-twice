"""The solver: meets a failure and derives a fix, behind an interface.

The interface is the contract: `solve(failure_text, state)` returns a
Solution or None, and every solver states what it is in `description`. An
LLM solver can implement this interface later without the loop changing.

The solver shipped here is deterministic and closed-world, and its record
says so: it matches the failure's signature terms against the frozen
fixture set, then derives applicability by running the verify step over
each candidate's own preconditions against the presented state. There is
no search and no model. Its derivation transcript -- every candidate
considered, every term matched, every precondition evaluated -- is its
work product, and it is what the token estimator measures on the solve
path.
"""

from __future__ import annotations

from dataclasses import dataclass

from .verify import verify_fix


@dataclass
class Solution:
    fixture_id: str
    fix: dict
    derivation: list
    work_text: str


class DeterministicSolver:
    description = (
        "deterministic fixture solver: closed-world signature matching plus "
        "precondition derivation over the frozen fixture set; no search, no model"
    )

    def __init__(self, fixtures):
        self._fixtures = sorted(fixtures, key=lambda f: f.id)

    def solve(self, failure_text: str, state: dict):
        derivation = []
        text = failure_text.lower()
        selected = None
        for fixture in self._fixtures:
            matched = [t for t in fixture.signature_terms if t.lower() in text]
            derivation.append(
                f"candidate {fixture.id}: signature terms "
                f"{len(matched)}/{len(fixture.signature_terms)} matched {matched}"
            )
            if len(matched) != len(fixture.signature_terms):
                continue
            verification = verify_fix(fixture.as_stored_payload(), failure_text, state)
            for check in verification.checks:
                mark = "ok" if check.ok else "MISS"
                derivation.append(
                    f"candidate {fixture.id}: precondition "
                    f"{check.precondition.get('kind')} [{mark}] {check.detail}"
                )
            if verification.passed:
                derivation.append(
                    f"candidate {fixture.id}: signature and all preconditions hold"
                )
                if selected is None:
                    selected = fixture
            else:
                derivation.append(
                    f"candidate {fixture.id}: rejected -- "
                    + "; ".join(verification.misses)
                )
        if selected is None:
            derivation.append("no candidate survived derivation; failure is unsolved")
            return None
        derivation.append(f"selected {selected.id}: {selected.fix.summary}")
        work_text = "\n".join(derivation)
        return Solution(
            fixture_id=selected.id,
            fix=selected.fix.as_dict(),
            derivation=derivation,
            work_text=work_text,
        )
