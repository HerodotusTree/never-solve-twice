"""The solver: meets a failure and derives a fix, behind an interface.

The interface is the contract: `solve(failure_text, state)` returns a
Solution or None, and every solver states what it is in `description`.

Two solvers ship. DeterministicSolver is deterministic and closed-world,
and its record says so: it matches the failure's signature terms against
the frozen fixture set, then derives applicability by running the verify
step over each candidate's own preconditions against the presented state.
There is no search and no model. Its derivation transcript -- every
candidate considered, every term matched, every precondition evaluated --
is its work product, and it is what the token estimator measures on the
solve path. It is the offline fallback.

OllamaSolver is the LLM solver: a local model (the hearth-01 seat) is
shown the failure and the state and must propose the fix as structured
data -- its own signature terms, its own preconditions drawn from the
verify step's kinds, and the fix. The proposal is validated as data and
machine-checked before it is returned, a failed check is fed back for
another attempt, and the loop verifies the accepted proposal again before
anything is stored or applied. Its token counts are the provider's own
usage metadata, accumulated across attempts; nothing is estimated.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .fixtures import FixtureError, Precondition
from .verify import verify_fix


@dataclass
class Solution:
    fixture_id: str
    fix: dict
    derivation: list
    work_text: str
    # A solver that proposes its own fix (the LLM solver) also returns the
    # proposal it derived -- signature terms, preconditions, fix -- and the
    # loop assembles the stored payload from it and verifies it before
    # anything is stored or applied. The deterministic solver derives from
    # the fixture set itself and leaves this None.
    proposal: dict = None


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


# -- the LLM solver ----------------------------------------------------------

_PROPOSAL_SYSTEM = """You are the solver in a system that never solves the same failure twice. You are given a build/test failure and the exact state it occurred in. Propose the fix as data.

Answer with exactly one JSON object and nothing else -- no prose, no markdown, no code fences. The object must have this shape:
{
  "signature_terms": ["...", "..."],
  "preconditions": [{"kind": ...}, ...],
  "fix": {
    "summary": "one or two sentences: what to change, and why",
    "actions": [{"kind": "...", ...}],
    "resulting_state": {}
  }
}

Rules:
- "signature_terms": 2 to 5 short substrings that appear literally in the failure text and identify this failure. Lowercase.
- "preconditions": the facts about the CURRENT state your fix depends on. Use only these kinds, each with exactly the fields shown:
  {"kind": "package_major", "package": NAME, "major": INT}
  {"kind": "package_present", "package": NAME}
  {"kind": "env_present", "name": NAME}
  {"kind": "env_absent", "name": NAME}
  {"kind": "env_equals", "name": NAME, "value": VALUE}
  {"kind": "file_contains", "path": PATH, "needle": SUBSTRING}
  {"kind": "file_equals", "path": PATH, "value": FULL_TEXT}
  {"kind": "state_equals", "key": DOTTED_KEY, "value": VALUE}
  Every precondition you state is machine-checked against the state shown. If any one fails, your fix is discarded. State only preconditions that are true of the state shown and that your fix genuinely depends on.
- "fix.resulting_state": the complete state after your fix is applied, in exactly the same shape as the state shown, your change applied and everything else unchanged.
- "fix.actions": the concrete steps of the fix, one object per step, each with a "kind" and the details it acts on.
- Never invent a secret value. If a fix needs a secret, write the placeholder "<set from secret store>".
- If the failure cannot be fixed from the state shown, answer {"unsolvable": "the reason"} instead.
"""


def _validate_proposal(content: str, failure_text: str):
    """Parse and validate one model answer, as data.

    Returns (proposal, problem, unsolvable): exactly one of the three is
    set. `problem` is a rejection the model can act on; `unsolvable` is
    the model's own declaration, which ends the solve.
    """
    text = content.strip()
    if text.startswith("```"):
        text = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("```")
        ).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, "the answer carried no JSON object", None
    try:
        raw = json.loads(text[start:end + 1])
    except json.JSONDecodeError as error:
        return None, f"the answer was not valid JSON: {error}", None
    if not isinstance(raw, dict):
        return None, "the answer was not a JSON object", None
    if "unsolvable" in raw:
        return None, None, str(raw["unsolvable"])
    terms = raw.get("signature_terms")
    if (
        not isinstance(terms, list)
        or not 2 <= len(terms) <= 5
        or not all(isinstance(t, str) and t.strip() for t in terms)
    ):
        return None, "signature_terms must be a list of 2 to 5 non-empty strings", None
    haystack = failure_text.lower()
    absent = [t for t in terms if t.lower() not in haystack]
    if absent:
        return None, f"signature terms do not appear in the failure text: {absent}", None
    preconditions_raw = raw.get("preconditions")
    if not isinstance(preconditions_raw, list) or not preconditions_raw:
        return None, "preconditions must be a non-empty list", None
    preconditions = []
    for index, item in enumerate(preconditions_raw):
        try:
            preconditions.append(
                Precondition.from_dict(item, f"preconditions[{index}]").as_dict()
            )
        except FixtureError as error:
            return None, str(error), None
    fix = raw.get("fix")
    if not isinstance(fix, dict):
        return None, "fix must be an object", None
    summary = fix.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None, "fix.summary must be a non-empty string", None
    actions = fix.get("actions")
    if (
        not isinstance(actions, list)
        or not actions
        or not all(isinstance(a, dict) and a.get("kind") for a in actions)
    ):
        return None, "fix.actions must be a non-empty list of objects each carrying a kind", None
    if not isinstance(fix.get("resulting_state"), dict):
        return None, "fix.resulting_state must be an object", None
    proposal = {
        "signature_terms": [t.strip() for t in terms],
        "preconditions": preconditions,
        "fix": {
            "summary": summary,
            "actions": actions,
            "resulting_state": fix["resulting_state"],
        },
    }
    return proposal, None, None



_PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "unsolvable": {"type": "string"},
        "signature_terms": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "maxItems": 5,
        },
        "preconditions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "package_major",
                            "package_present",
                            "env_present",
                            "env_absent",
                            "env_equals",
                            "file_contains",
                            "file_equals",
                            "state_equals",
                        ],
                    },
                    "package": {"type": "string"},
                    "major": {"type": "integer"},
                    "name": {"type": "string"},
                    "path": {"type": "string"},
                    "needle": {"type": "string"},
                    "value": {},
                    "key": {"type": "string"},
                },
                "required": ["kind"],
            },
        },
        "fix": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string"},
                            "package": {"type": "string"},
                            "major": {"type": "integer"},
                            "name": {"type": "string"},
                            "path": {"type": "string"},
                            "needle": {"type": "string"},
                            "value": {},
                            "key": {"type": "string"},
                        },
                        "required": ["kind"],
                    },
                },
                "resulting_state": {"type": "object"},
            },
            "required": ["summary", "actions", "resulting_state"],
        },
    },
}

class OllamaSolver:
    """An LLM solver over the local Ollama API.

    The model proposes the fix as structured data. Each answer is
    validated as data, then machine-checked with the verify step; a
    rejection or a failed check is fed back and the model tries again, up
    to `max_attempts`. Token usage is the API's own response metadata
    (prompt_eval_count / eval_count), accumulated across every attempt --
    the loop reads it through reset_usage/usage_totals and records it as
    measured. The deterministic solver remains the offline fallback.
    """

    description = (
        "ollama LLM solver: qwen3:4b (Q4_K_M) served by Ollama on "
        "hearth-01 over its local API; the fix is proposed as strict JSON, "
        "validated as data and checked by the verify step before use; "
        "token counts are the provider's own usage metadata"
    )

    measures_tokens = True

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434",
        model: str = "qwen3:4b",
        timeout: int = 3600,
        max_attempts: int = 3,
        temperature: float = 0.2,
        num_ctx: int = 32768,
        num_predict: int = 1024,
        think: bool = False,
        chat_fn=None,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.think = think
        self._chat_fn = chat_fn
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
        self.last_solve_report = None

    # -- the loop's usage protocol --------------------------------------

    def reset_usage(self):
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def usage_totals(self) -> dict:
        return {**self._usage, "model": self.model}

    # -- the model call ---------------------------------------------------

    def _chat(self, messages) -> dict:
        if self._chat_fn is not None:
            return self._chat_fn(messages)
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "format": _PROPOSAL_SCHEMA,
            "keep_alive": "30m",
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
        }
        request = urllib.request.Request(
            f"{self.endpoint}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read())
        message = payload.get("message", {})
        return {
            "content": message.get("content", ""),
            "thinking": message.get("thinking", ""),
            "prompt_eval_count": payload.get("prompt_eval_count", 0),
            "eval_count": payload.get("eval_count", 0),
        }

    # -- the solve ----------------------------------------------------------

    def solve(self, failure_text: str, state: dict):
        attempts = []
        transcript = []
        feedback = None
        for number in range(1, self.max_attempts + 1):
            user = (
                f"Failure:\n{failure_text}\n\nCurrent state (JSON):\n"
                f"{json.dumps(state, indent=2, sort_keys=True)}"
            )
            if feedback:
                user += (
                    "\n\nYour previous answer was rejected: "
                    f"{feedback}\nAnswer again with only the corrected JSON object."
                )
            messages = [
                {"role": "system", "content": _PROPOSAL_SYSTEM},
                {"role": "user", "content": user},
            ]
            try:
                reply = self._chat(messages)
            except Exception as error:  # the seat failed, not the fix
                detail = f"ollama call failed: {str(error)[:300]}"
                attempts.append({"attempt": number, "outcome": "transport-error", "detail": detail})
                transcript.append(f"attempt {number}: {detail}")
                feedback = None
                continue
            in_tokens = int(reply.get("prompt_eval_count") or 0)
            out_tokens = int(reply.get("eval_count") or 0)
            self._usage["input_tokens"] += in_tokens
            self._usage["output_tokens"] += out_tokens
            self._usage["calls"] += 1
            content = reply.get("content", "")
            transcript.append(
                f"attempt {number}: {in_tokens} in / {out_tokens} out tokens (provider counts)"
            )
            proposal, problem, unsolvable = _validate_proposal(content, failure_text)
            if unsolvable is not None:
                detail = f"model declared the failure unsolvable: {unsolvable}"
                attempts.append(
                    {"attempt": number, "outcome": "declared-unsolvable", "detail": detail,
                     "input_tokens": in_tokens, "output_tokens": out_tokens}
                )
                transcript.append(f"attempt {number}: {detail}")
                break
            if problem is not None:
                attempts.append(
                    {"attempt": number, "outcome": "rejected", "detail": problem,
                     "input_tokens": in_tokens, "output_tokens": out_tokens}
                )
                transcript.append(f"attempt {number}: rejected -- {problem}")
                feedback = problem
                continue
            verification = verify_fix(
                {
                    "signature_terms": proposal["signature_terms"],
                    "preconditions": proposal["preconditions"],
                },
                failure_text,
                state,
            )
            if not verification.passed:
                problem = (
                    "the machine check of your proposal failed: "
                    + "; ".join(verification.misses)
                )
                attempts.append(
                    {"attempt": number, "outcome": "verify-failed", "detail": problem,
                     "input_tokens": in_tokens, "output_tokens": out_tokens}
                )
                transcript.append(f"attempt {number}: verify failed -- {problem}")
                feedback = problem
                continue
            attempts.append(
                {"attempt": number, "outcome": "accepted",
                 "input_tokens": in_tokens, "output_tokens": out_tokens}
            )
            transcript.append("proposal validated as data and machine-checked; fix derived")
            self.last_solve_report = {
                "solver": self.description,
                "model": self.model,
                "outcome": "solved",
                "attempts": attempts,
                "usage": self.usage_totals(),
            }
            return Solution(
                fixture_id="",
                fix=proposal["fix"],
                derivation=transcript,
                work_text="\n".join(transcript) + "\n\n" + content,
                proposal=proposal,
            )
        self.last_solve_report = {
            "solver": self.description,
            "model": self.model,
            "outcome": "unsolved",
            "attempts": attempts,
            "usage": self.usage_totals(),
            "failure_shape": attempts[-1]["detail"] if attempts else "no attempts made",
        }
        return None
