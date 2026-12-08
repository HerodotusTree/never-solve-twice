"""The loop: solve, store, recall, verify, measure -- one encounter.

An encounter is one failure presented once, in one of three modes:

- "first":    recall is attempted and expected to miss; the solver works,
              and the fix is stored to Meko memory.
- "baseline": recall is disabled by design (the control); the solver works
              again at full price. Nothing is stored.
- "recall":   memory is searched (through context_search; see _recall).
              A hit is verified precondition by
              precondition against the current state before anything is
              applied; a pass applies and promotes, a miss or a failed
              verification falls back to the solver and files the gap.

Routing discipline (the slice record's routing law, applied on every
call): the project datapack id is passed explicitly wherever an operation
accepts one, the build agent id is constant, one conversation is created
per encounter and threaded through every call, and each step is logged
into that conversation.

Recall routing (BUILD3's recommendation, implemented): recall runs
through context_search, the one search surface Meko's self-learning log
records -- memory_search never enters that log. A recall miss therefore
files itself as a platform shortfall (an add_context to-do) with no extra
wiring, and every stored fix gains a replayable regression check through
selflearning_verify. The correction layer is untouched by the routing:
whatever the search returns is still verified precondition by
precondition against the current state before anything is applied.

Recall completeness (BUILD6): the search surfaces do not see the whole
pack. Promotion MOVES a memory out of the searchable store into the
promoted store -- same id, but memory_search and the context_search
memory bucket no longer return it, and memory_get_by_id no longer finds
it -- so every fix this loop ever promoted was invisible to its own
recall, and the bucket it searched held only facts the platform extracts
from this loop's own encounter conversations. Recall therefore completes
a bucket miss with an exact census of both memory listings (promoted
first, then regular), matching the payload's fixture id, and a
successful apply maintains the invariant that a solved class keeps a
live searchable copy: a fix applied out of the promoted store is
anchored back into the searchable store, and a fix the apply promotes
is re-stored behind its promotion. The census is exact, not ranked --
trace facts can fill the bucket, but they cannot hide a fix from it.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone

from .meko.base import MekoError
from .solver import DeterministicSolver
from .tokens import estimate_exchange
from .verify import verify_fix

# The datapack every scoped call is pinned to. The default is this
# entry's project datapack. A reader running the loop against their
# own Meko account sets NSTW_DATAPACK_ID to a datapack their account
# owns -- the same environment-override convention as NSTW_TRANSPORT,
# NSTW_SOLVER and NSTW_DEV_CLIENT. Without the override, calls from
# any other account are scoped to this entry's pack and fail there.
PROJECT_DATAPACK_ID = os.environ.get(
    "NSTW_DATAPACK_ID", "bbf2a59e-73fd-411f-8bc4-0d8dab379402"
)
BUILD_AGENT_ID = "never_solve_twice"
STORE_MARKER = "NSTW-PAYLOAD "
# The pack's conversational trace facts rank in the same memory bucket
# as the stored fixes; recall asks for a deep enough page that a stored
# fix is not crowded out of its own search by the traces around it. The
# page is the fast path only -- the store census in _recall is what
# guarantees the fix is found (BUILD6).
RECALL_SEARCH_LIMIT = 25
# Page size for the recall census of the memory listings. The server
# caps page_size at 100; the census pages until the listing is read.
CENSUS_PAGE_SIZE = 100


def _describe_precondition(precondition: dict) -> str:
    """One precondition as a prose fragment.

    A precondition that carries its own "describe" (the fixture form)
    already reads as prose; one without (an LLM proposal may omit it) is
    rendered mechanically from its kind and fields -- the same facts the
    verify step checks, in the words a reader searches with.
    """
    if precondition.get("describe"):
        return str(precondition["describe"])
    kind = precondition.get("kind")
    if kind == "package_present":
        return f"package {precondition['package']} is installed"
    if kind == "package_major":
        return (
            f"package {precondition['package']} is at major version "
            f"{precondition['major']}"
        )
    if kind == "env_present":
        return f"environment variable {precondition['name']} is set"
    if kind == "env_absent":
        return f"environment variable {precondition['name']} is not set"
    if kind == "env_equals":
        return (
            f"environment variable {precondition['name']} equals "
            f"{precondition['value']}"
        )
    if kind == "file_contains":
        return (
            f"file {precondition['path']} contains "
            f"'{precondition['needle']}'"
        )
    if kind == "file_equals":
        return f"file {precondition['path']} has exactly the expected content"
    if kind == "state_equals":
        return f"state value {precondition['key']} is {precondition['value']}"
    return str(kind)


def _describe_action(action: dict) -> str:
    """One fix step as a prose fragment."""
    change = (
        action.get("change")
        or action.get("description")
        or action.get("detail")
    )
    if change:
        path = action.get("path")
        return f"in {path}: {change}" if path else str(change)
    kind = action.get("kind", "step")
    if action.get("command"):
        return f"run: {action['command']}"
    if kind == "env_set" and action.get("name"):
        text = f"set environment variable {action['name']}"
        if action.get("value_source"):
            text += f" (value from {action['value_source']})"
        return text
    if kind == "package_change" and action.get("package"):
        return (
            f"change package {action['package']} to "
            f"{action.get('to', 'the required version')}"
        )
    fields = [
        f"{key} {value}" for key, value in action.items() if key != "kind"
    ]
    return f"{kind}: " + ", ".join(fields) if fields else str(kind)


def build_memory_text(payload: dict) -> str:
    """A stored fix: a prose record written for retrieval, then the payload.

    The human-facing text is a short prose account in the shape of a
    filed failure record -- the signature with its exact error strings,
    the fix in sentences with its concrete steps, and the checks that
    must hold before the fix applies -- carrying the signature's
    discriminating terms inside the sentences themselves, because a
    later failure's search is matched against this text: prose written
    for the query replays measurably higher than a headline diluted by
    the payload's JSON (BUILD4 section 4). The structured payload
    follows the marker unchanged, and the verify step reads only the
    payload -- what the prose says never changes what the loop trusts.
    """
    fix = payload["fix"]
    lines = [
        f"Failure record: {payload['fixture_id']} -- a solved failure "
        "fix, stored so this failure is never solved twice.",
        "",
        f"SIGNATURE: {payload['title']} -- the failure presents as: "
        f"{payload['signature']}.",
    ]
    terms = [str(term) for term in payload.get("signature_terms") or []]
    if terms:
        lines.append(
            "It is recognized in the failure text by these markers: "
            + ", ".join(f"'{term}'" for term in terms)
            + "."
        )
    lines.append("")
    lines.append(f"FIX: {fix['summary']}")
    actions = fix.get("actions") or []
    if actions:
        lines.append(
            "Concretely: "
            + "; ".join(_describe_action(action) for action in actions)
            + "."
        )
    preconditions = payload.get("preconditions") or []
    if preconditions:
        lines.append("")
        lines.append(
            "CHECKS BEFORE APPLYING: "
            + "; ".join(
                f"({index}) {_describe_precondition(precondition)}"
                for index, precondition in enumerate(preconditions, 1)
            )
            + "."
        )
    return "\n".join(lines) + "\n\n" + STORE_MARKER + json.dumps(payload, sort_keys=True)


def parse_memory_text(text: str):
    """Recover the structured payload from a stored memory, or None."""
    index = text.find(STORE_MARKER)
    if index < 0:
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(text[index + len(STORE_MARKER):])
    except json.JSONDecodeError:
        return None
    if isinstance(payload, dict) and payload.get("kind") == "failure_fix":
        return payload
    return None


def _digest(state: dict) -> str:
    canonical = json.dumps(state, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


class Loop:
    def __init__(self, transport, solver: DeterministicSolver):
        self.transport = transport
        self.solver = solver
        self._calls = []
        self._recall_search_info = None

    # -- Meko plumbing ----------------------------------------------------

    def _call(self, tool: str, arguments: dict) -> dict:
        self._calls.append(tool)
        return self.transport.call(tool, arguments)

    def _create_conversation(self, title: str) -> str:
        payload = self._call(
            "conversation_create",
            {
                "agent_id": BUILD_AGENT_ID,
                "title": title,
                "datapack_id": PROJECT_DATAPACK_ID,
            },
        )
        conversation_id = payload.get("id")
        if not conversation_id:
            raise MekoError(f"conversation_create returned no id: {payload}")
        return conversation_id

    def _log(self, conversation_id: str, step: str, output: str):
        self._call(
            "conversation_add_message",
            {
                "conversation_id": conversation_id,
                "agent_id": BUILD_AGENT_ID,
                "datapack_id": PROJECT_DATAPACK_ID,
                "input": step,
                "output": output,
            },
        )

    def _recall(self, conversation_id: str, fixture):
        """Search memory for this fixture's fix. Returns a hit dict or None.

        The search is a context_search: it is the surface the platform's
        self-learning log records, so this recall -- hit or miss -- is
        visible to selflearning_query_log, and a miss lands there as a
        shortfall on its own. Only the memory bucket can carry a stored
        fix (fixes are filed with memory_add); the knowledge-base and
        conversation buckets are counted for the record, never parsed.
        The search's shape is kept on the encounter record as
        "recall_search".

        A bucket miss is not the end of recall (BUILD6): promotion moves
        a fix out of the searchable store, so the loop completes the
        search with an exact census of both memory listings -- see
        _census_scan. A census hit carries score None (a listing has no
        ranking) and a "source" naming the store it was found in.
        """
        payload = self._call(
            "context_search",
            {
                "query": fixture.log_excerpt,
                "prompt": fixture.signature,
                "conversation_id": conversation_id,
                "agent_id": BUILD_AGENT_ID,
                "datapack_id": PROJECT_DATAPACK_ID,
                "limit": RECALL_SEARCH_LIMIT,
            },
        )
        results = payload.get("results", {})
        if not isinstance(results, dict):
            results = {}
        memories = results.get("memory") or []
        conversation = results.get("conversation") or {}
        self._recall_search_info = {
            "tool": "context_search",
            "match_quality": payload.get("match_quality"),
            "memory_candidates": len(memories),
            "knowledge_base_candidates": len(results.get("knowledge_base") or []),
            "conversation_hits": len(conversation.get("hits") or []),
            "store_census": None,
        }
        for result in memories:
            stored = parse_memory_text(str(result.get("memory", "")))
            if stored and stored.get("fixture_id") == fixture.id:
                return {
                    "memory_id": result.get("id"),
                    "score": result.get("score"),
                    "payload": stored,
                    "source": "search",
                    "candidates_seen": len(memories),
                }
        hit, scanned = self._census_scan(conversation_id, fixture.id)
        self._recall_search_info["store_census"] = {
            "scanned": scanned,
            "source": hit["source"] if hit else None,
        }
        return hit

    def _census_scan(self, conversation_id: str, fixture_id: str):
        """Exact scan of both memory listings for one fixture's fix.

        The listings are the pack's ground truth: memory_get_all reads
        every row, where the searches read a ranked page of one store.
        The promoted store is scanned first -- it is where a fix ends
        up once this loop has promoted it -- then the regular store, in
        case a fix was stored and never promoted and the ranked page
        hid it behind trace facts. Matching is on the parsed payload's
        fixture id, the same test the bucket scan applies, so old-format
        and new-format stored texts are equally visible here. Returns
        (hit or None, rows scanned).
        """
        scanned = 0
        for promoted, source in (
            (True, "promoted_store"),
            (False, "regular_store"),
        ):
            page = 1
            while True:
                payload = self._call(
                    "memory_get_all",
                    {
                        "conversation_id": conversation_id,
                        "agent_id": BUILD_AGENT_ID,
                        "datapack_id": PROJECT_DATAPACK_ID,
                        "promoted": promoted,
                        "page": page,
                        "page_size": CENSUS_PAGE_SIZE,
                    },
                )
                key = "promoted_memories" if promoted else "memories"
                rows = payload.get(key) or []
                for row in rows:
                    scanned += 1
                    stored = parse_memory_text(str(row.get("data", "")))
                    if stored and stored.get("fixture_id") == fixture_id:
                        return {
                            "memory_id": row.get("id"),
                            "score": None,
                            "payload": stored,
                            "source": source,
                            "candidates_seen": scanned,
                        }, scanned
                if page >= (payload.get("total_pages") or 1):
                    break
                page += 1
        return None, scanned

    def _store(self, conversation_id: str, payload: dict) -> str:
        payload = self._call(
            "memory_add",
            {
                "text": build_memory_text(payload),
                "conversation_id": conversation_id,
                "agent_id": BUILD_AGENT_ID,
                "datapack_id": PROJECT_DATAPACK_ID,
            },
        )
        results = payload.get("results", [])
        if not results or not results[0].get("id"):
            raise MekoError(f"memory_add returned no memory id: {payload}")
        return results[0]["id"]

    def _promote(self, conversation_id: str, memory_id: str) -> dict:
        return self._call(
            "memory_promote",
            {
                "conversation_id": conversation_id,
                "agent_id": BUILD_AGENT_ID,
                "memory_ids": [memory_id],
                "datapack_id": PROJECT_DATAPACK_ID,
            },
        )

    # -- the encounter ------------------------------------------------------

    def run_encounter(self, fixture, mode: str, run_id: str) -> dict:
        if mode not in ("first", "baseline", "recall"):
            raise ValueError(f"unknown mode {mode!r}")
        started = time.perf_counter()
        self._calls = []
        self._recall_search_info = None
        if hasattr(self.solver, "reset_usage"):
            self.solver.reset_usage()
        record = {
            "run_id": run_id,
            "fixture_id": fixture.id,
            "mode": mode,
            "path": None,
            "solver": self.solver.description,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "conversation_id": None,
            "memory_id_stored": None,
            "memory_id_recalled": None,
            "anchor_memory_id": None,
            "recall_score": None,
            "recall_search": None,
            "verify": None,
            "promote": None,
            "gaps": [],
            "notes": [],
            "errors": [],
            "state_before_digest": _digest(fixture.state),
            "state_after_digest": None,
            "meko_calls": [],
        }
        prompt_texts = [fixture.failure_text()]
        response_texts = []
        try:
            conversation_id = self._create_conversation(
                f"nstw {run_id}: {fixture.title}"
            )
            record["conversation_id"] = conversation_id
            self._log(
                conversation_id,
                f"encounter ({mode}): {fixture.id}",
                f"failure presented: {fixture.signature}",
            )
            if mode == "baseline":
                status = self._solve_path(
                    record, fixture, conversation_id, response_texts
                )
                record["path"] = (
                    "solve-baseline" if status == "solved" else "solve-failed"
                )
            else:
                hit = self._recall(conversation_id, fixture)
                record["recall_search"] = self._recall_search_info
                if hit is None:
                    self._log(
                        conversation_id,
                        "recall: miss",
                        "no stored fix for this signature; solving",
                    )
                    if mode == "recall":
                        record["gaps"].append(
                            {
                                "type": "recall_miss",
                                "detail": "recall mode found no stored fix for "
                                f"{fixture.id}; fell back to the solver",
                            }
                        )
                    status = self._solve_path(
                        record,
                        fixture,
                        conversation_id,
                        response_texts,
                        store=(mode == "first"),
                    )
                    if mode == "first":
                        record["path"] = {
                            "solved": "solve-store",
                            "rejected": "solve-rejected",
                            "unsolved": "solve-failed",
                        }[status]
                    else:
                        record["path"] = (
                            "recall-miss-solve"
                            if status == "solved"
                            else "recall-miss-solve-failed"
                        )
                else:
                    record["memory_id_recalled"] = hit["memory_id"]
                    record["recall_score"] = hit["score"]
                    prompt_texts.append(
                        build_memory_text(hit["payload"])
                    )
                    if hit["score"] is not None:
                        found = (
                            f"memory {hit['memory_id']} at score "
                            f"{hit['score']}"
                        )
                    else:
                        found = (
                            f"memory {hit['memory_id']} from the "
                            f"{hit['source']} census"
                        )
                    self._log(
                        conversation_id,
                        "recall: hit",
                        f"{found}; verifying before any application",
                    )
                    self._verify_path(
                        record, fixture, conversation_id, hit, response_texts
                    )
            usage = (
                self.solver.usage_totals()
                if hasattr(self.solver, "usage_totals")
                else None
            )
            if usage is not None:
                tokens = {
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "token_label": "measured",
                    "source": "ollama prompt_eval_count/eval_count",
                    "model": usage.get("model"),
                    "solver_calls": usage.get("calls"),
                }
            else:
                tokens = estimate_exchange(prompt_texts, response_texts)
            record["tokens"] = tokens
            track_arguments = {
                "conversation_id": conversation_id,
                "name": f"nstw-{mode}-{tokens['token_label']}",
                "input_tokens": tokens["input_tokens"],
                "output_tokens": tokens["output_tokens"],
                "datapack_id": PROJECT_DATAPACK_ID,
            }
            if tokens.get("model"):
                track_arguments["model"] = tokens["model"]
            self._call("track_token_usage", track_arguments)
            self._log(
                conversation_id,
                "measure",
                f"path {record['path']}; tokens ({tokens['token_label']}) "
                f"in {tokens['input_tokens']} out {tokens['output_tokens']}",
            )
        except MekoError as error:
            record["errors"].append(str(error))
            if record["path"] is None:
                record["path"] = "error"
        record["meko_calls"] = list(self._calls)
        record["wall_clock_seconds"] = round(time.perf_counter() - started, 3)
        return record

    # -- paths ---------------------------------------------------------------

    def _solve_path(self, record, fixture, conversation_id, response_texts, store=False):
        """Run the solver. Returns "solved", "rejected", or "unsolved".

        A solver that proposes its own fix (the LLM solver) has that fix
        checked by the verify step here, before anything is stored or
        applied -- the solver's own self-check is not the trust layer. A
        rejected proposal is neither stored nor applied, and the encounter
        files the failure instead.
        """
        solution = self.solver.solve(fixture.failure_text(), fixture.state)
        report = getattr(self.solver, "last_solve_report", None)
        if report is not None:
            record["solve_report"] = report
        if solution is None:
            record["errors"].append(
                f"solver returned no solution for {fixture.id}"
            )
            record["notes"].append("failure left unsolved by the solver")
            self._log(conversation_id, "solve: no solution", "solver derived no fix")
            return "unsolved"
        response_texts.append(solution.work_text)
        response_texts.append(solution.fix["summary"])
        if solution.proposal is not None:
            payload = {
                "kind": "failure_fix",
                "fixture_id": fixture.id,
                "title": fixture.title,
                "signature": fixture.signature,
                "signature_terms": list(solution.proposal["signature_terms"]),
                "preconditions": solution.proposal["preconditions"],
                "fix": solution.fix,
                "solver": self.solver.description,
            }
            verification = verify_fix(payload, fixture.failure_text(), fixture.state)
            record["solve_verify"] = verification.as_dict()
            transcript = [f"signature_ok: {verification.signature_ok}"]
            transcript.extend(
                f"precondition {check.precondition.get('kind')} "
                f"[{'ok' if check.ok else 'MISS'}] {check.detail}"
                for check in verification.checks
            )
            self._log(
                conversation_id,
                "verify (solver proposal, before store)",
                "\n".join(transcript),
            )
            if not verification.passed:
                record["errors"].append(
                    "solver proposal failed verification and was neither "
                    "stored nor applied: " + "; ".join(verification.misses)
                )
                record["notes"].append(
                    "the solver's own fix did not pass the verify step; "
                    "the failure is filed unsolved for this encounter"
                )
                self._log(
                    conversation_id,
                    "solve: proposal rejected by verify step",
                    "misses: " + "; ".join(verification.misses),
                )
                return "rejected"
        else:
            payload = fixture.as_stored_payload()
        record["state_after_digest"] = _digest(solution.fix["resulting_state"])
        self._log(
            conversation_id,
            "solve: derived",
            f"{solution.fixture_id or fixture.id}: {solution.fix['summary']}",
        )
        if store:
            memory_id = self._store(conversation_id, payload)
            record["memory_id_stored"] = memory_id
            self._log(
                conversation_id,
                "store",
                f"fix filed to memory as {memory_id} with its preconditions",
            )
        return "solved"

    def _store_anchor(self, record, conversation_id, hit):
        """Re-store a searchable copy of a fix that was just applied.

        Promotion moves a memory out of the store the searches read
        (BUILD6's census): left alone, every successful apply would
        strand its own fix, and the class's next encounter would miss
        and solve again -- the failure this loop exists to prevent.
        The anchor is the same payload filed again with memory_add; it
        is written in the current stored format whatever format the
        applied copy carried. A failed anchor does not un-apply the
        fix: the failure is filed as a gap on the encounter record.
        """
        try:
            anchor_id = self._store(conversation_id, hit["payload"])
        except MekoError as error:
            record["gaps"].append(
                {
                    "type": "anchor_store_failed",
                    "memory_id": hit["memory_id"],
                    "detail": "the applied fix could not be re-stored "
                    f"as a searchable anchor: {error}",
                }
            )
            return
        record["anchor_memory_id"] = anchor_id
        self._log(
            conversation_id,
            "anchor",
            f"searchable copy of the fix filed as {anchor_id}; "
            "the class stays recallable",
        )

    def _verify_path(self, record, fixture, conversation_id, hit, response_texts):
        stored = hit["payload"]
        verification = verify_fix(stored, fixture.failure_text(), fixture.state)
        record["verify"] = verification.as_dict()
        transcript = [f"signature_ok: {verification.signature_ok}"]
        transcript.extend(
            f"precondition {check.precondition.get('kind')} "
            f"[{'ok' if check.ok else 'MISS'}] {check.detail}"
            for check in verification.checks
        )
        response_texts.append("\n".join(transcript))
        self._log(
            conversation_id,
            "verify",
            "\n".join(transcript),
        )
        if verification.passed:
            record["state_after_digest"] = _digest(stored["fix"]["resulting_state"])
            response_texts.append(stored["fix"]["summary"])
            self._log(
                conversation_id,
                "apply",
                f"all preconditions hold; fix applied: {stored['fix']['summary']}",
            )
            if hit.get("source") == "promoted_store":
                # The fix already stands in shared knowledge; promoting
                # it again is not a step that exists. What the apply
                # owes the pack is the anchor: a searchable copy, so
                # the next encounter finds this class in the bucket
                # again (BUILD6).
                record["promote"] = {
                    "skipped": "fix already in the promoted store",
                    "inserted_ids": [],
                    "updated_ids": [],
                    "not_found_ids": [],
                }
                self._log(
                    conversation_id,
                    "promote",
                    "fix already stands in the promoted store; "
                    "no promotion to make",
                )
                self._store_anchor(record, conversation_id, hit)
            else:
                promote = self._promote(conversation_id, hit["memory_id"])
                record["promote"] = promote
                if hit["memory_id"] in promote.get("not_found_ids", []):
                    record["notes"].append(
                        "promotion reported the memory under not_found_ids; "
                        f"promote result filed verbatim: {promote}"
                    )
                self._log(
                    conversation_id,
                    "promote",
                    f"promotion result: {json.dumps(promote, sort_keys=True)}",
                )
                if hit["memory_id"] in promote.get("inserted_ids", []):
                    # The promotion moved the fix out of the searchable
                    # store; re-store a searchable copy behind it, so
                    # this class stays recallable (BUILD6).
                    self._store_anchor(record, conversation_id, hit)
            record["path"] = "recall-verify-apply"
        else:
            record["gaps"].append(
                {
                    "type": "stale_memory",
                    "memory_id": hit["memory_id"],
                    "misses": verification.misses,
                    "detail": "recalled fix failed verification and was not "
                    "applied; fell back to the solver",
                }
            )
            self._log(
                conversation_id,
                "verify: FAILED",
                "misses: " + "; ".join(verification.misses),
            )
            self._solve_path(record, fixture, conversation_id, response_texts)
            record["path"] = "recall-verify-fail-solve"
