import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from never_solve_twice.fixtures import load_fixture_set
from never_solve_twice.loop import (
    BUILD_AGENT_ID,
    PROJECT_DATAPACK_ID,
    RECALL_SEARCH_LIMIT,
    STORE_MARKER,
    Loop,
    build_memory_text,
    parse_memory_text,
)
from never_solve_twice.meko.base import MekoToolError
from never_solve_twice.solver import DeterministicSolver, Solution

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class FakeTransport:
    """In-memory stand-in with the Meko semantics the loop depends on.

    State is scoped by (datapack_id, agent_id); a call without a
    datapack_id routes to the default pack, silently, as the real server
    does. Promotion resolves ids inside one pack only -- and MOVES the
    memory out of the searchable store into the promoted store, as the
    real server does (BUILD6's census): after promotion the searches no
    longer return the memory, and only the promoted listing shows it.
    """

    DEFAULT_PACK = "default-pack"

    def __init__(self):
        self.calls = []
        self.memories = {}  # (pack, agent) -> {id: text}, the searchable store
        self.promoted_memories = {}  # (pack, agent) -> {id: text}
        self.promoted = set()
        self._seq = 0

    def _next(self, prefix):
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def call(self, tool, arguments):
        self.calls.append((tool, dict(arguments)))
        handler = getattr(self, f"_do_{tool}")
        return handler(arguments)

    def _scope(self, arguments):
        return (arguments.get("datapack_id") or self.DEFAULT_PACK,
                arguments.get("agent_id"))

    def _do_conversation_create(self, arguments):
        return {"id": self._next("conv")}

    def _do_conversation_add_message(self, arguments):
        if not arguments.get("datapack_id"):
            raise MekoToolError(
                "conversation_add_message",
                '{"error": "not_found", "detail": "conversation not found"}',
            )
        return {"status": "accepted", "message_id": self._next("msg")}

    def _do_memory_add(self, arguments):
        scope = self._scope(arguments)
        memory_id = self._next("mem")
        self.memories.setdefault(scope, {})[memory_id] = arguments["text"]
        return {"results": [{"id": memory_id, "memory": arguments["text"]}]}

    def _do_memory_search(self, arguments):
        scope = self._scope(arguments)
        query_words = set(arguments["query"].lower().split())
        results = []
        for memory_id, text in self.memories.get(scope, {}).items():
            words = set(text.lower().split())
            overlap = len(query_words & words) / max(len(query_words), 1)
            if overlap > 0:
                results.append(
                    {"id": memory_id, "memory": text, "score": round(overlap, 3)}
                )
        results.sort(key=lambda r: -r["score"])
        return {"results": results}

    def _do_context_search(self, arguments):
        scope = self._scope(arguments)
        query_words = set(arguments["query"].lower().split())
        rows = []
        for memory_id, text in self.memories.get(scope, {}).items():
            words = set(text.lower().split())
            overlap = len(query_words & words) / max(len(query_words), 1)
            if overlap > 0:
                rows.append(
                    {"id": memory_id, "memory": text, "score": round(overlap, 3)}
                )
        rows.sort(key=lambda r: -r["score"])
        rows = rows[: arguments.get("limit") or 10]
        return {
            "results": {
                "knowledge_base": [],
                "memory": rows,
                "conversation": {"hits": [], "thread": []},
            },
            "match_quality": "high" if rows else "low",
        }

    def _do_memory_promote(self, arguments):
        scope = self._scope(arguments)
        held = self.memories.get(scope, {})
        inserted, not_found = [], []
        for memory_id in arguments["memory_ids"]:
            if memory_id in held:
                inserted.append(memory_id)
                self.promoted.add(memory_id)
                # The platform move: out of the searchable store, into
                # the promoted store, under the same id.
                self.promoted_memories.setdefault(scope, {})[memory_id] = (
                    held.pop(memory_id)
                )
            else:
                not_found.append(memory_id)
        return {
            "inserted_ids": inserted,
            "updated_ids": [],
            "not_found_ids": not_found,
        }

    def _do_memory_get_all(self, arguments):
        scope = self._scope(arguments)
        promoted = bool(arguments.get("promoted"))
        store = (
            self.promoted_memories.get(scope, {})
            if promoted
            else self.memories.get(scope, {})
        )
        page = arguments.get("page") or 1
        page_size = arguments.get("page_size") or 20
        items = sorted(store.items())
        total = len(items)
        total_pages = max(1, -(-total // page_size))
        start = (page - 1) * page_size
        rows = [
            {
                "id": memory_id,
                "data": text,
                "agent_id": scope[1],
                "conversation_id": None,
                "created_at": "2026-12-06T00:00:00Z",
            }
            for memory_id, text in items[start:start + page_size]
        ]
        key = "promoted_memories" if promoted else "memories"
        return {
            key: rows,
            "total": total,
            "total_pages": total_pages,
            "page": page,
            "page_size": page_size,
        }

    def _do_track_token_usage(self, arguments):
        return {"status": "recorded"}


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = load_fixture_set(FIXTURE_DIR)
        self.transport = FakeTransport()
        self.loop = Loop(self.transport, DeterministicSolver(self.fixtures))
        self.npm = next(
            f for f in self.fixtures if f.id == "npm-eresolve-peer-conflict"
        )

    def test_first_encounter_solves_and_stores(self):
        record = self.loop.run_encounter(self.npm, "first", "t-first")
        self.assertEqual(record["path"], "solve-store")
        self.assertIsNotNone(record["memory_id_stored"])
        self.assertEqual(record["errors"], [])
        tools = [tool for tool, _ in self.transport.calls]
        self.assertEqual(tools[0], "conversation_create")
        self.assertIn("memory_add", tools)
        self.assertIn("track_token_usage", tools)
        scope = (PROJECT_DATAPACK_ID, BUILD_AGENT_ID)
        self.assertIn(record["memory_id_stored"], self.transport.memories[scope])

    def test_baseline_never_touches_memory_writes(self):
        record = self.loop.run_encounter(self.npm, "baseline", "t-base")
        self.assertEqual(record["path"], "solve-baseline")
        tools = [tool for tool, _ in self.transport.calls]
        self.assertNotIn("memory_add", tools)
        self.assertNotIn("memory_search", tools)

    def test_recall_verifies_applies_and_promotes(self):
        self.loop.run_encounter(self.npm, "first", "t-first")
        record = self.loop.run_encounter(self.npm, "recall", "t-recall")
        self.assertEqual(record["path"], "recall-verify-apply")
        self.assertTrue(record["verify"]["passed"])
        self.assertEqual(record["promote"]["inserted_ids"], [record["memory_id_recalled"]])
        self.assertIn(record["memory_id_recalled"], self.transport.promoted)
        self.assertIsNotNone(record["state_after_digest"])

    def test_verify_failure_never_applies_and_files_the_gap(self):
        self.loop.run_encounter(self.npm, "first", "t-first")
        import dataclasses

        drifted_state = {
            "packages": {"react": "18.3.1", "@testing-library/react": "15.0.0"},
            "env": {},
            "files": dict(self.npm.state["files"]),
        }
        drifted = dataclasses.replace(self.npm, state=drifted_state)
        record = self.loop.run_encounter(drifted, "recall", "t-drift")
        self.assertEqual(record["path"], "recall-verify-fail-solve")
        self.assertEqual(record["gaps"][0]["type"], "stale_memory")
        self.assertTrue(
            any("package_major" in miss for miss in record["gaps"][0]["misses"])
        )
        # The stale fix was not applied: no resulting state was produced,
        # because the honest solver also refuses this state.
        self.assertIsNone(record["state_after_digest"])

    def test_recall_miss_falls_back_and_files_the_gap(self):
        record = self.loop.run_encounter(self.npm, "recall", "t-miss")
        self.assertEqual(record["path"], "recall-miss-solve")
        self.assertEqual(record["gaps"][0]["type"], "recall_miss")
        self.assertIsNone(record["memory_id_stored"])

    def test_routing_law_on_every_call(self):
        self.loop.run_encounter(self.npm, "first", "t-first")
        self.loop.run_encounter(self.npm, "recall", "t-recall")
        for tool, arguments in self.transport.calls:
            self.assertEqual(
                arguments.get("datapack_id"), PROJECT_DATAPACK_ID, tool
            )
            if tool == "track_token_usage":
                continue  # its schema carries datapack_id but no agent_id
            self.assertEqual(arguments.get("agent_id"), BUILD_AGENT_ID, tool)

    def test_recall_routes_through_context_search(self):
        self.loop.run_encounter(self.npm, "first", "t-first")
        record = self.loop.run_encounter(self.npm, "recall", "t-recall")
        self.assertEqual(record["path"], "recall-verify-apply")
        tools = [tool for tool, _ in self.transport.calls]
        self.assertIn("context_search", tools)
        self.assertNotIn("memory_search", tools)
        search = record["recall_search"]
        self.assertEqual(search["tool"], "context_search")
        self.assertEqual(search["match_quality"], "high")
        self.assertGreaterEqual(search["memory_candidates"], 1)
        self.assertEqual(search["knowledge_base_candidates"], 0)

    def test_context_search_call_carries_the_log_fields(self):
        self.loop.run_encounter(self.npm, "first", "t-first")
        searches = [
            args for tool, args in self.transport.calls
            if tool == "context_search"
        ]
        self.assertEqual(len(searches), 1)
        arguments = searches[0]
        self.assertEqual(arguments["query"], self.npm.log_excerpt)
        self.assertEqual(arguments["prompt"], self.npm.signature)
        self.assertEqual(arguments["limit"], RECALL_SEARCH_LIMIT)
        self.assertTrue(arguments["conversation_id"])

    def test_baseline_makes_no_search_call(self):
        self.loop.run_encounter(self.npm, "baseline", "t-base")
        tools = [tool for tool, _ in self.transport.calls]
        self.assertNotIn("context_search", tools)
        self.assertNotIn("memory_search", tools)

    def test_recall_miss_is_a_context_search_and_files_the_gap(self):
        record = self.loop.run_encounter(self.npm, "recall", "t-miss")
        self.assertEqual(record["path"], "recall-miss-solve")
        self.assertEqual(record["gaps"][0]["type"], "recall_miss")
        tools = [tool for tool, _ in self.transport.calls]
        self.assertIn("context_search", tools)
        self.assertEqual(record["recall_search"]["match_quality"], "low")
        self.assertEqual(record["recall_search"]["memory_candidates"], 0)

    def test_tokens_are_labeled_estimated(self):
        record = self.loop.run_encounter(self.npm, "first", "t-first")
        self.assertEqual(record["tokens"]["token_label"], "estimated")
        self.assertGreater(record["tokens"]["output_tokens"], 0)


if __name__ == "__main__":
    unittest.main()


class StubProposalSolver:
    """A solver that proposes its own fix, with provider-style usage."""

    description = "stub proposal solver (tests)"

    measures_tokens = True

    def __init__(self, fixture, mutate=None):
        self._fixture = fixture
        self._mutate = mutate
        self.last_solve_report = None
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def reset_usage(self):
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def usage_totals(self):
        return {**self._usage, "model": "stub-model"}

    def solve(self, failure_text, state):
        self._usage["input_tokens"] += 111
        self._usage["output_tokens"] += 42
        self._usage["calls"] += 1
        payload = self._fixture.as_stored_payload()
        proposal = {
            "signature_terms": list(payload["signature_terms"]),
            "preconditions": [dict(p) for p in payload["preconditions"]],
            "fix": payload["fix"],
        }
        if self._mutate:
            proposal = self._mutate(proposal)
        self.last_solve_report = {
            "solver": self.description,
            "outcome": "solved",
            "attempts": [{"attempt": 1, "outcome": "accepted"}],
            "usage": self.usage_totals(),
        }
        return Solution(
            fixture_id="",
            fix=proposal["fix"],
            derivation=["stub derivation"],
            work_text="stub work",
            proposal=proposal,
        )


class ProposalLoopTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = load_fixture_set(FIXTURE_DIR)
        self.npm = next(
            f for f in self.fixtures if f.id == "npm-eresolve-peer-conflict"
        )
        self.transport = FakeTransport()

    def test_proposal_is_verified_stored_and_measured(self):
        loop = Loop(self.transport, StubProposalSolver(self.npm))
        record = loop.run_encounter(self.npm, "first", "t-prop")
        self.assertEqual(record["path"], "solve-store")
        self.assertTrue(record["solve_verify"]["passed"])
        self.assertEqual(record["tokens"]["token_label"], "measured")
        self.assertEqual(record["tokens"]["input_tokens"], 111)
        self.assertEqual(record["tokens"]["output_tokens"], 42)
        self.assertEqual(record["solve_report"]["outcome"], "solved")
        scope = (PROJECT_DATAPACK_ID, BUILD_AGENT_ID)
        stored_text = self.transport.memories[scope][record["memory_id_stored"]]
        payload = parse_memory_text(stored_text)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["solver"], StubProposalSolver.description)
        self.assertEqual(
            payload["preconditions"],
            [p.as_dict() for p in self.npm.preconditions],
        )
        track = [
            args for tool, args in self.transport.calls
            if tool == "track_token_usage"
        ]
        self.assertEqual(track[0]["name"], "nstw-first-measured")
        self.assertEqual(track[0]["datapack_id"], PROJECT_DATAPACK_ID)
        self.assertEqual(track[0]["input_tokens"], 111)

    def test_rejected_proposal_is_neither_stored_nor_applied(self):
        def break_a_precondition(proposal):
            for precondition in proposal["preconditions"]:
                if precondition["kind"] == "package_major":
                    precondition["major"] = 18
            return proposal

        loop = Loop(
            self.transport, StubProposalSolver(self.npm, mutate=break_a_precondition)
        )
        record = loop.run_encounter(self.npm, "first", "t-prop-bad")
        self.assertEqual(record["path"], "solve-rejected")
        self.assertIsNone(record["memory_id_stored"])
        self.assertIsNone(record["state_after_digest"])
        self.assertFalse(record["solve_verify"]["passed"])
        tools = [tool for tool, _ in self.transport.calls]
        self.assertNotIn("memory_add", tools)


class StoredTextFormatTests(unittest.TestCase):
    """The stored fix's human-facing text is prose written for retrieval.

    BUILD4 section 4: a headline diluted by the payload JSON replayed at
    band mid where prose written for the query reached high. The prose
    now carries the signature, every discriminating term, the fix and
    its steps, and the checks -- and the payload behind the marker is
    recovered exactly as before.
    """

    def setUp(self):
        fixtures = load_fixture_set(FIXTURE_DIR)
        self.npm = next(
            f for f in fixtures if f.id == "npm-eresolve-peer-conflict"
        )
        self.payload = self.npm.as_stored_payload()
        self.text = build_memory_text(self.payload)
        self.prose, _, _ = self.text.partition(STORE_MARKER)

    def test_prose_carries_signature_terms_and_fix(self):
        self.assertIn(self.payload["signature"], self.prose)
        for term in self.payload["signature_terms"]:
            self.assertIn(term, self.prose)
        self.assertIn(self.payload["fix"]["summary"], self.prose)
        self.assertIn("CHECKS BEFORE APPLYING", self.prose)
        for precondition in self.npm.preconditions:
            self.assertIn(precondition.describe, self.prose)

    def test_prose_is_not_the_old_headline(self):
        self.assertFalse(self.text.startswith("Failure fix:"))
        self.assertTrue(self.text.startswith("Failure record:"))

    def test_payload_round_trips_through_the_prose(self):
        self.assertEqual(parse_memory_text(self.text), self.payload)

    def test_precondition_without_describe_renders_mechanically(self):
        payload = {
            "kind": "failure_fix",
            "fixture_id": "synthetic",
            "title": "synthetic failure",
            "signature": "synthetic signature",
            "signature_terms": ["synthetic"],
            "preconditions": [
                {"kind": "env_absent", "name": "LEGACY_MODE"},
                {"kind": "package_major", "package": "node", "major": 20},
            ],
            "fix": {
                "summary": "Do the synthetic thing.",
                "actions": [{"kind": "command", "command": "make synthetic"}],
                "resulting_state": {},
            },
        }
        text = build_memory_text(payload)
        self.assertIn("environment variable LEGACY_MODE is not set", text)
        self.assertIn("package node is at major version 20", text)
        self.assertIn("run: make synthetic", text)
        self.assertEqual(parse_memory_text(text), payload)


class StoreCensusTests(unittest.TestCase):
    """BUILD6: recall is complete over both stores, and an apply never
    strands its own fix behind a promotion.

    The platform moves a promoted memory out of the searchable store
    (the fake now models the move); before BUILD6 every fix the loop
    promoted was invisible to the loop's own recall. The census finds
    the fix in whichever store holds it, and the anchor keeps a
    searchable copy behind every promotion.
    """

    def setUp(self):
        self.fixtures = load_fixture_set(FIXTURE_DIR)
        self.transport = FakeTransport()
        self.loop = Loop(self.transport, DeterministicSolver(self.fixtures))
        self.npm = next(
            f for f in self.fixtures if f.id == "npm-eresolve-peer-conflict"
        )
        self.scope = (PROJECT_DATAPACK_ID, BUILD_AGENT_ID)

    def _seed_promoted(self, text):
        added = self.transport.call(
            "memory_add",
            {
                "text": text,
                "conversation_id": "conv-seed",
                "agent_id": BUILD_AGENT_ID,
                "datapack_id": PROJECT_DATAPACK_ID,
            },
        )
        memory_id = added["results"][0]["id"]
        self.transport.call(
            "memory_promote",
            {
                "conversation_id": "conv-seed",
                "agent_id": BUILD_AGENT_ID,
                "datapack_id": PROJECT_DATAPACK_ID,
                "memory_ids": [memory_id],
            },
        )
        self.transport.calls.clear()
        return memory_id

    def test_recall_finds_fix_living_only_in_the_promoted_store(self):
        seeded = self._seed_promoted(build_memory_text(self.npm.as_stored_payload()))
        self.assertNotIn(seeded, self.transport.memories.get(self.scope, {}))
        self.assertIn(seeded, self.transport.promoted_memories[self.scope])
        record = self.loop.run_encounter(self.npm, "recall", "t-census")
        self.assertEqual(record["path"], "recall-verify-apply")
        self.assertEqual(record["memory_id_recalled"], seeded)
        census = record["recall_search"]["store_census"]
        self.assertEqual(census["source"], "promoted_store")
        # Already collective: no second promotion was attempted.
        tools = [tool for tool, _ in self.transport.calls]
        self.assertNotIn("memory_promote", tools)
        self.assertIn("skipped", record["promote"])
        # And the apply left a searchable anchor behind.
        anchor = record["anchor_memory_id"]
        self.assertIsNotNone(anchor)
        self.assertIn(anchor, self.transport.memories[self.scope])
        self.assertEqual(
            parse_memory_text(self.transport.memories[self.scope][anchor])[
                "fixture_id"
            ],
            self.npm.id,
        )

    def test_bucket_hit_promotes_and_leaves_an_anchor(self):
        first = self.loop.run_encounter(self.npm, "first", "t-first")
        stored = first["memory_id_stored"]
        record = self.loop.run_encounter(self.npm, "recall", "t-recall")
        self.assertEqual(record["path"], "recall-verify-apply")
        self.assertIsNone(record["recall_search"]["store_census"])
        self.assertEqual(record["promote"]["inserted_ids"], [stored])
        # The promotion moved the original out of the searchable store;
        # the anchor stands in its place.
        self.assertIn(stored, self.transport.promoted_memories[self.scope])
        self.assertNotIn(stored, self.transport.memories[self.scope])
        anchor = record["anchor_memory_id"]
        self.assertIsNotNone(anchor)
        self.assertIn(anchor, self.transport.memories[self.scope])
        # The next encounter finds the class in the bucket again.
        third = self.loop.run_encounter(self.npm, "recall", "t-recall-2")
        self.assertEqual(third["path"], "recall-verify-apply")
        self.assertEqual(third["memory_id_recalled"], anchor)
        self.assertIsNone(third["recall_search"]["store_census"])

    def test_census_runs_only_when_the_bucket_misses(self):
        self.loop.run_encounter(self.npm, "first", "t-first")
        before = len(self.transport.calls)
        self.loop.run_encounter(self.npm, "recall", "t-recall")
        new_tools = [tool for tool, _ in self.transport.calls[before:]]
        self.assertNotIn("memory_get_all", new_tools)

    def test_old_format_fix_in_the_promoted_store_still_applies(self):
        payload = self.npm.as_stored_payload()
        old_text = (
            f"Failure fix: {payload['title']}. "
            f"Signature: {payload['signature']}. "
            f"Fix: {payload['fix']['summary']}"
            + "\n\n"
            + STORE_MARKER
            + json.dumps(payload, sort_keys=True)
        )
        seeded = self._seed_promoted(old_text)
        record = self.loop.run_encounter(self.npm, "recall", "t-old")
        self.assertEqual(record["path"], "recall-verify-apply")
        self.assertEqual(record["memory_id_recalled"], seeded)
        self.assertTrue(record["verify"]["passed"])
        # The anchor is written in the current format, same payload.
        anchor_text = self.transport.memories[self.scope][
            record["anchor_memory_id"]
        ]
        self.assertTrue(anchor_text.startswith("Failure record:"))
        self.assertEqual(parse_memory_text(anchor_text), payload)

    def test_recall_miss_after_census_still_files_the_gap(self):
        record = self.loop.run_encounter(self.npm, "recall", "t-miss")
        self.assertEqual(record["path"], "recall-miss-solve")
        self.assertEqual(record["gaps"][0]["type"], "recall_miss")
        census = record["recall_search"]["store_census"]
        self.assertIsNotNone(census)
        self.assertIsNone(census["source"])
        self.assertEqual(census["scanned"], 0)
