"""The self-learning routing demonstration, run live against Meko.

BUILD3 exercised Meko's self-learning surface by hand and filed the
recommendation: route the loop's recall through context_search, the one
search surface the platform's self-learning log records. This script is
that recommendation running as the loop's own behavior, end to end:

1. A failure class genuinely absent from the project pack is presented.
   Absence is proven first with a memory_search pre-check -- the
   unlogged surface, so the pre-check itself files nothing.
2. The loop meets the failure in "first" mode. The recall inside the
   encounter is a context_search; it misses; and because the routing is
   the loop's own, the platform logs the miss as a shortfall with no
   hand work anywhere in the step.
3. The solver solves and the loop stores the fix, exactly as it always
   does.
4. The logged shortfall is read back from selflearning_query_log and
   selflearning_verify replays it: the band before/after is the
   platform's own verdict on the stored fix.
5. The loop meets the failure again in "recall" mode and takes the
   recall-verify-apply path through the same routing.

Evidence is filed as JSON under runs/<stamp>-selflearning-demo/. The
transport follows the harness's environment conventions. The
deterministic solver is used and suffices -- no LLM is involved, so the
encounters' token figures are the loop's labeled estimates, as always.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from never_solve_twice.fixtures import load_fixture
from never_solve_twice.harness import _transport
from never_solve_twice.loop import (
    BUILD_AGENT_ID,
    PROJECT_DATAPACK_ID,
    Loop,
    parse_memory_text,
)
from never_solve_twice.solver import DeterministicSolver

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_FIXTURE = Path(__file__).resolve().parent / "cpp-linker-undefined-reference.json"
RUNS_DIR = PROJECT_ROOT / "runs"


def _scoped(transport, tool, arguments, conversation_id):
    arguments = dict(arguments)
    arguments.setdefault("datapack_id", PROJECT_DATAPACK_ID)
    arguments.setdefault("conversation_id", conversation_id)
    return transport.call(tool, arguments)


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"{stamp}-selflearning-demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture(DEMO_FIXTURE)
    transport = _transport(os.environ.get("NSTW_TRANSPORT", "dev"))
    evidence = {"stamp": stamp, "fixture_id": fixture.id, "steps": {}}

    # A conversation to nest the read-back calls in.
    created = transport.call(
        "conversation_create",
        {
            "agent_id": BUILD_AGENT_ID,
            "title": f"nstw self-learning routing demo {stamp}",
            "datapack_id": PROJECT_DATAPACK_ID,
        },
    )
    conversation_id = created["id"]
    evidence["demo_conversation_id"] = conversation_id

    # Step 1 -- absence, proven on the unlogged surface.
    precheck = transport.call(
        "memory_search",
        {
            "query": fixture.log_excerpt,
            "conversation_id": conversation_id,
            "agent_id": BUILD_AGENT_ID,
            "datapack_id": PROJECT_DATAPACK_ID,
        },
    )
    precheck_rows = precheck.get("results", [])
    payload_hits = [
        row
        for row in precheck_rows
        if (parse_memory_text(str(row.get("memory", ""))) or {}).get(
            "fixture_id"
        )
        == fixture.id
    ]
    evidence["steps"]["precheck_absence"] = {
        "surface": "memory_search (never enters the self-learning log)",
        "candidates_seen": len(precheck_rows),
        "best_score": max((row.get("score") or 0) for row in precheck_rows)
        if precheck_rows
        else None,
        "stored_fix_hits_for_this_fixture": len(payload_hits),
    }
    print(
        f"pre-check: {len(precheck_rows)} candidates, "
        f"{len(payload_hits)} stored fixes for {fixture.id} (absence)"
    )
    if payload_hits:
        raise SystemExit("the demo failure class is not absent from the pack")

    loop = Loop(transport, DeterministicSolver([fixture]))

    # Steps 2-3 -- the loop meets the failure; its own recall misses and
    # is logged by the platform; the solver solves; the fix is stored.
    first = loop.run_encounter(fixture, "first", f"{fixture.id}-first-{stamp}")
    evidence["steps"]["first_encounter"] = first
    print(
        f"first encounter: path {first['path']}, "
        f"recall_search {first['recall_search']}, "
        f"stored {first['memory_id_stored']}"
    )
    if first["path"] != "solve-store":
        raise SystemExit(f"first encounter did not solve-store: {first['path']}")

    # Step 4 -- the miss, read back from the platform's own log, replayed.
    # The log stores long query text truncated with an ellipsis, so the
    # row is matched on the prompt field (the failure signature, stored
    # whole) plus the agent. The read is polled briefly: the log is a
    # read-back surface, not part of the encounter's own transaction.
    logged = None
    for _attempt in range(6):
        log = _scoped(
            transport,
            "selflearning_query_log",
            {"band": "all", "last": "7d"},
            conversation_id,
        )
        ours = [
            row
            for row in log.get("rows", [])
            if row.get("prompt") == fixture.signature
            and row.get("agent_id") == BUILD_AGENT_ID
        ]
        if ours:
            logged = ours[0]
            break
        time.sleep(10)
    if logged is None:
        raise SystemExit("the loop's recall miss is not in the query log")
    evidence["steps"]["logged_miss"] = logged
    print(
        f"logged miss: id {logged['id']}, band {logged.get('band')}, "
        f"best_score {logged.get('best_score')}, "
        f"reason {logged.get('reason')}, category {logged.get('category')}, "
        f"todos {logged.get('todos')}"
    )

    verify = _scoped(
        transport,
        "selflearning_verify",
        {"log_id": logged["id"]},
        conversation_id,
    )
    evidence["steps"]["verify_replay"] = verify
    print(f"verify replay: {json.dumps(verify, sort_keys=True)[:400]}")

    shortfalls = _scoped(
        transport,
        "selflearning_shortfalls",
        {"todo_id": "add_context"},
        conversation_id,
    )
    evidence["steps"]["shortfalls_after"] = shortfalls
    status = _scoped(transport, "selflearning_status", {}, conversation_id)
    evidence["steps"]["status_after"] = status

    # Step 5 -- the failure returns; recall through the same routing.
    recall = loop.run_encounter(fixture, "recall", f"{fixture.id}-recall-{stamp}")
    evidence["steps"]["recall_encounter"] = recall
    print(
        f"recall encounter: path {recall['path']}, "
        f"score {recall['recall_score']}, verify passed "
        f"{(recall['verify'] or {}).get('passed')}"
    )

    (out_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"evidence filed under {out_dir}")
    return evidence


if __name__ == "__main__":
    main()
