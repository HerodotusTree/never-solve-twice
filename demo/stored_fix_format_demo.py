"""The stored-fix format demonstration, run live against Meko.

BUILD4 section 4 filed the open edge: the loop's stored fixes -- one
human line plus the NSTW-PAYLOAD JSON -- replay lower than prose
written for retrieval. BUILD3's hand-written prose fix replayed at
0.7781 (band high, shortfall verified); the loop's own stored fix for
the cpp-linker shortfall (log abf55c04-a158-4671-82e0-01652ccb7125)
replayed at 0.6537 (band mid) and that shortfall stands open.

BUILD5 changes what the loop stores: the human-facing text is now a
prose failure record (signature with its exact error strings, the fix
in sentences, the checks before applying), the payload preserved
behind its marker. This script proves the change on the open shortfall
through the loop's own path:

1. A second instance of the same failure class (undefined reference to
   OpenSSL SSL_CTX_* symbols, a different translation unit and symbol
   set, the same root cause and fix shape) is presented. Absence is
   proven first on the unlogged surface. The original instance's fix
   cannot be re-stored by the loop -- a fresh encounter of it recalls
   and applies the existing fix, which is the loop working as designed
   -- so the class's new-format fix is stored from this instance.
2. The loop meets the instance in "first" mode: recall misses (no
   stored fix carries this fixture id), the solver solves, and the fix
   is stored in the NEW format. The stored text is read back verbatim.
3. The instance returns in "recall" mode: the new-format memory is
   recalled, parsed, verified precondition by precondition, applied.
4. The ORIGINAL shortfall's logged search is replayed with
   selflearning_verify. The replay searches the pack as it now stands;
   its band and best score, against the old format's 0.6537 / mid, are
   the platform's own verdict on the new format, and the shortfall's
   state (open or verified) is read back from selflearning_shortfalls.

Evidence is filed as JSON under runs/<stamp>-stored-fix-format/. The
deterministic solver is used and suffices -- no LLM is involved, so
the encounters' token figures are the loop's labeled estimates.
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
    RECALL_SEARCH_LIMIT,
    Loop,
    parse_memory_text,
)
from never_solve_twice.solver import DeterministicSolver

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_FIXTURE = (
    Path(__file__).resolve().parent
    / "cpp-linker-undefined-reference-session.json"
)
RUNS_DIR = PROJECT_ROOT / "runs"
ORIGINAL_SHORTFALL_LOG_ID = "abf55c04-a158-4671-82e0-01652ccb7125"
OLD_FORMAT_BEST = 0.6537
OLD_FORMAT_BAND = "mid"


def _scoped(transport, tool, arguments, conversation_id):
    arguments = dict(arguments)
    arguments.setdefault("datapack_id", PROJECT_DATAPACK_ID)
    arguments.setdefault("conversation_id", conversation_id)
    return transport.call(tool, arguments)


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"{stamp}-stored-fix-format"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture(DEMO_FIXTURE)
    transport = _transport(os.environ.get("NSTW_TRANSPORT", "dev"))
    evidence = {
        "stamp": stamp,
        "fixture_id": fixture.id,
        "original_shortfall_log_id": ORIGINAL_SHORTFALL_LOG_ID,
        "old_format": {"best_score": OLD_FORMAT_BEST, "band": OLD_FORMAT_BAND},
        "steps": {},
    }

    created = transport.call(
        "conversation_create",
        {
            "agent_id": BUILD_AGENT_ID,
            "title": f"nstw stored-fix format demo {stamp}",
            "datapack_id": PROJECT_DATAPACK_ID,
        },
    )
    conversation_id = created["id"]
    evidence["demo_conversation_id"] = conversation_id

    # Step 1 -- absence for this instance, proven on the unlogged surface.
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
        "stored_fix_hits_for_this_fixture": len(payload_hits),
    }
    print(
        f"pre-check: {len(precheck_rows)} candidates, "
        f"{len(payload_hits)} stored fixes for {fixture.id} (absence)"
    )
    if payload_hits:
        raise SystemExit("this instance already has a stored fix in the pack")

    loop = Loop(transport, DeterministicSolver([fixture]))

    # Step 2 -- first encounter: the loop stores the fix in the new format.
    first = loop.run_encounter(fixture, "first", f"{fixture.id}-first-{stamp}")
    evidence["steps"]["first_encounter"] = first
    print(
        f"first encounter: path {first['path']}, "
        f"stored {first['memory_id_stored']}"
    )
    if first["path"] != "solve-store":
        raise SystemExit(f"first encounter did not solve-store: {first['path']}")

    # Read the stored text back verbatim, through the recall surface.
    time.sleep(3)
    readback = _scoped(
        transport,
        "context_search",
        {
            "query": fixture.log_excerpt,
            "prompt": fixture.signature,
            "limit": RECALL_SEARCH_LIMIT,
        },
        conversation_id,
    )
    memories = (readback.get("results") or {}).get("memory") or []
    stored_row = next(
        (row for row in memories if row.get("id") == first["memory_id_stored"]),
        None,
    )
    evidence["steps"]["stored_text_readback"] = {
        "found": stored_row is not None,
        "score": (stored_row or {}).get("score"),
        "text": (stored_row or {}).get("memory"),
    }
    print(
        f"stored text read back: found {stored_row is not None}, "
        f"score {(stored_row or {}).get('score')}"
    )

    # Step 3 -- the instance returns: recall, verify, apply, promote.
    time.sleep(3)
    recall = loop.run_encounter(
        fixture, "recall", f"{fixture.id}-recall-{stamp}"
    )
    evidence["steps"]["recall_encounter"] = recall
    print(
        f"recall encounter: path {recall['path']}, "
        f"score {recall['recall_score']}, verify passed "
        f"{(recall['verify'] or {}).get('passed')}"
    )

    # Step 4 -- replay the ORIGINAL shortfall's logged search.
    time.sleep(3)
    verify = _scoped(
        transport,
        "selflearning_verify",
        {"log_id": ORIGINAL_SHORTFALL_LOG_ID},
        conversation_id,
    )
    evidence["steps"]["verify_replay_original_shortfall"] = verify
    print(f"verify replay of the original shortfall: {json.dumps(verify, sort_keys=True)[:500]}")

    shortfalls = _scoped(
        transport,
        "selflearning_shortfalls",
        {"todo_id": "add_context"},
        conversation_id,
    )
    evidence["steps"]["shortfalls_after"] = shortfalls
    status = _scoped(transport, "selflearning_status", {}, conversation_id)
    evidence["steps"]["status_after"] = status

    (out_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"evidence filed under {out_dir}")
    return evidence


if __name__ == "__main__":
    main()
