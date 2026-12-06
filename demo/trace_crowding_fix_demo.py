"""The trace-crowding fix demonstration, run live against Meko.

BUILD5 section 3 filed the open edge: a later probe of the cpp-linker
class's own search returned a memory bucket of trace facts only (best
0.4843) -- neither stored fix in the returned rows. BUILD6's census
named the mechanism from the platform's own listings: the regular
(searchable) store held 44 rows, all of them facts the platform
extracts from this loop's encounter conversations, plus one prose
record; every payload fix the loop ever stored (14) stood in the
PROMOTED store, moved there by the loop's own promote step, invisible
to memory_search and to the context_search memory bucket alike.

The fix (loop.py): recall completes a bucket miss with an exact census
of both memory listings, and a successful apply keeps a live
searchable copy of the fix behind its promotion (the anchor). This
script proves it on the class that exposed the problem, through the
loop's own path:

1. BEFORE probe: the loop's exact recall search for the original
   cpp-linker fixture -- neither stored fix in the memory rows.
2. A recall encounter on the original fixture: the census finds the
   old-format fix (ff07c446..., promoted in BUILD4) in the promoted
   store; it verifies, applies, and leaves an anchor.
3. A recall encounter on the session fixture: the census finds the
   new-format fix (c6682238..., promoted in BUILD5); same path.
4. AFTER probe: the same search as step 1 -- the class's fix now
   stands in the returned memory rows, with its score.
5. A second recall encounter on the original fixture: the bucket
   itself hits the anchor, at a search score -- the semantic path
   warm again.

Evidence is filed as JSON under runs/<stamp>-trace-crowding/. The
deterministic solver is used throughout -- no LLM is involved, so the
encounters' token figures are the loop's labeled estimates.
"""

from __future__ import annotations

import json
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
RUNS_DIR = PROJECT_ROOT / "runs"
OLD_FIX = "ff07c446-5cd7-4f74-bcd9-c55975efe791"
NEW_FIX = "c6682238-b0fc-4ade-9712-03990b2ea5b3"
BASELINES = {"old_format_last_search_score": 0.6537,
             "new_format_last_search_score": 0.6582}


def _scoped(transport, tool, arguments, conversation_id):
    arguments = dict(arguments)
    arguments.setdefault("datapack_id", PROJECT_DATAPACK_ID)
    arguments.setdefault("conversation_id", conversation_id)
    return transport.call(tool, arguments)


def probe(transport, fixture, conversation_id):
    """The loop's exact recall search, read raw."""
    payload = _scoped(
        transport,
        "context_search",
        {
            "query": fixture.log_excerpt,
            "prompt": fixture.signature,
            "agent_id": BUILD_AGENT_ID,
            "limit": RECALL_SEARCH_LIMIT,
        },
        conversation_id,
    )
    results = payload.get("results", {})
    memories = results.get("memory") or []
    rows = []
    for row in memories:
        parsed = parse_memory_text(str(row.get("memory", "")))
        rows.append(
            {
                "id": row.get("id"),
                "score": row.get("score"),
                "fixture_id": parsed.get("fixture_id") if parsed else None,
                "text_head": str(row.get("memory", ""))[:90],
            }
        )
    return {
        "match_quality": payload.get("match_quality"),
        "memory_rows": rows,
        "old_fix_present": OLD_FIX in [r["id"] for r in rows],
        "new_fix_present": NEW_FIX in [r["id"] for r in rows],
        "payload_rows": [r for r in rows if r["fixture_id"]],
    }


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"{stamp}-trace-crowding"
    out_dir.mkdir(parents=True, exist_ok=True)
    transport = _transport("dev")
    original = load_fixture(
        PROJECT_ROOT / "demo" / "cpp-linker-undefined-reference.json"
    )
    session = load_fixture(
        PROJECT_ROOT / "demo" / "cpp-linker-undefined-reference-session.json"
    )
    evidence = {"stamp": stamp, "baselines": BASELINES, "steps": {}}

    conv = transport.call(
        "conversation_create",
        {
            "agent_id": BUILD_AGENT_ID,
            "title": f"nstw trace-crowding proof {stamp}",
            "datapack_id": PROJECT_DATAPACK_ID,
        },
    )
    probe_conversation = conv["id"]
    evidence["probe_conversation_id"] = probe_conversation

    before = probe(transport, original, probe_conversation)
    evidence["steps"]["probe_before"] = before
    print(
        f"before probe: {len(before['memory_rows'])} memory rows, "
        f"old fix present {before['old_fix_present']}, "
        f"new fix present {before['new_fix_present']}, "
        f"payload rows {len(before['payload_rows'])}"
    )
    if before["old_fix_present"] or before["new_fix_present"]:
        raise SystemExit("a stored fix is already in the bucket; "
                         "the before state does not hold")

    loop = Loop(transport, DeterministicSolver([original, session]))
    time.sleep(2)
    recall_original = loop.run_encounter(
        original, "recall", f"{original.id}-recall-{stamp}"
    )
    evidence["steps"]["recall_original"] = recall_original
    print(
        f"recall original: path {recall_original['path']}, recalled "
        f"{recall_original['memory_id_recalled']}, census "
        f"{(recall_original['recall_search'] or {}).get('store_census')}, "
        f"anchor {recall_original['anchor_memory_id']}"
    )
    time.sleep(2)
    recall_session = loop.run_encounter(
        session, "recall", f"{session.id}-recall-{stamp}"
    )
    evidence["steps"]["recall_session"] = recall_session
    print(
        f"recall session: path {recall_session['path']}, recalled "
        f"{recall_session['memory_id_recalled']}, census "
        f"{(recall_session['recall_search'] or {}).get('store_census')}, "
        f"anchor {recall_session['anchor_memory_id']}"
    )

    time.sleep(3)
    after = probe(transport, original, probe_conversation)
    evidence["steps"]["probe_after"] = after
    print(
        f"after probe: {len(after['memory_rows'])} memory rows, "
        f"payload rows: "
        + ", ".join(
            f"{r['fixture_id']}@{r['score']}" for r in after["payload_rows"]
        )
    )

    time.sleep(2)
    recall_again = loop.run_encounter(
        original, "recall", f"{original.id}-recall-again-{stamp}"
    )
    evidence["steps"]["recall_original_again"] = recall_again
    print(
        f"recall original again: path {recall_again['path']}, recalled "
        f"{recall_again['memory_id_recalled']} at score "
        f"{recall_again['recall_score']}, census "
        f"{(recall_again['recall_search'] or {}).get('store_census')}"
    )

    (out_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"evidence filed under {out_dir}")
    return evidence


if __name__ == "__main__":
    main()
