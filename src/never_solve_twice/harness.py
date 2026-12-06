"""The A/B harness: every fixture, three encounters, records filed.

Per fixture, in order:

- "first"    -- memory holds nothing for this signature yet: solve, store.
- "baseline" -- recall disabled: the same failure solved again at full
                price. The control.
- "recall"   -- the failure returns: recall, verify, apply, promote.

Each encounter files one JSON record under runs/<stamp>/, and the harness
files a summary with the deltas (baseline against recall; wall-clock
measured, tokens estimated and labeled). Transport selection is by
environment: NSTW_TRANSPORT=dev (default; the local vault-backed client)
or direct (MEKO_API_KEY).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .fixtures import load_fixture_set
from .loop import Loop
from .meko import DevClientTransport, DirectHttpTransport
from .solver import DeterministicSolver

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = PROJECT_ROOT / "fixtures"
RUNS_DIR = PROJECT_ROOT / "runs"
MODES = ("first", "baseline", "recall")


def _transport(name: str):
    if name == "dev":
        return DevClientTransport()
    if name == "direct":
        return DirectHttpTransport()
    raise ValueError(f"unknown transport {name!r}; expected 'dev' or 'direct'")


def _run_view(record: dict) -> dict:
    tokens = record.get("tokens") or {}
    return {
        "path": record["path"],
        "wall_clock_seconds": record["wall_clock_seconds"],
        "tokens_estimated": {
            "input": tokens.get("input_tokens"),
            "output": tokens.get("output_tokens"),
            "total": (tokens.get("input_tokens") or 0) + (tokens.get("output_tokens") or 0),
        },
        "errors": record["errors"],
        "gaps": record["gaps"],
    }


def run_harness(transport_name: str = None, out_dir: Path = None) -> dict:
    transport_name = transport_name or os.environ.get("NSTW_TRANSPORT", "dev")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_dir or (RUNS_DIR / stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = load_fixture_set(FIXTURE_DIR)
    solver = DeterministicSolver(fixtures)
    loop = Loop(_transport(transport_name), solver)
    summary = {
        "harness_run": stamp,
        "transport": transport_name,
        "solver": solver.description,
        "token_label": "estimated",
        "fixtures": {},
    }
    for fixture in fixtures:
        views = {}
        for mode in MODES:
            run_id = f"{fixture.id}-{mode}-{stamp}"
            record = loop.run_encounter(fixture, mode, run_id)
            file_path = out_dir / f"{fixture.id}__{mode}.json"
            file_path.write_text(
                json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
            )
            views[mode] = _run_view(record)
        baseline = views["baseline"]
        recall = views["recall"]
        summary["fixtures"][fixture.id] = {
            **views,
            "delta": {
                "wall_clock_seconds_baseline_minus_recall": round(
                    baseline["wall_clock_seconds"] - recall["wall_clock_seconds"], 3
                ),
                "tokens_estimated_baseline_minus_recall": baseline["tokens_estimated"][
                    "total"
                ]
                - recall["tokens_estimated"]["total"],
            },
        }
        print(
            f"{fixture.id}: first={views['first']['path']} "
            f"baseline={baseline['path']} recall={recall['path']}"
        )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"records filed under {out_dir}")
    return summary


def main():
    run_harness()


if __name__ == "__main__":
    main()
