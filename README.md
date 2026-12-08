# Never Solve It Twice

A ContextCon "Remember Everything" entry (HackerEarth, hosted by YugabyteDB).

**The problem.** A coding agent hits a build or test failure and solves it the
expensive way: iterations, dead ends, tokens. The next time the same failure
signature appears — a later session, a second agent — it pays the full price
again.

**The loop.** Solve → store → recall → verify → measure.

1. **Solve.** A solver meets the failure and derives a fix.
2. **Store.** The fix is filed to Meko memory with the failure signature and
   the preconditions the fix depends on (packages, versions, env, files).
3. **Recall.** When the signature appears again, memory returns the stored fix
   in one step instead of a second full solve. Recall runs through Meko's
   `context_search` -- the one search surface the platform's self-learning
   log records -- so a recall miss files itself as a shortfall there, and
   every stored fix can be replay-checked with `selflearning_verify`. A
   search miss is not the end of recall: the loop completes it with an
   exact census of both memory listings (see the promotion note below),
   so a stored fix is found wherever in the datapack it stands.
4. **Verify.** The recalled fix is never applied blind. Each stored
   precondition is checked against the current state, as data. All hold →
   apply. Any miss → fall back to the solver and file the stale entry as a
   gap in the run record. Verified recall, not bare recall, is the point.
5. **Measure.** Every run is timed, its token cost is recorded, and an A/B
   harness compares a baseline re-solve against the recall path over a frozen
   fixture set.

After a verified recall, the fix is promoted inside the datapack from the
solving agent's memory into shared knowledge, so a second agent's one-step
recall is a promotion story. Promotion on this platform is a move: the
promoted memory leaves the store the searches read, so the loop keeps a
live searchable copy of the fix behind every promotion (an anchor), and
the recall census above reads the promoted store directly. A solved
failure stays solved -- promotion cannot strand its own fix.

## Results so far

Counted from the run records under `runs/`, as of December 7, 2026:

- **Measured** (LLM solver; counts are the provider's own usage
  metadata): one full A/B run is on record. A baseline re-solve of the
  three frozen classes cost 6,739 measured tokens (invoice 3,596;
  stripe-key 2,156; npm 987), and each class's recorded recall cost 0
  solver tokens. Cumulative measured tokens saved since the project's
  first run: **6,739**, across 3 recall encounters. No later run used
  the LLM solver, so the total has not moved since it was filed.
- **Estimated** (deterministic solver; counts from the local
  estimator): 35 recall encounters are on record. Counted the same
  way, this axis nets negative (-13,038): the estimator prices the
  loop's own conversation texts, and the recall path converses more
  than the closed-world solve. No model burns tokens on this path, so
  no savings figure is quoted from it; it is kept so the offline
  records stay internally consistent. Measured and estimated counts
  are never added together.

## Layout

- `fixtures/` — three frozen failure fixtures, as data. Each carries its
  signature, its preconditions as checked quantities, and its verified fix.
- `src/never_solve_twice/` — the loop. Standard library only.
  - `fixtures.py` — fixture loading and validation.
  - `solver.py` — the solver interface and two solvers behind it. The
    deterministic solver works the fixture set (signature matching plus
    precondition derivation) and is the offline fallback. The Ollama
    solver is an LLM solver: a local model proposes the fix as structured
    data -- its own signature terms, preconditions, and fix -- which is
    validated as data and machine-checked before use. Nothing in the loop
    depends on which solver is behind the interface.
  - `verify.py` — precondition verification of a recalled fix.
  - `tokens.py` — the deterministic local token estimator (see below).
  - `meko/` — the Meko layer: two transports behind one interface.
  - `loop.py` — one encounter end to end.
  - `harness.py` — the A/B runner that files per-run records.
- `tests/` — unit tests for fixture parsing, the solver, and the verify step,
  plus the loop against an in-memory fake transport.
- `demo/` — the self-learning routing demonstration: a fourth failure
  fixture (kept out of the frozen set) and the script that runs the loop
  live so a recall miss lands in Meko's self-learning log, its fix is
  stored, and the platform's replay verdict is read back. Also the
  stored-fix format demonstration and the trace-crowding proof, which
  runs the cpp-linker class's recall before and after the BUILD6 fix.
- `runs/` — per-run records written by the harness (not source; git-ignored).

## Meko transports

The loop talks to Meko's hosted MCP server through one interface with two
transports:

- **Direct HTTP transport** (`meko/direct.py`) speaks MCP to
  `https://mcp.mekodata.ai/mcp` and reads the API key from the
  `MEKO_API_KEY` environment variable. This is the transport to use with your
  own Meko account:

  ```sh
  export MEKO_API_KEY=<your Meko API key>
  export NSTW_TRANSPORT=direct
  ```

  One more step with your own account: the loop pins every call to
  one datapack. Set `NSTW_DATAPACK_ID` to the id of a datapack your
  account owns:

  ```sh
  export NSTW_DATAPACK_ID=<your datapack id>
  ```

  Without it, the loop scopes its calls to this entry's project
  datapack, and calls from any other account fail there.

- **Development transport** (`meko/dev.py`) shells out to a local MCP client
  that holds the credential in a vault, so development runs never place a key
  in the project, its config, or its logs. It is the transport the filed build
  runs used. The client path defaults to the local vault-backed client and
  can be overridden with `NSTW_DEV_CLIENT`.

Routing discipline, hard-coded and applied on every call: the project
datapack id is passed explicitly wherever an operation accepts one (omitting
it routes silently to the account's default datapack), one conversation is
created per run and threaded through every call, and each step is logged into
that conversation.

## Run it

You need a current Python 3 -- developed and verified on 3.12.3;
the project is standard library only, but no older interpreter was
available to verify a lower floor. The unit tests run anywhere,
as-is. The harness talks to Meko, so it needs the transport set
first: without `NSTW_TRANSPORT` it defaults to the development
transport, which shells out to a client that exists only on the
author's machine.

```sh
# unit tests
PYTHONPATH=src python3 -m unittest discover -s tests

# Set up for the harness: your own Meko account, the direct transport
export MEKO_API_KEY=<your Meko API key>
export NSTW_TRANSPORT=direct
export NSTW_DATAPACK_ID=<your datapack id>

# A/B harness over the frozen fixtures (writes records under runs/)
PYTHONPATH=src python3 -m never_solve_twice.harness

# Solver selection: the LLM solver (a local Ollama seat) ...
NSTW_SOLVER=ollama PYTHONPATH=src python3 -m never_solve_twice.harness
# ... or the deterministic offline fallback (the default solver)
NSTW_SOLVER=deterministic PYTHONPATH=src python3 -m never_solve_twice.harness
```

The Ollama variant needs a seat running before you start: Ollama
serving on `http://127.0.0.1:11434` with the `qwen3:4b` model
pulled. Override either with `NSTW_OLLAMA_ENDPOINT` and
`NSTW_OLLAMA_MODEL`. With no seat up, the run still completes --
every LLM solve fails into its run record as unsolved, which is
easy to mistake for a working run.

## A note on the numbers

Wall-clock times in the run records are measured. Token counts depend on the
solver, and every record labels which kind it carries. With the LLM solver
wired behind the solver interface, the counts are the provider's own usage
metadata (Ollama's `prompt_eval_count` / `eval_count`), accumulated across
every attempt the solve took, and are labeled `"measured"`. With the
deterministic solver, the counts come from a deterministic local estimator
over the run's actual prompt and response texts and are labeled
`"estimated"`. The deterministic solver's own record states plainly what it
is: a closed-world derivation over the fixture set, not an expensive search.
