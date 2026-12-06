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
   in one step instead of a second full solve.
4. **Verify.** The recalled fix is never applied blind. Each stored
   precondition is checked against the current state, as data. All hold →
   apply. Any miss → fall back to the solver and file the stale entry as a
   gap in the run record. Verified recall, not bare recall, is the point.
5. **Measure.** Every run is timed, its token cost is recorded, and an A/B
   harness compares a baseline re-solve against the recall path over a frozen
   fixture set.

After a verified recall, the fix is promoted inside the datapack from the
solving agent's memory into shared knowledge, so a second agent's one-step
recall is a promotion story.

## Layout

- `fixtures/` — three frozen failure fixtures, as data. Each carries its
  signature, its preconditions as checked quantities, and its verified fix.
- `src/never_solve_twice/` — the loop. Standard library only.
  - `fixtures.py` — fixture loading and validation.
  - `solver.py` — the solver interface and a deterministic solver over the
    fixture set (signature matching plus precondition derivation). An LLM
    solver can implement the same interface later; nothing in the loop
    depends on which solver is behind it.
  - `verify.py` — precondition verification of a recalled fix.
  - `tokens.py` — the deterministic local token estimator (see below).
  - `meko/` — the Meko layer: two transports behind one interface.
  - `loop.py` — one encounter end to end.
  - `harness.py` — the A/B runner that files per-run records.
- `tests/` — unit tests for fixture parsing, the solver, and the verify step,
  plus the loop against an in-memory fake transport.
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

- **Development transport** (`meko/dev.py`) shells out to a local MCP client
  that holds the credential in a vault, so development runs never place a key
  in the project, its config, or its logs. It is the transport the filed build
  runs used.

Routing discipline, hard-coded and applied on every call: the project
datapack id is passed explicitly wherever an operation accepts one (omitting
it routes silently to the account's default datapack), one conversation is
created per run and threaded through every call, and each step is logged into
that conversation.

## Run it

```sh
# unit tests
PYTHONPATH=src python3 -m unittest discover -s tests

# A/B harness over the frozen fixtures (writes records under runs/)
PYTHONPATH=src python3 -m never_solve_twice.harness
```

## A note on the numbers

Wall-clock times in the run records are measured. Token counts at this stage
come from a deterministic local estimator over each run's actual prompt and
response texts, and are labeled `"estimated"` in every record. They are a
stand-in for provider usage counts, which replace them when an LLM solver is
wired behind the solver interface. The deterministic solver's own record
states plainly what it is: a closed-world derivation over the fixture set,
not an expensive search.
