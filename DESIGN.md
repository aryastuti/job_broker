# Shared GPU Job Broker — Design

Written before coding, then updated to match what was built. Where the implementation changed a
decision, the change and the reason are marked **(changed)**.

Stack: Python 3.10+, FastAPI, SQLite, pytest. No external services.

## 1. Scope

**Built:** submit / get / cancel / complete, scheduler, fake provider, idle reaper, cost report,
restart safety, trace replay + policy comparison, retrieval endpoint + P@3 / P@5.

**Cut (see README):** interruptible nodes, preemption, aging, authentication, UI, multi-process
locking.

## 2. Decisions at a glance

| Topic | Decision | Why |
|---|---|---|
| Tenant isolation | A node belongs to one team; only that team's jobs run on it | Security rule is absolute; it costs utilisation, accepted on purpose |
| Fairness | Round-robin across teams; inside a team: priority, then oldest first | Vision is 53% of jobs; plain FIFO lets it crowd out the small teams |
| High priority | Ordering only, never preempts a running job | Predictable; nothing already running is ever killed |
| Placement | Best fit: the team's READY node with the fewest free GPUs that still fits | Packs tightly, keeps big gaps open |
| Node sizing | **(changed)** Queue-aware: size for the job plus the team's other waiting demand, max 8 GPUs | First replay showed 1-GPU nodes hit the 10-node cap; vision waited ~2 h |
| Launch failure | Job stays QUEUED; **global** exponential backoff 1, 2, 4, 8 min (cap 8) | Provider failures come in bursts and are provider-wide, not per team |
| Idle cost | Charged to the node's owner team | Finance asked who is accountable; isolation makes the owner unambiguous |
| Interruptible nodes | Not implemented | Optional in the spec; behaviour documented in README |
| Persistence | SQLite, one transaction per public operation | Durable, zero setup, easy to test |
| Time | Simulated clock jumping from event to event, stored in the DB | Runs in under a second; resumes after restart |

## 3. Job lifecycle

```
QUEUED ──► RUNNING ──► SUCCEEDED
  │           ├──────► FAILED
  └──► CANCELLED ◄────┘
```

- Legal moves: QUEUED→RUNNING, QUEUED→CANCELLED, RUNNING→SUCCEEDED/FAILED/CANCELLED. Terminal
  states never change. `jobs.transition()` is the only code that writes a job's state and it
  checks the table, with an `UPDATE … WHERE state = <old state>` so a concurrent change cannot slip in.
- Cancelling a RUNNING job frees its GPUs at once and re-runs the scheduler.
- gpus must be 1, 2, 4 or 8: otherwise HTTP 422. In the trace replay such rows are reported as invalid.
- **Idempotency:** `UNIQUE(team, idempotency_key)` in SQLite. Repeating a (team, key) returns the
  original job (HTTP 200 instead of 201). The database constraint is the guarantee, not
  application code. A job without a key is always new (SQL treats NULLs as distinct).

## 4. Scheduling

Runs after every state change. Teams are visited in rotation, starting after the team served
last (stored in `sim_state.rr_last`). A team's turn ends after one placement or one launch, then the next team goes.

For a team's jobs, best first (priority, then submit time, then id):

1. **Place:** a READY node of the same team with enough free GPUs; take the one with the fewest free GPUs that fits.
2. **Wait:** else if a STARTING node of the same team has unclaimed room, claim it (nothing is launched). Claims are recomputed on every pass, so they need no storage.
3. **Launch:** else, if fewer than 10 nodes are alive and the backoff has expired, launch a node.
   **(changed)** size = `min(8, max(job.gpus, team's remaining demand − spare GPUs the team already has))`
   rounded up to the smallest node type that holds it. With `launch_sizing="smallest"` it is just the job's size.
4. If the provider raises `CapacityUnavailable`: record the attempt, double the backoff, keep the job QUEUED. Existing nodes keep serving their jobs.

A job that cannot be placed does not block the team's other jobs (no head-of-line blocking).
A successful launch resets the backoff.

`policy="fifo"` is the comparison baseline: one global queue ordered by priority then age,
without the per-team turns. Tenant isolation is identical in both.

Known weaknesses (accepted, listed in README): a team holding many nodes can keep them while
others wait for the reaper; there is no aging, so a low-priority job can wait behind a stream of
high-priority ones from its own team; the scheduler ignores `estimated_minutes`.

## 5. Node lifecycle and reaper

```
STARTING ──► READY ──► TERMINATED
    └──► FAILED  (never became ready; provider reports it after 15 minutes)
```

- Billing starts at launch. Ready after 4–8 minutes (seeded random). About 3% never become
  ready: the provider reports failure at 15 minutes and the node is billed until then. **(changed)**
  No job is ever assigned to a STARTING node, so nothing needs to be moved when one fails: the
  jobs are still QUEUED and the next scheduling pass launches a replacement.
- **Reaper:** a READY node with no running job for **more than** `idle_timeout_minutes` (default 10) is terminated.
  It never touches STARTING nodes or nodes that have running jobs. The idle clock starts when the node becomes ready or
  when its last job ends, and resets when a job is placed.
- The provider interface is `launch_node / terminate_node / get_node / event_time`. The scheduler never touches
  provider internals. The fake provider draws from `Random(f"{seed}:{attempt}")` with the attempt counter
  stored in SQLite, so runs are repeatable and a restart continues the same sequence. Capacity bursts are modelled as a time window:
  once a burst starts, every launch fails until it ends.

## 6. Simulated clock

Event-driven. `advance_to(t)` repeatedly jumps to the next event (job end, node ready/failed, idle timeout, backoff expiry)
and handles it, in this order: finish jobs, update nodes, schedule, reap, schedule again if anything was reaped.
Finishing before scheduling lets freed GPUs be reused; scheduling before reaping lets a node that is about to be
reaped take new work first. `now` is stored in the database. Time moves only through `POST /clock/advance` or the replay.

## 7. Cost report

- Node bill = per-second from launch, minimum 10 minutes. **(changed)** The minimum is modelled as billed time that extends
  past termination: `billed_end = max(ended_at or now, launched_at + 600 s)`. A window counts the seconds of
  `[launched_at, billed_end)` that fall inside it, so windows add up exactly.
- Everything on a node is charged to its owner team.
- Per team and window:
  - `gpu_hours` = GPUs requested × hours the job ran (clipped to the window).
  - `job_cost` = `gpu_hours` × node price ÷ node GPUs.
  - `idle_cost` = `node_cost − job_cost`: unused GPUs, idle waiting, boot time, failed launches, the minimum-billing top-up.
  - `idle_share` = `idle_cost ÷ node_cost`.

## 8. Restart safety

Tables: `jobs`, `nodes`, `launch_attempts`, `provider_nodes`, `sim_state` (clock, provider counters, backoff,
round-robin pointer). Every public operation is one transaction. On start the service reads these and continues from the
stored clock. Running jobs keep their planned end time and nodes stay alive and billing. Tested by running a scenario straight through and
again with a close-and-reopen in the middle; the final state must be identical.
Settings (idle timeout, seed, …) come from the process, not the database.

## 9. HTTP API

| Method | Path | Purpose |
|---|---|---|
| POST | /jobs | Submit (team, gpus, estimated_minutes, priority, idempotency_key) |
| GET | /jobs/{id} | Job status |
| POST | /jobs/{id}/cancel | Cancel queued or running (409 if finished) |
| POST | /jobs/{id}/complete | Client reports a running job ended |
| GET | /queue | Queued jobs per team, in start order |
| GET | /nodes | Live nodes and their jobs (`?include_ended=true` for all) |
| GET | /costs?from=&to= | Cost report per team |
| GET / POST | /clock, /clock/advance | Read / move simulated time |
| POST | /retrieval/search | Similar failures + resolutions |

## 10. Retrieval (RAG track)

Retrieval only, no LLM, no downloads.

1. **Ingest** `01b_failure_logs.jsonl`.
2. **Preprocess** (same code for documents and queries): redact secrets → drop INFO/DEBUG/WARN chatter lines (each log has one signal line among many noise lines)
   → remove timestamps and long numbers → split glued identifiers (`ImagePullBackOff`).
3. **Three signals**, each 0..1, combined 0.5 / 0.3 / 0.2:
   BM25 over words (normalised by the best possible score; unknown words count against the query),
   TF-IDF cosine over character 3–5-grams, and concept overlap from a small hand-written thesaurus
   (`exit code 137` ≈ out of memory, `disk is full` ≈ no space left, …).
   Concepts come from the log only, because resolutions are advice text.
4. **Abstain** if even the best match scores below 0.20.
5. **Return** id, score, team, resolution, redacted excerpt and per-signal scores. An empty resolution comes back as
   `null` plus an explicit message.
6. Expected ids are used by `rag/evaluate.py` only; a test checks that the retriever source never mentions them.

## 11. Trace replay

- All timestamps → timezone-aware UTC; naive ones are treated as UTC (the spec says "UTC unless stated").
- The 13 duplicate rows stay as separate jobs (no key to prove they are retries).
- Rows with 3 or 16 GPUs are invalid: not queued, listed in the output.
- Failed and cancelled rows run for `actual_minutes`; the scheduler sees only the estimate (and in fact ignores it).
- Output: wait p50/p90/p99 per team, cost per team, node statistics.
- Comparison: round-robin vs FIFO (and node sizing: queue-aware vs smallest), same trace, same provider seed,
  then 8 seeds to check the difference is not one lucky draw.

## 12. Build order (one commit each)

1. Config, schema, clock → 2. Jobs and state machine → 3. Fake provider → 4. Nodes, reaper, scheduler, Broker
→ 5. Costs and restart → 6. Replay → 7. API → 8. Retrieval → 9. Docs.
