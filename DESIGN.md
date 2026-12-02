# Shared GPU Job Broker — Design

Blueprint written before coding. Every decision here should be explainable in the interview.
Stack: Python 3.10+, FastAPI, SQLite, pytest. No external services.

## 1. Scope

**Built:** submit / get / cancel, scheduler, fake provider, idle reaper, cost report,
restart safety, trace replay + policy comparison, retrieval endpoint + P@3 / P@5.

**Cut (documented in README as next steps):** interruptible nodes, preemption, auth,
UI, real concurrency/locking, jitter on retries.

## 2. Decisions at a glance

| Topic | Decision | Why |
|---|---|---|
| Tenant isolation | A node belongs to one team; only that team's jobs run on it | Security rule is absolute; it costs utilisation, accepted on purpose |
| Fairness | Round-robin across teams; inside a team: priority, then oldest first | Vision is 53% of jobs; FIFO would let it crowd out others |
| High priority | Ordering only, no preemption | Never kills running work; predictable |
| Node choice | Smallest type that fits the job (1→gpu-s, 2/4→gpu-m, 8→gpu-l) | Avoids paying for unused GPUs |
| Placement | Smallest-free-GPU READY node of the same team that fits (best fit) | Keeps big gaps open, packs tightly |
| Launch failure | Job stays QUEUED; retry with exponential backoff (1,2,4,8 min, cap 8) | Provider failures come in bursts |
| Idle cost | Charged to the node's owner team | Finance asked who is accountable; isolation makes the owner unambiguous |
| Interruptible nodes | Not implemented | Optional in spec |
| Persistence | SQLite, one transaction per state change | Durable, zero setup, easy to test |
| Time | Simulated clock, event-driven, stored in DB | Runs in seconds; resumes after restart |

## 3. Job lifecycle

```
QUEUED ──► RUNNING ──► SUCCEEDED
  │           ├──────► FAILED
  └──► CANCELLED ◄────┘
```

- Allowed: QUEUED→RUNNING, QUEUED→CANCELLED, RUNNING→SUCCEEDED/FAILED/CANCELLED.
- Terminal states never change. One function `transition(job, new_state)` enforces the table; nothing else writes status.
- Cancelling a RUNNING job frees its GPUs immediately.
- A job that can never fit (gpus not in {1,2,4,8}) is rejected at submit with HTTP 422. In the trace replay these rows are reported as invalid, not queued.

**Idempotency:** `UNIQUE(team, idempotency_key)` in SQLite. A second submit with the same pair returns the existing job (HTTP 200 instead of 201). The DB constraint, not application code, is what guarantees no duplicates, even under retries.

## 4. Scheduling

Run on every clock tick/event:

1. Build the order: round-robin over teams that have queued jobs (rotation pointer persisted). Take each team's best job: priority (high>normal>low), then submit time.
2. For that job, look for a READY node of **its team** with enough free GPUs. Choose the one with the fewest free GPUs that still fits. Start the job there.
3. Otherwise, if the team has a STARTING node with enough unclaimed GPUs, wait for it (do not launch another).
4. Otherwise launch the smallest fitting node, if fewer than 10 nodes are alive and the team is not in backoff.
5. If the provider raises `CapacityUnavailable`: job stays QUEUED, record attempt, set `team.backoff_until`. Other teams and other placements keep working.

Known trade-off: with 10 nodes and team-owned nodes, a team with no node can wait while other teams' idle nodes sit until the reaper frees them. Accepted for simplicity; mention in README.

## 5. Node lifecycle and reaper

```
STARTING ──► READY ──► TERMINATED
    └──► FAILED (never ready; provider reports at 15 min) 
```

- Launch → billing starts. Ready after 4–8 min (seeded random). 3% never become ready; reported failed after 15 min, billed for those 15 min. Jobs planned for it go back to the queue front and the scheduler launches again.
- Idle reaper: READY node with zero running jobs for **more than IDLE_TIMEOUT_MINUTES** (default 10, configurable) is terminated. Never touches STARTING nodes or nodes with running jobs.
- Provider interface is three calls (`launch_node`, `terminate_node`, `get_node`); scheduler never sees fake-provider internals. Fake provider is seeded, so tests and replays are deterministic, and failure bursts are modelled as a "bad window" during which launches fail.

## 6. Simulated clock

Event-driven: the clock jumps to the next event (job finish, node ready/failed, reaper check, backoff expiry, trace submission). No sleeps. `now` is stored in the DB. The HTTP API has `POST /clock/advance` for demos; trace replay drives the same code directly.

## 7. Cost report

- Node bill = `max(lifetime_seconds, 600) × price_per_hour / 3600`. A node that was never ready is billed until the provider reports failure.
- Everything on a node is charged to its owner team.
- Per team, for a window `[from, to)`:
  - `gpu_hours` = requested GPUs × hours the job ran, clipped to the window.
  - `node_cost` = node bill, prorated by seconds in window; the minimum-billing top-up goes to the termination time.
  - `job_cost` = job `gpu_hours` × node price per GPU-hour.
  - `idle_cost` = `node_cost − job_cost` (unused GPUs, idle time, starting time, minimum-billing top-up).
- Report returns all four so Finance can see the idle share.

## 8. Restart safety

Tables: `jobs`, `nodes`, `launch_attempts`, `team_state` (backoff, rotation), `sim_state` (clock, provider state: seed/RNG counter, bad-window). Every state change is one transaction. On start the service loads these and carries on from the stored clock; running jobs keep their scheduled finish time; nodes stay alive and billing. Tested by: build state → drop service object → rebuild from the same DB file → compare.

## 9. HTTP API

| Method | Path | Purpose |
|---|---|---|
| POST | /jobs | Submit (team, gpus, estimated_minutes, priority, idempotency_key) |
| GET | /jobs/{id} | Job status |
| POST | /jobs/{id}/cancel | Cancel queued or running |
| GET | /queue | Queued jobs by team |
| GET | /nodes | Nodes and their jobs |
| GET | /costs?from=&to= | Cost report per team |
| POST | /clock/advance | Move simulated time |
| POST | /retrieval/search | Similar failures + resolutions |

Docs: auto-generated at `/docs`.

## 10. Retrieval (RAG track)

Retrieval only, no LLM. Pipeline:

1. **Ingest** `01b_failure_logs.jsonl`.
2. **Preprocess:** lowercase, redact tokens/passwords/bearer strings, strip noise like timestamps and hex addresses, keep error text. Expand a small hand-written synonym map (e.g. `exit code 137` → oom, `disk full` → no space left, `nan` → diverged loss, `401`/`expired` → auth) — applied to both documents and queries.
3. **Index:** BM25 on words, plus TF-IDF on char n-grams (typos, partial matches). Scores are normalised and combined with weights chosen by looking at the results, not just fitted to the labelled set.
4. **Return** top-k with score, team, log excerpt and resolution. If a failure has no resolution, return `resolution: null` and a message saying none was recorded.
5. **Abstain:** if the best score is below a threshold, return an empty list. Threshold checked on the 6 "nothing relevant" questions and on a handful of my own unseen questions.

`expected_ids` are used only by the evaluator script, never by retrieval. Report P@3 and P@5 over the 18 labelled queries, plus the abstain result for the 6 empty ones.

## 11. Trace replay

- Parse all timestamps as timezone-aware, convert to UTC; naive timestamps are treated as UTC (spec: "UTC unless stated").
- Keep the 13 duplicate rows as separate jobs (no key to prove they are the same).
- Rows with 3 or 16 GPUs are invalid: not queued, listed in the report.
- Failed and cancelled rows run for `actual_minutes`. The scheduler sees only `estimated_minutes`.
- Output per team: wait-time p50 / p90 / p99, total node cost, idle cost share.
- **Comparison:** policy A (round-robin + priority) vs policy B (one global queue, priority then FIFO). Same trace, same provider seed. Report what fairness costs and gains, and caveats (synthetic data, seeded provider, one run).

## 12. Assumptions (to list in README)

- Wait time = submit → job start.
- A team's job only ever runs on its own team's nodes.
- Estimates are used for nothing but ordering and the report; the scheduler never kills a job for exceeding its estimate.
- The "10 minutes to start" goal is measured and reported, not guaranteed: node boot takes 4–8 minutes by itself.
- Which AI tools I used and for what, plus start/finish times and hours worked, go in the README.

## 13. Build order (commit after each step)

1. Skeleton, clock, DB schema
2. Jobs: submit, idempotency, state machine, cancel (+ tests)
3. Fake provider + node lifecycle + reaper (+ tests)
4. Scheduler (+ tests: fit, best fit, isolation, fairness, backoff)
5. Cost report (+ tests) and restart test
6. Retrieval + evaluator
7. Trace replay + policy comparison
8. README: how to run, API, trade-offs, what was cut
