# Shared GPU Job Broker

A small service that accepts GPU jobs from teams, places them on simulated cloud nodes, starts and
stops nodes to control cost, and reports cost per team. A second component finds similar past
failures for a failed job's log or a free-text question (the Retrieval / AI track).

Everything runs on a **simulated clock** (no sleeps): the full week-long trace replays in about a second.
Design reasoning is in [DESIGN.md](DESIGN.md); this file is how to run it, what it does, what it found, and what I cut.

## Run it

Python 3.10+ (developed on 3.11). If `python3 --version` is older than 3.10, use `python3.11` (or any 3.10+) in the first command below.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                   # 100+ tests, ~3 s
python scripts/replay_trace.py              # trace replay: round-robin vs FIFO (about 1 s)
python scripts/replay_trace.py --matrix     # policy x node sizing
python scripts/replay_trace.py --seeds 8    # is the policy difference just one lucky provider seed?
python -m rag.evaluate                      # retrieval: P@3 / P@5 on all query sets

BROKER_DB=broker.db uvicorn broker.main:app # HTTP API; docs at http://127.0.0.1:8000/docs
```

Example:

```bash
curl -X POST localhost:8000/jobs -H 'content-type: application/json' \
  -d '{"team":"vision","gpus":4,"estimated_minutes":60,"priority":"high","idempotency_key":"vision-001"}'
curl -X POST localhost:8000/clock/advance -H 'content-type: application/json' -d '{"minutes":9}'
curl localhost:8000/nodes ; curl localhost:8000/costs
curl -X POST localhost:8000/retrieval/search -H 'content-type: application/json' \
  -d '{"query":"container killed with exit code 137","k":5}'
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/jobs` | Submit. `team, gpus (1/2/4/8), estimated_minutes, priority (low/normal/high), idempotency_key?`. 201 new, **200 if the same (team, key) was already submitted**, 422 invalid |
| GET | `/jobs/{id}` | Status, node, wait time |
| POST | `/jobs/{id}/cancel` | Cancel a queued or running job; 409 if already finished |
| POST | `/jobs/{id}/complete` | A client reports a running job ended (`succeeded`/`failed`/`cancelled`). The alternative is the simulated clock ending it |
| GET | `/queue` | Queued jobs per team in the order they will start |
| GET | `/nodes` | Live nodes, free GPUs, running jobs (`?include_ended=true` for all) |
| GET | `/costs?from=&to=` | Per team: `gpu_hours`, `job_cost`, `idle_cost`, `node_cost`, `idle_share` (ISO-8601 times, default whole history) |
| GET, POST | `/clock`, `/clock/advance` | Read or move simulated time |
| POST | `/retrieval/search` | `{query, k}` → similar failures with resolutions |

`actual_minutes` and `outcome` are optional simulation fields on `POST /jobs`: when the clock should end the job (default: the estimate).

## What the people around the service asked for, and what I did with it

| Voice | Weight I gave it | What the code does |
|---|---|---|
| **Security** | Absolute | A node belongs to one team and only runs that team's jobs. Cross-team sharing is impossible, not just discouraged. Cost: some idle GPUs. |
| **Finance** | High | Every cost, **including idle node time**, is charged to the team that owns the node, with a split into used vs idle so the waste is visible. The idle reaper (default 10 min, configurable) stops paying for empty nodes. |
| **ML engineers** ("start within 10 minutes") | A goal I measure, not a promise | A new node takes 4–8 minutes to boot, so the best case is already 4–8 minutes. 40% of replayed jobs waited more than 10 minutes, almost all of them vision's burst (see results). |
| **Platform team** (no weekly pages) | Medium | Provider failures never crash or stall the service: jobs stay queued and launches back off. State is in SQLite and survives restarts. No manual operations are needed. |

## Policies and decisions

- **Fairness: round-robin across teams, priority then age inside a team.** A team's turn ends after one placement or launch, so a team with 264 jobs cannot starve one with 25. Plain FIFO is the baseline I compared against.
- **What "high" priority means:** it goes ahead of normal and low in its team's queue. It **never interrupts a running job** (no preemption): that keeps behaviour predictable and avoids lost work.
- **Placement:** best fit, i.e. the team's READY node with the fewest free GPUs that still fits the job.
- **Launching:** a node is sized for the job plus the team's other waiting GPU demand, up to 8 GPUs (`launch_sizing="queue_aware"`). My first version launched the smallest node that fits the job, and the replay showed why that is wrong here: vision's 211 one-GPU jobs each launched a 1-GPU node, the 10-node cap became the bottleneck, and vision waited about 2 h. `launch_sizing="smallest"` remains available and is part of the comparison below.
- **Provider failures:** `CapacityUnavailable` keeps the job queued and pauses launches with exponential backoff (1, 2, 4, 8 min, capped). The backoff is global because a capacity burst is provider-wide. A node that never becomes ready is billed until the provider reports failure (15 min), and the next pass launches a replacement.
- **Interruptible nodes: not implemented.** Decision for when they are added: only low-priority jobs would run on them; when a node is reclaimed (2 minutes' notice) its running jobs go back to the front of their team's queue with the same priority and restart from scratch (the broker does not know about checkpoints). The time already run stays billed to the team. Using the 35% price on about 5% interruptions would be a clear saving for low-priority work.
- **Idle reaper:** READY nodes with no running job for **more than** N minutes. Never STARTING nodes, never nodes with running jobs.

## Cost attribution

All node cost goes to the node's owner team (possible because nodes are never shared).
`job_cost` = GPU-hours the team's jobs used × the node's price per GPU-hour; `idle_cost` = node cost − `job_cost`.
So `idle_cost` covers unused GPUs on a busy node, time spent waiting to be reaped, boot time, failed launches and the 10-minute minimum.
For a time window only the seconds inside it count, and windows add up exactly (tested).
Jobs running longer than the report window are clipped to it.

## Restart safety

All state (jobs, nodes, launch attempts, clock, provider counters, backoff, round-robin pointer) is in SQLite and every public operation is one transaction.
`tests/test_restart.py` runs a randomised scenario twice, once straight through and once closing and reopening the service in the middle, and requires **identical** jobs, nodes, failures, costs and clock.
I also killed a real `uvicorn` process and restarted it: clock, running job and idempotency key survived.
Limits: one process only (the lock is in-process), and settings come from the process rather than the database.

## Trace replay results

Data handling: timestamps normalised to UTC (no timezone = UTC, as the spec says); the 13 exact-duplicate rows are **kept** (no key proves they are retries); the 3-GPU (line 88) and 16-GPU (line 393) rows are **reported as invalid** and not queued, so 492 of 494 rows are replayed; failed and cancelled rows run for `actual_minutes`.
Output below is from `python scripts/replay_trace.py` (provider seed 42; full text in [reports/replay.txt](reports/replay.txt)).

Wait time (submit → start) in minutes:

| Team | jobs | p50 | p90 | p99 | share > 10 min |
|---|---|---|---|---|---|
| forecast | 64 | 3.0 | 9.6 | 40.4 | 11% |
| nlp | 83 | 5.2 | 10.4 | 38.5 | 12% |
| platform | 25 | 3.7 | 8.4 | 17.1 | 4% |
| speech | 56 | 5.2 | 11.4 | 82.6 | 12% |
| **vision** | 264 | **74.5** | **177.6** | 193.6 | **66%** |

Cost (round-robin): **$3,028** total node cost for 2,104 GPU-hours of job work; $746 (**25%**) of it idle. Utilisation 76% of paid GPU-hours. 189 nodes launched, peak 10 alive, 8 never became ready, 6 launches refused by the provider.

**Why vision waits.** 171 of its 264 jobs arrive within one hour (06:00 UTC on 5 March), against a hard cap of 10 nodes shared by all teams. That is a capacity limit, not a scheduling bug: no policy can give vision 10-minute starts without more nodes. Everyone else mostly meets the 10-minute goal at the median.

### Policy comparison (round-robin vs global priority/FIFO)

Seed 42, node sizing queue-aware, wait in minutes (p50 / p90):

| Policy | vision | speech | nlp | forecast | platform | total cost | idle share |
|---|---|---|---|---|---|---|---|
| **round-robin** | 75 / 178 | 5 / 11 | 5 / 10 | 3 / 10 | 4 / 8 | $3,028 | 25% |
| FIFO | 65 / 150 | 5 / 20 | 6 / 13 | 4 / 33 | 4 / 81 | $3,098 | 26% |

- Round-robin protects the small teams' **tails**: platform's p90 is 8 min instead of 81 and forecast's is 10 instead of 33. In the seed-42 run it also costs vision 10 minutes at the median (75 vs 65), but see the seed check below: that gap is mostly seed luck.
- Total cost is about the same: the difference is inside the noise of the provider seed.
- Over 8 provider seeds ([reports/replay_seeds.txt](reports/replay_seeds.txt)) platform's p90 is 7–59 min under round-robin and 77–93 under FIFO; vision's median differs by only 0–2 min between the two policies in seeds 1–8. So seed 42's 10-minute gap for vision is an outlier, not a typical cost of round-robin; vision pays little for the fairness. The tail protection for small teams holds on every seed.
- Node sizing ([reports/replay_matrix.txt](reports/replay_matrix.txt)): queue-aware cuts vision's median from 109 to 75 min and p90 from 256 to 178, with total cost within 1.5%.
- Idle timeout ([reports/idle_timeout_sensitivity.txt](reports/idle_timeout_sensitivity.txt)): going from 10 to 5 minutes cuts cost by about 4% with no meaningful change in waits; 40 minutes costs 13% more. I kept the default at 10 because that is the example in the brief, but the data favours about 5.

**Caveats.** One synthetic week; provider behaviour (bursts, 3% never-ready) is my model, so absolute numbers depend on it; the seed sweep is the only variance estimate I did; the scheduler ignores `estimated_minutes`, so how wrong estimates are (median |estimate − actual| / actual about 21%) does not affect these results.

## Retrieval track

`POST /retrieval/search` returns the most similar past failures and their resolutions for a pasted log or a question.

**Approach (no LLM, no model download):** redact secrets → drop INFO/DEBUG/WARN chatter lines (each log has one real error line among many routine ones) → split glued error names (`ImagePullBackOff`) → rank by BM25 + character n-gram TF-IDF + concept overlap from a small hand-written thesaurus (`exit code 137` ≈ out of memory, `disk is full` ≈ `no space left`, …). If even the best match is weak, it **abstains** and returns nothing. A failure with no recorded resolution is returned with `resolution: null` and an explicit message.
**Secrets:** the sample logs contain `Authorization: Bearer …` and `SERVICE_PASSWORD=…` lines. They are redacted before indexing, before ranking and in the echoed query (a test caught the echo leaking at first).

Results (`python -m rag.evaluate`, [reports/retrieval_eval.txt](reports/retrieval_eval.txt)):

| Query set | labelled n | P@3 | P@5 | out-of-scope abstained |
|---|---|---|---|---|
| **Supplied (24 queries)** | 18 | **1.000** | **1.000** | **6 / 6** |
| My paraphrases, written before tuning, then used to tune | 40 | 0.983 | 0.980 | 8 / 8 |
| Holdout 1 (later used to fix bugs, so no longer unseen) | 18 | 1.000 | 1.000 | 4 / 4 |
| **Holdout 2: written last, run once, never tuned on** | 21 | **0.937** | **0.943** | 5 / 5 |

The honest number for *unseen* questions is the last row. Holdout 1 first scored P@3 0.67 / P@5 0.63, mostly because the system abstained on real questions phrased in words my thesaurus did not know ("ranks", "not-a-number", "taken away"); I fixed the vocabulary and a splitting bug (it cut `cuDNN` into `cu DNN`), which is why it no longer counts.
Retrieval ignores the expected ids: they are read only by the evaluator (a test checks the retriever source).
The weights (0.5/0.3/0.2) were chosen up front. In a one-off check (not saved as a script) I tried seven weightings on the supplied set: six, including 0.4/0.4/0.2 and an even 0.34/0.33/0.33, gave the same 1.000/1.000; putting most weight on BM25 (0.7/0.2/0.1) dropped it to 0.889. So the result is stable for moderate changes to the weights, not for any weights.

**Limitations**
- Coverage is bounded by the thesaurus. Holdout 2 shows it: "batch too big for the GPU, allocation failed" is wrongly refused because nothing maps "allocation failed" to out-of-memory.
- Logs of the same cause with different wording (`cublas` vs `cudnn`) rely on the concept signal alone, and an unrelated OOM log (F910) can slip into the top 5.
- `ImagePullBackOff unauthorized` is ambiguous between registry and token failures.
- F900 and F901 have identical logs and different fixes; both are returned, the log alone cannot decide.
- The abstention threshold (0.20) is only safe on the supplied set, where the gap is wide (best out-of-scope 0.11, weakest in-scope 0.29). On my own sets the best out-of-scope score is 0.18 while two in-scope questions score 0.11 and 0.21, so no threshold separates them perfectly. I set 0.20 from the supplied queries' gap and did not move it afterwards.
- Next step if time allowed: an embedding model as a fourth signal for paraphrases, evaluated with the same holdout discipline.

## Assumptions

- Wait time = submit → job start. Cost window = `[from, to)`.
- A job's GPUs are held from start to end; estimates are stored and reported but not used by the scheduler.
- A queued job cannot be "completed"; only running jobs can be completed or cancelled.
- The max-10-nodes limit counts STARTING and READY nodes.
- Nodes are not re-assigned between teams, even when empty (data isolation), so an idle node of another team can occupy one of the 10 slots until the reaper removes it.

## What I cut, and what I would do next

Cut: interruptible nodes (design above), preemption, aging, authentication, a UI, multi-process safety, a persistent settings table.
Next, in order: (1) node-slot fairness when the cap binds (let a starved team reclaim an idle node from a team holding many), because the replay shows the cap is the real bottleneck; (2) use `estimated_minutes` for backfill and to keep nodes for jobs known to be coming; (3) interruptible nodes for low-priority work; (4) embedding signal for retrieval; (5) per-team budgets/alerts for Finance.

## Layout

```
broker/    config, db, clock, jobs (state machine), provider (fake cloud), nodes (lifecycle + reaper),
           scheduler, broker (public operations), costs, replay, api, main
rag/       preprocess (redaction, noise), concepts (thesaurus), retriever, evaluate
scripts/   replay_trace.py
tests/     jobs, provider, scheduler, costs, restart, replay, invariants (whole-trace safety), api, retrieval
data/      supplied files + my query sets (extra_, holdout_, holdout2_)
reports/   saved outputs of the commands above
```

## AI assistance and time

- **Tools:** Claude Code (Claude Sonnet 5.5) in the terminal, for: turning the brief into a design, writing most of the code and tests under my direction, running the experiments, and drafting this README. I made the decisions listed in DESIGN.md (priority semantics, fairness policy, skipping interruptible nodes, retrieval approach, trace handling, adopting queue-aware sizing after seeing the replay) in a question-and-answer session.

