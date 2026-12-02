import pytest

from broker import jobs
from broker.broker import Broker
from broker.config import Settings

MIN = 60


def make(**kw):
    """Broker with a perfectly reliable provider unless the test says otherwise."""
    base = dict(p_burst=0, p_never_ready=0)
    base.update(kw)
    return Broker(settings=Settings(**base))


def ready_all(b):
    b.advance(8)    # nodes are ready within 8 minutes


def nodes(b, team=None):
    return [n for n in b.list_nodes() if team in (None, n["team"])]


@pytest.mark.parametrize("gpus,node_type", [(1, "gpu-s"), (2, "gpu-m"), (4, "gpu-m"), (8, "gpu-l")])
def test_launches_smallest_node_that_fits(gpus, node_type):
    b = make()
    b.submit("vision", gpus, 30)
    assert [n["type"] for n in nodes(b)] == [node_type]


def test_job_waits_for_node_then_runs():
    b = make()
    job, _ = b.submit("vision", 2, 30)
    assert job["state"] == "QUEUED"
    ready_all(b)
    job = b.get_job(job["id"])
    assert job["state"] == "RUNNING" and 4 * MIN <= job["wait_seconds"] <= 8 * MIN


def test_same_team_jobs_share_a_node():
    b = make()
    b.submit("vision", 2, 60)
    ready_all(b)
    j2, _ = b.submit("vision", 2, 60)
    assert b.get_job(j2["id"])["state"] == "RUNNING"          # fits in the free 2 GPUs, no new node
    assert len(nodes(b)) == 1 and nodes(b)[0]["free_gpus"] == 0


def test_second_job_uses_room_on_a_starting_node_instead_of_launching():
    b = make()
    b.submit("vision", 2, 60)
    b.submit("vision", 2, 60)
    assert len(nodes(b)) == 1
    b.submit("vision", 2, 60)         # the gpu-m has only 4 GPUs: now a second node is needed
    assert len(nodes(b)) == 2


def test_best_fit_prefers_the_fullest_node_that_fits():
    b = make()
    b.submit("vision", 2, 120)        # node-1 (gpu-m): 2 GPUs left over
    b.submit("vision", 4, 120)        # does not fit in node-1's remaining 2: node-2 (gpu-m)
    b.submit("vision", 1, 5, actual_minutes=5)   # 1 GPU: fits node-1 (2 left)
    ready_all(b)
    assert [n["free_gpus"] for n in nodes(b)] == [1, 0]
    j, _ = b.submit("vision", 1, 120)
    assert b.get_job(j["id"])["node_id"] == "node-1"          # the node with the least room that fits


def test_teams_never_share_a_node():
    b = make()
    b.submit("vision", 2, 60)
    ready_all(b)                                               # vision's gpu-m has 2 free GPUs
    j, _ = b.submit("speech", 1, 60)
    assert b.get_job(j["id"])["state"] == "QUEUED"             # free GPUs exist, but they belong to vision
    assert {n["team"] for n in nodes(b)} == {"vision", "speech"}
    b.advance(8)
    job = b.get_job(j["id"])
    owner = [n for n in b.list_nodes() if n["id"] == job["node_id"]][0]
    assert owner["team"] == "speech"


def test_node_cap_is_respected():
    b = make(max_nodes=3)
    for _ in range(6):
        b.submit("vision", 8, 60)
    assert len(nodes(b)) == 3
    assert sum(1 for j in b.all_jobs() if j["state"] == "QUEUED") == 6


def _queue_without_scheduling(b, specs):
    for team, gpus in specs:
        jobs.create_job(b.conn, b.now, team, gpus, 60, "normal")
    b.conn.commit()


def test_round_robin_gives_each_team_a_turn_when_nodes_are_scarce():
    b = make(max_nodes=3)
    _queue_without_scheduling(b, [("vision", 8)] * 5 + [("speech", 8)] + [("nlp", 8)])
    b.scheduler.run(b.now)
    assert sorted(n["team"] for n in nodes(b)) == ["nlp", "speech", "vision"]


def test_fifo_policy_lets_the_first_team_take_everything():
    b = make(max_nodes=3, policy="fifo")
    _queue_without_scheduling(b, [("vision", 8)] * 5 + [("speech", 8)] + [("nlp", 8)])
    b.scheduler.run(b.now)
    assert [n["team"] for n in nodes(b)] == ["vision"] * 3


def test_high_priority_starts_first_but_never_preempts():
    b = make(max_nodes=1)
    low, _ = b.submit("vision", 8, 60, "low")
    ready_all(b)                                               # low is running
    normal, _ = b.submit("vision", 8, 60, "normal")
    high, _ = b.submit("vision", 8, 60, "high")
    assert b.get_job(low["id"])["state"] == "RUNNING"          # not interrupted
    b.advance(61)
    assert b.get_job(high["id"])["state"] == "RUNNING"          # went ahead of the older normal job
    assert b.get_job(normal["id"])["state"] == "QUEUED"


def test_cancel_running_job_frees_gpus_for_the_queue():
    b = make(max_nodes=1)
    a, _ = b.submit("vision", 8, 600)
    ready_all(b)
    q, _ = b.submit("vision", 8, 60)
    assert b.get_job(q["id"])["state"] == "QUEUED"
    assert b.cancel(a["id"])["state"] == "CANCELLED"
    assert b.get_job(q["id"])["state"] == "RUNNING"


def test_cancel_queued_and_terminal_rules():
    b = make()
    a, _ = b.submit("vision", 2, 60)
    assert b.cancel(a["id"])["state"] == "CANCELLED"
    with pytest.raises(jobs.InvalidTransition):
        b.cancel(a["id"])


def test_client_can_report_completion():
    b = make()
    a, _ = b.submit("vision", 2, 600)
    ready_all(b)
    assert b.complete(a["id"], "failed")["state"] == "FAILED"
    with pytest.raises(jobs.InvalidTransition):
        b.complete(a["id"], "succeeded")


def test_simulator_uses_actual_minutes_not_the_estimate():
    b = make()
    a, _ = b.submit("vision", 2, 100, actual_minutes=10)
    ready_all(b)
    b.advance(11)
    assert b.get_job(a["id"])["state"] == "SUCCEEDED"


# ---- provider trouble -------------------------------------------------------------------------
def test_capacity_burst_keeps_job_queued_and_backs_off_exponentially():
    b = make()
    b.provider._set("prov_burst_until", b.now + 20 * MIN)
    j, _ = b.submit("vision", 2, 30)
    b.advance(19)
    attempts = [(a["at"] - b.clock.now + 19 * MIN) // MIN for a in b.launch_attempts()]
    assert attempts == [0, 1, 3, 7, 15]                        # waits of 1, 2, 4, 8 minutes
    assert b.get_job(j["id"])["state"] == "QUEUED"             # still queued, service still alive
    b.advance(20)                                              # burst over: launch succeeds, job runs
    b.advance(10)
    assert b.get_job(j["id"])["state"] == "RUNNING"


def test_other_work_continues_during_a_burst():
    b = make()
    b.submit("vision", 2, 120)
    ready_all(b)
    b.provider._set("prov_burst_until", b.now + 60 * MIN)
    j, _ = b.submit("vision", 1, 10)                           # fits on the existing node
    assert b.get_job(j["id"])["state"] == "RUNNING"


def test_never_ready_node_is_billed_then_replaced():
    b = make(p_never_ready=1)
    j, _ = b.submit("vision", 2, 30)
    b.s.p_never_ready = 0                                      # the replacement works
    b.advance(15)
    states = [n["state"] for n in b.list_nodes(include_ended=True)]
    assert states[0] == "FAILED" and len(states) == 2
    b.advance(10)
    assert b.get_job(j["id"])["state"] == "RUNNING"


# ---- idle reaper ------------------------------------------------------------------------------
def test_idle_node_is_reaped_only_after_the_timeout():
    b = make(idle_timeout_minutes=10, ready_minutes=(5, 5))
    b.submit("vision", 2, 5, actual_minutes=5)                 # ready at 5, job ends at 10
    b.advance(10 + 10)
    assert nodes(b)[0]["state"] == "READY"                     # exactly 10 minutes idle: not "more than"
    b.advance(1)
    assert nodes(b) == []


def test_reaper_leaves_starting_and_busy_nodes_alone():
    b = make(idle_timeout_minutes=1, ready_minutes=(5, 5))
    b.submit("vision", 2, 600)
    b.advance(3)
    assert nodes(b)[0]["state"] == "STARTING"                  # older than the 1 minute timeout, not idle
    b.advance(300)
    assert nodes(b)[0]["state"] == "READY" and nodes(b)[0]["running_jobs"]   # busy for hours


def test_idle_timer_restarts_when_a_new_job_arrives():
    b = make(idle_timeout_minutes=10, ready_minutes=(5, 5))
    b.submit("vision", 2, 5, actual_minutes=5)                 # job runs 5-10
    b.advance(10 + 8)                                          # idle for 8 minutes (t=18)
    b.submit("vision", 2, 5, actual_minutes=5)                 # reuses the node: runs 18-23
    b.advance(5 + 8)                                           # t=31: 8 minutes idle again, but not 16
    assert len(nodes(b)) == 1


# ---- node sizing ------------------------------------------------------------------------------
def test_queue_aware_sizing_launches_one_big_node_for_a_burst_of_small_jobs():
    b = make(max_nodes=10)
    _queue_without_scheduling(b, [("vision", 1)] * 6)
    b.scheduler.run(b.now)
    assert [n["type"] for n in nodes(b)] == ["gpu-l"]          # 6 GPUs wanted -> one 8-GPU node, not six gpu-s
    ready_all(b)
    assert sum(1 for j in b.all_jobs() if j["state"] == "RUNNING") == 6


def test_smallest_sizing_launches_one_node_per_job():
    b = make(launch_sizing="smallest")
    _queue_without_scheduling(b, [("vision", 1)] * 6)
    b.scheduler.run(b.now)
    assert [n["type"] for n in nodes(b)] == ["gpu-s"] * 6


def test_queue_aware_sizing_does_not_oversize_for_other_teams_jobs():
    b = make()
    _queue_without_scheduling(b, [("vision", 1), ("speech", 1), ("nlp", 1)])
    b.scheduler.run(b.now)
    assert [n["type"] for n in nodes(b)] == ["gpu-s"] * 3      # demand is counted per team
