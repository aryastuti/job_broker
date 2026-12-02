"""Safety properties checked over the full week-long trace, for both policies and both sizing rules.

These do not depend on any particular outcome, only on rules that must never be broken."""
import dataclasses

import pytest

from broker.broker import Broker
from broker.config import MIN_BILLED_SECONDS, Settings
from broker.replay import load_trace

TRACE = "data/01a_trace.csv"


def run(policy, sizing):
    rows, _ = load_trace(TRACE)
    s = Settings(policy=policy, launch_sizing=sizing)
    b = Broker(":memory:", s, start_time=rows[0]["ts"])
    for r in rows:
        b.advance_to(r["ts"])
        b.submit(r["team"], r["gpus"], r["estimated"], r["priority"], actual_minutes=r["actual"], outcome=r["outcome"])
    b.run_until_quiet()
    return b


@pytest.fixture(scope="module", params=[("round_robin", "queue_aware"), ("fifo", "queue_aware"),
                                        ("round_robin", "smallest"), ("fifo", "smallest")], ids=str)
def replayed(request):
    return run(*request.param)


def test_every_job_finished_and_started_after_submission(replayed):
    jobs = replayed.all_jobs()
    assert len(jobs) == 492
    assert all(j["state"] in ("SUCCEEDED", "FAILED", "CANCELLED") for j in jobs)
    assert all(j["started_at"] >= j["submitted_at"] and j["finished_at"] > j["started_at"] for j in jobs)


def test_jobs_run_for_their_actual_duration(replayed):
    for j in replayed.all_jobs():
        assert j["finished_at"] - j["started_at"] == pytest.approx(j["sim_actual_minutes"] * 60, abs=1)


def test_a_job_only_ever_runs_on_its_own_teams_node(replayed):
    owner = {n["id"]: n["team"] for n in replayed.list_nodes(include_ended=True)}
    assert all(owner[j["node_id"]] == j["team"] for j in replayed.all_jobs())


def test_jobs_never_exceed_node_capacity_at_any_moment(replayed):
    nodes = {n["id"]: n for n in replayed.list_nodes(include_ended=True)}
    by_node = {}
    for j in replayed.all_jobs():
        by_node.setdefault(j["node_id"], []).append(j)
    for node_id, js in by_node.items():
        events = sorted([(j["started_at"], j["gpus"]) for j in js] + [(j["finished_at"], -j["gpus"]) for j in js],
                        key=lambda e: (e[0], e[1]))               # releases before acquisitions at equal times
        used = 0
        for _, delta in events:
            used += delta
            assert 0 <= used <= nodes[node_id]["gpus"], node_id


def test_jobs_only_run_while_their_node_is_ready(replayed):
    rows = {r["id"]: r for r in replayed.conn.execute("SELECT * FROM nodes").fetchall()}
    for j in replayed.all_jobs():
        n = rows[j["node_id"]]
        assert n["ready_at"] is not None and n["ready_at"] <= j["started_at"]
        assert j["finished_at"] <= n["ended_at"]


def test_never_more_than_ten_nodes_alive(replayed):
    events = []
    for n in replayed.conn.execute("SELECT launched_at, ended_at FROM nodes").fetchall():
        events += [(n["launched_at"], 1), (n["ended_at"], -1)]
    alive = 0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):
        alive += delta
        assert alive <= 10


def test_all_nodes_end_up_terminated_and_billed_at_least_the_minimum(replayed):
    for n in replayed.conn.execute("SELECT * FROM nodes").fetchall():
        assert n["state"] in ("TERMINATED", "FAILED") and n["ended_at"] is not None
    # total cost is at least the per-node minimum for every node launched
    floor = sum(max(n["ended_at"] - n["launched_at"], MIN_BILLED_SECONDS) / 3600 * n["price_per_hour"]
                for n in replayed.conn.execute("SELECT * FROM nodes").fetchall())
    assert replayed.cost_report(0, replayed.now + 1)["total"]["node_cost"] == pytest.approx(floor, rel=1e-3)


def test_job_cost_plus_idle_cost_equals_node_cost(replayed):
    for team, c in replayed.cost_report(0, replayed.now + 1)["teams"].items():
        assert c["job_cost"] + c["idle_cost"] == pytest.approx(c["node_cost"], abs=1e-3), team
