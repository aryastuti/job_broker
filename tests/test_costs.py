import pytest

from broker.broker import Broker
from broker.config import Settings

MIN = 60


def make(**kw):
    base = dict(p_burst=0, p_never_ready=0, ready_minutes=(5, 5), idle_timeout_minutes=10)
    base.update(kw)
    return Broker(settings=Settings(**base))


def test_cost_split_between_job_and_idle():
    b = make()
    t0 = b.now
    b.submit("vision", 2, 30, actual_minutes=30)       # gpu-m (4 GPUs, $4.50/h); runs 5..35 min
    b.run_until_quiet()                                # idle from 35 min, reaped at 45 min + 1 s
    node_seconds = 45 * MIN + 1
    r = b.cost_report(t0, b.now)["teams"]["vision"]
    assert r["node_cost"] == pytest.approx(node_seconds / 3600 * 4.50, abs=1e-4)
    assert r["gpu_hours"] == pytest.approx(1.0)                         # 2 GPUs x 0.5 h
    assert r["job_cost"] == pytest.approx(1.0 * 4.50 / 4)               # 1 GPU-hour at $1.125
    assert r["idle_cost"] == pytest.approx(r["node_cost"] - r["job_cost"], abs=1e-4)
    assert r["idle_share"] == pytest.approx(r["idle_cost"] / r["node_cost"], abs=1e-3)


def test_ten_minute_minimum_applies():
    b = make(idle_timeout_minutes=1)
    t0 = b.now
    j, _ = b.submit("vision", 1, 30)                   # gpu-s at $1/h
    b.cancel(j["id"])                                  # the node is launched anyway
    b.run_until_quiet()                                # ready at 5 min, reaped at 6 min + 1 s
    r = b.cost_report(t0, b.now + 3600)["teams"]["vision"]
    assert r["node_cost"] == pytest.approx(10 / 60 * 1.00, abs=1e-4)           # billed 10 min, not 6
    assert r["gpu_hours"] == 0 and r["idle_cost"] == r["node_cost"]


def test_failed_launch_is_billed_until_failure_is_reported():
    b = make(p_never_ready=1)
    b.submit("vision", 1, 30)
    b.s.p_never_ready = 0
    b.advance(15)
    first = b.list_nodes(include_ended=True)[0]
    assert first["state"] == "FAILED"
    r = b.cost_report(0, b.now)["teams"]["vision"]
    assert r["node_cost"] >= 15 / 60 * 1.00                            # at least the failed 15 minutes


def test_windows_add_up():
    b = make()
    t0 = b.now
    b.submit("vision", 4, 120, actual_minutes=120)
    b.submit("speech", 1, 45, actual_minutes=45)
    b.run_until_quiet()
    mid = t0 + 70 * MIN
    whole = b.cost_report(t0, b.now + 3600)
    first, second = b.cost_report(t0, mid), b.cost_report(mid, b.now + 3600)
    for team in whole["teams"]:
        for k in ("gpu_hours", "job_cost", "node_cost"):
            assert first["teams"][team][k] + second["teams"][team][k] == pytest.approx(whole["teams"][team][k], abs=1e-3)


def test_cost_goes_to_node_owner():
    b = make()
    b.submit("vision", 1, 30)
    b.submit("speech", 1, 30)
    b.run_until_quiet()
    r = b.cost_report(0, b.now + 3600)
    assert set(r["teams"]) == {"speech", "vision"}
    assert r["total"]["node_cost"] == pytest.approx(sum(t["node_cost"] for t in r["teams"].values()), abs=1e-3)
