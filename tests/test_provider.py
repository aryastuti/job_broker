import pytest

from broker.config import Settings
from broker.provider import CapacityUnavailable, FakeProvider, FAILED, READY, STARTING, TERMINATED


def provider(conn, **kw):
    return FakeProvider(conn, Settings(**kw))


def test_node_becomes_ready_between_4_and_8_minutes(conn):
    p = provider(conn, p_burst=0, p_never_ready=0)
    for _ in range(20):
        nid = p.launch_node("gpu-s", 0)
        ready = p.event_time(nid)
        assert 4 * 60 <= ready <= 8 * 60
        assert p.get_node(nid, ready - 1) == STARTING
        assert p.get_node(nid, ready) == READY


def test_never_ready_node_reports_failure_after_15_minutes(conn):
    p = provider(conn, p_burst=0, p_never_ready=1)
    nid = p.launch_node("gpu-m", 100)
    assert p.get_node(nid, 100 + 14 * 60) == STARTING
    assert p.get_node(nid, 100 + 15 * 60) == FAILED


def test_about_3_percent_never_ready(conn):
    p = provider(conn, p_burst=0)
    ids = [p.launch_node("gpu-s", 0) for _ in range(2000)]
    failed = sum(p.get_node(i, 10_000) == FAILED for i in ids)
    assert 0.015 < failed / 2000 < 0.05


def test_failures_come_in_bursts(conn):
    p = provider(conn, p_burst=1, burst_minutes=(10, 10))
    with pytest.raises(CapacityUnavailable):
        p.launch_node("gpu-s", 0)
    p.s.p_burst = 0
    with pytest.raises(CapacityUnavailable):      # still inside the 10 minute burst
        p.launch_node("gpu-s", 9 * 60)
    assert p.launch_node("gpu-s", 10 * 60 + 1)    # burst over


def test_terminate_and_determinism(conn):
    p = provider(conn, p_burst=0, p_never_ready=0)
    nid = p.launch_node("gpu-s", 0)
    p.terminate_node(nid, 900)
    assert p.get_node(nid, 900) == TERMINATED
    from broker.db import connect
    c2 = connect(":memory:")
    p2 = FakeProvider(c2, Settings(p_burst=0, p_never_ready=0))
    assert p2.event_time(p2.launch_node("gpu-s", 0)) == p.event_time(nid)   # same seed, same result
