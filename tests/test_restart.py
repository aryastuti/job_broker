"""Restart safety: closing the service and opening it again on the same file must change nothing."""
from broker.broker import Broker
from broker.config import Settings

MIN = 60


def settings():
    return Settings(p_burst=0.3, p_never_ready=0.1)      # lots of provider randomness on purpose


def workload(b, part):
    if part == 1:
        for i in range(12):
            b.submit(["vision", "speech", "nlp"][i % 3], [1, 2, 4, 8][i % 4], 30, ["low", "normal", "high"][i % 3],
                     idempotency_key=f"k{i}", actual_minutes=20 + i)
        b.advance(25)
    else:
        b.submit("platform", 2, 15, actual_minutes=10)
        b.advance(40)
        b.run_until_quiet()


def snapshot(b):
    return {"now": b.now, "jobs": b.all_jobs(), "nodes": b.list_nodes(include_ended=True),
            "attempts": b.launch_attempts(), "cost": b.cost_report(0, b.now + 3600)}


def test_state_survives_restart(tmp_path):
    path = str(tmp_path / "broker.db")
    b = Broker(path, settings())
    workload(b, 1)
    before = snapshot(b)
    assert any(j["state"] == "RUNNING" for j in before["jobs"]) or any(j["state"] == "QUEUED" for j in before["jobs"])
    assert before["nodes"]
    b.close()

    b2 = Broker(path, settings())
    assert snapshot(b2) == before                         # jobs, nodes, billing, clock: all still there


def test_restart_does_not_change_what_happens_next(tmp_path):
    straight = Broker(str(tmp_path / "a.db"), settings())
    workload(straight, 1)
    workload(straight, 2)

    path = str(tmp_path / "b.db")
    first = Broker(path, settings())
    workload(first, 1)
    first.close()
    second = Broker(path, settings())                     # simulated crash and restart in the middle
    workload(second, 2)

    assert snapshot(second) == snapshot(straight)         # same clock, jobs, nodes, failures, costs


def test_idempotency_key_still_works_after_restart(tmp_path):
    path = str(tmp_path / "broker.db")
    b = Broker(path, settings())
    a, _ = b.submit("vision", 2, 30, idempotency_key="same")
    b.close()
    b2 = Broker(path, settings())
    again, created = b2.submit("vision", 2, 30, idempotency_key="same")
    assert not created and again["id"] == a["id"]
