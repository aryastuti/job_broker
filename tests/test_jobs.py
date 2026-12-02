import pytest

from broker import jobs
from broker.jobs import InvalidTransition, ValidationError


def make(conn, **kw):
    args = dict(team="vision", gpus=4, estimated_minutes=60, priority="high", idempotency_key=None)
    args.update(kw)
    return jobs.create_job(conn, 1000, **args)


def test_submit_creates_queued_job(conn):
    job, created = make(conn)
    assert created and job["state"] == "QUEUED" and job["id"] == 1


@pytest.mark.parametrize("bad", [
    dict(gpus=3), dict(gpus=16), dict(gpus=0), dict(estimated_minutes=0),
    dict(priority="urgent"), dict(team=" "),
])
def test_validation_rejects_bad_requests(conn, bad):
    with pytest.raises(ValidationError):
        make(conn, **bad)


def test_same_idempotency_key_returns_same_job(conn):
    a, created_a = make(conn, idempotency_key="k1")
    b, created_b = make(conn, idempotency_key="k1")
    assert created_a and not created_b and a["id"] == b["id"]
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1


def test_idempotency_key_is_per_team(conn):
    a, _ = make(conn, team="vision", idempotency_key="k1")
    b, created = make(conn, team="speech", idempotency_key="k1")
    assert created and a["id"] != b["id"]


def test_no_key_means_separate_jobs(conn):
    a, _ = make(conn)
    b, created = make(conn)
    assert created and a["id"] != b["id"]


def test_legal_path(conn):
    job, _ = make(conn)
    job = jobs.transition(conn, job["id"], "RUNNING", 1100, node_id="n1")
    assert job["started_at"] == 1100
    job = jobs.transition(conn, job["id"], "SUCCEEDED", 1200)
    assert job["finished_at"] == 1200


@pytest.mark.parametrize("terminal", ["SUCCEEDED", "FAILED", "CANCELLED"])
@pytest.mark.parametrize("target", ["QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED"])
def test_terminal_states_never_change(conn, terminal, target):
    job, _ = make(conn)
    jobs.transition(conn, job["id"], "RUNNING", 1100)
    jobs.transition(conn, job["id"], terminal, 1200)
    with pytest.raises(InvalidTransition):
        jobs.transition(conn, job["id"], target, 1300)


def test_queued_can_be_cancelled_but_not_succeed(conn):
    job, _ = make(conn)
    with pytest.raises(InvalidTransition):
        jobs.transition(conn, job["id"], "SUCCEEDED", 1100)
    assert jobs.transition(conn, job["id"], "CANCELLED", 1100)["state"] == "CANCELLED"
