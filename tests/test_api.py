import pytest
from fastapi.testclient import TestClient

from broker.api import create_app
from broker.config import Settings


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "api.db"), Settings(p_burst=0, p_never_ready=0)))


BODY = {"team": "vision", "gpus": 4, "estimated_minutes": 60, "priority": "high", "idempotency_key": "vision-001"}


def test_submit_and_get(client):
    r = client.post("/jobs", json=BODY)
    assert r.status_code == 201 and r.json()["state"] == "QUEUED"
    assert client.get(f"/jobs/{r.json()['id']}").json()["team"] == "vision"


def test_same_idempotency_key_returns_the_same_job(client):
    first = client.post("/jobs", json=BODY)
    again = client.post("/jobs", json=BODY)
    assert again.status_code == 200 and again.json()["id"] == first.json()["id"]
    assert len(client.get("/queue").json()["vision"]) == 1


@pytest.mark.parametrize("bad", [{"gpus": 3}, {"gpus": 16}, {"priority": "urgent"}, {"estimated_minutes": 0}, {"team": ""}])
def test_bad_requests_are_rejected(client, bad):
    assert client.post("/jobs", json={**BODY, **bad}).status_code == 422


def test_unknown_job_is_404(client):
    assert client.get("/jobs/999").status_code == 404
    assert client.post("/jobs/999/cancel").status_code == 404


def test_cancel_then_cancel_again_is_409(client):
    job = client.post("/jobs", json=BODY).json()
    assert client.post(f"/jobs/{job['id']}/cancel").json()["state"] == "CANCELLED"
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409


def test_full_flow_with_clock_nodes_and_costs(client):
    job = client.post("/jobs", json={**BODY, "estimated_minutes": 30}).json()
    assert client.get("/nodes").json()[0]["state"] == "STARTING"
    client.post("/clock/advance", json={"minutes": 9})
    assert client.get(f"/jobs/{job['id']}").json()["state"] == "RUNNING"
    assert client.get("/nodes").json()[0]["running_jobs"] == [job["id"]]
    client.post("/clock/advance", json={"minutes": 31})
    assert client.get(f"/jobs/{job['id']}").json()["state"] == "SUCCEEDED"
    costs = client.get("/costs").json()
    assert costs["teams"]["vision"]["gpu_hours"] == pytest.approx(2.0)      # 4 GPUs x 30 min
    assert costs["teams"]["vision"]["idle_cost"] > 0
    assert client.get("/costs", params={"from": "bad"}).status_code == 422


def test_complete_endpoint(client):
    job = client.post("/jobs", json={**BODY, "estimated_minutes": 600}).json()
    client.post("/clock/advance", json={"minutes": 9})
    done = client.post(f"/jobs/{job['id']}/complete", json={"outcome": "failed"}).json()
    assert done["state"] == "FAILED"
    assert client.post(f"/jobs/{job['id']}/complete").status_code == 409


def test_service_restart_keeps_everything(tmp_path):
    path = str(tmp_path / "restart.db")
    s = Settings(p_burst=0, p_never_ready=0)
    c1 = TestClient(create_app(path, s))
    job = c1.post("/jobs", json=BODY).json()
    c1.post("/clock/advance", json={"minutes": 9})
    before = (c1.get("/clock").json(), c1.get("/nodes").json(), c1.get(f"/jobs/{job['id']}").json())
    c1.app.state.broker.close()
    c2 = TestClient(create_app(path, s))                               # "restart the service"
    assert (c2.get("/clock").json(), c2.get("/nodes").json(), c2.get(f"/jobs/{job['id']}").json()) == before
    assert c2.post("/jobs", json=BODY).json()["id"] == job["id"]
