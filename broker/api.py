"""HTTP API (FastAPI). Interactive docs are served at /docs."""
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, Field

from . import jobs
from .broker import Broker
from .clock import iso
from .config import Settings
from rag.retriever import Retriever

DEFAULT_LOGS = Path(__file__).resolve().parent.parent / "data" / "01b_failure_logs.jsonl"


class SubmitJob(BaseModel):
    team: str = Field(min_length=1, examples=["vision"])
    gpus: Literal[1, 2, 4, 8]
    estimated_minutes: int = Field(gt=0)
    priority: Literal["low", "normal", "high"] = "normal"
    idempotency_key: Optional[str] = Field(default=None, description="Same (team, key) returns the same job.")
    # Simulation only: when the simulated clock should end the job (default: estimated_minutes).
    actual_minutes: Optional[float] = Field(default=None, gt=0)
    outcome: Literal["succeeded", "failed", "cancelled"] = "succeeded"


class Complete(BaseModel):
    outcome: Literal["succeeded", "failed", "cancelled"] = "succeeded"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="A free-text question or a pasted failure log.")
    k: int = Field(default=5, ge=1, le=20)


class Advance(BaseModel):
    minutes: float = Field(gt=0)


def _parse_time(text, name):
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(422, f"{name} must be an ISO-8601 timestamp, e.g. 2025-03-03T00:00:00Z")
    return int((dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp())


def create_app(db_path: str = "broker.db", settings: Optional[Settings] = None, broker: Optional[Broker] = None,
               retriever: Optional[Retriever] = None):
    broker = broker or Broker(db_path, settings)
    retriever = retriever or Retriever.from_file(DEFAULT_LOGS)
    app = FastAPI(title="Shared GPU Job Broker", version="1.0")
    app.state.broker = broker

    @app.exception_handler(jobs.NotFound)
    def _not_found(_, e):
        return _error(404, e)

    @app.exception_handler(jobs.InvalidTransition)
    def _conflict(_, e):
        return _error(409, e)

    @app.exception_handler(jobs.ValidationError)
    def _invalid(_, e):
        return _error(422, e)

    @app.post("/jobs", status_code=201)
    def submit(body: SubmitJob, response: Response):
        """Queue a job. Re-sending the same (team, idempotency_key) returns the original job (HTTP 200)."""
        job, created = broker.submit(body.team, body.gpus, body.estimated_minutes, body.priority,
                                     body.idempotency_key, body.actual_minutes, body.outcome)
        if not created:
            response.status_code = 200
        return job

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int):
        return broker.get_job(job_id)

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id: int):
        """Cancel a queued or running job. 409 if it already finished."""
        return broker.cancel(job_id)

    @app.post("/jobs/{job_id}/complete")
    def complete(job_id: int, body: Complete = Complete()):
        """Report that a running job ended (the alternative to letting the simulated clock end it)."""
        return broker.complete(job_id, body.outcome)

    @app.get("/queue")
    def queue():
        """Queued jobs per team, in the order each team's jobs will be started."""
        return broker.queue()

    @app.get("/nodes")
    def list_nodes(include_ended: bool = False):
        return broker.list_nodes(include_ended)

    @app.get("/costs")
    def costs(from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None):
        """GPU-hours and cost per team for [from, to). Defaults to the whole history up to now."""
        t_from = None if from_ is None else _parse_time(from_, "from")
        t_to = None if to is None else _parse_time(to, "to")
        return {"from": iso(0 if t_from is None else t_from), "to": iso(broker.now if t_to is None else t_to),
                **broker.cost_report(t_from, t_to)}

    @app.get("/clock")
    def get_clock():
        return {"now": iso(broker.now)}

    @app.post("/clock/advance")
    def advance(body: Advance):
        """Move simulated time forward; jobs finish, nodes become ready and idle nodes are reaped on the way."""
        broker.advance(body.minutes)
        return {"now": iso(broker.now)}

    @app.post("/retrieval/search")
    def search(body: SearchRequest):
        """Most similar past failures and their resolutions. Secrets in the query are redacted;
        returns an empty list with abstained=true when nothing relevant is known."""
        return retriever.search(body.query, body.k)

    return app


def _error(status, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=status, content={"detail": str(exc)})
