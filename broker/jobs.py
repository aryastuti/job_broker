"""Job records: validation, idempotent creation and the lifecycle state machine."""
import sqlite3

from .config import OUTCOMES, PRIORITY_RANK, VALID_GPUS

QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED = "QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED"

# The only legal moves. Terminal states have no entries, so they can never change.
ALLOWED = {
    QUEUED: {RUNNING, CANCELLED},
    RUNNING: {SUCCEEDED, FAILED, CANCELLED},
    SUCCEEDED: set(),
    FAILED: set(),
    CANCELLED: set(),
}
TERMINAL = {SUCCEEDED, FAILED, CANCELLED}


class ValidationError(ValueError):
    pass


class NotFound(LookupError):
    pass


class InvalidTransition(ValueError):
    pass


def validate(team, gpus, estimated_minutes, priority, outcome="succeeded", actual_minutes=None):
    if not isinstance(team, str) or not team.strip():
        raise ValidationError("team is required")
    if gpus not in VALID_GPUS:
        raise ValidationError(f"gpus must be one of {VALID_GPUS}, got {gpus!r}")
    if not isinstance(estimated_minutes, (int, float)) or estimated_minutes <= 0:
        raise ValidationError("estimated_minutes must be > 0")
    if priority not in PRIORITY_RANK:
        raise ValidationError(f"priority must be one of {tuple(PRIORITY_RANK)}")
    if outcome not in OUTCOMES:
        raise ValidationError(f"outcome must be one of {OUTCOMES}")
    if actual_minutes is not None and actual_minutes <= 0:
        raise ValidationError("actual_minutes must be > 0")


def create_job(conn, now, team, gpus, estimated_minutes, priority="normal", idempotency_key=None,
               actual_minutes=None, outcome="succeeded"):
    """Insert a QUEUED job. Returns (row, created). Same (team, key) returns the original job."""
    validate(team, gpus, estimated_minutes, priority, outcome, actual_minutes)
    team = team.strip()
    if idempotency_key is not None:
        existing = _by_key(conn, team, idempotency_key)
        if existing:
            return existing, False
    try:
        cur = conn.execute(
            "INSERT INTO jobs(team,gpus,estimated_minutes,priority,idempotency_key,state,submitted_at,"
            "sim_actual_minutes,sim_outcome) VALUES (?,?,?,?,?,?,?,?,?)",
            (team, gpus, estimated_minutes, priority, idempotency_key, QUEUED, now, actual_minutes, outcome),
        )
    except sqlite3.IntegrityError:
        # A concurrent request inserted the same key first: the UNIQUE constraint is the real guard.
        return _by_key(conn, team, idempotency_key), False
    return get_job(conn, cur.lastrowid), True


def _by_key(conn, team, key):
    return conn.execute("SELECT * FROM jobs WHERE team=? AND idempotency_key=?", (team, key)).fetchone()


def get_job(conn, job_id):
    row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise NotFound(f"job {job_id} not found")
    return row


def transition(conn, job_id, new_state, now, **fields):
    """Move a job to new_state if the state machine allows it. The only writer of jobs.state."""
    job = get_job(conn, job_id)
    if new_state not in ALLOWED[job["state"]]:
        raise InvalidTransition(f"job {job_id}: {job['state']} -> {new_state} is not allowed")
    if new_state == RUNNING:
        fields.update(started_at=now)
    if new_state in TERMINAL:
        fields.update(finished_at=now)
    cols = ", ".join(f"{k}=?" for k in fields)
    # "AND state=?" makes the move atomic: if the state changed under us, no row matches.
    cur = conn.execute(f"UPDATE jobs SET state=?, {cols} WHERE id=? AND state=?",
                       (new_state, *fields.values(), job_id, job["state"]))
    if cur.rowcount != 1:
        raise InvalidTransition(f"job {job_id} changed state concurrently")
    return get_job(conn, job_id)
