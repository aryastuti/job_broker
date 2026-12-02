"""SQLite connection and schema. All times are integer seconds of simulated UTC epoch."""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS sim_state (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    estimated_minutes INTEGER NOT NULL,
    priority TEXT NOT NULL,
    idempotency_key TEXT,
    state TEXT NOT NULL,
    submitted_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    node_id TEXT,
    sim_actual_minutes REAL,          -- simulation only: when the simulator ends the job
    sim_outcome TEXT NOT NULL DEFAULT 'succeeded',
    planned_end INTEGER,
    UNIQUE (team, idempotency_key)    -- NULL keys are distinct, so keyless jobs never collide
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    team TEXT NOT NULL,               -- owner: only this team's jobs run here
    node_type TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    price_per_hour REAL NOT NULL,
    state TEXT NOT NULL,              -- STARTING | READY | TERMINATED | FAILED
    launched_at INTEGER NOT NULL,     -- billing starts here
    ready_at INTEGER,
    idle_since INTEGER,               -- set while READY with no running job
    ended_at INTEGER                  -- billing stops here (before the 10 min minimum)
);
CREATE TABLE IF NOT EXISTS launch_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at INTEGER NOT NULL, team TEXT NOT NULL, node_type TEXT NOT NULL,
    ok INTEGER NOT NULL, node_id TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS provider_nodes (
    id TEXT PRIMARY KEY,
    node_type TEXT NOT NULL,
    launched_at INTEGER NOT NULL,
    ready_at INTEGER,                 -- NULL for a node that will never become ready
    fail_at INTEGER,                  -- set for a node that will never become ready
    terminated_at INTEGER
);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    # check_same_thread=False: FastAPI runs sync handlers in a thread pool;
    # the Broker serialises access with one lock.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if path != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn
