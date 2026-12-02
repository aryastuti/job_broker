"""Simulated clock. The current time lives in the database so a restart resumes where it stopped."""
import sqlite3
from datetime import datetime, timezone

DEFAULT_START = int(datetime(2025, 3, 3, tzinfo=timezone.utc).timestamp())


class Clock:
    def __init__(self, conn: sqlite3.Connection, start: int = DEFAULT_START):
        self.conn = conn
        # INSERT OR IGNORE: on restart the stored time wins over `start`.
        conn.execute("INSERT OR IGNORE INTO sim_state(key, value) VALUES ('now', ?)", (str(start),))
        conn.commit()

    @property
    def now(self) -> int:
        return int(self.conn.execute("SELECT value FROM sim_state WHERE key='now'").fetchone()[0])

    def set(self, t: int) -> None:
        if t < self.now:
            raise ValueError("simulated time cannot go backwards")
        self.conn.execute("UPDATE sim_state SET value=? WHERE key='now'", (str(int(t)),))


def iso(t: int | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t, tz=timezone.utc).isoformat().replace("+00:00", "Z")
