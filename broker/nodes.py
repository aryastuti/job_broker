"""Node lifecycle: STARTING -> READY -> TERMINATED (or FAILED if it never becomes ready)."""
from . import provider as prov

STARTING, READY, TERMINATED, FAILED = "STARTING", "READY", "TERMINATED", "FAILED"
ALIVE = (STARTING, READY)


class NodeManager:
    def __init__(self, conn, provider, settings):
        self.conn, self.provider, self.s = conn, provider, settings

    def alive_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM nodes WHERE state IN ('STARTING','READY')").fetchone()[0]

    def running_count(self, node_id) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM jobs WHERE node_id=? AND state='RUNNING'",
                                 (node_id,)).fetchone()[0]

    def mark_idle_if_empty(self, node_id, at):
        """Called whenever a job leaves a node: start the idle timer if nothing else runs there."""
        if self.running_count(node_id) == 0:
            self.conn.execute("UPDATE nodes SET idle_since=? WHERE id=? AND state='READY'", (at, node_id))

    def refresh_starting(self, now):
        """Ask the provider about nodes still starting; mark them READY or FAILED."""
        for n in self.conn.execute("SELECT * FROM nodes WHERE state='STARTING'").fetchall():
            status = self.provider.get_node(n["id"], now)
            if status == prov.READY:
                t = self.provider.event_time(n["id"])
                self.conn.execute("UPDATE nodes SET state='READY', ready_at=?, idle_since=? WHERE id=?",
                                  (t, t, n["id"]))
            elif status == prov.FAILED:
                t = self.provider.event_time(n["id"])    # billed until the provider reported failure
                self.provider.terminate_node(n["id"], t)
                self.conn.execute("UPDATE nodes SET state='FAILED', ended_at=? WHERE id=?", (t, n["id"]))

    def reap_idle(self, now) -> int:
        """Terminate READY nodes with no running job for MORE than the idle timeout."""
        limit = int(self.s.idle_timeout_minutes * 60)
        reaped = 0
        for n in self.conn.execute("SELECT * FROM nodes WHERE state='READY' AND idle_since IS NOT NULL").fetchall():
            if now - n["idle_since"] > limit and self.running_count(n["id"]) == 0:
                self.provider.terminate_node(n["id"], now)
                self.conn.execute("UPDATE nodes SET state='TERMINATED', ended_at=?, idle_since=NULL WHERE id=?",
                                  (now, n["id"]))
                reaped += 1
        return reaped

    def next_event_time(self):
        """Earliest moment a node changes state on its own (ready/failed, or idle timeout)."""
        times = []
        for n in self.conn.execute("SELECT id FROM nodes WHERE state='STARTING'").fetchall():
            times.append(self.provider.event_time(n["id"]))
        limit = int(self.s.idle_timeout_minutes * 60)
        for n in self.conn.execute("SELECT idle_since FROM nodes WHERE state='READY' AND idle_since IS NOT NULL"):
            times.append(n["idle_since"] + limit + 1)    # "more than" N minutes
        return min(times) if times else None
