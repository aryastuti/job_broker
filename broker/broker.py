"""The Broker: public operations on top of jobs, nodes, scheduler, provider and clock.

Every public method runs under one lock and one SQLite transaction, so a crash can never leave
half an update behind. Time only moves when advance()/advance_to() is called.
"""
import threading

from . import jobs
from .clock import DEFAULT_START, Clock, iso
from .costs import cost_report
from .config import PRIORITY_RANK, Settings
from .db import connect
from .nodes import NodeManager
from .provider import FakeProvider
from .scheduler import Scheduler

END_STATE = {"succeeded": jobs.SUCCEEDED, "failed": jobs.FAILED, "cancelled": jobs.CANCELLED}


class Broker:
    def __init__(self, db_path=":memory:", settings=None, start_time=DEFAULT_START):
        self.s = settings or Settings()
        self.conn = connect(db_path)
        self.clock = Clock(self.conn, start_time)
        self.provider = FakeProvider(self.conn, self.s)
        self.nodes = NodeManager(self.conn, self.provider, self.s)
        self.scheduler = Scheduler(self.conn, self.provider, self.nodes, self.s)
        self.lock = threading.RLock()

    def close(self):
        self.conn.close()

    # ---- jobs -------------------------------------------------------------------------------
    def submit(self, team, gpus, estimated_minutes, priority="normal", idempotency_key=None,
               actual_minutes=None, outcome="succeeded"):
        """Returns (job, created). A repeated (team, idempotency_key) returns the original job."""
        with self.lock, self.conn:
            job, created = jobs.create_job(self.conn, self.clock.now, team, gpus, estimated_minutes, priority,
                                           idempotency_key, actual_minutes, outcome)
            if created:
                self._process()
            return self._job(job["id"]), created

    def get_job(self, job_id):
        with self.lock:
            return self._job(job_id)

    def cancel(self, job_id):
        with self.lock, self.conn:
            job = jobs.get_job(self.conn, job_id)
            if job["state"] == jobs.RUNNING:
                self._end_job(job, jobs.CANCELLED, self.clock.now)
            else:
                jobs.transition(self.conn, job_id, jobs.CANCELLED, self.clock.now)  # only legal from QUEUED
            self._process()
            return self._job(job_id)

    def complete(self, job_id, outcome="succeeded"):
        """A client reports that a running job finished (the other way to end a job is the clock)."""
        with self.lock, self.conn:
            if outcome not in END_STATE:
                raise jobs.ValidationError(f"outcome must be one of {tuple(END_STATE)}")
            self._end_job(jobs.get_job(self.conn, job_id), END_STATE[outcome], self.clock.now)
            self._process()
            return self._job(job_id)

    # ---- time -------------------------------------------------------------------------------
    def advance(self, minutes):
        return self.advance_to(self.clock.now + int(minutes * 60))

    def advance_to(self, t):
        with self.lock, self.conn:
            if t < self.clock.now:
                raise ValueError("simulated time cannot go backwards")
            while True:
                nxt = self._next_event()
                if nxt is None or nxt > t:
                    break
                self.clock.set(max(nxt, self.clock.now))
                self._process()
                after = self._next_event()
                if after is not None and after <= self.clock.now:
                    raise RuntimeError("clock is stuck: an event is due but was not handled")
            self.clock.set(t)
            return t

    def run_until_quiet(self):
        """Run until no event is pending: every job finished and every node reaped."""
        with self.lock:
            while (nxt := self._next_event()) is not None:
                self.advance_to(nxt)

    # ---- queries ----------------------------------------------------------------------------
    @property
    def now(self):
        return self.clock.now

    def queue(self):
        with self.lock:
            rows = self.conn.execute("SELECT * FROM jobs WHERE state='QUEUED'").fetchall()
            rows.sort(key=lambda j: (PRIORITY_RANK[j["priority"]], j["submitted_at"], j["id"]))
            out = {}
            for r in rows:
                out.setdefault(r["team"], []).append(self._fmt(r))
            return out

    def list_nodes(self, include_ended=False):
        with self.lock:
            sql = "SELECT * FROM nodes" + ("" if include_ended else " WHERE state IN ('STARTING','READY')")
            result = []
            for n in self.conn.execute(sql + " ORDER BY launched_at, id").fetchall():
                running = self.conn.execute("SELECT id, gpus FROM jobs WHERE node_id=? AND state='RUNNING'",
                                            (n["id"],)).fetchall()
                result.append({"id": n["id"], "team": n["team"], "type": n["node_type"], "gpus": n["gpus"],
                               "state": n["state"], "launched_at": iso(n["launched_at"]),
                               "ready_at": iso(n["ready_at"]), "ended_at": iso(n["ended_at"]),
                               "free_gpus": n["gpus"] - sum(r["gpus"] for r in running),
                               "running_jobs": [r["id"] for r in running]})
            return result

    def all_jobs(self):
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM jobs ORDER BY id").fetchall()]

    def cost_report(self, t_from=None, t_to=None):
        """Cost per team for [t_from, t_to). Defaults: from the beginning until now."""
        with self.lock:
            return cost_report(self.conn, self.now, 0 if t_from is None else t_from,
                               self.now if t_to is None else t_to)

    def launch_attempts(self):
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM launch_attempts ORDER BY id").fetchall()]

    # ---- internals --------------------------------------------------------------------------
    def _job(self, job_id):
        return self._fmt(jobs.get_job(self.conn, job_id))

    @staticmethod
    def _fmt(r):
        wait = None if r["started_at"] is None else r["started_at"] - r["submitted_at"]
        return {"id": r["id"], "team": r["team"], "gpus": r["gpus"], "estimated_minutes": r["estimated_minutes"],
                "priority": r["priority"], "idempotency_key": r["idempotency_key"], "state": r["state"],
                "submitted_at": iso(r["submitted_at"]), "started_at": iso(r["started_at"]),
                "finished_at": iso(r["finished_at"]), "node_id": r["node_id"], "wait_seconds": wait}

    def _end_job(self, job, state, at):
        jobs.transition(self.conn, job["id"], state, at)
        if job["node_id"]:
            self.nodes.mark_idle_if_empty(job["node_id"], at)

    def _next_event(self):
        times = [r[0] for r in self.conn.execute(
            "SELECT planned_end FROM jobs WHERE state='RUNNING' AND planned_end IS NOT NULL")]
        n = self.nodes.next_event_time()
        if n is not None:
            times.append(n)
        b = self.scheduler.backoff_until()
        if b > self.clock.now and self.conn.execute("SELECT 1 FROM jobs WHERE state='QUEUED' LIMIT 1").fetchone():
            times.append(b)          # retry the launch when the backoff ends
        return min(times) if times else None

    def _process(self):
        """Handle everything due at the current time. Order matters: finish jobs, update nodes,
        schedule (so a node that just freed up is reused), then reap what is still idle."""
        now = self.clock.now
        for j in self.conn.execute("SELECT * FROM jobs WHERE state='RUNNING' AND planned_end<=? "
                                   "ORDER BY planned_end, id", (now,)).fetchall():
            self._end_job(j, END_STATE[j["sim_outcome"]], j["planned_end"])
        self.nodes.refresh_starting(now)
        self.scheduler.run(now)
        if self.nodes.reap_idle(now):
            self.scheduler.run(now)   # a freed node slot may let another team launch
