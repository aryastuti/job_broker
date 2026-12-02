"""Scheduling pass: decide which queued jobs start where, and when to launch nodes.

Rules (see DESIGN.md section 4):
  * A node belongs to one team; a job only ever runs on its own team's nodes (tenant isolation).
  * Fairness: teams take turns (round-robin). Inside a team: priority, then oldest first.
    policy="fifo" is the comparison baseline: one global queue ordered by priority then age.
  * Placement: best fit = READY node with the fewest free GPUs that still fits the job.
  * If nothing fits: wait for a STARTING node of the team that has room, else launch a node
    (if fewer than max_nodes are alive and not backing off). Its size is queue-aware by default:
    the job plus the team's other waiting demand, up to 8 GPUs (see _launch_size).
  * Provider failure: the job stays queued; launches pause with exponential backoff.
"""
from . import jobs
from .config import NODE_TYPES, PRIORITY_RANK, node_type_for
from .provider import CapacityUnavailable

PLACED, LAUNCHED, CLAIMED, BLOCKED = "placed", "launched", "claimed", "blocked"


class Scheduler:
    def __init__(self, conn, provider, nodes, settings):
        self.conn, self.provider, self.nodes, self.s = conn, provider, nodes, settings

    # -- persisted scheduler state ---------------------------------------------------------
    def _get(self, key, default=0):
        row = self.conn.execute("SELECT value FROM sim_state WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def _set(self, key, value):
        self.conn.execute("INSERT INTO sim_state(key,value) VALUES(?,?) "
                          "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    def backoff_until(self) -> int:
        return int(self._get("backoff_until", 0))

    # -- the pass ----------------------------------------------------------------------------
    def run(self, now: int) -> None:
        queued = self.conn.execute("SELECT * FROM jobs WHERE state='QUEUED'").fetchall()
        if not queued:
            return
        queued.sort(key=lambda j: (PRIORITY_RANK[j["priority"]], j["submitted_at"], j["id"]))
        groups: dict[str, list] = {}
        for j in queued:
            groups.setdefault(j["team"] if self.s.policy == "round_robin" else "*", []).append(j)

        self._now = now
        self._free = {}        # READY node id -> free GPUs
        self._starting = {}    # STARTING node id -> GPUs not yet claimed by a waiting job
        self._owner = {}
        for n in self.conn.execute("SELECT * FROM nodes WHERE state IN ('READY','STARTING')").fetchall():
            self._owner[n["id"]] = n["team"]
            if n["state"] == "READY":
                self._free[n["id"]] = n["gpus"] - self._used(n["id"])
            else:
                self._starting[n["id"]] = n["gpus"]

        # GPUs the team still wants that are not yet placed or claimed (used to size new nodes)
        self._demand = {}
        for j in queued:
            self._demand[j["team"]] = self._demand.get(j["team"], 0) + j["gpus"]

        done = set()
        progress = True
        while progress:
            progress = False
            for key in self._turn_order(sorted(groups)):
                for job in groups[key]:
                    if job["id"] in done:
                        continue
                    result = self._try(job)
                    if result in (PLACED, LAUNCHED, CLAIMED):
                        done.add(job["id"])
                        self._demand[job["team"]] -= job["gpus"]
                    if result in (PLACED, LAUNCHED):
                        progress = True
                        self._set("rr_last", job["team"])
                        break                        # one placement per turn, then the next team

    def _turn_order(self, keys):
        """Teams in rotation, starting just after the team served last."""
        last = self._get("rr_last", "")
        after = [k for k in keys if k > last]
        return after + [k for k in keys if k <= last]

    def _used(self, node_id) -> int:
        return self.conn.execute("SELECT COALESCE(SUM(gpus),0) FROM jobs WHERE node_id=? AND state='RUNNING'",
                                 (node_id,)).fetchone()[0]

    def _try(self, job):
        now, team, gpus = self._now, job["team"], job["gpus"]
        # 1. best fit among the team's READY nodes
        fits = [(free, nid) for nid, free in self._free.items() if self._owner[nid] == team and free >= gpus]
        if fits:
            _, nid = min(fits)
            self._free[nid] -= gpus
            minutes = job["sim_actual_minutes"] or job["estimated_minutes"]
            jobs.transition(self.conn, job["id"], jobs.RUNNING, now, node_id=nid,
                            planned_end=now + int(round(minutes * 60)))
            self.conn.execute("UPDATE nodes SET idle_since=NULL WHERE id=?", (nid,))
            return PLACED
        # 2. a node of this team that is already starting has room: wait for it, don't launch another
        for nid in sorted(self._starting):
            if self._owner[nid] == team and self._starting[nid] >= gpus:
                self._starting[nid] -= gpus
                return CLAIMED
        # 3. launch a new node, sized by _launch_size (queue-aware by default)
        if self.nodes.alive_count() >= self.s.max_nodes or now < self.backoff_until():
            return BLOCKED
        return self._launch(job)

    def _launch_size(self, job) -> int:
        """GPUs the new node should offer. "smallest": just this job. "queue_aware": also cover the
        team's other waiting demand that no existing/starting node of the team can absorb, so a
        burst of small jobs gets a few big nodes instead of many 1-GPU nodes (the node cap is the
        scarce resource, not GPU price)."""
        if self.s.launch_sizing == "smallest":
            return job["gpus"]
        team = job["team"]
        spare = sum(f for nid, f in self._free.items() if self._owner[nid] == team)
        spare += sum(f for nid, f in self._starting.items() if self._owner[nid] == team)
        return min(8, max(job["gpus"], self._demand[team] - spare))

    def _launch(self, job):
        now, team = self._now, job["team"]
        node_type = node_type_for(self._launch_size(job))
        capacity, price = NODE_TYPES[node_type]
        try:
            nid = self.provider.launch_node(node_type, now)
        except CapacityUnavailable as e:
            failures = int(self._get("launch_failures", 0)) + 1
            wait = min(self.s.backoff_base_minutes * 2 ** (failures - 1), self.s.backoff_max_minutes)
            self._set("launch_failures", failures)
            self._set("backoff_until", now + int(wait * 60))
            self.conn.execute("INSERT INTO launch_attempts(at,team,node_type,ok,error) VALUES(?,?,?,0,?)",
                              (now, team, node_type, str(e)))
            return BLOCKED                  # the job stays QUEUED; nothing else is affected
        self._set("launch_failures", 0)
        self.conn.execute("INSERT INTO nodes(id,team,node_type,gpus,price_per_hour,state,launched_at) "
                          "VALUES(?,?,?,?,?,'STARTING',?)", (nid, team, node_type, capacity, price, now))
        self.conn.execute("INSERT INTO launch_attempts(at,team,node_type,ok,node_id) VALUES(?,?,?,1,?)",
                          (now, team, node_type, nid))
        self._owner[nid] = team
        self._starting[nid] = capacity - job["gpus"]     # this job takes its share
        return LAUNCHED
