"""Fake cloud provider.

The broker only uses launch_node / terminate_node / get_node / event_time, so swapping in a
real provider would not touch the scheduler. All state is in SQLite (the provider's nodes are
still "alive and billing" after a service restart) and all randomness comes from a seed plus
a persisted attempt counter, so runs are deterministic and restart-safe.
"""
import random
import sqlite3

from .config import NODE_TYPES, Settings

STARTING, READY, FAILED, TERMINATED = "STARTING", "READY", "FAILED", "TERMINATED"


class CapacityUnavailable(Exception):
    """The provider has no machines to give right now."""


class FakeProvider:
    def __init__(self, conn: sqlite3.Connection, settings: Settings):
        self.conn, self.s = conn, settings

    # -- persisted counters ------------------------------------------------------------------
    def _get(self, key, default):
        row = self.conn.execute("SELECT value FROM sim_state WHERE key=?", (key,)).fetchone()
        return float(row[0]) if row else default

    def _set(self, key, value):
        self.conn.execute("INSERT INTO sim_state(key,value) VALUES(?,?) "
                          "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    # -- API used by the broker --------------------------------------------------------------
    def launch_node(self, node_type: str, now: int) -> str:
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type {node_type}")
        attempt = int(self._get("prov_attempts", 0)) + 1
        self._set("prov_attempts", attempt)
        rng = random.Random(f"{self.s.provider_seed}:{attempt}")  # same attempt number, same dice
        # Failures come in bursts: once one starts, every launch fails until it ends.
        if now < self._get("prov_burst_until", 0):
            raise CapacityUnavailable("capacity burst in progress")
        if rng.random() < self.s.p_burst:
            lo, hi = self.s.burst_minutes
            self._set("prov_burst_until", now + int(rng.uniform(lo, hi) * 60))
            raise CapacityUnavailable("capacity burst started")
        node_id = f"node-{int(self._get('prov_nodes', 0)) + 1}"
        self._set("prov_nodes", int(self._get("prov_nodes", 0)) + 1)
        ready_at = fail_at = None
        if rng.random() < self.s.p_never_ready:   # never ready; provider reports failure later
            fail_at = now + int(self.s.never_ready_report_minutes * 60)
        else:
            lo, hi = self.s.ready_minutes
            ready_at = now + int(rng.uniform(lo, hi) * 60)
        self.conn.execute("INSERT INTO provider_nodes(id,node_type,launched_at,ready_at,fail_at) "
                          "VALUES(?,?,?,?,?)", (node_id, node_type, now, ready_at, fail_at))
        return node_id

    def terminate_node(self, node_id: str, at: int) -> None:
        self.conn.execute("UPDATE provider_nodes SET terminated_at=? WHERE id=? AND terminated_at IS NULL",
                          (at, node_id))

    def get_node(self, node_id: str, now: int) -> str:
        n = self.conn.execute("SELECT * FROM provider_nodes WHERE id=?", (node_id,)).fetchone()
        if n["terminated_at"] is not None and n["terminated_at"] <= now:
            return FAILED if n["fail_at"] is not None else TERMINATED
        if n["fail_at"] is not None:
            return FAILED if now >= n["fail_at"] else STARTING
        return READY if now >= n["ready_at"] else STARTING

    def event_time(self, node_id: str) -> int:
        """When this node will next change state by itself (ready, or reported failed)."""
        n = self.conn.execute("SELECT ready_at, fail_at FROM provider_nodes WHERE id=?", (node_id,)).fetchone()
        return n["fail_at"] if n["fail_at"] is not None else n["ready_at"]
