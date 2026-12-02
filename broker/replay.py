"""Replay a trace CSV through the Broker on the simulated clock (no sleeping: runs in seconds)."""
import csv
import dataclasses
from datetime import datetime, timezone

from .broker import Broker
from .config import PRIORITY_RANK, VALID_GPUS, Settings


def parse_ts(text: str) -> int:
    """Timezone-aware parse -> UTC epoch seconds. No timezone means UTC (the spec says so)."""
    dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def load_trace(path):
    """Returns (valid_rows, invalid_rows). Duplicates are kept: with no client key we cannot
    tell a retry from a genuinely separate job."""
    valid, invalid = [], []
    with open(path, newline="") as f:
        for line_no, r in enumerate(csv.DictReader(f), start=2):      # line 1 is the header
            try:
                row = dict(line=line_no, ts=parse_ts(r["submitted_at"]), team=r["team"].strip(),
                           gpus=int(r["gpus"]), estimated=int(r["estimated_minutes"]),
                           actual=float(r["actual_minutes"]), priority=r["priority"].strip(),
                           outcome=r["outcome"].strip())
            except (KeyError, ValueError) as e:
                invalid.append({"line": line_no, "reason": f"unparseable: {e}", "row": r})
                continue
            if row["gpus"] not in VALID_GPUS:
                invalid.append({"line": line_no, "reason": f"gpus={row['gpus']} not in {VALID_GPUS}", "row": r})
            elif row["priority"] not in PRIORITY_RANK or row["actual"] <= 0 or row["estimated"] <= 0:
                invalid.append({"line": line_no, "reason": "bad priority or duration", "row": r})
            else:
                valid.append(row)
    valid.sort(key=lambda r: (r["ts"], r["line"]))
    return valid, invalid


def percentile(values, p):
    """Linear-interpolated percentile (p in 0..100) of a list of numbers."""
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def replay(rows, settings: Settings):
    broker = Broker(":memory:", settings, start_time=rows[0]["ts"])
    for r in rows:
        broker.advance_to(r["ts"])
        broker.submit(r["team"], r["gpus"], r["estimated"], r["priority"], actual_minutes=r["actual"],
                      outcome=r["outcome"])
    broker.run_until_quiet()
    return summarise(broker, settings)


def summarise(broker: Broker, settings: Settings):
    jobs = broker.all_jobs()
    waits = {}
    for j in jobs:
        if j["started_at"] is not None:
            waits.setdefault(j["team"], []).append((j["started_at"] - j["submitted_at"]) / 60)
    teams = {}
    for team, w in sorted(waits.items()):
        teams[team] = {"jobs": len(w), "mean": sum(w) / len(w), "p50": percentile(w, 50), "p90": percentile(w, 90),
                       "p99": percentile(w, 99), "max": max(w), "over_10min": sum(x > 10 for x in w) / len(w)}
    all_w = [x for w in waits.values() for x in w]
    teams["ALL"] = {"jobs": len(all_w), "mean": sum(all_w) / len(all_w), "p50": percentile(all_w, 50),
                    "p90": percentile(all_w, 90), "p99": percentile(all_w, 99), "max": max(all_w),
                    "over_10min": sum(x > 10 for x in all_w) / len(all_w)}
    cost = broker.cost_report(0, broker.now + 1)
    nodes = broker.list_nodes(include_ended=True)
    attempts = broker.launch_attempts()
    return {
        "policy": settings.policy,
        "jobs": {"total": len(jobs), "never_started": sum(j["started_at"] is None for j in jobs)},
        "wait_minutes": teams,
        "cost": cost,
        "nodes": {"launched": len(nodes), "never_ready": sum(n["state"] == "FAILED" for n in nodes),
                  "launch_failures": sum(1 for a in attempts if not a["ok"]), "peak_alive": _peak(broker),
                  "utilisation": _utilisation(broker)},
        "finished_at": broker.now,
    }


def _peak(broker):
    events = []
    for n in broker.conn.execute("SELECT launched_at, ended_at FROM nodes").fetchall():
        events += [(n["launched_at"], 1), (n["ended_at"] if n["ended_at"] is not None else broker.now, -1)]
    alive = peak = 0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):
        alive += delta
        peak = max(peak, alive)
    return peak


def _utilisation(broker):
    """Job GPU-hours as a share of GPU-hours paid for (ignoring the 10-minute minimum top-up)."""
    paid = sum(n["gpus"] * ((n["ended_at"] or broker.now) - n["launched_at"]) for n in
               broker.conn.execute("SELECT gpus, launched_at, ended_at FROM nodes").fetchall()) / 3600
    used = broker.cost_report(0, broker.now + 1)["total"]["gpu_hours"]
    return used / paid if paid else 0.0


def run_policies(path, base: Settings, policies=("round_robin", "fifo")):
    rows, invalid = load_trace(path)
    return {p: replay(rows, dataclasses.replace(base, policy=p)) for p in policies}, rows, invalid
