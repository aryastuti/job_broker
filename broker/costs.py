"""Cost report per team for a time window. Attribution rule (DESIGN.md section 7):

  * The whole node bill goes to the team that owns the node (nodes are never shared across teams).
  * job_cost  = GPU-hours the team's jobs used x the node's price per GPU-hour.
  * idle_cost = node bill - job_cost: unused GPUs, idle time, boot time, failed launches,
                and the 10-minute minimum top-up. Finance sees who is paying for waste.
  * Billing is per second from launch, with a 10-minute minimum per node. The minimum is
    modelled as billed time that extends past termination, so it lands in whichever window
    contains that time. A window only counts the seconds that fall inside it.
"""
from .config import MIN_BILLED_SECONDS


def _overlap(a_start, a_end, w_start, w_end):
    return max(0, min(a_end, w_end) - max(a_start, w_start))


def cost_report(conn, now, t_from, t_to):
    teams = {}

    def row(team):
        return teams.setdefault(team, {"gpu_hours": 0.0, "job_cost": 0.0, "node_cost": 0.0})

    price_per_gpu_hour = {}
    for n in conn.execute("SELECT * FROM nodes").fetchall():
        end = n["ended_at"] if n["ended_at"] is not None else now
        billed_end = max(end, n["launched_at"] + MIN_BILLED_SECONDS)
        seconds = _overlap(n["launched_at"], billed_end, t_from, t_to)
        row(n["team"])["node_cost"] += seconds / 3600 * n["price_per_hour"]
        price_per_gpu_hour[n["id"]] = n["price_per_hour"] / n["gpus"]

    for j in conn.execute("SELECT * FROM jobs WHERE started_at IS NOT NULL").fetchall():
        end = j["finished_at"] if j["finished_at"] is not None else now
        gpu_hours = j["gpus"] * _overlap(j["started_at"], end, t_from, t_to) / 3600
        r = row(j["team"])
        r["gpu_hours"] += gpu_hours
        r["job_cost"] += gpu_hours * price_per_gpu_hour[j["node_id"]]

    report = {}
    for team, r in sorted(teams.items()):
        idle = max(0.0, r["node_cost"] - r["job_cost"])
        report[team] = {
            "gpu_hours": round(r["gpu_hours"], 4),
            "job_cost": round(r["job_cost"], 4),
            "idle_cost": round(idle, 4),
            "node_cost": round(r["node_cost"], 4),
            "idle_share": round(idle / r["node_cost"], 4) if r["node_cost"] else 0.0,
        }
    total = {k: round(sum(t[k] for t in report.values()), 4) for k in ("gpu_hours", "job_cost", "idle_cost", "node_cost")}
    total["idle_share"] = round(total["idle_cost"] / total["node_cost"], 4) if total["node_cost"] else 0.0
    return {"teams": report, "total": total}
