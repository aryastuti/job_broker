"""Replay data/01a_trace.csv under two scheduling policies and print the comparison.

    python scripts/replay_trace.py                 # default settings
    python scripts/replay_trace.py --seed 7        # another provider seed
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from broker.config import Settings          # noqa: E402
from broker.replay import load_trace, replay, run_policies      # noqa: E402
import dataclasses                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="data/01a_trace.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--idle-timeout", type=float, default=10)
    ap.add_argument("--sizing", default="queue_aware", choices=["queue_aware", "smallest"])
    ap.add_argument("--matrix", action="store_true", help="compare policy x node sizing in one table")
    ap.add_argument("--seeds", type=int, default=0, help="compare round_robin vs fifo over seeds 1..N")
    args = ap.parse_args()
    base = Settings(provider_seed=args.seed, idle_timeout_minutes=args.idle_timeout, launch_sizing=args.sizing)

    if args.matrix:
        return matrix(args.trace, base)
    if args.seeds:
        return seeds(args.trace, base, args.seeds)
    results, rows, invalid = run_policies(args.trace, base)
    print(f"trace: {len(rows)} jobs replayed, {len(invalid)} invalid rows skipped")
    for bad in invalid:
        print(f"  line {bad['line']}: {bad['reason']}")
    for name, r in results.items():
        print(f"\n=== policy: {name} ===")
        print(f"{'team':10} {'jobs':>5} {'mean':>7} {'p50':>7} {'p90':>7} {'p99':>7} {'max':>8} {'>10min':>7}   (wait, minutes)")
        for team, w in r["wait_minutes"].items():
            print(f"{team:10} {w['jobs']:>5} {w['mean']:>7.1f} {w['p50']:>7.1f} {w['p90']:>7.1f} {w['p99']:>7.1f} "
                  f"{w['max']:>8.1f} {w['over_10min']:>6.0%}")
        c = r["cost"]
        print(f"{'team':10} {'gpu_hours':>10} {'job_cost':>10} {'idle_cost':>10} {'node_cost':>10} {'idle%':>6}")
        for team, v in {**c["teams"], "TOTAL": c["total"]}.items():
            print(f"{team:10} {v['gpu_hours']:>10.1f} {v['job_cost']:>10.2f} {v['idle_cost']:>10.2f} "
                  f"{v['node_cost']:>10.2f} {v['idle_share']:>6.0%}")
        n = r["nodes"]
        print(f"nodes launched={n['launched']} never_ready={n['never_ready']} launch_failures={n['launch_failures']} "
              f"peak_alive={n['peak_alive']} utilisation={n['utilisation']:.0%} never_started={r['jobs']['never_started']}")


def seeds(trace, base, n):
    """Is the policy difference real or just one lucky provider seed?"""
    rows, _ = load_trace(trace)
    print("wait minutes (vision p50 / platform p90 / forecast p90) and total node cost, per provider seed")
    print(f"{'seed':>4} | {'round_robin':^28} | {'fifo':^28}")
    for seed in range(1, n + 1):
        cells = []
        for policy in ("round_robin", "fifo"):
            r = replay(rows, dataclasses.replace(base, provider_seed=seed, policy=policy))
            w = r["wait_minutes"]
            cells.append(f"{w['vision']['p50']:4.0f} {w['platform']['p90']:5.0f} {w['forecast']['p90']:5.0f}  ${r['cost']['total']['node_cost']:6.0f}")
        print(f"{seed:>4} | {cells[0]:^28} | {cells[1]:^28}")


def matrix(trace, base):
    rows, _ = load_trace(trace)
    teams = ["vision", "speech", "nlp", "forecast", "platform", "ALL"]
    print("wait minutes, p50/p90 per team | total node cost | idle share | utilisation | nodes launched")
    print(f"{'sizing':12} {'policy':12} | " + " ".join(f"{t:>9}" for t in teams) + " |   cost  idle%  util nodes")
    for sizing in ("smallest", "queue_aware"):
        for policy in ("round_robin", "fifo"):
            r = replay(rows, dataclasses.replace(base, launch_sizing=sizing, policy=policy))
            w, c = r["wait_minutes"], r["cost"]["total"]
            print(f"{sizing:12} {policy:12} | " + " ".join(f"{w[t]['p50']:4.0f}/{w[t]['p90']:<4.0f}" for t in teams)
                  + f" | {c['node_cost']:6.0f} {c['idle_share']:5.0%} {r['nodes']['utilisation']:5.0%} {r['nodes']['launched']:5}")


if __name__ == "__main__":
    main()
