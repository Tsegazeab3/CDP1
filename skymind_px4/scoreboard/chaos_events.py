#!/usr/bin/env python3
"""
SkyMind chaos events (vision Phase 7) + emergency priority (vision Phase 4) - fleet simulation, NOT PX4.
Same physics/plans as fleet_scoreboard.py (CDP1 group code + SkyMind cpa_math).

  emergency : drone 0 declares a medical emergency. Compared: SkyMind tactical with equal effort vs with emergency
              priority (the emergency drone keeps its path, the other drone of each pair takes the full sidestep).
  lost      : drone 0's telemetry freezes for 3 s just before the conflict; SkyMind dead-reckons it from the last
              velocity and cannot send it new commands.
  lowbat    : drone 0 abandons its mission at t = 4 s and flies straight back to its start (unplanned path)

    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python scoreboard/chaos_events.py --out ~/skymind_recovery/reports/chaos
"""
import argparse
import copy
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fleet_scoreboard as fs                                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="4,8")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for n in [int(x) for x in a.sizes.split(",")]:
        for seed in range(1, a.seeds + 1):
            starts, goals = fs.scenario("swap", n, seed)
            longest = max(math.dist(s, g) for s, g in zip(starts, goals))
            plans = {pm: fs.make_plan(pm, starts, goals, horizon_s=longest / fs.SPEED * 2.5 + 10) for pm in ("straight", "sipp")}
            t_cross = longest / 2 / fs.SPEED
            cases = [
                ("emergency", "straight", "skymind", "equal effort", {}),
                ("emergency", "straight", "skymind", "emergency priority", {"emergency": {0}}),
                ("emergency", "straight", "cpa_hold", "emergency never holds", {"emergency": {0}}),
                ("lost", "straight", "none", "no tactical", {"lost": (0, max(0.0, t_cross - 4.0), 3.0)}),
                ("lost", "straight", "cpa_hold", "CPA hold", {"lost": (0, max(0.0, t_cross - 4.0), 3.0)}),
                ("lost", "straight", "skymind", "SkyMind (dead reckoning)", {"lost": (0, max(0.0, t_cross - 4.0), 3.0)}),
                ("lowbat", "sipp", "none", "SIPP plan only", {"lowbat": (0, 4.0)}),
                ("lowbat", "sipp", "skymind", "SIPP + SkyMind tactical", {"lowbat": (0, 4.0)}),
            ]
            for event, pm, method, label, chaos in cases:
                plan, dtp, _ = plans[pm]
                r = fs.run(method, copy.deepcopy(plan), dtp, list(goals), seed, chaos=chaos)
                r.update(event=event, plan=pm, method=method, variant=label, seed=seed)
                rows.append(r)
                print(f"N={n} seed {seed} {event:9s} {label:26s} min sep {r['min_sep_m']:5.2f}  collisions "
                      f"{r['collision_pairs']:2d}  arrived {r['arrived']}/{n}  emergency delay {r.get('emergency_delay_s')} "
                      f"path {r.get('emergency_path_m')}", flush=True)
    with open(os.path.join(a.out, "chaos.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(os.path.join(a.out, "chaos.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
