#!/usr/bin/env python3
"""
SkyMind "city in chaos" (vision Phase 7): one busy city scenario, three chaos events, five setups - same city, same
seeds, same events, same physics (CDP1 group model). Simulation only, NOT PX4.

City   : 12 delivery drones cross a 36 m x 36 m district between vertiports on its edges (all at 3 m, same layer).
Events : drone 0 = MEDICAL drone from the hospital (south edge, "H") to the north edge - declares an emergency (priority);
         drone 1 = LOST SIGNAL from t = 6 s for 4 s (SkyMind sees only its last state, cannot command it);
         drone 2 = LOW BATTERY at t = 7 s: abandons its delivery and flies straight home (unplanned path).
Setups : none     - no SkyMind, straight routes
         cpa_hold - CPA hold (stop & wait), emergency drone never holds
         orca     - the group's ORCA dodge (Python-RVO2), when installed
         skymind  - SkyMind horizontal tactical layer with emergency priority (unequal effort)
         full     - full SkyMind: group SIPP strategic plan + SkyMind tactical layer
Crash mode: drones whose propellers touch (< 0.78 m) fall and stop.

    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python scoreboard/chaos_city.py --seeds 5 --out ~/skymind_recovery/reports/chaos_city
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fleet_scoreboard as fs                                       # noqa: E402

HALF = 18.0
N = 12


def city(seed):
    rng = random.Random(100 + seed)
    starts, goals = [(-HALF, 0.0)], [(HALF, rng.uniform(-3, 3))]          # drone 0: hospital (south edge) -> north edge
    sides = ["N", "S", "E", "W"]

    def edge(side, u):
        return {"N": (HALF, u), "S": (-HALF, u), "E": (u, HALF), "W": (u, -HALF)}[side]
    opposite = {"N": "S", "S": "N", "E": "W", "W": "E"}
    while len(starts) < N:
        side = sides[len(starts) % 4]
        p = edge(side, rng.uniform(-HALF + 3, HALF - 3))
        g = edge(opposite[side], rng.uniform(-HALF + 3, HALF - 3))
        if all(math.dist(p, q) >= 4.0 for q in starts) and all(math.dist(g, q) >= 4.0 for q in goals):
            starts.append(p)
            goals.append(g)
    return starts, goals


SETUPS = [("none", "direct", "none", "sidestep"), ("cpa_hold", "direct", "cpa_hold", "sidestep"),
          ("orca", "direct", "orca", "sidestep"), ("skymind", "direct", "skymind", "sidestep"),
          ("full", "sipp", "skymind", "sidestep"), ("full_v2", "sipp", "orca_prio", "sidestep")]
LABELS = {"none": "No SkyMind", "cpa_hold": "CPA hold (stop & wait)", "orca": "Group ORCA dodge",
          "skymind": "SkyMind tactical", "full": "Full SkyMind (SIPP + tactical)",
          "full_corridor": "Full SkyMind + emergency corridor",
          "full_v2": "Full SkyMind v2 (SIPP + priority ORCA)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--record-seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    chaos = {"emergency": {0}, "lost": (1, 6.0, 4.0), "lowbat": (2, 7.0)}
    rows, replay = [], {}
    for seed in range(1, a.seeds + 1):
        starts, goals = city(seed)
        horizon = 2 * HALF / fs.SPEED * 2.5 + 10
        plans = {pm: fs.make_plan(pm, starts, goals, horizon_s=horizon) for pm in ("direct", "sipp")}
        for key, pm, method, emode in SETUPS:
            if method == "orca" and fs.rvo2 is None:
                continue
            plan, dtp, ct = plans[pm]
            rec = [] if seed == a.record_seed else None
            r = fs.run(method, copy.deepcopy(plan), dtp, list(goals), seed, chaos=dict(chaos, emergency_mode=emode), record=rec,
                       crash=True)
            ev = r.pop("events")
            r.update(setup=key, label=LABELS[key], seed=seed, plan=pm, method=method, emergency_mode=emode)
            rows.append(r)
            print(f"seed {seed} {LABELS[key]:32s} collisions {r['collision_pairs']:2d} crashed {r['crashed']:2d} "
                  f"near {r['near_miss_pairs']:2d} min {r['min_sep_m']:5.2f} m arrived {r['arrived']:2d}/{N} "
                  f"wait {r['mean_wait_s']:5.2f} s emergency delay {r['emergency_delay_s']}", flush=True)
            if rec is not None:
                replay[key] = dict(label=LABELS[key], frames=rec, events=ev, metrics={k: v for k, v in r.items()})
        if seed == a.record_seed:
            replay_meta = dict(starts=starts, goals=goals, half=HALF, roles={"0": "medical", "1": "lost_signal", "2": "low_battery"},
                               chaos=dict(emergency=0, lost=[1, 6.0, 4.0], lowbat=[2, 7.0]),
                               collision_m=fs.COLLISION_M, near_miss_m=fs.NEAR_MISS_M, frame_dt=0.2,
                               note="Simulation (CDP1 group physics model + SkyMind cpa_math), not PX4. x = North, y = East.")
    with open(os.path.join(a.out, "chaos_city.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(meta=replay_meta, setups=replay), open(os.path.join(a.out, "chaos_city_replay.json"), "w"),
              separators=(",", ":"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
