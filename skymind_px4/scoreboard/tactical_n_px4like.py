#!/usr/bin/env python3
"""N-drone tactical layer (tactical_n.py) on the PX4-like x500 simulator (Gazebo x500 physics + PX4 cascade).
Each drone follows a constant-speed straight-leg receipt through the SkyMind setpoint logic (carrot <= 4 m/s,
lead <= 2 m) at 3 m altitude; the tactical layer adds its horizontal displacement to the setpoint.
TRUE minimum 3-D separation is reported. Usage: tactical_n_px4like.py OUTDIR"""
import json, math, os, random, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import px4like_sim as ps
from tactical_n import Drone, TacticalN, OrcaN

SPEED, ALT, DT = 1.5, 3.0, 0.004
GEOMS = {
    "x4_diagonals": [((0, 0), (14, 10)), ((0, 10), (14, 0)), ((14, 0), (0, 10)), ((14, 10), (0, 0))],
    "plus4_headon": [((0, 5), (14, 5)), ((14, 5), (0, 5)), ((7, -2), (7, 12)), ((7, 12), (7, -2))],
    "xcollide2": [((0, 0), (14, 10)), ((0, 10), (14, 0))],
}


def random_geom(n, seed, r=9.0):
    """n drones on a circle of radius r, each flying to a point near the opposite side -> all paths cross the centre."""
    rng = random.Random(seed)
    base = rng.uniform(0, 2 * math.pi)
    out = []
    for k in range(n):
        a = base + 2 * math.pi * k / n + rng.uniform(-0.15, 0.15)
        b = a + math.pi + rng.uniform(-0.35, 0.35)
        out.append(((7 + r * math.cos(a), 5 + r * math.sin(a)), (7 + r * math.cos(b), 5 + r * math.sin(b))))
    return out


def run(legs, tactical, emergency=None, t_max=40.0, record=False):
    n = len(legs)
    start = np.array([[a[0], a[1], -ALT] for a, _ in legs], float)
    goal = np.array([[b[0], b[1], -ALT] for _, b in legs], float)
    L = np.linalg.norm(goal - start, axis=1)
    u = (goal - start) / L[:, None]
    fleet = ps.X500Fleet(start.tolist())
    carrot = start.copy()
    tac = OrcaN(emergency=emergency) if tactical == "orca" else TacticalN(emergency=emergency)
    t, k, min_sep, pair_min, trips, events, rows = 0.0, 0, 1e9, None, 0, [], []
    while t < t_max:
        s = np.minimum(SPEED * (t + 2.0 * 0), L)               # plan progress (m along the leg)
        plan = start + u * s[:, None]
        off_now = np.array([[*tac.offsets.get(i + 1, (0.0, 0.0)), 0.0] for i in range(n)])
        # like skymind_controller: the carrot's 2 m lead limit is measured from the NOMINAL (offset-free) position;
        # measuring it from the displaced vehicle (bug fixed 27 Nov) made the offset compound (9 m detours, 4 m cap)
        carrot = ps.carrot_setpoints(plan, None, fleet.p - off_now, carrot, DT)
        if tactical and k % 12 == 0:                           # ~20 Hz supervisor, like the controller
            ds = [Drone(id=i + 1, pos=tuple(fleet.p[i]), vel=tuple(fleet.v[i]),
                        nominal=(fleet.p[i, 0] - tac.offsets.get(i + 1, (0, 0))[0], fleet.p[i, 1] - tac.offsets.get(i + 1, (0, 0))[1]))
                  for i in range(n)]
            pv = {i + 1: ((u[i, 0] * SPEED, u[i, 1] * SPEED) if s[i] < L[i] else (0.0, 0.0)) for i in range(n)}
            for e in (tac.step(ds, pv, 12 * DT) if tactical == "orca" else tac.step(ds, t, 12 * DT)):
                events.append((round(t, 2),) + e)
        off = np.array([[*tac.offsets.get(i + 1, (0.0, 0.0)), 0.0] for i in range(n)])
        v_ff = np.where((s < L)[:, None], u * SPEED, 0.0); v_ff[:, 2] = np.nan
        fleet.step(DT, carrot + off, v_ff)
        if k % 25 == 0:
            for i in range(n):
                for j in range(i + 1, n):
                    d = float(np.linalg.norm(fleet.p[i] - fleet.p[j]))
                    if d < min_sep:
                        min_sep, pair_min = d, (i + 1, j + 1)
            if record:
                rows.append([round(t, 2)] + [round(float(x), 3) for i in range(n) for x in (fleet.p[i, 0], fleet.p[i, 1])]
                            + [round(float(x), 3) for i in range(n) for x in off[i, :2]])
        t += DT; k += 1
    final_err = np.linalg.norm(fleet.p[:, :2] - goal[:, :2], axis=1)
    return dict(n=n, tactical=tactical, min_sep_m=round(min_sep, 2), closest_pair=pair_min, trips=tac.trips,
                max_final_goal_err_m=round(float(final_err.max()), 2), events=events[:30]), rows


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/skymind_recovery/reports/tactical_n_px4like")
    os.makedirs(out, exist_ok=True)
    cases = [(g, GEOMS[g]) for g in GEOMS] + [(f"random{n}_s{s}", random_geom(n, s)) for n in (4, 6) for s in range(5)]
    res = []
    for name, legs in cases:
        for tac in (False, True, "orca"):
            r, rows = run(legs, tac, record=name in ("x4_diagonals", "plus4_headon"))
            r["case"] = name; res.append(r)
            if rows:
                json.dump(dict(legs=legs, rows=rows), open(f"{out}/{name}_{('orca' if tac == 'orca' else 'tac') if tac else 'none'}_track.json", "w"))
            print(f"{name:16s} n={r['n']} {('ORCA-N  ' if tac == 'orca' else 'TACTICAL') if tac else 'none    '} min_sep {r['min_sep_m']:5.2f} m  pair {r['closest_pair']}  "
                  f"trips {r['trips']:2d}  final goal err {r['max_final_goal_err_m']:.2f} m", flush=True)
    json.dump(res, open(f"{out}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
