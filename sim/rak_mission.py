#!/usr/bin/env python3
"""
RAK operations mission: the whole SkyMind pipeline in one flight on the real Ras Al Khaimah map.

  Stage 1  Requests     nine delivery requests (drone ID, start, destination) from the drone hub east of the HCT campus
  Stage 2  Strategic    the group's D4ORM plan for those requests (receipt_hct10_d4orm.json, drones 1-9: conflict-free)
  Stage 3  Tactical     an emergency medical flight (drone 10, defibrillator to the stadium) gets a PRIORITY clearance
                        that is NOT strategically deconflicted. Its launch time is chosen so that it meets one delivery
                        drone head-on at the same flight level: only the onboard tactical layer can resolve it
                        (--emergency 10: the emergency drone keeps its path, the delivery drone sidesteps)
  Stage 4  Arrival      every drone lands on its checked pad; the controller writes the flight report

The emergency station, the crossing partner and the launch time are SEARCHED, not hand-placed:
  * station and stadium pad: open ground (sim/world_ground.py pad_ok), station ground within 0.3 m of the hub's
    (the controller needs one shared ground level)
  * crossing at 60-120 deg, partner mid-route, partner's other neighbours >= 15 m away around the meeting
  * every OTHER drone stays >= 25 m (same level) / >= 15 m (other level) from the emergency drone the whole time
so exactly ONE conflict exists and it is a clean, single-pair encounter.

    ~/tools/gazebo_terrain_generator/.venv/bin/python sim/rak_mission.py
writes ~/skymind_plans/receipt_rak_ops.json and prints the 'rak_ops' scenario entry for skymind_controller.py.
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from world_ground import Ground  # noqa: E402

WORLD = os.path.expanduser("~/gz_worlds/hct_rak")
OX, OY = -284.0, 588.0                 # Gazebo x (East), y (North) of drone 1's pad = the hub
STADIUM_NE = (210.0, 690.0)            # infield of the athletics track (from the aerial image)
SPEED, ACCEL, DT = 3.0, 1.0, 0.5
DELIVERY_NAMES = {                     # what each request delivers (destinations as seen on the aerial image)
    1: "parcel to the stadium offices",
    2: "pharmacy order to a residential block (south-east)",
    3: "parcel to a home by the southern roundabout",
    4: "documents to the residential area south of the hub",
    5: "spare part to the HCT campus south gate",
    6: "lab samples to the walled compound (east)",
    7: "food order to the eastern roundabout",
    8: "pharmacy order to the residential grid (south)",
    9: "parcel to the southern residential area",
}


def gz(n, e):
    return OX + e, OY + n


def straight_leg(start, goal, t_launch, level, T_end):
    """Hold at the station at `level` until t_launch, fly a trapezoidal-speed straight line, hold at the goal."""
    s, g = np.array(start, float), np.array(goal, float)
    L = float(np.linalg.norm(g - s))
    u = (g - s) / L
    ta = SPEED / ACCEL                                 # accel time
    if L < SPEED * ta:
        raise ValueError("leg too short")
    t_fly = L / SPEED + ta
    rows = []
    t = 0.0
    while t <= T_end + 1e-9:
        tau = t - t_launch
        if tau <= 0:
            d, v = 0.0, 0.0
        elif tau < ta:
            d, v = 0.5 * ACCEL * tau * tau, ACCEL * tau
        elif tau < t_fly - ta:
            d, v = 0.5 * ACCEL * ta * ta + SPEED * (tau - ta), SPEED
        elif tau < t_fly:
            r = t_fly - tau
            d, v = L - 0.5 * ACCEL * r * r, ACCEL * r
        else:
            d, v = L, 0.0
        p = s + u * d
        vv = u * v
        rows.append([round(t, 3), round(float(p[0]), 4), round(float(p[1]), 4), -level,
                     round(float(vv[0]), 4), round(float(vv[1]), 4), 0.0])
        t += DT
    return rows, t_fly


def time_to(dist):
    """time from launch to cover `dist` metres with the trapezoidal profile (cruise part)"""
    ta = SPEED / ACCEL
    da = 0.5 * ACCEL * ta * ta
    return math.sqrt(2 * dist / ACCEL) if dist < da else ta + (dist - da) / SPEED


def seg_intersect(p, p2, q, q2):
    r, s = p2 - p, q2 - q
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den
    u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / den
    return (t, u) if 0 <= t <= 1 and 0 <= u <= 1 else None


def pos_at(rows, t):
    a = np.array(rows)
    return np.array([np.interp(t, a[:, 0], a[:, 1]), np.interp(t, a[:, 0], a[:, 2])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/skymind_plans/receipt_hct10_d4orm.json"))
    ap.add_argument("--out", default=os.path.expanduser("~/skymind_plans/receipt_rak_ops.json"))
    a = ap.parse_args()
    base = json.load(open(a.base))
    g = Ground(WORLD)
    z_hub = g.z(*gz(0, 0))
    plans = {int(k): v for k, v in base["drones"].items() if int(k) <= 9}
    T_plan = max(v["trajectory"][-1][0] for v in plans.values())
    tr = {k: np.array(v["trajectory"]) for k, v in plans.items()}
    times = np.arange(0.0, T_plan + 120.0 + 1e-9, DT)

    def track(k, t):
        r = tr[k]
        return np.stack([np.interp(t, r[:, 0], r[:, 1]), np.interp(t, r[:, 0], r[:, 2])], -1)

    # stadium pad: nearest open-ground point to the infield centre
    goal = None
    for rad in range(0, 60, 2):
        for ang in range(0, 360, 15):
            n = STADIUM_NE[0] + rad * math.cos(math.radians(ang))
            e = STADIUM_NE[1] + rad * math.sin(math.radians(ang))
            if g.pad_ok(*gz(n, e), clear_m=8.0):
                goal = (round(n, 1), round(e, 1))
                break
        if goal:
            break
    if goal is None:
        sys.exit("no open pad found in the stadium")

    best = None
    for n in range(-900, 400, 20):
        for e in range(-600, 1250, 20):
            if math.hypot(n, e) < 150 or math.hypot(n - goal[0], e - goal[1]) < 300:
                continue
            x, y = gz(n, e)
            if not g.pad_ok(x, y, clear_m=8.0) or abs(g.z(x, y) - z_hub) > 0.3:
                continue
            S, G = np.array([n, e], float), np.array(goal, float)
            L = float(np.linalg.norm(G - S))
            if L > 900:
                continue
            for k in plans:
                r = tr[k]
                lvl = plans[k]["level_m"]
                for i in range(0, len(r) - 10, 10):          # 5 s segments
                    p, p2 = r[i, 1:3], r[i + 10, 1:3]
                    if np.linalg.norm(p2 - p) < 1e-3:
                        continue
                    hit = seg_intersect(S, G, p, p2)
                    if not hit:
                        continue
                    X = S + (G - S) * hit[0]
                    t_k = r[i, 0] + (r[i + 10, 0] - r[i, 0]) * hit[1]
                    d1, d2 = G - S, p2 - p
                    ang = math.degrees(math.acos(abs(np.dot(d1, d2)) / np.linalg.norm(d1) / np.linalg.norm(d2)))
                    if ang < 60 or t_k < 60:
                        continue
                    if np.linalg.norm(X - r[0, 1:3]) < 60 or np.linalg.norm(X - r[-1, 1:3]) < 60:
                        continue
                    t_L = t_k - time_to(float(np.linalg.norm(X - S)))
                    if t_L < 30:
                        continue
                    rows, t_fly = straight_leg(S, G, t_L, lvl, times[-1])
                    em = np.array(rows)[:, 1:3]
                    ok = True
                    for j in plans:            # every other drone stays clear of the emergency drone
                        if j == k:
                            continue
                        lim = 25.0 if plans[j]["level_m"] == lvl else 15.0
                        if np.min(np.linalg.norm(track(j, times) - em, axis=1)) < lim:
                            ok = False
                            break
                    if not ok:
                        continue
                    w = (times >= t_k - 15) & (times <= t_k + 15)   # partner's neighbours around the meeting
                    pk = track(k, times[w])
                    if min(np.min(np.linalg.norm(track(j, times[w]) - pk, axis=1)) for j in plans if j != k) < 15:
                        continue
                    score = t_L + t_fly + abs(ang - 90) * 0.5
                    if best is None or score < best["score"]:
                        best = dict(score=score, station=(n, e), k=k, X=X.tolist(), t_k=t_k, t_L=t_L, t_fly=t_fly,
                                    angle=ang, level=lvl, L=L)
                    break                          # first crossing with this partner is enough
    if best is None:
        sys.exit("no emergency route meets the constraints")

    S, k, lvl = best["station"], best["k"], best["level"]
    T_end = max(T_plan, best["t_L"] + best["t_fly"] + 10.0)
    em_rows, _ = straight_leg(S, goal, best["t_L"], lvl, T_end)
    out = copy.deepcopy(base)
    out["drones"] = {str(i): plans[i] for i in plans}
    for i in plans:                                   # deliveries hold at their goal until the mission ends
        r = out["drones"][str(i)]["trajectory"]
        t = r[-1][0]
        while t < T_end - 1e-9:
            t = round(t + DT, 3)
            r.append([t, r[-1][1], r[-1][2], r[-1][3], 0.0, 0.0, 0.0])
    out["drones"]["10"] = dict(start_ne=list(S), goal_ne=list(goal), level_m=lvl, trajectory=em_rows,
                               priority="EMERGENCY", strategic_deconfliction=False)
    em = np.array(em_rows)[:, 1:3]
    partner = track(k, np.array(em_rows)[:, 0])
    i_min = int(np.argmin(np.linalg.norm(partner - em, axis=1)))
    out.update(
        scenario="rak_ops",
        authorisation_id="SKM-" + format(abs(hash((S, goal, round(best["t_L"], 1)))) % 16 ** 12, "012x"),
        issued_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        mission=dict(
            name="RAK operations: 9 deliveries + 1 emergency medical flight",
            stage1_requests=[dict(drone=i, start_ne=plans[i]["start_ne"], destination_ne=plans[i]["goal_ne"],
                                  payload=DELIVERY_NAMES[i]) for i in sorted(plans)]
                            + [dict(drone=10, start_ne=list(S), destination_ne=list(goal),
                                    payload="defibrillator to the stadium (emergency call)")],
            stage2_strategic=dict(planner=base["planner"], drones=sorted(plans), conflict_count=0,
                                  min_separation_m=base["plan_metrics"]["min_separation_m"]),
            stage3_injected_conflict=dict(
                emergency_drone=10, partner_drone=k, level_m=lvl, launch_s=round(best["t_L"], 1),
                crossing_ne=[round(v, 1) for v in best["X"]], partner_at_crossing_s=round(best["t_k"], 1),
                crossing_angle_deg=round(best["angle"], 1),
                planned_min_distance_m=round(float(np.linalg.norm(partner[i_min] - em[i_min])), 2),
                planned_min_distance_at_s=float(em_rows[i_min][0]),
                note="priority clearance without strategic deconfliction; resolved only by the onboard tactical "
                     "layer (fly with --emergency 10: the delivery drone takes the full sidestep)"),
            stage4_arrival="every drone lands on its pad; flight report in the run's log directory"),
    )
    out["plan_metrics"] = dict(out["plan_metrics"], note="metrics of the 9-drone strategic plan; drone 10 is outside it")
    json.dump(out, open(a.out, "w"))
    x, y = gz(*S)
    print(f"hub ground z={z_hub:.2f}  station ground z={g.z(x, y):.2f}  station gz x,y = {x:.1f},{y:.1f}")
    print(f"stadium pad NE {goal}, emergency station NE {S}, leg {best['L']:.0f} m at {lvl:.0f} m")
    print(f"partner UAV {k}: crossing {[round(v, 1) for v in best['X']]} at t={best['t_k']:.1f} s, angle {best['angle']:.0f} deg; "
          f"emergency launch t={best['t_L']:.1f} s, planned miss {np.linalg.norm(partner[i_min] - em[i_min]):.2f} m "
          f"at t={em_rows[i_min][0]:.1f} s; mission ends t={T_end:.0f} s")
    print(f"wrote {a.out}")
    print("\nscenario entry for skymind_controller.py (copy of hct10 with drone 10 at the station):")
    print(f'  gz_extra_poses ... last pose -> "{S[1]:g},{S[0]:g}"   nominal_start_ne[10] = {S}   routes_ne[10] = [{S}, {goal}]')


if __name__ == "__main__":
    main()
