#!/usr/bin/env python3
"""
Strategic plans (flight receipts) for ANY controller scenario with any number of drones, e.g. the 10-drone
vertiport ring 'ring10' - the Gazebo counterpart of the group's 3D flight deck (uav_deconfliction/sim3d_server.py):
drones depart from pads on a circle, each to a different pad, at alternating flight levels, planned by the group's
strategic planners (strategic_optimizer.py, unmodified).

Start and goal of every drone come from SCENARIOS in skymind_px4/skymind_controller.py (first and last route point),
so the receipts always match the Gazebo spawn positions. Output format = skymind_px4/tools/group_plan_export.py,
which the controller flies with --plan.

Run with the project venv (JAX), not the ROS Python:
    env -u PYTHONPATH .venv/bin/python ring_plan_export.py --scenario ring10 --methods straight,fcfs,sipp,d4orm
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "uav_deconfliction"))
import numpy as np                                                    # noqa: E402
import airspace                                                       # noqa: E402  (group code)
from strategic_optimizer import StrategicTrajectoryOptimizer          # noqa: E402  (group code)


def load_scenario(name):
    src = open(os.path.join(HERE, "skymind_px4", "skymind_controller.py")).read()
    s = src.index("SCENARIOS = {")
    e = src.index("SCENARIO = ", s)
    ns = {}
    exec(src[s:e], {"dict": dict}, ns)
    if name not in ns["SCENARIOS"]:
        sys.exit(f"unknown scenario {name!r}; choose from {', '.join(ns['SCENARIOS'])}")
    return ns["SCENARIOS"][name]


def finish_at_goals(tr, goals, dt, speed, accel, tol=0.3):
    """Planners may stop short (the group code counts 'within max(5 m, 1.5 x radius)' as arrived), and the drone
    then lands there. Append a straight, slow leg from the last planned point to the exact goal for every drone that
    ended more than `tol` away; everyone else holds position meanwhile. Returns (trajectories, drones extended)."""
    T, n, D = tr.shape
    short = [i for i in range(n) if np.linalg.norm(tr[-1, i, :2] - goals[i, :2]) > tol]
    if not short:
        return tr, []
    v = min(speed, 1.5)                               # gentle final approach
    legs = {i: np.linalg.norm(goals[i, :2] - tr[-1, i, :2]) for i in short}
    steps = int(math.ceil((max(legs.values()) / v + v / max(accel, 0.1)) / dt)) + 4
    ext = np.repeat(tr[-1:, :, :], steps, axis=0).copy()
    ext[:, :, 3:6] = 0.0
    for i in short:
        a0 = tr[-1, i, :3].copy()
        b0 = np.array([goals[i, 0], goals[i, 1], a0[2]])
        L = legs[i]
        for k in range(steps):
            s = min(1.0, (k + 1) * dt * v / L)
            s = s * s * (3 - 2 * s)                     # smooth start and stop
            ext[k, i, :3] = a0 + (b0 - a0) * s
        ext[:-1, i, 3:6] = (ext[1:, i, :3] - ext[:-1, i, :3]) / dt
    return np.concatenate([tr, ext], axis=0), short


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="ring10")
    ap.add_argument("--methods", default="straight,fcfs,sipp,d4orm",
                    help="any of: straight, fcfs, sipp, sipp-3d, d4orm, d4orm-d, mppi, cem")
    ap.add_argument("--levels", default="4,8",
                    help="flight levels in m above ground, assigned in turn (drone 1 -> first level, drone 2 -> "
                         "second, ...), like the flight deck's alternating 90/105 m; one value = everyone at that height")
    ap.add_argument("--speed", type=float, default=2.0, help="max horizontal speed (m/s)")
    ap.add_argument("--accel", type=float, default=1.0, help="max acceleration (m/s^2)")
    ap.add_argument("--profile", default="UWB", help="group sensor profile (sets the separation radius)")
    ap.add_argument("--model", default="dji_mini_4_pro",
                    help="drone model for every drone (Gazebo flies identical x500s); see uav_deconfliction/drone_models.py")
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--horizon-s", type=float, default=80.0)
    ap.add_argument("--out", default=os.path.expanduser("~/skymind_plans"))
    a = ap.parse_args()

    sc = load_scenario(a.scenario)
    ids = sorted(int(k) for k in sc["routes_ne"])
    n = len(ids)
    levels = [float(x) for x in a.levels.split(",")]
    alt = {k: levels[i % len(levels)] for i, k in enumerate(ids)}
    start_ne = {k: tuple(sc["routes_ne"][k][0]) for k in ids}
    goal_ne = {k: tuple(sc["routes_ne"][k][-1]) for k in ids}
    starts = np.array([[*start_ne[k], -alt[k], 0, 0, 0] for k in ids], float)
    goals = np.array([[*goal_ne[k], -alt[k], 0, 0, 0] for k in ids], float)
    os.makedirs(a.out, exist_ok=True)
    try:
        version = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True,
                                 text=True).stdout.strip() or "unknown"
    except Exception:
        version = "unknown"

    print(f"{a.scenario}: {n} drones, levels {sorted(set(alt.values()))} m, max {a.speed} m/s, profile {a.profile}")
    for m in a.methods.split(","):
        opt = StrategicTrajectoryOptimizer(
            sensor_profile_id=a.profile, dt=a.dt, horizon_steps=int(a.horizon_s / a.dt),
            max_speed_ms=a.speed, max_accel_ms2=a.accel,
            airspace_config=airspace.AirspaceConfig(floor_m=1.0, ceiling_m=max(levels) + 4.0),
            lock_altitude=True, time_budget_s=300)
        t0 = time.time()
        r = opt.plan(starts, goals, method=m, agent_classes=[a.model] * n, seed=1)
        tr, snapped = finish_at_goals(np.asarray(r.trajectories, float), goals, a.dt, a.speed, a.accel)
        if snapped:
            print(f"{m:9s} ended short of the goal for UAV {[ids[i] for i in snapped]}: added a final straight leg "
                  f"to the exact goal (separation below includes it)")
        # closest 3D approach between any two drones at any time
        d = np.linalg.norm(tr[:, :, None, :3] - tr[:, None, :, :3], axis=-1)
        d[:, np.arange(n), np.arange(n)] = np.inf
        k_min = np.unravel_index(np.argmin(d), d.shape)
        goal_err = [float(np.linalg.norm(tr[-1, i, :2] - goals[i, :2])) for i in range(n)]
        drones = {}
        for i, k in enumerate(ids):
            rows = [[round(s * a.dt, 3)] + [round(float(v), 4) for v in tr[s, i]] for s in range(tr.shape[0])]
            drones[str(k)] = dict(start_ne=list(start_ne[k]), goal_ne=list(goal_ne[k]), level_m=alt[k], trajectory=rows)
        body = dict(
            planner=m, planner_source=f"CDP1 group repository {version} (strategic_optimizer.py, unmodified)",
            scenario=a.scenario, dt=a.dt, departure_time_s=0.0, frame="shared NED, down relative to ground",
            sensor_profile=a.profile, separation_radius_m=opt.sensor_profile.safe_separation_radius_m,
            max_speed_ms=a.speed, drone_model=a.model,
            plan_metrics=dict(min_separation_m=round(float(d.min()), 3), min_separation_at_s=round(float(k_min[0] * a.dt), 2),
                              min_separation_pair=[ids[k_min[1]], ids[k_min[2]]],
                              conflict_count=int(r.conflict_count), goal_error_m=[round(g, 3) for g in goal_err],
                              compute_time_s=round(float(r.compute_time_s), 3),
                              failed_agents=[ids[i] for i in r.failed_agents]),
            drones=drones)
        body["authorisation_id"] = "SKM-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
        body["issued_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        path = os.path.join(a.out, f"receipt_{a.scenario}_{m}.json")
        json.dump(body, open(path, "w"), indent=1)
        reached = sum(g <= 1.0 for g in goal_err)
        print(f"{m:9s} conflicts {r.conflict_count:3d}  closest {d.min():5.2f} m (UAV {ids[k_min[1]]}-{ids[k_min[2]]})  "
              f"reached {reached}/{n}  failed {[ids[i] for i in r.failed_agents]}  {time.time() - t0:5.1f} s  -> {path}")


if __name__ == "__main__":
    main()
