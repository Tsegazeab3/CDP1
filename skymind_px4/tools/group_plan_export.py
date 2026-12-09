#!/usr/bin/env python3
"""
Export flight receipts from the CDP1 group's STRATEGIC planners (~/cdp1_group, used unmodified) for the PX4 controller.

Run with the group's virtual environment (JAX etc.), not the ROS Python:
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python tools/group_plan_export.py --scenario xcollide \
        --methods straight,fcfs,sipp,d4orm --out ~/skymind_recovery/integration/receipts

Each receipt (one JSON file per planner) follows the receipt fields of the CDP I report, Appendix B, where applicable:
authorisation_id, planner and version, departure time, dt, per-drone 4D trajectory, plan metrics.
Trajectory rows are [t, north, east, down, v_north, v_east, v_down] in the SHARED NED frame of skymind_controller.py
(Drone 1's start = origin; down is relative to the take-off ground, so down = -3 means 3 m above ground).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

GROUP = os.path.expanduser("~/cdp1_group")
sys.path.insert(0, os.path.join(GROUP, "uav_deconfliction"))

import numpy as np                                   # noqa: E402
import airspace                                      # noqa: E402  (group code)
from strategic_optimizer import StrategicTrajectoryOptimizer   # noqa: E402  (group code)

ALT_M = 3.0
# start/goal (north, east) per drone - must match SCENARIOS in skymind_controller.py
SCENARIOS = {
    "xcollide": {1: ((0.0, 0.0), (14.0, 10.0)), 2: ((0.0, 10.0), (14.0, 0.0))},
    "xcross": {1: ((0.0, 0.0), (14.0, 3.0)), 2: ((0.0, 10.0), (14.0, -7.0))},
    "headon": {1: ((0.0, 0.0), (0.0, 10.0)), 2: ((0.0, 10.0), (0.0, 0.0))},          # same line, opposite directions
    "shallow": {1: ((0.0, 0.0), (24.0, 7.2)), 2: ((0.0, 10.0), (24.0, 2.8))},        # 33 deg crossing at N=16.7
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="xcollide", choices=sorted(SCENARIOS))
    ap.add_argument("--methods", default="straight,fcfs,sipp,d4orm")
    ap.add_argument("--speed", type=float, default=1.5, help="max horizontal speed (m/s), PX4 cruise")
    ap.add_argument("--accel", type=float, default=1.0)
    ap.add_argument("--profile", default="UWB", help="group sensor profile (sets the separation radius)")
    ap.add_argument("--horizon-s", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sc = SCENARIOS[a.scenario]
    starts = np.array([[*sc[i][0], -ALT_M, 0, 0, 0] for i in (1, 2)], float)
    goals = np.array([[*sc[i][1], -ALT_M, 0, 0, 0] for i in (1, 2)], float)
    try:
        version = subprocess.run(["git", "-C", GROUP, "rev-parse", "--short", "HEAD"], capture_output=True,
                                 text=True).stdout.strip()
    except Exception:
        version = "unknown"
    for m in a.methods.split(","):
        dt = 0.25
        opt = StrategicTrajectoryOptimizer(sensor_profile_id=a.profile, dt=dt, horizon_steps=int(a.horizon_s / dt),
                                           max_speed_ms=a.speed, max_accel_ms2=a.accel,
                                           airspace_config=airspace.AirspaceConfig(floor_m=1.0, ceiling_m=10.0),
                                           lock_altitude=True, time_budget_s=120)
        if m == "direct":                  # SkyMind constant-speed straight line (collision course), not a group planner
            steps = int(a.horizon_s / dt) + 1
            tr = np.zeros((steps, 2, 6))
            for i in range(2):
                (sx, sy), (gx, gy) = starts[i, :2], goals[i, :2]
                L = float(np.hypot(gx - sx, gy - sy)); ux, uy = (gx - sx) / L, (gy - sy) / L
                for k in range(steps):
                    t = k * dt
                    if t < L / a.speed:
                        tr[k, i] = [sx + ux * a.speed * t, sy + uy * a.speed * t, -ALT_M, ux * a.speed, uy * a.speed, 0]
                    else:
                        tr[k, i] = [gx, gy, -ALT_M, 0, 0, 0]
            sep_ = np.linalg.norm(tr[:, 0, :3] - tr[:, 1, :3], axis=1)
            r = type("R", (), dict(trajectories=tr, conflict_count=int(np.sum(sep_ < opt.sensor_profile.safe_separation_radius_m)),
                                   compute_time_s=0.0, failed_agents=[]))()
        else:
            r = opt.plan(starts, goals, method=m, agent_classes=["dji_mini_4_pro"] * 2, seed=1)
        tr = r.trajectories
        sep = np.linalg.norm(tr[:, 0, :3] - tr[:, 1, :3], axis=1)
        goal_err = [float(np.linalg.norm(tr[-1, i, :2] - goals[i, :2])) for i in range(2)]
        drones = {}
        for i in range(2):
            rows = [[round(k * dt, 3)] + [round(float(v), 4) for v in tr[k, i]] for k in range(tr.shape[0])]
            drones[str(i + 1)] = dict(start_ne=list(sc[i + 1][0]), goal_ne=list(sc[i + 1][1]), trajectory=rows)
        body = dict(planner=m, planner_source=("SkyMind constant-speed direct route (no coordination)" if m == "direct" else
                                               f"CDP1 group repository {version} (strategic_optimizer.py, unmodified)"),
                    scenario=a.scenario, dt=dt, departure_time_s=0.0, frame="shared NED, down relative to ground",
                    sensor_profile=a.profile, separation_radius_m=opt.sensor_profile.safe_separation_radius_m,
                    max_speed_ms=a.speed, plan_metrics=dict(min_separation_m=round(float(sep.min()), 3),
                                                            min_separation_at_s=round(float(sep.argmin() * dt), 2),
                                                            conflict_count=int(r.conflict_count),
                                                            goal_error_m=[round(g, 3) for g in goal_err],
                                                            compute_time_s=round(float(r.compute_time_s), 3),
                                                            failed_agents=list(r.failed_agents)),
                    drones=drones)
        body["authorisation_id"] = "SKM-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
        body["issued_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        path = os.path.join(a.out, f"receipt_{a.scenario}_{m}.json")
        json.dump(body, open(path, "w"), indent=1)
        print(f"{m:9s} min sep {sep.min():5.2f} m  conflicts {r.conflict_count:3d}  goal error "
              f"{goal_err[0]:.2f}/{goal_err[1]:.2f} m  -> {path}")


if __name__ == "__main__":
    main()
