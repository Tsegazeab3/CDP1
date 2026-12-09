#!/usr/bin/env python3
"""
SkyMind Gazebo ground-truth monitor (READ-ONLY: gz-transport subscriber; publishes nothing, changes nothing).

Records the TRUE poses of the PX4 models from Gazebo's /world/<world>/pose/info (independent of PX4's estimator)
and, optionally, Gazebo's simulated clock. Used for the ground test's "no lift" criterion (F4) and for the sim-time
investigation.

    python3 tools/gazebo_truth_monitor.py --seconds 60 --csv truth.csv --json truth_summary.json
"""
import argparse
import csv
import json
import math
import os
import sys
import threading
import time

from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node

MODELS = tuple(f"x500_{i}" for i in range(int(os.environ.get("SKYMIND_N_UAVS", "2"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--world", default="default")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    lock = threading.Lock()
    rows, first, stats = [], {}, {m: dict(n=0, max_rise=0.0, max_drop=0.0, max_hdisp=0.0, last=None) for m in MODELS}
    clock = {"sim": None, "wall": None, "first": None}

    def on_pose(msg):
        w = time.time()
        with lock:
            for p in msg.pose:
                if p.name not in MODELS:
                    continue
                x, y, z = p.position.x, p.position.y, p.position.z
                if p.name not in first:
                    first[p.name] = (x, y, z)
                fx, fy, fz = first[p.name]
                st = stats[p.name]
                st["n"] += 1
                st["max_rise"] = max(st["max_rise"], z - fz)
                st["max_drop"] = max(st["max_drop"], fz - z)
                st["max_hdisp"] = max(st["max_hdisp"], math.hypot(x - fx, y - fy))
                st["last"] = (x, y, z)
                if a.csv and st["n"] % 5 == 1:          # decimate (pose/info is published at a high rate)
                    rows.append((round(w, 3), p.name, round(x, 4), round(y, 4), round(z, 4)))

    def on_clock(msg):
        with lock:
            s = msg.sim.sec + msg.sim.nsec * 1e-9
            clock["sim"], clock["wall"] = s, time.time()
            if clock["first"] is None:
                clock["first"] = (s, clock["wall"])

    node = Node()
    if not node.subscribe(Pose_V, f"/world/{a.world}/pose/info", on_pose):
        raise SystemExit("could not subscribe to pose/info")
    node.subscribe(Clock, f"/world/{a.world}/clock", on_clock)
    t_end = time.time() + a.seconds
    live = None
    if a.csv:                                   # stream rows to disk every second (live readers, e.g. the order dashboard)
        live = open(a.csv, "w", newline="")
        lw = csv.writer(live); lw.writerow(["wall_time", "model", "x_east", "y_north", "z_up"]); live.flush()
    written = 0
    last_flush = time.time()
    while time.time() < t_end:
        time.sleep(0.1)
        if live and time.time() - last_flush >= 1.0:
            with lock:
                new = rows[written:]; written = len(rows)
            lw.writerows(new); live.flush(); last_flush = time.time()
    with lock:
        out = {"source": "Gazebo ground truth (gz-transport /world/%s/pose/info), ENU world frame, metres" % a.world,
               "duration_wall_s": a.seconds, "models": {}}
        for m in MODELS:
            st = stats[m]
            out["models"][m] = dict(samples=st["n"], start=first.get(m), end=st["last"],
                                    max_rise_m=round(st["max_rise"], 4), max_drop_m=round(st["max_drop"], 4),
                                    max_horizontal_displacement_m=round(st["max_hdisp"], 4))
        if clock["first"] and clock["sim"] is not None and clock["wall"] > clock["first"][1]:
            out["real_time_factor_measured"] = round((clock["sim"] - clock["first"][0]) /
                                                     (clock["wall"] - clock["first"][1]), 4)
    if live:
        lw.writerows(rows[written:]); live.close()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    sys.stdout.flush()
    # gz-transport's background threads abort the interpreter during normal shutdown ("terminate called without an
    # active exception"); all output is written and flushed above, so leave immediately.
    os._exit(0)


if __name__ == "__main__":
    main()
