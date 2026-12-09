"""Measured flight quality from the fleet track log against the signed plan in the UTM database:
cross-track error in cruise, height error, time against the plan, top speed, minimum distance between drones."""
import csv
import itertools
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skymind_utm import flights           # noqa: E402
from skymind_utm.geo import dist_point_segment   # noqa: E402

DB = Path(__file__).resolve().parent.parent / "data" / "skymind.db"


def load(track_csv):
    rows = defaultdict(list)
    for r in csv.DictReader(open(track_csv)):
        rows[r["serial"]].append(r)
    return rows


def flight_report(fid, rows):
    conn = sqlite3.connect(DB); conn.row_factory = sqlite3.Row
    f = dict(conn.execute("SELECT * FROM flights WHERE id = ?", (fid,)).fetchone())
    traj = flights._traj_of(f)
    mine = [r for rs in rows.values() for r in rs if r["flight"] == fid]
    t = np.array([float(r["wall"]) for r in mine]); P = np.array([[float(r["n"]), float(r["e"]), float(r["up"])] for r in mine])
    air = P[:, 2] > 2
    t_off, t_land = t[air][0], t[air][-1]
    segs = [(traj[i, 1:3], traj[i + 1, 1:3]) for i in range(len(traj) - 1) if np.hypot(*(traj[i + 1, 1:3] - traj[i, 1:3])) > 1]
    cruise = P[:, 2] > f["alt_m"] - 3
    xt = [min(dist_point_segment(p[:2], a, b) for a, b in segs) for p in P[cruise]]
    sp = np.hypot([float(r["vn"]) for r in mine], [float(r["ve"]) for r in mine])
    plan_dur = traj[-1, 0] - traj[0, 0]
    # time error: compare actual position with the planned position at the same wall time (cruise only)
    want = flights.sample(traj, t[cruise])
    along = np.hypot(*(P[cruise, :2] - want[:, :2]).T)
    return dict(flight=fid, drone=mine[0]["serial"], alt_m=f["alt_m"], planned_s=round(plan_dur, 1),
                takeoff_late_s=round(t_off - traj[0, 0], 1), landed_vs_plan_s=round(t_land - traj[-1, 0], 1),
                flown_s=round(t_land - t_off, 1), cross_track_mean_m=round(float(np.mean(xt)), 2),
                cross_track_p95_m=round(float(np.percentile(xt, 95)), 2), cross_track_max_m=round(float(np.max(xt)), 2),
                cruise_height_err_max_m=round(float(np.max(np.abs(P[cruise, 2] - f["alt_m"]))), 2),
                plan_position_err_max_m=round(float(np.max(along)), 1), top_speed_ms=round(float(sp.max()), 2))


def min_separation(rows):
    series = {k: {round(float(r["wall"]) * 2) / 2: (float(r["n"]), float(r["e"]), float(r["up"])) for r in v} for k, v in rows.items()}
    best = None
    for a, b in itertools.combinations(series, 2):
        for tk in series[a].keys() & series[b].keys():
            pa, pb = series[a][tk], series[b][tk]
            if pa[2] < 2 and pb[2] < 2:
                continue
            d = math.dist(pa, pb)
            if best is None or d < best[0]:
                best = (round(d, 1), a, b, tk)
    return best


if __name__ == "__main__":
    rows = load(sys.argv[1])
    for fid in sys.argv[2:]:
        print(flight_report(fid, rows))
    print("closest approach between two airborne drones (m, a, b, t):", min_separation(rows))
