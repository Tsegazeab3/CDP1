#!/usr/bin/env python3
"""
Stop test analysis (Phase 1: braking distance) from Gazebo ground truth.
    python3 tools/analyze_stop_test.py SESSION_DIR RUN_DIR RECEIPT.json [--plot OUT.png]
The receipt makes each drone cruise north and stop its setpoint at a fixed point. Measured per drone:
speed when the stop is commanded, distance travelled after the stop command, overshoot beyond the stop point,
and time to come to rest (horizontal speed < 0.1 m/s).
"""
import csv
import datetime as dt
import json
import math
import sys


def main():
    sess, run, rec = sys.argv[1], sys.argv[2], sys.argv[3]
    plot = sys.argv[sys.argv.index("--plot") + 1] if "--plot" in sys.argv else None
    receipt = json.load(open(rec))
    route_wall = None
    for e in csv.DictReader(open(run + "/events.csv")):
        if e["kind"] == "STATE" and "TAKEOFF -> ROUTE" in e["detail"]:
            route_wall = dt.datetime.fromisoformat(e["wall_utc"]).timestamp()
    if route_wall is None:
        sys.exit("no ROUTE start in events.csv")
    tracks = {"x500_0": [], "x500_1": []}
    for r in csv.DictReader(open(sess + "/gazebo_truth.csv")):
        tracks[r["model"]].append((float(r["wall_time"]), float(r["y_north"]), float(r["x_east"])))
    out = {}
    for did, model in (("1", "x500_0"), ("2", "x500_1")):
        d = receipt["drones"][did]
        t_stop = route_wall + d["stop_at_s"]
        tr = tracks[model]
        k = min(range(len(tr)), key=lambda i: abs(tr[i][0] - t_stop))
        n0 = tr[k][1]
        j = max(k - 5, 1)
        v0 = (tr[k][1] - tr[j][1]) / (tr[k][0] - tr[j][0])
        after = [p for p in tr if p[0] >= t_stop and p[0] <= t_stop + 15]
        n_max = max(p[1] for p in after)
        rest = None
        for a, b in zip(after, after[1:]):
            if b[0] > a[0] and math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) < 0.1 and b[1] >= n_max - 0.05:
                rest = b[0] - t_stop
                break
        stop_n = d["goal_ne"][0]
        out[did] = dict(cruise_planned_ms=d["cruise_ms"], speed_at_stop_ms=round(v0, 2), n_at_stop_m=round(n0, 2),
                        distance_after_stop_m=round(n_max - n0, 2), overshoot_beyond_stop_point_m=round(n_max - stop_n, 2),
                        time_to_rest_s=None if rest is None else round(rest, 2), lag_behind_setpoint_at_stop_m=round(stop_n - n0, 2))
        if plot:
            out[did]["_series"] = [(p[0] - t_stop, p[1]) for p in tr if -6 <= p[0] - t_stop <= 10]
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        for did, col in (("1", "#1f6fd1"), ("2", "#e0661c")):
            s = out[did].pop("_series")
            ax.plot([a for a, _ in s], [b for _, b in s], color=col, lw=2,
                    label=f"Drone {did}: {out[did]['speed_at_stop_ms']} m/s at stop, travels {out[did]['distance_after_stop_m']} m, "
                          f"overshoot {out[did]['overshoot_beyond_stop_point_m']} m")
        ax.axvline(0, color="#18212b", lw=1, ls="--")
        ax.axhline(receipt["drones"]["1"]["goal_ne"][0], color="#c62f2f", lw=1, ls=":")
        ax.text(0.1, receipt["drones"]["1"]["goal_ne"][0] + 0.15, "stop point", color="#c62f2f", fontsize=9)
        ax.set_xlabel("time from stop command (s)")
        ax.set_ylabel("North position (m, Gazebo ground truth)")
        ax.set_title("PX4 SITL stop test (x500, position setpoint stops)", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.savefig(plot, dpi=130)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
