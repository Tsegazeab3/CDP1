"""Minimum Gazebo ground-truth 3-D separation over every pair of x500 models while both are airborne (> 0.5 m).
Samples of two models are compared when their wall times are within 0.05 s."""
import csv, itertools, math, sys
rows = list(csv.DictReader(open(sys.argv[1]))); last = {}; best = (1e9, None, None, None)
for r in rows:
    m = r["model"]
    last[m] = (float(r["wall_time"]), float(r["x_east"]), float(r["y_north"]), float(r["z_up"]))
    for o, b in last.items():
        if o == m:
            continue
        a = last[m]
        if abs(a[0] - b[0]) < 0.05 and min(a[3], b[3]) > 0.5:
            d = math.dist(a[1:], b[1:])
            if d < best[0]:
                best = (d, round(a[3], 2), round(b[3], 2), tuple(sorted((m, o))))
pair = f", pair {best[3][0]}-{best[3][1]}" if best[3] else ""
print(f"GAZEBO TRUTH min 3-D separation while both airborne (>0.5 m): {best[0]:.2f} m (altitudes {best[1]}, {best[2]}{pair})")
