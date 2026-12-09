"""Mixed fleet separation from TRUTH: PX4 drones from Gazebo (gazebo_truth.csv, ENU: x=E, y=N, z=up) and virtual drones
from their own simulator log (virtual/virtual_truth.csv, shared NED). Samples matched within 0.06 s wall time.
Reports the closest approach per pair type (PX4-PX4, PX4-virtual, virtual-virtual), both drones above 0.5 m."""
import bisect, csv, itertools, math, sys
from collections import defaultdict
S = sys.argv[1]
tr = defaultdict(list)
for r in csv.DictReader(open(f"{S}/gazebo_truth.csv")):
    tr[r["model"]].append((float(r["wall_time"]), float(r["y_north"]), float(r["x_east"]), float(r["z_up"])))
for r in csv.DictReader(open(f"{S}/virtual/virtual_truth.csv")):
    tr[f"virtual_{int(r['id']) - 100}"].append((float(r["wall_time"]), float(r["n"]), float(r["e"]), -float(r["d"])))
keys = sorted(tr)
ts = {k: [x[0] for x in tr[k]] for k in keys}
best = {}
for a, b in itertools.combinations(keys, 2):
    kind = "-".join(sorted(("virtual" if k.startswith("virtual") else "PX4") for k in (a, b)))
    for t, n, e, z in tr[a][::2]:
        i = bisect.bisect_left(ts[b], t)
        for j in (i - 1, i):
            if 0 <= j < len(tr[b]) and abs(tr[b][j][0] - t) < 0.06:
                _, n2, e2, z2 = tr[b][j]
                if z > 0.5 and z2 > 0.5:
                    d = math.dist((n, e, z), (n2, e2, z2))
                    if kind not in best or d < best[kind][0]:
                        best[kind] = (d, a, b)
for k, (d, a, b) in sorted(best.items()):
    print(f"TRUTH closest {k:16s}: {d:.2f} m ({a} - {b})")
