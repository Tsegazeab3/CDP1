#!/usr/bin/env python3
"""Real-map city (Ras Al Khaimah, OSM): 16 drones, order stream, simulated clock. Measures the closest approach of any
airborne drone to any real building (true position) and the drone-drone separation. Usage: map_experiment.py OUTDIR [seeds]"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skymind_order as so
from rak_map import RakMap, MARGIN

M = RakMap()
so.MAP, so.CITY_HUBS, so.CITY_SPEED, so.ALT = M, dict(M.hubs), 10.0, 20.0
boxes = [(min(p[0] for p in b), max(p[0] for p in b), min(p[1] for p in b), max(p[1] for p in b), b) for b in M.buildings]


def dmin_building(n, e):
    best = 1e9
    for n0, n1, e0, e1, poly in boxes:
        if n0 - best <= n <= n1 + best and e0 - best <= e <= e1 + best:
            best = min(best, M.dist_to_building((n, e), poly))
    return best


def run(seed, out, T=900.0, DT=0.05):
    clock = [1_000_000.0]; so.now = lambda: clock[0]
    so.STATE_DIR = os.path.join(out, "state", f"s{seed}")
    st = so.Store(); st.max_events = 10 ** 6
    city = so.City(st, n=16, seed=seed, autostart=False)
    orders = so.Orders(st, city, None, autostart=False)
    rng = random.Random(500 + seed); hubs = list(so.CITY_HUBS)
    t, nxt, bmin, k = 0.0, 0.0, 1e9, 0
    while t < T:
        if t >= nxt and t < T - 200:
            a, b = rng.sample(hubs, 2)
            orders.create("map", a, b, "medical" if rng.random() < 0.15 else "normal", "city"); nxt = t + rng.expovariate(1 / 6.0)
        if k % 10 == 0:
            orders.dispatch_once()
        city.step(DT); t += DT; clock[0] += DT; k += 1
        if k % 20 == 0:
            for d in city.drones:
                if d["z"] < -1.0:
                    bmin = min(bmin, dmin_building(d["x"], d["y"]))
    return dict(seed=seed, orders=len(st.orders), delivered=sum(o["status"] == "delivered" for o in st.orders),
                min_sep_m=round(city.min_sep, 2), near_miss_events=city.near_miss_events,
                min_dist_to_building_m=round(bmin, 2), keep_out_margin_m=MARGIN)


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rs = []
    for s in range(n):
        r = run(s, out); rs.append(r); print(r, flush=True)
    json.dump(rs, open(f"{out}/map_results.json", "w"), indent=1)
