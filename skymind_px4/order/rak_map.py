"""
Real district map for SkyMind Order: a part of Ras Al Khaimah (UAE) from OpenStreetMap (downloaded once, offline after).
  * buildings -> no-fly polygons (inflated by a safety margin) on a 4 m occupancy grid
  * named / typed places (hospital, police, schools, supermarkets, bank, ...) -> delivery hubs (outside buildings)
  * strategic routing: A* on the grid (8-connected) + line-of-sight shortcut -> waypoint list avoiding every building
Local frame: metres, x = North, y = East, origin = centre of the downloaded box.
Data (c) OpenStreetMap contributors, ODbL.
"""
import heapq, json, math, os

OSM = os.path.expanduser("~/skymind_recovery/rak_map/rak_osm.json")
CELL, MARGIN = 4.0, 8.0                       # grid cell (m), keep-out margin around every building (m)
PLAN_EXTRA = 3.0                              # planning inflates the margin by this (grid sampling + corner turns)


class RakMap:
    def __init__(self, path=OSM):
        d = json.load(open(path))
        els = d["elements"]
        lat0 = (25.7800 + 25.7960) / 2; lon0 = (55.9400 + 55.9600) / 2
        self.lat0, self.lon0 = lat0, lon0
        R = 6378137.0
        self.k_n = math.radians(1) * R; self.k_e = math.radians(1) * R * math.cos(math.radians(lat0))
        P = lambda lat, lon: ((lat - lat0) * self.k_n, (lon - lon0) * self.k_e)
        self.buildings = [[P(g["lat"], g["lon"]) for g in e["geometry"]] for e in els
                          if e.get("type") == "way" and "building" in e.get("tags", {}) and len(e.get("geometry", [])) >= 3]
        self.roads = [[P(g["lat"], g["lon"]) for g in e["geometry"]] for e in els
                      if e.get("type") == "way" and "highway" in e.get("tags", {})]
        ns = [p[0] for b in self.buildings for p in b]; es = [p[1] for b in self.buildings for p in b]
        self.n0, self.n1 = min(ns) - 40, max(ns) + 40
        self.e0, self.e1 = min(es) - 40, max(es) + 40
        self.W = int((self.e1 - self.e0) / CELL) + 1; self.H = int((self.n1 - self.n0) / CELL) + 1
        self.blocked = bytearray(self.W * self.H)
        self._rasterise()
        self.hubs = self._pick_hubs(els, P)

    # ---------------------------------------------------------------- grid
    def cell(self, n, e):
        return int((n - self.n0) / CELL), int((e - self.e0) / CELL)

    def centre(self, i, j):
        return self.n0 + (i + 0.5) * CELL, self.e0 + (j + 0.5) * CELL

    def free(self, i, j):
        return 0 <= i < self.H and 0 <= j < self.W and not self.blocked[i * self.W + j]

    @staticmethod
    def _inside(p, poly):
        x, y = p; c = False
        for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
                c = not c
        return c

    @staticmethod
    def _dseg(p, a, b):
        ax, ay = a; bx, by = b; px, py = p
        L2 = (bx - ax) ** 2 + (by - ay) ** 2
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / L2))
        return math.hypot(px - ax - t * (bx - ax), py - ay - t * (by - ay))

    def dist_to_building(self, p, poly):
        if self._inside(p, poly):
            return 0.0
        return min(self._dseg(p, a, b) for a, b in zip(poly, poly[1:] + poly[:1]))

    def _rasterise(self):
        for poly in self.buildings:
            ns = [q[0] for q in poly]; es = [q[1] for q in poly]
            i0, j0 = self.cell(min(ns) - MARGIN - PLAN_EXTRA, min(es) - MARGIN - PLAN_EXTRA); i1, j1 = self.cell(max(ns) + MARGIN + PLAN_EXTRA, max(es) + MARGIN + PLAN_EXTRA)
            for i in range(max(0, i0), min(self.H, i1 + 1)):
                for j in range(max(0, j0), min(self.W, j1 + 1)):
                    if not self.blocked[i * self.W + j] and self.dist_to_building(self.centre(i, j), poly) < MARGIN + PLAN_EXTRA:
                        self.blocked[i * self.W + j] = 1

    def _nearest_free(self, n, e):
        i0, j0 = self.cell(n, e)
        for r in range(0, 60):
            best = None
            for i in range(i0 - r, i0 + r + 1):
                for j in range(j0 - r, j0 + r + 1):
                    if max(abs(i - i0), abs(j - j0)) == r and self.free(i, j):
                        c = self.centre(i, j); d = math.hypot(c[0] - n, c[1] - e)
                        if best is None or d < best[0]:
                            best = (d, c)
            if best:
                return best[1]
        raise ValueError("no free cell near hub")

    def _pick_hubs(self, els, P):
        """Real places -> hubs. A hub inside a building's keep-out moves to the nearest free cell (its 'landing pad')."""
        want = [("hospital", "Hospital"), ("police", "Police HQ"), ("school", "School"), ("supermarket", "Supermarket"),
                ("bank", "Bank"), ("community_centre", "Wedding Hall"), ("marketplace", "Market"), ("clinic", "Clinic")]
        got, used = {}, []
        for e in els:
            t = e.get("tags", {}); kind = t.get("amenity") or t.get("shop")
            if not kind:
                continue
            if e["type"] == "node":
                lat, lon = e["lat"], e["lon"]
            elif e.get("geometry"):
                lat = sum(g["lat"] for g in e["geometry"]) / len(e["geometry"]); lon = sum(g["lon"] for g in e["geometry"]) / len(e["geometry"])
            else:
                continue
            for k, label in want:
                if kind == k:
                    name = t.get("name:en") or (t.get("name") if (t.get("name") or "").isascii() else None) or label
                    p = P(lat, lon)
                    if all(math.dist(p, q) > 120 for q in used):         # keep hubs spread out
                        key = name if name not in got else f"{name} {sum(1 for x in got if x.startswith(name)) + 1}"
                        got[key] = self._nearest_free(*p); used.append(p)
        return dict(list(got.items())[:10])

    # ---------------------------------------------------------------- routing
    def _los(self, a, b):
        L = math.dist(a, b); n = max(2, int(L / (CELL / 2)))
        return all(self.free(*self.cell(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)) for k in range(n + 1))

    def route(self, a, b):
        """Building-free path a -> b (list of (n, e) waypoints, last = b). Straight line when already clear."""
        if self._los(a, b):
            return [tuple(b)]
        s = self.cell(*a); g = self.cell(*b)
        if not self.free(*s):
            s = self.cell(*self._nearest_free(*a))
        if not self.free(*g):
            g = self.cell(*self._nearest_free(*b))
        openq = [(0.0, s)]; came = {s: None}; cost = {s: 0.0}
        while openq:
            _, c = heapq.heappop(openq)
            if c == g:
                break
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    nb = (c[0] + di, c[1] + dj)
                    if not self.free(*nb):
                        continue
                    nc = cost[c] + math.hypot(di, dj)
                    if nc < cost.get(nb, 1e18):
                        cost[nb] = nc; came[nb] = c
                        heapq.heappush(openq, (nc + math.hypot(nb[0] - g[0], nb[1] - g[1]), nb))
        if g not in came:
            return [tuple(b)]                                    # no path (should not happen): straight, logged by caller
        cells = []; c = g
        while c is not None:
            cells.append(self.centre(*c)); c = came[c]
        pts = [tuple(a)] + cells[::-1][1:-1] + [tuple(b)]
        out, k = [], 0                                           # line-of-sight shortcut
        while k < len(pts) - 1:
            j = len(pts) - 1
            while j > k + 1 and not self._los(pts[k], pts[j]):
                j -= 1
            out.append(pts[j]); k = j
        return out

    def geometry(self):
        r = lambda poly: [[round(p[0], 1), round(p[1], 1)] for p in poly]
        return dict(buildings=[r(b) for b in self.buildings], roads=[r(x) for x in self.roads], margin_m=MARGIN,
                    attribution="Map data (c) OpenStreetMap contributors, ODbL - Ras Al Khaimah, UAE")


if __name__ == "__main__":
    import time
    t = time.time(); m = RakMap()
    print(f"{len(m.buildings)} buildings, grid {m.W}x{m.H} ({CELL} m), {sum(m.blocked)} blocked cells, {time.time() - t:.1f} s")
    for k, v in m.hubs.items():
        print(f"  hub {k:22s} N={v[0]:7.1f} E={v[1]:7.1f}")
    hs = list(m.hubs.values())
    for a, b in ((hs[0], hs[1]), (hs[2], hs[-1])):
        r = m.route(a, b); L = sum(math.dist(p, q) for p, q in zip([a] + r, r))
        print(f"  route {len(r)} waypoints, {L:.0f} m (straight {math.dist(a, b):.0f} m)")
