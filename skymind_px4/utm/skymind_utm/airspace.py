"""Ras Al Khaimah city airspace from OpenStreetMap (25.745-25.815 N, 55.925-55.995 E, about 7.8 x 7.0 km).

* Buildings  -> keep-out (BUILDING_MARGIN_M) on a 4 m planning grid (rasterised, then a Euclidean distance transform).
* Aerodromes -> no-drone zone (Al Saqr Airfield, OMRS, is inside the map) with AIRFIELD_BUFFER_M around its boundary.
* Helipads   -> keep-clear circles (HELIPAD_RADIUS_M).
* Named real places (hospitals, police, civil defence, malls, supermarkets, pharmacies, banks, schools, university)
  -> landing pads, placed at the nearest point outside every keep-out.
* Routing: A* (8-connected, octile) on the grid with buildings + zones active in the flight window, then
  line-of-sight shortcutting. Every route is then checked against the exact building polygons and zone shapes.

Limitation (stated in the UI): only buildings that exist in OpenStreetMap are known. Flight layers (40-85 m) are above
most low-rise buildings in the city, but an unmapped tall structure would not be known to the planner.
Map data (c) OpenStreetMap contributors, ODbL.
"""
import heapq
import json
import math
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label

from . import config, db
from .geo import dist_point_polygon, dist_point_segment, haversine, to_ll, to_ne

CELL = config.GRID_CELL_M
MARGIN = config.BUILDING_MARGIN_M
PLAN_EXTRA = config.PLAN_EXTRA_M
SQ2 = math.sqrt(2.0)

PAD_KINDS = [  # (tag value, category, label when unnamed, max pads of this kind)
    ("hospital", "hospital", "Hospital", 8), ("clinic", "hospital", "Clinic", 3), ("police", "police", "Police", 3),
    ("fire_station", "civil_defence", "Civil Defence", 2), ("mall", "mall", "Mall", 8),
    ("supermarket", "supermarket", "Supermarket", 8), ("marketplace", "market", "Market", 2),
    ("pharmacy", "pharmacy", "Pharmacy", 6), ("bank", "bank", "Bank", 4), ("university", "education", "University", 4),
    ("school", "education", "School", 6), ("community_centre", "community", "Community centre", 2)]


LAYERS_FOR_PADS = (40.0, 85.0)
NOT_A_PAD = ("muncipality", "municipality")          # mis-tagged in OSM as a hospital


class NoRoute(Exception):
    pass


def _poly_contains(points, poly):
    """Vectorised point-in-polygon. points: (k, 2) array; poly: list of (n, e)."""
    x = points[:, 0]; y = points[:, 1]; inside = np.zeros(len(points), bool)
    P = np.asarray(poly, float); Q = np.roll(P, -1, axis=0)
    for (x1, y1), (x2, y2) in zip(P, Q):
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= cond & (x < xi)
    return inside


class Airspace:
    def __init__(self, path=None):
        d = json.load(open(path or config.OSM_PATH))
        els = d["elements"]
        lat0, lon0, lat1, lon1 = d.get("bbox", [25.745, 55.925, 25.815, 55.995])
        self.n0, self.e0 = to_ne(lat0, lon0); self.n1, self.e1 = to_ne(lat1, lon1)
        self.bounds = dict(n0=self.n0, n1=self.n1, e0=self.e0, e1=self.e1)
        self.H = int(math.ceil((self.n1 - self.n0) / CELL)); self.W = int(math.ceil((self.e1 - self.e0) / CELL))
        P = lambda g: [to_ne(p["lat"], p["lon"]) for p in g]
        self.buildings, self.roads, self.water, self.aerodromes, self.helipads, places = [], [], [], [], [], []
        for e in els:
            t = e.get("tags", {}); g = e.get("geometry")
            if e["type"] == "way" and g and len(g) >= 3 and "building" in t:
                self.buildings.append(P(g))
            elif e["type"] == "way" and g and "highway" in t:
                self.roads.append(dict(cls=t["highway"], name=t.get("name:en") or t.get("name"), pts=P(g)))
            elif e["type"] == "way" and g and (t.get("natural") in ("water", "coastline") or "waterway" in t):
                self.water.append(dict(kind=t.get("natural") or "waterway", pts=P(g)))
            if t.get("aeroway") == "aerodrome" and g:
                self.aerodromes.append(dict(name=t.get("name:en") or t.get("name") or "Aerodrome", icao=t.get("icao"), pts=P(g)))
            elif t.get("aeroway") == "helipad":
                pts = P(g) if g else [to_ne(e["lat"], e["lon"])]
                self.helipads.append((sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)))
            kind = t.get("amenity") or t.get("shop")
            if kind and any(kind == k[0] for k in PAD_KINDS):
                if e["type"] == "node":
                    c = to_ne(e["lat"], e["lon"])
                elif g:
                    pts = P(g); c = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
                else:
                    continue
                places.append((kind, t, c))
        for kind, name, lat, lon, src in config.EXTRA_PLACES:   # real places OSM does not have
            places.append((kind, {"name:en": name, "source": src}, to_ne(lat, lon)))
        self._raster()
        self._bucket = defaultdict(list)                       # 50 m spatial hash of building bounding boxes
        for k, b in enumerate(self.buildings):
            ns = [p[0] for p in b]; es = [p[1] for p in b]
            for bi in range(int(min(ns) // 50), int(max(ns) // 50) + 1):
                for bj in range(int(min(es) // 50), int(max(es) // 50) + 1):
                    self._bucket[(bi, bj)].append(k)
        self.map_zones = self._map_zones()
        self._zone_cache = {}
        self.pads, self.pad_info = self._pick_pads(places)

    # ------------------------------------------------------------ grid
    def cell(self, n, e):
        return int((n - self.n0) / CELL), int((e - self.e0) / CELL)

    def centre(self, i, j):
        return self.n0 + (i + 0.5) * CELL, self.e0 + (j + 0.5) * CELL

    def _img_pts(self, poly):
        return [((e - self.e0) / CELL, (n - self.n0) / CELL) for n, e in poly]

    def _raster(self):
        img = Image.new("1", (self.W, self.H), 0); dr = ImageDraw.Draw(img)
        for b in self.buildings:
            dr.polygon(self._img_pts(b), fill=1, outline=1)
        bmask = np.array(img, dtype=bool)
        self.bdist = distance_transform_edt(~bmask) * CELL          # metres from each cell centre to building cells
        # conservative: cell-centre distance can overstate true clearance by up to ~0.71 cell
        self.blocked = self.bdist < (MARGIN + PLAN_EXTRA + 0.71 * CELL)

    # ------------------------------------------------------------ map-derived zones (seeded into the zones table)
    def _map_zones(self):
        out = []
        for a in self.aerodromes:
            cn = sum(p[0] for p in a["pts"]) / len(a["pts"]); ce = sum(p[1] for p in a["pts"]) / len(a["pts"])
            r = max(math.hypot(p[0] - cn, p[1] - ce) for p in a["pts"]) + config.AIRFIELD_BUFFER_M
            lat, lon = to_ll(cn, ce)
            out.append(dict(kind="airport", name=f"{a['name']} ({a['icao']})" if a["icao"] else a["name"], shape="circle",
                            geometry=dict(lat=lat, lon=lon, radius_m=round(r, 1)), floor_m=0.0, ceiling_m=10000.0,
                            reason="Aerodrome: no drone flights (boundary + buffer)"))
        for k, (n, e) in enumerate(self.helipads):
            lat, lon = to_ll(n, e)
            out.append(dict(kind="restricted", name=f"Helipad {k + 1}", shape="circle",
                            geometry=dict(lat=lat, lon=lon, radius_m=config.HELIPAD_RADIUS_M), floor_m=0.0,
                            ceiling_m=10000.0, reason="Keep clear for helicopter operations"))
        return out

    # ------------------------------------------------------------ pads
    def _pick_pads(self, places):
        static = [dict(z, id=-1, active_from=None, active_to=None) for z in self.map_zones]
        free, lab = self.free_space(static, max(LAYERS_FOR_PADS))
        main = np.bincount(lab[lab > 0].ravel()).argmax()
        pads, info, used = {}, {}, []
        count = defaultdict(int)
        order = {k[0]: i for i, k in enumerate(PAD_KINDS)}
        places.sort(key=lambda x: (order[x[0]], 0 if (x[1].get("name:en") or x[1].get("name")) else 1))
        for kind, t, c in places:
            spec = next(k for k in PAD_KINDS if k[0] == kind)
            if count[kind] >= spec[3] or not self.in_map(*c):
                continue
            nm = t.get("name:en") or (t.get("name") if (t.get("name") or "").isascii() else None)
            if not nm:
                continue                                         # only real named places become pads
            if any(w in nm.lower() for w in NOT_A_PAD):
                continue
            try:
                p = self._nearest_free(*c, static, lambda i, j: lab[i, j] == main)
            except NoRoute:
                continue
            if any(math.dist(p, q) < 80 for q in used) or math.dist(p, c) > 150:
                continue
            key = nm.strip()
            while key in pads:
                key += " (2)"
            pads[key] = (round(p[0], 1), round(p[1], 1)); used.append(p); count[kind] += 1
            lat, lon = to_ll(*c)
            info[key] = dict(category=spec[1], osm_kind=kind, place_lat=lat, place_lon=lon, offset_m=round(math.dist(p, c), 1))
            if t.get("source"):
                info[key]["source"] = t["source"]
        return pads, info

    def _nearest_free(self, n, e, zones=(), ok=lambda i, j: True):
        i0, j0 = self.cell(n, e)
        for r in range(0, 40):
            best = None
            for i in range(i0 - r, i0 + r + 1):
                for j in range(j0 - r, j0 + r + 1):
                    if max(abs(i - i0), abs(j - j0)) != r or not (0 <= i < self.H and 0 <= j < self.W) or self.blocked[i, j] or not ok(i, j):
                        continue
                    c = self.centre(i, j)
                    if any(self.zone_hit(z, c[0], c[1], 0.0) for z in zones):
                        continue
                    dd = math.hypot(c[0] - n, c[1] - e)
                    if best is None or dd < best[0]:
                        best = (dd, c)
            if best:
                return best[1]
        raise NoRoute("no free point near the place")

    # ------------------------------------------------------------ zones
    @staticmethod
    def active_zones(conn, t0, t1):
        out = []
        for z in db.rows(conn.execute("SELECT * FROM zones WHERE active = 1 ORDER BY id")):
            if z["active_from"] is not None and z["active_from"] > t1:
                continue
            if z["active_to"] is not None and z["active_to"] < t0:
                continue
            z["geometry"] = json.loads(z["geometry"])
            out.append(z)
        return out

    @staticmethod
    def zone_hit(z, n, e, alt):
        if not (z["floor_m"] <= alt <= z["ceiling_m"]):
            return False
        g = z["geometry"]
        if z["shape"] == "circle":
            cn, ce = to_ne(g["lat"], g["lon"])
            return math.hypot(n - cn, e - ce) <= g["radius_m"]
        return bool(_poly_contains(np.array([[n, e]]), [to_ne(*p) for p in g["points"]])[0])

    @staticmethod
    def _applies(z, alt):
        """A zone matters for a flight at cruise altitude alt if any height from 0 to alt is inside [floor, ceiling]."""
        return z["floor_m"] <= alt

    def free_space(self, zones, alt):
        """(free bool grid, connected-component labels) for the zones that apply at alt. Cached."""
        zs = [z for z in zones if self._applies(z, alt)]
        key = tuple(sorted((z["shape"], json.dumps(z["geometry"], sort_keys=True)) for z in zs))
        if key not in self._zone_cache:
            if len(self._zone_cache) > 32:
                self._zone_cache.clear()
            free = ~(self.blocked | self.zone_mask(zs, alt))
            lab, _ = label(free, structure=np.ones((3, 3), int))
            self._zone_cache[key] = (free, lab)
        return self._zone_cache[key]

    def zone_mask(self, zones, alt):
        zs = [z for z in zones if self._applies(z, alt)]
        mask = np.zeros((self.H, self.W), bool)
        ii, jj = None, None
        for z in zs:
            g = z["geometry"]
            if z["shape"] == "circle":
                cn, ce = to_ne(g["lat"], g["lon"]); r = g["radius_m"] + PLAN_EXTRA + 0.71 * CELL
                i0, j0 = self.cell(cn - r, ce - r); i1, j1 = self.cell(cn + r, ce + r)
                i0, j0 = max(0, i0), max(0, j0); i1, j1 = min(self.H - 1, i1), min(self.W - 1, j1)
                if i1 < i0 or j1 < j0:
                    continue
                I, J = np.mgrid[i0:i1 + 1, j0:j1 + 1]
                cnn = self.n0 + (I + 0.5) * CELL; cee = self.e0 + (J + 0.5) * CELL
                mask[i0:i1 + 1, j0:j1 + 1] |= np.hypot(cnn - cn, cee - ce) <= r
            else:
                img = Image.new("1", (self.W, self.H), 0)
                ImageDraw.Draw(img).polygon(self._img_pts([to_ne(*p) for p in g["points"]]), fill=1, outline=1)
                pm = np.array(img, dtype=bool)
                if pm.any():
                    mask |= distance_transform_edt(~pm) * CELL <= PLAN_EXTRA + 0.71 * CELL
        return mask

    # ------------------------------------------------------------ exact checks
    def in_map(self, n, e):
        return self.n0 <= n <= self.n1 and self.e0 <= e <= self.e1

    def building_clearance(self, n, e):
        i, j = self.cell(n, e)
        if not (0 <= i < self.H and 0 <= j < self.W):
            return 0.0
        g = self.bdist[i, j]
        if g > MARGIN + 2 * CELL:
            return float(g - CELL)                                  # far from everything: lower bound is enough
        best = 1e9
        for bi in range(int((n - 60) // 50), int((n + 60) // 50) + 1):
            for bj in range(int((e - 60) // 50), int((e + 60) // 50) + 1):
                for k in self._bucket.get((bi, bj), ()):
                    best = min(best, dist_point_polygon((n, e), self.buildings[k]))
        return best

    def check_path(self, pts, alt, zones, step=2.0, pad_radius=12.0):
        """Exact check of a polyline at cruise altitude alt. Returns a list of problems (empty = clear).
        Points within pad_radius of the two ends are exempt from the building margin (pads sit beside buildings)."""
        a_end, b_end = pts[0], pts[-1]
        S = []
        for a, b in zip(pts, pts[1:]):
            k = max(1, int(math.dist(a, b) / step))
            s = np.linspace(0, 1, k + 1)[:, None]
            S.append(np.asarray(a) + (np.asarray(b) - np.asarray(a)) * s)
        S = np.vstack(S) if S else np.asarray([a_end])
        out = (S[:, 0] < self.n0) | (S[:, 0] > self.n1) | (S[:, 1] < self.e0) | (S[:, 1] > self.e1)
        if out.any():
            return ["leaves the mapped area of Ras Al Khaimah"]
        I = ((S[:, 0] - self.n0) / CELL).astype(int).clip(0, self.H - 1); J = ((S[:, 1] - self.e0) / CELL).astype(int).clip(0, self.W - 1)
        near = (np.hypot(S[:, 0] - a_end[0], S[:, 1] - a_end[1]) < pad_radius) | (np.hypot(S[:, 0] - b_end[0], S[:, 1] - b_end[1]) < pad_radius)
        suspect = np.where((self.bdist[I, J] <= MARGIN + 2 * CELL) & ~near)[0]
        for k in suspect:
            c = self.building_clearance(*S[k])
            if c < MARGIN - 0.5:
                return [f"passes {c:.1f} m from a building (minimum {MARGIN:.0f} m)"]
        for z in zones:
            if not self._applies(z, alt):
                continue
            g = z["geometry"]
            if z["shape"] == "circle":
                cn, ce = to_ne(g["lat"], g["lon"])
                inside = np.hypot(S[:, 0] - cn, S[:, 1] - ce) <= g["radius_m"]
            else:
                inside = _poly_contains(S, [to_ne(*p) for p in g["points"]])
            if inside.any():
                return [f"enters zone '{z['name']}'"]
        return []

    # ------------------------------------------------------------ routing
    def route(self, a, b, alt, zones):
        """Path a -> b avoiding buildings and the zones that apply at alt. Raises NoRoute."""
        for p in (a, b):
            for z in zones:
                if self._applies(z, alt) and (self.zone_hit(z, p[0], p[1], 0.0) or self.zone_hit(z, p[0], p[1], min(alt, z["ceiling_m"]))):
                    raise NoRoute(f"pad inside zone '{z['name']}'")
        free, lab = self.free_space(zones, alt)
        H, W = self.H, self.W

        def los(p, q):
            k = max(2, int(math.dist(p, q) / (CELL / 2)))
            s = np.linspace(0, 1, k + 1)
            I = ((p[0] + (q[0] - p[0]) * s - self.n0) / CELL).astype(int); J = ((p[1] + (q[1] - p[1]) * s - self.e0) / CELL).astype(int)
            if I.min() < 0 or J.min() < 0 or I.max() >= H or J.max() >= W:
                return False
            ok = free[I, J]
            # the pad ends may sit inside the building margin: exempt the first/last PAD cells
            d0 = np.hypot((I + .5) * CELL + self.n0 - a[0], (J + .5) * CELL + self.e0 - a[1])
            d1 = np.hypot((I + .5) * CELL + self.n0 - b[0], (J + .5) * CELL + self.e0 - b[1])
            return bool((ok | (d0 < 12.0) | (d1 < 12.0)).all())

        if los(a, b):
            return [tuple(a), tuple(b)]

        def snap(p):
            i, j = self.cell(*p)
            for r in range(0, 8):
                best = None
                for di in range(-r, r + 1):
                    for dj in range(-r, r + 1):
                        if max(abs(di), abs(dj)) == r and 0 <= i + di < H and 0 <= j + dj < W and free[i + di, j + dj]:
                            dd = abs(di) + abs(dj)
                            if best is None or dd < best[0]:
                                best = (dd, (i + di, j + dj))
                if best:
                    return best[1]
            raise NoRoute("pad is enclosed by obstacles")

        s, g = snap(a), snap(b)
        if lab[s] != lab[g]:
            raise NoRoute("no path around buildings and active zones")
        fb = free.tobytes(); S_, G_ = s[0] * W + s[1], g[0] * W + g[1]
        gi, gj = g
        nb8 = [(-1, -1, SQ2), (-1, 0, 1.0), (-1, 1, SQ2), (0, -1, 1.0), (0, 1, 1.0), (1, -1, SQ2), (1, 0, 1.0), (1, 1, SQ2)]
        cost = {S_: 0.0}; came = {S_: -1}; openq = [(0.0, S_)]; closed = set()
        while openq:
            _, c = heapq.heappop(openq)
            if c == G_:
                break
            if c in closed:
                continue
            closed.add(c)
            ci, cj = divmod(c, W); cc = cost[c]
            for di, dj, w in nb8:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < H and 0 <= nj < W:
                    k = ni * W + nj
                    if fb[k] and k not in closed:
                        nc = cc + w
                        if nc < cost.get(k, 1e18):
                            cost[k] = nc; came[k] = c
                            dx, dy = abs(ni - gi), abs(nj - gj)
                            heapq.heappush(openq, (nc + 1.4 * ((dx + dy) + (SQ2 - 2) * min(dx, dy)), k))
        if G_ not in came:
            raise NoRoute("no path around buildings and active zones")
        cells = []; c = G_
        while c != -1:
            cells.append(self.centre(*divmod(c, W))); c = came[c]
        pts = [tuple(a)] + cells[::-1] + [tuple(b)]
        out = [pts[0]]; k = 0
        while k < len(pts) - 1:
            j = len(pts) - 1
            while j > k + 1 and not los(pts[k], pts[j]):
                j -= 1
            out.append(pts[j]); k = j
        return out

    # ------------------------------------------------------------ any location on the map
    def label(self, n, e):
        """Human label for a point: nearest named place within 150 m, else nearest named street, else coordinates."""
        best = None
        for name, p in self.pads.items():
            d = math.dist(p, (n, e))
            if d < 150 and (best is None or d < best[0]):
                best = (d, name)
        if best:
            return best[1] if best[0] < 40 else f"near {best[1]}"
        bestr = None
        for r in self.roads:
            if not r["name"] or not r["name"].isascii():
                continue
            for a, b in zip(r["pts"], r["pts"][1:]):
                d = dist_point_segment((n, e), a, b)
                if d < 120 and (bestr is None or d < bestr[0]):
                    bestr = (d, r["name"])
        if bestr:
            return bestr[1]
        lat, lon = to_ll(n, e)
        return f"{lat:.5f}, {lon:.5f}"

    def resolve(self, stop, zones, alt_max=85.0, max_move=60.0):
        """A stop is a pad name or {"lat", "lon", optional "name"}. Returns dict(name, n, e, lat, lon, moved_m, kind).
        Raises NoRoute with a reason the user can act on."""
        if isinstance(stop, str):
            if stop not in self.pads:
                raise NoRoute(f"unknown place '{stop}'")
            n, e = self.pads[stop]; lat, lon = to_ll(n, e)
            return dict(name=stop, kind="pad", n=n, e=e, lat=lat, lon=lon, moved_m=0.0)
        try:
            lat, lon = float(stop["lat"]), float(stop["lon"])
        except (KeyError, TypeError, ValueError):
            raise NoRoute("a location needs lat and lon")
        n, e = to_ne(lat, lon)
        if not self.in_map(n, e):
            raise NoRoute("location is outside the covered area of Ras Al Khaimah")
        for z in zones:
            if self._applies(z, alt_max) and self.zone_hit(z, n, e, 0.0):
                raise NoRoute(f"location is inside zone '{z['name']}'")
        free, lab = self.free_space(zones, alt_max)
        main = self._main_label(lab)
        i, j = self.cell(n, e)
        if free[i, j] and lab[i, j] == main:
            pn, pe = n, e
        else:
            try:
                pn, pe = self._nearest_free(n, e, [z for z in zones if self._applies(z, alt_max)],
                                            lambda a, b: free[a, b] and lab[a, b] == main)
            except NoRoute:
                raise NoRoute("no safe landing spot near this location")
            if math.dist((pn, pe), (n, e)) > max_move:
                raise NoRoute(f"location is on or beside buildings; nearest safe landing spot is "
                              f"{math.dist((pn, pe), (n, e)):.0f} m away")
        plat, plon = to_ll(pn, pe)
        nm = (stop.get("name") or "").strip()[:80] or self.label(pn, pe)
        return dict(name=nm, kind="point", n=round(pn, 2), e=round(pe, 2), lat=plat, lon=plon,
                    moved_m=round(math.dist((pn, pe), (n, e)), 1))

    @staticmethod
    def _main_label(lab):
        return int(np.bincount(lab[lab > 0].ravel()).argmax())

    # ------------------------------------------------------------ export
    def geojson(self, conn, t=None):
        t = db.now() if t is None else t
        LL = lambda p: [round(to_ll(*p)[1], 7), round(to_ll(*p)[0], 7)]
        feats = []
        for i, poly in enumerate(self.buildings):
            feats.append(dict(type="Feature", properties=dict(kind="building", id=i),
                              geometry=dict(type="Polygon", coordinates=[[LL(p) for p in poly] + [LL(poly[0])]])))
        for r in self.roads:
            feats.append(dict(type="Feature", properties=dict(kind="road", cls=r["cls"], name=r["name"]),
                              geometry=dict(type="LineString", coordinates=[LL(p) for p in r["pts"]])))
        for w in self.water:
            feats.append(dict(type="Feature", properties=dict(kind="water", water=w["kind"]),
                              geometry=dict(type="LineString", coordinates=[LL(p) for p in w["pts"]])))
        for name, p in self.pads.items():
            feats.append(dict(type="Feature", properties=dict(kind="pad", name=name, **self.pad_info[name]),
                              geometry=dict(type="Point", coordinates=LL(p))))
        for z in self.active_zones(conn, t, t + 24 * 3600):
            g = z["geometry"]
            props = dict(kind="zone", zone_kind=z["kind"], id=z["id"], name=z["name"], floor_m=z["floor_m"],
                         ceiling_m=z["ceiling_m"], active_from=z["active_from"], active_to=z["active_to"], reason=z["reason"])
            if z["shape"] == "circle":
                props["radius_m"] = g["radius_m"]
                geom = dict(type="Point", coordinates=[g["lon"], g["lat"]])
            else:
                ring = [[p[1], p[0]] for p in g["points"]]
                geom = dict(type="Polygon", coordinates=[ring + [ring[0]]])
            feats.append(dict(type="Feature", properties=props, geometry=geom))
        lat0, lon0 = to_ll(self.n0, self.e0); lat1, lon1 = to_ll(self.n1, self.e1)
        return dict(type="FeatureCollection", features=feats, bbox=[lon0, lat0, lon1, lat1],
                    attribution="Map data (c) OpenStreetMap contributors, ODbL",
                    note=f"{len(self.buildings)} buildings mapped in OpenStreetMap; unmapped structures are not known to the planner")


def ensure_airport_zone(conn):
    """Seed the permanent zones: RAK International Airport (outside the map), aerodromes and helipads found in the map."""
    a = config.AIRPORT
    want = [dict(kind="airport", name=f"{a['name']} ({a['code']})", shape="circle",
                 geometry=dict(lat=a["lat"], lon=a["lon"], radius_m=a["radius_m"]), floor_m=0.0, ceiling_m=10000.0,
                 reason="No drone flights near the airport")] + get().map_zones
    have = {r["name"] for r in conn.execute("SELECT name FROM zones")}
    for z in want:
        if z["name"] not in have:
            conn.execute("""INSERT INTO zones(kind, name, shape, geometry, floor_m, ceiling_m, reason, created_at)
                            VALUES (?,?,?,?,?,?,?,?)""",
                         (z["kind"], z["name"], z["shape"], db.dumps(z["geometry"]), z["floor_m"], z["ceiling_m"],
                          z["reason"], db.now()))


def distance_to_airport_km(lat, lon):
    return haversine(lat, lon, config.AIRPORT["lat"], config.AIRPORT["lon"]) / 1000.0


_instance = None


def get():
    global _instance
    if _instance is None:
        _instance = Airspace()
    return _instance
