#!/usr/bin/env python3
"""
SkyMind Order - central management system: customers order a drone from A to B; SkyMind assigns a drone, reserves the
landing pads, issues a signed receipt and flies the order - in a live city simulation or on PX4 SITL drones.

  City backend : N drones on the CDP1 group's physics model (quadcopter_dynamics.py) with the group's ORCA (Python-RVO2)
                 + SkyMind priority (a medical drone keeps its path; the others avoid it with a doubled radius).
  PX4 backend  : the order becomes a receipt for skymind_controller.py --plan (2 PX4 drones in Gazebo); launched only from
                 the dispatcher page on this computer, through scripts/demo_flight.sh (safety checks, operator step, video).
  Strategic    : first-come-first-served; landing pads are reserved in time (no two landings on one pad within PAD_GAP_S);
                 a departure is delayed until its pads are free (register row 8: docks are shared bottlenecks).
Pages: /  (customer, needs the access code)   /dispatch  (dispatcher, localhost only).
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python order/skymind_order.py --port 8095 --code SKY123
"""
import argparse, hashlib, hmac, json, math, os, random, secrets, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = os.path.expanduser("~/cdp1_group/uav_deconfliction")
sys.path.insert(0, GROUP)
STATE_DIR = os.path.expanduser("~/skymind_recovery/order_platform")

# ------------------------------------------------------------------ world: city hubs (metres, x = North, y = East)
CITY_HUBS = {"Hospital": (0.0, 0.0), "Lab": (55.0, 10.0), "Mall": (30.0, 50.0), "Pharmacy": (-35.0, 40.0),
             "Campus": (-45.0, -30.0), "Clinic": (40.0, -45.0), "Depot": (-5.0, -55.0), "Tower": (5.0, 45.0)}
PX4_HUBS = {"West": (7.0, 0.0), "East": (7.0, 10.0), "Centre": (7.0, 5.0), "North-West": (14.0, 0.0),
            "North-East": (14.0, 10.0)}           # Gazebo area; drone homes X1 (0,0), X2 (0,10) are not order hubs
CITY_SPEED, PX4_SPEED, ALT = 4.0, 1.5, 3.0
MAP = None                       # --map rak: real Ras Al Khaimah district (order/rak_map.py), routes avoid buildings
SPEEDUP = 1                      # --speedup k: city simulation runs k steps per wall step (recordings)
MAP_OBST_INFLATE = 6.5           # building box inflation for ORCA (+ 1.5 m agent radius = 8 m keep-out)
PAD_GAP_S = 12.0                 # minimum time between two drones using the same pad
BATTERY_WH, HOVER_W = 74.0, 350.0
SEP_M = 3.0                      # ORCA separation (radius 1.5 m); near miss = < 2 m true 3-D distance
ORCA_T = 4.0                     # ORCA time horizon (s)
MED_R = 1.6                      # medical drone radius factor: others keep a wider berth (it still runs ORCA itself)
# Ambulance mode (--ambulance): a flying medical drone opens a CORRIDOR along its remaining route; other drones pull over
# sideways out of it (like cars for an ambulance), wait at its edge instead of entering, and departures inside it stay on
# the pad. Time-based: only the part of the route the medical drone reaches within CORR_T seconds is closed. ORCA stays on
# for everyone (safety net), so the medical drone still dodges if a drone is somehow left in its way.
CORR_W = 7.0                     # corridor half-width (m)
CORR_T = 20.0                    # close the route the medical drone reaches within this many seconds
CORR_BEHIND = 2.0                # a drone this far behind the medical drone is released (corridor closes behind it)
PAD_HOLD_M = 20.0                # emergency pad priority: a bumped drone hovers this far out until its new slot
CORR_LOOK = 3.0                  # a drone whose next CORR_LOOK s of flight enters the corridor waits at its edge


def now():
    return time.time()


class Store:
    def __init__(self):
        os.makedirs(STATE_DIR, exist_ok=True)
        kp = os.path.join(STATE_DIR, "signing_key.hex")
        if not os.path.exists(kp):
            open(kp, "w").write(secrets.token_hex(32)); os.chmod(kp, 0o600)
        self.key = bytes.fromhex(open(kp).read().strip())
        self.lock = threading.RLock()
        self.orders, self.events = [], []
        self.pads = {}            # hub -> list of (t0, t1, order_id)
        self.log = open(os.path.join(STATE_DIR, "orders.jsonl"), "a")

    def sign(self, body):
        return hmac.new(self.key, json.dumps(body, sort_keys=True, separators=(",", ":")).encode(), hashlib.sha256).hexdigest()

    def event(self, kind, text, order=None):
        e = dict(t=round(now(), 2), kind=kind, text=text, order=order)
        self.events.append(e); self.events = self.events[-getattr(self, "max_events", 300):]
        self.log.write(json.dumps(e) + "\n"); self.log.flush()

    def reserve(self, hub, t_arr, oid):
        """Earliest arrival >= t_arr with no other use of this pad within PAD_GAP_S. Returns the reserved time."""
        uses = sorted(self.pads.get(hub, []))
        t = t_arr
        moved = True
        while moved:
            moved = False
            for (a, b, o) in uses:
                if abs(t - a) < PAD_GAP_S:
                    t = a + PAD_GAP_S; moved = True
        self.pads.setdefault(hub, []).append((t, t + PAD_GAP_S, oid))
        return t


# ------------------------------------------------------------------ city backend (live simulation)
class City:
    """City fleet. Each drone NAVIGATES on its own position estimate (GNSS blended with IMU dead reckoning), so a GNSS
    spoof really drags the drone; separation statistics use the TRUE (simulated) position.
    Chaos: spoof(drone, jump|drift), land_all(), central_down(fallback hold|none), central_up()."""
    AIR = ("to_pickup", "to_dropoff", "braking", "holding", "blind")

    def __init__(self, store, n=12, seed=3, autostart=True, detect=True, ambulance=False, preempt=False):
        import rvo2
        from quadcopter_dynamics import DynamicUAVState, QuadcopterPhysicsSimulator
        self.rvo2 = rvo2
        self.rng = random.Random(seed)
        self.phys = QuadcopterPhysicsSimulator(tau=0.35, max_accel=4.0, max_climb_rate=2.0, enable_wind=True,
                                               steady_wind=(0.4, -0.3, 0.0), gust_intensity=0.3)
        self.store = store
        self.detect = detect                       # GNSS plausibility check on/off (for the A/B experiment)
        self.central_alive, self.fallback, self.down_since = True, "hold", None
        self.sky_closed = False                    # set by land_all(); no new departures until reopen()
        self.ambulance = ambulance                 # corridor for medical drones on/off (A/B)
        self.preempt = preempt                     # emergency dispatch: a medical order may take a drone without a parcel
        self.preempted = 0                         # normal orders put back in the queue by emergency dispatch
        self.corridors = []                        # [dict(id, pts)] - published to the dispatcher page
        self.yield_s = 0.0                         # drone-seconds spent yielding (cost of the corridor to the fleet)
        self.yield_blocked = 0                     # pull-overs refused by the building check (held in place instead)
        self.spoofs = {}                           # drone id -> dict(kind, off=[n,e], rate=[n,e])
        hubs = list(CITY_HUBS)
        self.drones = []
        for i in range(n):
            h = hubs[i % len(hubs)]
            x, y = CITY_HUBS[h]
            x += (i // len(hubs)) * 3.0
            self.drones.append(dict(id=f"C{i + 1:02d}", hub=h, x=x, y=y, z=0.0, vx=0.0, vy=0.0, state="idle",
                                    battery=100.0 - 5 * (i % 4), legs=[], order=None, medical=False, avoiding=False,
                                    depart_at=None, est=[x, y], rep=[x, y], bias=[0.0, 0.0], uncertain=False,
                                    hold_t=0.0, phys=DynamicUAVState(id=str(i), x=x, y=y, z=0.0)))
        self.t = 0.0
        self.min_sep, self.near_miss, self.near_miss_events = 1e9, 0, 0
        self._pair_close = set()
        self._bbox = [(min(p[0] for p in b), max(p[0] for p in b), min(p[1] for p in b), max(p[1] for p in b))
                      for b in MAP.buildings] if MAP is not None else []
        if autostart:
            threading.Thread(target=self.loop, daemon=True).start()

    # ---------------------------------------------------------------- chaos controls
    def spoof(self, did, kind="jump", metres=15.0, rate=0.6):
        d = next(x for x in self.drones if x["id"] == did)
        ang = self.rng.uniform(0, 2 * math.pi)
        u = (math.cos(ang), math.sin(ang))
        self.spoofs[did] = dict(kind=kind, off=[u[0] * metres, u[1] * metres] if kind == "jump" else [0.0, 0.0],
                                rate=[u[0] * rate, u[1] * rate] if kind == "drift" else [0.0, 0.0])
        self.store.event("chaos", f"GNSS SPOOFING on {did}: " + (f"position jumps {metres:.0f} m" if kind == "jump"
                                                                 else f"position drifts {rate:.1f} m/s"), d["order"]["id"] if d["order"] else None)

    def land_all(self):
        n = 0
        for d in self.drones:
            if d["state"] in self.AIR:
                self._abort(d, "land-all order")
                n += 1
        self.sky_closed = True
        self.store.event("chaos", f"LAND ALL NOW: sky CLOSED; {n} airborne drones braking and landing in place")

    def reopen(self):
        self.sky_closed = False
        self.store.event("chaos", "Sky reopened - departures allowed again")

    def central_down(self, fallback="hold"):
        self.central_alive, self.fallback, self.down_since = False, fallback, self.t
        for d in self.drones:
            if d["state"] in ("to_pickup", "to_dropoff") and d["phys"].z > -0.5:
                self._ground_cancel(d, requeue=True)
                continue
            if d["state"] in ("to_pickup", "to_dropoff"):
                if fallback in ("hold", "v2v"):
                    d["state"], d["hold_t"] = "braking", 0.0
                    d["after_brake"] = "holding"
                else:
                    d["state"] = "blind"            # keeps flying its leg with no coordination
        self.store.event("chaos", f"SKYMIND CENTRAL DOWN - drone fallback: "
                         + {"hold": "brake, hover 10 s, then land in place (no avoidance)",
                            "v2v": "brake, hover 10 s, land in place - onboard ORCA from neighbours' broadcasts",
                            "none": "NONE (continue without avoidance)"}[fallback])

    def central_up(self):
        self.central_alive = True
        self.store.event("chaos", "SkyMind central back up - new orders accepted; landed drones wait for new tasks")

    def _ground_cancel(self, d, requeue):
        """A drone still on the pad (not yet airborne) simply stays there; its order is re-queued or aborted."""
        o = d["order"]
        if o:
            o["status"], o["drone"] = ("queued", None) if requeue else ("aborted", o.get("drone"))
            if not requeue:
                o["abort_reason"] = "cancelled on the pad"
        d.update(state="idle", order=None, medical=False, legs=[], depart_at=None)
        d["phys"].vx = d["phys"].vy = d["phys"].vz = 0.0; d["phys"].z = 0.0

    def _abort(self, d, why):
        if d["phys"].z > -0.5 and d["state"] in ("to_pickup", "to_dropoff"):
            return self._ground_cancel(d, requeue=False)
        o = d["order"]
        if o and o["status"] not in ("delivered",):
            o["status"] = "aborted"; o["abort_reason"] = why
        d["state"], d["after_brake"] = "braking", "landing"

    # ---------------------------------------------------------------- simulation
    def loop(self):
        dt = 0.05
        while True:
            t0 = now()
            with self.store.lock:
                for _ in range(SPEEDUP):
                    self.step(dt)
            time.sleep(max(0.0, dt - (now() - t0)))

    def sense(self, d, dt):
        """GNSS report (possibly spoofed) + IMU dead reckoning. Integrity check: over a sliding window (<= 10 s) the
        displacement GNSS reports must match the displacement the IMU integrates (bias walk <= 0.05 m/s -> <= 0.5 m
        in 10 s). Mismatch > 2.5 m -> position UNCERTAIN: navigate on (trusted GNSS fix at window start + IMU
        displacement since). Catches jumps at once and drifts >~0.3 m/s within seconds; slower drifts are NOT caught."""
        p = d["phys"]
        sp = self.spoofs.get(d["id"])
        if sp:
            sp["off"][0] += sp["rate"][0] * dt; sp["off"][1] += sp["rate"][1] * dt
        off = sp["off"] if sp else (0.0, 0.0)
        d["rep"] = [p.x + off[0] + self.rng.gauss(0, 0.05), p.y + off[1] + self.rng.gauss(0, 0.05)]
        d["bias"][0] += self.rng.gauss(0, 0.004); d["bias"][1] += self.rng.gauss(0, 0.004)        # IMU velocity bias walk
        d["bias"] = [max(-0.05, min(0.05, b)) for b in d["bias"]]
        ins = d.setdefault("ins", [0.0, 0.0])
        ins[0] += (p.vx + d["bias"][0]) * dt; ins[1] += (p.vy + d["bias"][1]) * dt
        h = d.setdefault("gh", [])
        if not h or self.t - h[-1][0] >= 0.5:
            h.append((self.t, tuple(d["rep"]), tuple(ins)))
            while len(h) > 1 and self.t - h[1][0] >= 10.0:
                h.pop(0)
        if not self.detect:
            d["est"] = list(d["rep"]); return                                       # no check: trust GNSS blindly
        if d["uncertain"]:
            a, ai = d["anchor"]
            d["est"] = [a[0] + ins[0] - ai[0], a[1] + ins[1] - ai[1]]; return       # ignore GNSS
        t0, g0, i0 = h[0]
        mis = math.hypot((d["rep"][0] - g0[0]) - (ins[0] - i0[0]), (d["rep"][1] - g0[1]) - (ins[1] - i0[1]))
        if mis > 2.5 and d["state"] in self.AIR:
            d["uncertain"], d["anchor"] = True, (g0, i0)
            d["est"] = [g0[0] + ins[0] - i0[0], g0[1] + ins[1] - i0[1]]
            self.store.event("detect", f"{d['id']}: GNSS moved {mis:.1f} m differently from the inertial sensors in the last "
                                       f"{self.t - t0:.1f} s - position UNCERTAIN; navigating on inertial estimate, others keep "
                                       f"3x distance, braking and landing in place", d["order"]["id"] if d["order"] else None)
            self._abort(d, "GNSS spoofing detected")
            return
        d["est"] = list(d["rep"])

    def step(self, dt):
        self.t += dt
        wind = self.phys.update_gust(dt)
        for d in self.drones:
            self.sense(d, dt)
        pref = {}
        for d in self.drones:
            st = d["state"]
            if st == "landing":                   # descends in place but KEEPS avoiding sideways (ORCA) until near ground
                pref[d["id"]] = (0.0, 0.0, 0.8)
                continue
            if st not in self.AIR:
                continue
            p = d["phys"]
            vz = 1.5 * (-ALT - p.z)
            if st in ("braking", "holding"):
                pref[d["id"]] = (0.0, 0.0, vz)
                if st == "braking" and math.hypot(p.vx, p.vy) < 0.3:
                    d["state"] = d.get("after_brake", "landing")
                    if d["state"] == "landing":
                        self.store.event("landing", f"{d['id']} landing in place", d["order"]["id"] if d["order"] else None)
                if st == "holding":
                    d["hold_t"] += dt
                    if d["hold_t"] > 10.0:
                        self._abort(d, "SkyMind central down (fallback)"); d["state"] = "landing"
                continue
            if d["depart_at"] and now() < d["depart_at"]:
                pref[d["id"]] = (0.0, 0.0, 0.0); continue
            pw = [(h, u) for h, u in d.get("pad_wait", {}).items() if now() < u]
            if pw and d["legs"] and not (len(d["legs"][0]) > 2 and d["legs"][0][2] == "via") and \
                    any(math.dist(d["est"], CITY_HUBS[h]) < PAD_HOLD_M for h, u in pw):
                pref[d["id"]] = (0.0, 0.0, vz if p.z < -0.3 else 0.0)   # pad given to a medical drone: wait out here
                d["pad_hold"] = True
                continue
            d["pad_hold"] = False
            if not d["legs"]:                     # a drone flying blind reached the end of its route: land there
                if d["order"] and d["order"]["status"] not in ("aborted",):
                    d["order"]["status"] = "landing"
                d["state"] = "landing"
                continue
            tx, ty = d["legs"][0][0], d["legs"][0][1]
            via = len(d["legs"][0]) > 2 and d["legs"][0][2] == "via"
            ex, ey = tx - d["est"][0], ty - d["est"][1]                             # navigate on the ESTIMATE
            dist = math.hypot(ex, ey)
            if via:                               # slow down before a sharp turn so the corner is not cut
                turn = 0.0
                if len(d["legs"]) > 1:
                    nx_, ny_ = d["legs"][1][0] - tx, d["legs"][1][1] - ty
                    c = (ex * nx_ + ey * ny_) / max(1e-6, dist * math.hypot(nx_, ny_))
                    turn = math.degrees(math.acos(max(-1.0, min(1.0, c))))
                sp = CITY_SPEED if turn < 20 else max(3.0, min(CITY_SPEED, 0.9 * dist + 3.0 * math.cos(math.radians(min(turn, 89)))))
            else:
                sp = min(CITY_SPEED, 0.8 * dist + 0.2)
            pref[d["id"]] = (ex / max(dist, 1e-6) * sp, ey / max(dist, 1e-6) * sp, vz)
            if via and dist < 3.0:
                d["legs"].pop(0)                                                   # pass through, no stop
            elif dist < 0.8 and abs(p.z + ALT) < 0.6:
                d["legs"].pop(0)
                self.arrived(d)
        self._apply_corridors(pref, dt)
        cmd = dict(pref)
        air = [d for d in self.drones if d["id"] in pref and d["phys"].z < -0.3]      # climbing drones join early
        if self.central_alive:
            coord = [d for d in air if d["state"] != "blind"]
        elif self.fallback == "v2v":
            coord = air                           # onboard ORCA from neighbours' broadcast states (0.2 s old)
        else:
            coord = []
        for d in self.drones:
            h = d.setdefault("bc_hist", [])
            h.append((tuple(d["est"]), (d["phys"].vx, d["phys"].vy))); del h[:-4]
        for d in air:
            d["avoiding"] = False
        if coord:
            sim = self.rvo2.PyRVOSimulator(dt, 15.0, 10, ORCA_T, 2.0, SEP_M / 2, CITY_SPEED * 1.6, (0.0, 0.0))
            v2v = not self.central_alive
            for d in coord:
                r = SEP_M / 2 * (3.0 if d["uncertain"] else MED_R if d["medical"] else 1.0)
                (pn, pe), (vn, ve) = d["bc_hist"][0] if v2v else ((d["est"][0], d["est"][1]), (d["phys"].vx, d["phys"].vy))
                if v2v:                               # each drone knows ITS OWN state now, others' from the broadcast
                    pn, pe = pn + vn * 0.15, pe + ve * 0.15     # receiver extrapolates the 0.2 s-old broadcast (imperfect)
                sim.addAgent((pn, pe), 15.0, 10, ORCA_T, 2.0, r, CITY_SPEED * 1.6, (vn, ve))
            for k, d in enumerate(coord):
                sim.setAgentPrefVelocity(k, pref[d["id"]][:2])
            sim.doStep()
            for k, d in enumerate(coord):
                v = sim.getAgentVelocity(k)          # medical drones ALSO obey ORCA (priority = wider berth from others)
                if MAP is not None:                  # an ORCA dodge must not lead into a building's keep-out
                    v = self._building_safe(d, v, pref[d["id"]][:2])
                d["avoiding"] = math.hypot(v[0] - pref[d["id"]][0], v[1] - pref[d["id"]][1]) > 0.3
                cmd[d["id"]] = (v[0], v[1], pref[d["id"]][2])
        for d in self.drones:
            p = d["phys"]
            if d["id"] in cmd:
                self.phys.step_uav(p, cmd[d["id"]], dt, wind)
                d["battery"] = max(0.0, d["battery"] - HOVER_W * dt / 3600 / BATTERY_WH * 100)
                if d["state"] == "landing" and p.z >= -0.05:
                    p.z = 0.0
                    self.landed(d)
            elif d["state"] == "idle" and d["battery"] < 100:
                d["battery"] = min(100.0, d["battery"] + 0.4 * dt)
            d.update(x=p.x, y=p.y, z=p.z, vx=p.vx, vy=p.vy)
        airborne = [d for d in self.drones if d["z"] < -1.0]
        close = set()
        for i in range(len(airborne)):
            for j in range(i + 1, len(airborne)):
                a, b = airborne[i], airborne[j]
                s = math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"]))
                self.min_sep = min(self.min_sep, s)
                if s < 2.0:
                    self.near_miss += 1
                    close.add((a["id"], b["id"]))
        for pr in close - self._pair_close:
            self.near_miss_events += 1
            self.store.event("near_miss", f"NEAR MISS {pr[0]}-{pr[1]} (< 2 m, true positions)")
        self._pair_close = close

    # ---------------------------------------------------------------- ambulance mode
    @staticmethod
    def _closest(p, pts):
        """Closest point of polyline pts to p: (distance, arc length from pts[0], closest point, segment direction)."""
        best, s0 = None, 0.0
        for a, b in zip(pts, pts[1:]):
            L = math.dist(a, b)
            if L < 1e-6:
                continue
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            t = max(0.0, min(L, (p[0] - a[0]) * ux + (p[1] - a[1]) * uy))
            c = (a[0] + ux * t, a[1] + uy * t)
            dd = math.dist(p, c)
            if best is None or dd < best[0] - 1e-9:
                best = (dd, s0 + t, c, (ux, uy))
            s0 += L
        return best

    def _corridor_pts(self, m):
        """Remaining route of medical drone m, cut to the length it flies in CORR_T s."""
        pts, left = [tuple(m["est"])], CITY_SPEED * CORR_T
        for l in m["legs"]:
            q = (l[0], l[1]); L = math.dist(pts[-1], q)
            if L >= left:
                f = left / max(L, 1e-6)
                pts.append((pts[-1][0] + f * (q[0] - pts[-1][0]), pts[-1][1] + f * (q[1] - pts[-1][1]))); break
            pts.append(q); left -= L
        return pts

    def _in_corridor(self, p, c):
        """(inside, distance, closest point, direction): inside = within CORR_W of the corridor and not behind it."""
        r = self._closest(p, c["pts"])
        if r is None:
            return False, 1e9, None, None
        dd, s, cp, u = r
        if s < 1e-6:                                # beside or behind the medical drone: released once CORR_BEHIND behind
            a = c["pts"][0]
            if (p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1] < -CORR_BEHIND:
                return False, dd, cp, u
            dd = math.dist(p, a) if (p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1] < 0 else dd
        return dd < CORR_W, dd, cp, u

    def _apply_corridors(self, pref, dt):
        for d in self.drones:
            d["yield"] = None
        self.corridors = []
        if not self.ambulance or not self.central_alive:
            return
        for m in self.drones:
            if m["medical"] and m["state"] in ("to_pickup", "to_dropoff") and m["legs"]:
                c = dict(id=m["id"], pts=self._corridor_pts(m))
                if len(c["pts"]) >= 2:
                    self.corridors.append(c)
        if not self.corridors:
            return
        for d in self.drones:
            if d["medical"] or d["id"] not in pref or d["state"] not in ("to_pickup", "to_dropoff"):
                continue
            p, (vx, vy, vz) = d["est"], pref[d["id"]]
            on_pad = d["phys"].z > -0.3
            for c in self.corridors:
                inside, dd, cp, u = self._in_corridor(p, c)
                if inside and on_pad:                                       # departure inside the corridor: stay down
                    pref[d["id"]] = (0.0, 0.0, 0.0); d["yield"] = "pad"; break
                if inside:                                                  # pull over: straight out sideways
                    if dd > 0.3:
                        ox, oy = (p[0] - cp[0]) / dd, (p[1] - cp[1]) / dd
                    else:                                                   # on the centre line: go to the right
                        ox, oy = u[1], -u[0]
                    sp = min(CITY_SPEED, 1.2 * (CORR_W + 1.0 - dd) + 0.8)
                    v = (ox * sp, oy * sp)
                    if MAP is not None and self._building_safe(d, v, (0.0, 0.0)) != v:
                        self.yield_blocked += 1; v = (0.0, 0.0)             # never pull over into a building's keep-out
                    pref[d["id"]] = (v[0], v[1], vz); d["yield"] = "pull_over"; break
                if not on_pad and (vx or vy):                               # about to enter: wait at the edge
                    ahead = [(p[0] + vx * k * CORR_LOOK / 4, p[1] + vy * k * CORR_LOOK / 4) for k in (1, 2, 3, 4)]
                    if any(self._in_corridor(q, c)[0] for q in ahead):
                        pref[d["id"]] = (0.0, 0.0, vz); d["yield"] = "edge"; break
                if on_pad and (vx or vy or vz):                             # do not take off into the corridor
                    if self._in_corridor(p, dict(pts=c["pts"]))[1] < CORR_W + 3.0:
                        pref[d["id"]] = (0.0, 0.0, 0.0); d["yield"] = "pad"; break
            if d["yield"]:
                self.yield_s += dt
                if not d.get("yield_logged") == d["yield"] + c["id"]:
                    d["yield_logged"] = d["yield"] + c["id"]
                    self.store.event("corridor", f"{d['id']} " + {"pull_over": "pulls over", "edge": "waits at the corridor edge",
                                                                    "pad": "holds on the pad"}[d["yield"]]
                                     + f" for medical {c['id']}", d["order"]["id"] if d["order"] else None)

    def _bdist(self, n, e):
        best = 1e9
        for k, (n0, n1, e0, e1) in enumerate(self._bbox):
            if n0 - best <= n <= n1 + best and e0 - best <= e <= e1 + best:
                best = min(best, MAP.dist_to_building((n, e), MAP.buildings[k]))
        return best

    def _building_safe(self, d, v, vp, look=1.5):
        """Keep the ORCA velocity unless it carries the drone inside a building's keep-out within `look` s (and closer
        than it is now): then try rotated / slower versions of it, and finally slow to a near stop (the other drone,
        also running ORCA, then resolves the conflict)."""
        n, e = d["est"]
        if math.hypot(v[0] - vp[0], v[1] - vp[1]) < 0.3:
            return v                                     # not dodging: the planned route already keeps 11 m
        from rak_map import MARGIN
        now_d = self._bdist(n, e)
        ok = lambda w: (self._bdist(n + w[0] * look, e + w[1] * look) >= MARGIN or
                        self._bdist(n + w[0] * look, e + w[1] * look) >= now_d)
        if ok(v):
            return v
        for ang in (25, -25, 50, -50, 75, -75):
            c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            for k in (1.0, 0.6):
                w = (k * (v[0] * c - v[1] * s_), k * (v[0] * s_ + v[1] * c))
                if ok(w):
                    return w
        self.bldg_holds = getattr(self, "bldg_holds", 0) + 1
        return (0.15 * v[0], 0.15 * v[1])

    def arrived(self, d):
        o = d["order"]
        if d["state"] == "to_pickup":
            d["state"] = "to_dropoff"; o["status"] = "flying"
            self.store.event("pickup", f"{d['id']} picked up order {o['id']} at {o['pickup']}", o["id"])
        elif d["state"] == "to_dropoff":
            d["state"] = "landing"; o["status"] = "landing"

    def landed(self, d):
        o = d["order"]
        if o and o["status"] == "landing":
            o["status"] = "delivered"; o["delivered_t"] = now(); d["hub"] = o["dropoff"]
            o["landing_error_m"] = round(math.dist((d["x"], d["y"]), d.get("goal", (d["x"], d["y"]))), 2)
            self.store.event("delivered", f"order {o['id']} delivered at {o['dropoff']} by {d['id']} "
                                          f"({o['delivered_t'] - o['created_t']:.0f} s after ordering"
                                          + (f", landed {o['landing_error_m']} m from the pad" if o["landing_error_m"] > 2 else "") + ")", o["id"])
        elif o:
            self.store.event("landed", f"{d['id']} landed in place, order {o['id']} {o['status']} ({o.get('abort_reason', '')})", o["id"])
        d["hub"] = d["hub"] if o is None or o["status"] == "delivered" else None
        d["order"], d["medical"], d["state"], d["legs"], d["depart_at"] = None, False, "idle", [], None
        d["pad_wait"] = {}
        if d["uncertain"]:
            d["state"] = "grounded"                     # detected GNSS fault: out of service until inspected
            self.store.event("landed", f"{d['id']} grounded for inspection (GNSS fault)")
        d["phys"].vx = d["phys"].vy = d["phys"].vz = 0.0

    def _claim_pad(self, hub, t, oid):
        """Emergency pad priority: the medical order takes the pad at t; normal reservations within PAD_GAP_S of it are
        moved behind it, and their drones hover PAD_HOLD_M out from the pad (or stay on their pad) until the new slot."""
        byid = {o["id"]: o for o in self.store.orders}
        uses = self.store.pads.setdefault(hub, [])
        live = lambda u: byid.get(u[2], {}).get("status") not in (None, "delivered", "aborted")
        near = [u for u in uses if abs(u[0] - t) < PAD_GAP_S and u[2] != oid]
        if any(live(u) and byid[u[2]]["priority"] == "medical" for u in near):   # another emergency: queue behind it
            return self.store.reserve(hub, t, oid)
        bumped = [u for u in near if live(u)]                       # normal orders move back
        uses[:] = [u for u in uses if u not in near]                # stale slots (order already done) are dropped
        uses.append((t, t + PAD_GAP_S, oid))
        for (a, b, o2) in bumped:
            t2 = self.store.reserve(hub, t + PAD_GAP_S, o2)
            dr = next((x for x in self.drones if x["order"] and x["order"]["id"] == o2), None)
            if dr:
                dr.setdefault("pad_wait", {})[hub] = t2
                self.bumped = getattr(self, "bumped", 0) + 1
                self.store.event("pad", f"pad {hub} given to medical order {oid}: {dr['id']} (order {o2}) waits "
                                        f"{t2 - a:.0f} s more, hovering {PAD_HOLD_M:.0f} m out", o2)
        return t

    def assign(self, o):
        if not self.central_alive or self.sky_closed:
            return None
        p, q = CITY_HUBS[o["pickup"]], CITY_HUBS[o["dropoff"]]
        best = None
        med = o["priority"] == "medical"
        for d in self.drones:
            take = (self.preempt and med and d["state"] == "to_pickup" and not d["medical"] and not d["uncertain"]
                    and d["order"] is not None)                     # flying out to collect a parcel: carries nothing yet
            if d["state"] != "idle" and not take:
                continue
            leg1 = math.dist((d["x"], d["y"]), p); leg2 = math.dist(p, q)
            need = ((leg1 + leg2) / CITY_SPEED + 40) * HOVER_W / 3600 / BATTERY_WH * 100 * 1.25
            if d["battery"] - need < 20:
                continue
            score = leg1 / CITY_SPEED + (0 if o["priority"] == "medical" else (100 - d["battery"]) * 0.05)
            if best is None or score < best[0]:
                best = (score, d, leg1, leg2)
        if best is None:
            return None
        _, d, leg1, leg2 = best
        if d["state"] == "to_pickup":                               # emergency dispatch: its normal order goes back
            prev = d["order"]
            prev["status"], prev["drone"] = "queued", None
            self.preempted += 1
            self.store.event("preempt", f"EMERGENCY DISPATCH: {d['id']} drops normal order {prev['id']} (no parcel on board, "
                                        f"order re-queued) and flies medical order {o['id']}", o["id"])
            d["legs"], d["depart_at"] = [], None
            for h in self.store.pads:                               # free the pads it had reserved
                self.store.pads[h] = [u for u in self.store.pads[h] if u[2] != prev["id"]]
        if self.preempt and med:                                    # emergency pad priority: first slot, others move back
            t_pick = self._claim_pad(o["pickup"], now() + leg1 / CITY_SPEED + 3, o["id"])
            t_drop = self._claim_pad(o["dropoff"], t_pick + leg2 / CITY_SPEED + 3, o["id"])
        else:
            t_pick = self.store.reserve(o["pickup"], now() + leg1 / CITY_SPEED + 3, o["id"])
            t_drop = self.store.reserve(o["dropoff"], t_pick + leg2 / CITY_SPEED + 3, o["id"])
        delay = max(0.0, t_pick - (now() + leg1 / CITY_SPEED + 3))
        k = sum(1 for x in self.drones if x is not d and (x["hub"] == o["dropoff"] and x["state"] == "idle"
                                                        or x["order"] and x["order"]["dropoff"] == o["dropoff"]))
        if MAP is not None:                       # parking spot: outside every building's keep-out, 3 m from other spots
            taken = [x["goal"] for x in self.drones if x is not d and x.get("goal") and (x["state"] != "idle" or x["hub"] == o["dropoff"])]
            spot = None
            for r_ in (0.0, 3.0, 6.0, 9.0, 12.0):
                for ang in range(0, 360, 45):
                    c_ = (q[0] + r_ * math.cos(math.radians(ang)), q[1] + r_ * math.sin(math.radians(ang)))
                    if MAP.free(*MAP.cell(*c_)) and all(math.dist(c_, t_) >= 3.0 for t_ in taken):
                        spot = c_; break
                    if r_ == 0.0:
                        break
                if spot:
                    break
            q = spot or q
        else:
            q = (q[0] + 3.0 * ((k + 1) // 2) * (1 if k % 2 else -1), q[1] + 3.0 * (k > 0))     # own parking spot beside the pad
        if MAP is not None:                       # strategic routing around the real buildings
            legs = [(w[0], w[1], "via") for w in MAP.route((d["x"], d["y"]), p)[:-1]] + [(p[0], p[1], "pickup")]
            legs += [(w[0], w[1], "via") for w in MAP.route(p, q)[:-1]] + [(q[0], q[1], "dropoff")]
        else:
            legs = [(p[0], p[1], "pickup"), (q[0], q[1], "dropoff")]
        d.update(state="to_pickup", order=o, medical=o["priority"] == "medical", legs=legs, goal=q,
                 depart_at=now() + delay if delay > 0.5 else None)
        return d, dict(pickup_eta_s=round(t_pick - now(), 1), dropoff_eta_s=round(t_drop - now(), 1),
                       departure_delay_s=round(delay, 1), route=[[round(d["x"], 2), round(d["y"], 2)], list(p), list(q)])

    def snapshot(self):
        return [dict(id=d["id"], backend="city", x=round(d["x"], 2), y=round(d["y"], 2), alt=round(-d["z"], 2),
                     state=d["state"], battery=round(d["battery"], 1), order=d["order"]["id"] if d["order"] else None,
                     medical=d["medical"], avoiding=d["avoiding"], target=list(d["legs"][0][:2]) if d["legs"] else None,
                     route=[list(l[:2]) for l in d["legs"][:40]] if MAP is not None else None,
                     uncertain=d["uncertain"], yld=d.get("yield"), pad_hold=bool(d.get("pad_hold")), gnss=[round(v, 2) for v in d["rep"]] if d["id"] in self.spoofs else None)
                for d in self.drones]


# ------------------------------------------------------------------ PX4 backend (receipt -> skymind_controller.py)
class PX4:
    """Two PX4 SITL drones in Gazebo (controller scenario xcollide: X1 home (0,0), X2 home (0,10)). Orders use the three
    delivery hubs only (the homes are not order hubs). Each free drone can take one order; the dispatcher's
    'Approve & launch' flies ALL awaiting PX4 orders in ONE controller run (both drones, routes may cross; tactical
    layer on). A drone without an order hovers above its home pad. Two orders never share a pickup or drop-off hub."""
    HOMES = {"X1": (0.0, 0.0), "X2": (0.0, 10.0)}

    def __init__(self, store):
        self.store = store
        self.drones = [dict(id=k, backend="px4", hub=f"home {k}", x=v[0], y=v[1], alt=0.0, state="idle", battery=100.0,
                            order=None, spawn=v) for k, v in self.HOMES.items()]
        self.proc, self.label = None, None
        threading.Thread(target=self.watch, daemon=True).start()

    def assign(self, o):
        if self.proc:
            return None                                   # a flight is in progress: wait for the next launch window
        busy = [d["order"] for d in self.drones if d["order"]]
        if any(b["pickup"] in (o["pickup"], o["dropoff"]) or b["dropoff"] in (o["pickup"], o["dropoff"]) for b in busy):
            return None
        free = [d for d in self.drones if d["state"] == "idle"]
        if not free:
            return None
        p, q = PX4_HUBS[o["pickup"]], PX4_HUBS[o["dropoff"]]
        d = min(free, key=lambda d: math.dist(d["spawn"], p))
        d.update(state="awaiting_launch", order=o)
        leg1, leg2 = math.dist(d["spawn"], p), math.dist(p, q)
        return d, dict(pickup_eta_s=round(leg1 / PX4_SPEED + 25, 1), dropoff_eta_s=round((leg1 + leg2) / PX4_SPEED + 33, 1),
                       departure_delay_s=0.0, route=[list(d["spawn"]), list(p), list(q)])

    @staticmethod
    def path(points, hold_s=3.0):
        rows, t = [], 0.0
        for (a, b) in zip(points, points[1:]):
            L = math.dist(a, b); T = L / PX4_SPEED if L > 0 else 0.0
            u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L) if L > 0 else (0.0, 0.0)
            k = 0
            while k * 0.25 < T:
                s = k * 0.25 * PX4_SPEED
                rows.append([round(t + k * 0.25, 3), round(a[0] + u[0] * s, 3), round(a[1] + u[1] * s, 3), -ALT,
                             round(u[0] * PX4_SPEED, 3), round(u[1] * PX4_SPEED, 3), 0.0]); k += 1
            t += T
            for h in range(int(hold_s / 0.25)):
                rows.append([round(t + h * 0.25, 3), b[0], b[1], -ALT, 0.0, 0.0, 0.0])
            t += hold_s
        return rows

    def receipt(self):
        paths = {}
        for d in self.drones:
            o = d["order"]
            if o:
                paths[d["id"]] = self.path([d["spawn"], PX4_HUBS[o["pickup"]], PX4_HUBS[o["dropoff"]]])
        T_end = max(r[-1][0] for r in paths.values())
        for d in self.drones:
            if d["id"] not in paths:                      # no order: hover above the home pad for the whole flight
                paths[d["id"]] = [[round(i * 0.25, 3), d["spawn"][0], d["spawn"][1], -ALT, 0.0, 0.0, 0.0]
                                  for i in range(int(T_end / 0.25) + 1)]
        body = dict(planner="skymind-order", planner_source="SkyMind Order dispatcher (direct legs, 1.5 m/s; tactical layer on PX4)",
                    dt=0.25, orders={d["id"]: d["order"]["id"] for d in self.drones if d["order"]},
                    drones={d["id"][1]: dict(start_ne=paths[d["id"]][0][1:3], goal_ne=paths[d["id"]][-1][1:3],
                                             trajectory=paths[d["id"]]) for d in self.drones},
                    plan_metrics=dict(min_separation_m=None, conflict_count=None))
        body["authorisation_id"] = "SKM-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
        return body

    def launch(self, o=None):
        """Fly every PX4 order awaiting launch in one controller run."""
        if self.proc:
            return False
        flying = [d for d in self.drones if d["state"] == "awaiting_launch"]
        if not flying:
            return False
        rc = self.receipt()
        label = "ORDER-" + "-".join(d["order"]["id"] for d in flying)
        path = os.path.join(STATE_DIR, f"px4_receipt_{label}.json")
        json.dump(rc, open(path, "w"), indent=1)
        log = open(os.path.join(STATE_DIR, f"{label}.log"), "w")
        env = dict(os.environ, SKYMIND_MARKERS=path, SKYMIND_CAM="5.0,6.95,14.0,5.0,7.0,0.0")
        self.proc = subprocess.Popen([os.path.expanduser("~/skymind_ws/scripts/demo_flight.sh"), label,
                                      f"--coordination tactical --plan {path}"], stdout=log, stderr=subprocess.STDOUT,
                                     env=env, cwd=os.path.expanduser("~/skymind_ws"))
        self.label, self.launch_t = label, time.time()
        for d in flying:
            d["state"] = "launching"; d["order"]["status"] = "launching"; d["order"]["px4_label"] = label
            d["order"]["px4_receipt"] = rc["authorisation_id"]
        self.store.event("launch", f"PX4 flight {label} approved by the dispatcher - receipt {rc['authorisation_id']}, "
                                   f"{len(flying)} order(s), both drones airborne, tactical layer ON")
        return True

    def watch(self):
        import csv, glob
        while True:
            time.sleep(1.0)
            with self.store.lock:
                if not self.proc:
                    continue
                sess = [p for p in sorted(glob.glob(os.path.expanduser(f"~/skymind_recovery/mission_logs/campaign/{self.label}_session_*")))
                        if os.path.getmtime(p) >= self.launch_t - 5]          # only THIS flight's folder, never an older one
                if sess:
                    try:
                        tail = open(os.path.join(sess[-1], "gazebo_truth.csv")).read().splitlines()[-8:]
                        for r in csv.reader(tail):
                            if r and r[0] != "wall_time" and r[1] in ("x500_0", "x500_1"):
                                x = self.drones[0] if r[1] == "x500_0" else self.drones[1]
                                x.update(x=float(r[3]), y=float(r[2]), alt=float(r[4]))
                    except Exception:
                        pass
                for d in self.drones:
                    if d["state"] == "launching" and d["alt"] > 1.0:
                        d["state"] = "flying"; d["order"]["status"] = "flying"
                if self.proc.poll() is not None:
                    # the CONTROLLER's run summary decides - never the script's exit code
                    runs = [p for p in glob.glob(os.path.expanduser(f"~/skymind_recovery/mission_logs/campaign/*_{self.label}_*"))
                            if "_session_" not in p and os.path.getmtime(p) >= self.launch_t - 5]
                    summ, why = {}, "no controller run summary found"
                    if runs:
                        try:
                            rd = max(runs, key=os.path.getmtime)
                            summ = json.load(open(os.path.join(rd, "summary.json")))
                            ab = [r for r in csv.reader(open(os.path.join(rd, "events.csv"))) if len(r) > 4 and r[2] == "ABORT"]
                            why = ab[0][4] if ab else summ.get("final_state", "?")
                        except Exception as exc:
                            why = f"run summary unreadable ({exc})"
                    ok = bool(summ.get("mission_completed"))
                    # took off = PX4 confirmed arming (an "airborne" separation can appear on the ground when the barometer drifts)
                    flew = False
                    try:
                        flew = any(len(r) > 2 and r[2] == "ARMED" for r in csv.reader(open(os.path.join(rd, "events.csv"))))
                    except Exception:
                        pass
                    for d in self.drones:
                        o = d["order"]
                        if not o:
                            d.update(state="idle", order=None); continue
                        if ok:
                            o["status"] = "delivered"; o["delivered_t"] = now()
                            self.store.event("delivered", f"order {o['id']} delivered at {o['dropoff']} by PX4 drone {d['id']}", o["id"])
                        elif not flew:
                            o["status"] = "awaiting_launch"; d["state"] = "awaiting_launch"
                            self.store.event("failed", f"PX4 flight did not take off ({why}) - order {o['id']} kept, awaiting a new approval", o["id"])
                            continue
                        else:
                            o["status"] = "failed"; o["fail_reason"] = why; o["delivered_t"] = now()
                            self.store.event("failed", f"order {o['id']} FAILED on PX4 drone {d['id']}: {why}", o["id"])
                        d.update(state="idle", order=None)
                    self.proc = None
                    if ok:                                # next flight: drones start where they landed (needs a new scenario)
                        self.store.event("info", "PX4 drones landed at their drop-off hubs; simulator restarts at the homes for the next flight")
                        for d in self.drones:
                            d["spawn"] = self.HOMES[d["id"]]

    def snapshot(self):
        return [dict(id=d["id"], backend="px4", x=round(d["x"], 2), y=round(d["y"], 2), alt=round(d["alt"], 2), state=d["state"],
                     battery=d["battery"], order=d["order"]["id"] if d["order"] else None, medical=False, avoiding=False,
                     target=list(PX4_HUBS[d["order"]["dropoff"]]) if d["order"] else None)
                for d in self.drones]


# ------------------------------------------------------------------ orders
class Orders:
    def __init__(self, store, city, px4, autostart=True):
        self.s, self.city, self.px4 = store, city, px4
        self.n = 0
        if autostart:
            threading.Thread(target=self.dispatcher, daemon=True).start()

    def create(self, customer, pickup, dropoff, priority, backend):
        hubs = PX4_HUBS if backend == "px4" else CITY_HUBS
        if pickup not in hubs or dropoff not in hubs or pickup == dropoff:
            return None, "pickup and drop-off must be two different hubs"
        if priority not in ("normal", "medical"):
            return None, "priority must be normal or medical"
        with self.s.lock:
            self.n += 1
            o = dict(id=f"{'P' if backend == 'px4' else 'C'}{self.n:04d}", customer=customer[:40] or "guest", pickup=pickup,
                     dropoff=dropoff, priority=priority, backend=backend, status="queued", created_t=now())
            self.s.orders.append(o)
            self.s.event("order", f"order {o['id']} from {o['customer']}: {pickup} -> {dropoff} ({priority}, {backend})", o["id"])
        return o, None

    def dispatcher(self):
        while True:
            time.sleep(0.5)
            self.dispatch_once()

    def dispatch_once(self):
            with self.s.lock:
                queued = [o for o in self.s.orders if o["status"] == "queued"]
                queued.sort(key=lambda o: (o["priority"] != "medical", o["created_t"]))   # medical first, then FCFS
                for o in queued:
                    be = self.px4 if o["backend"] == "px4" else self.city
                    r = be.assign(o) if be else None
                    if not r:
                        continue
                    d, plan = r
                    body = dict(receipt_schema="skymind-order-receipt/1", order=o["id"], customer=o["customer"], drone=d["id"],
                                pickup=o["pickup"], dropoff=o["dropoff"], priority=o["priority"], issued_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                **plan)
                    o["receipt"] = dict(body, signature=self.s.sign(body))
                    o["drone"] = d["id"]
                    o["status"] = "awaiting_launch" if o["backend"] == "px4" else "assigned"
                    self.s.event("assigned", f"order {o['id']} -> drone {d['id']} (pickup ETA {plan['pickup_eta_s']} s"
                                             + (f", departure delayed {plan['departure_delay_s']} s for a free pad" if plan["departure_delay_s"] > 0 else "")
                                             + ")", o["id"])


# ------------------------------------------------------------------ HTTP
def make_handler(app, code):
    pages = {"/": "customer.html", "/dispatch": "dispatch.html"}

    class H(BaseHTTPRequestHandler):
        def send(self, status, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else body.encode()
            self.send_response(status); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

        def local(self):
            return self.client_address[0] in ("127.0.0.1", "::1")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in pages:
                if path == "/dispatch" and not self.local():
                    return self.send(403, "dispatcher page is available on the SkyMind computer only", "text/plain")
                return self.send(200, open(os.path.join(HERE, pages[path]), "rb").read(), "text/html; charset=utf-8")
            if path == "/api/state":
                with app["store"].lock:
                    st = dict(t=now(), hubs=dict(city=CITY_HUBS, px4=PX4_HUBS),
                              drones=(app["city"].snapshot() if app["city"] else []) + app["px4"].snapshot(),
                              orders=[{k: v for k, v in o.items() if k != "receipt"} | dict(receipt_id=o.get("receipt", {}).get("signature", "")[:12])
                                      for o in app["store"].orders[-60:]],
                              events=app["store"].events[-40:],
                              stats=dict(min_sep=round(app["city"].min_sep, 2) if app["city"] and app["city"].min_sep < 1e8 else None,
                                         near_miss_ticks=app["city"].near_miss if app["city"] else 0,
                                         near_miss_events=app["city"].near_miss_events if app["city"] else 0,
                                         central_alive=app["city"].central_alive if app["city"] else True,
                                         gnss_check=app["city"].detect if app["city"] else True,
                                         sky_closed=app["city"].sky_closed if app["city"] else False,
                                         ambulance=app["city"].ambulance if app["city"] else False,
                                         emergency_dispatch=app["city"].preempt if app["city"] else False,
                                         corridors=[dict(id=c["id"], pts=[[round(a, 1), round(b, 1)] for a, b in c["pts"]], w=CORR_W)
                                                    for c in app["city"].corridors] if app["city"] else [],
                                         yielding=sum(1 for d in app["city"].drones if d.get("yield")) if app["city"] else 0,
                                         delivered=sum(o["status"] == "delivered" for o in app["store"].orders),
                                         total=len(app["store"].orders)))
                return self.send(200, json.dumps(st))
            if path == "/api/map":
                return self.send(200 if MAP else 404, json.dumps(MAP.geometry() if MAP else {}))
            if path == "/api/px4_preview":
                if not self.local():
                    return self.send(403, "{}")
                with app["store"].lock:
                    ok = any(d["state"] == "awaiting_launch" for d in app["px4"].drones)
                    return self.send(200 if ok else 404, json.dumps(app["px4"].receipt() if ok else {}))
            if path.startswith("/api/receipt/"):
                oid = path.rsplit("/", 1)[1]
                o = next((o for o in app["store"].orders if o["id"] == oid), None)
                return self.send(200 if o and o.get("receipt") else 404, json.dumps(o.get("receipt") if o else {}, indent=1))
            self.send(404, "{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            q = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/order":
                if not self.local() and q.get("code") != code:
                    return self.send(403, json.dumps(dict(error="wrong access code")))
                o, err = app["orders"].create(q.get("customer", ""), q.get("pickup", ""), q.get("dropoff", ""),
                                              q.get("priority", "normal"), q.get("backend", "city"))
                return self.send(200 if o else 400, json.dumps(dict(order=o, error=err)))
            if self.path == "/api/chaos":
                if not self.local():
                    return self.send(403, json.dumps(dict(error="chaos controls are on the SkyMind computer only")))
                c, k = app["city"], q.get("kind")
                with app["store"].lock:
                    if k == "spoof":
                        cand = [d for d in c.drones if d["state"] in ("to_pickup", "to_dropoff") and d["id"] not in c.spoofs]
                        did = q.get("drone") or (c.rng.choice(cand)["id"] if cand else None)
                        if not did:
                            return self.send(400, json.dumps(dict(error="no flying drone to spoof")))
                        c.spoof(did, q.get("mode", "jump"), float(q.get("metres", 15)), float(q.get("rate", 0.6)))
                    elif k == "land_all":
                        c.land_all()
                    elif k == "central_down":
                        c.central_down(q.get("fallback", "hold"))
                    elif k == "reopen":
                        c.reopen()
                    elif k == "central_up":
                        c.central_up()
                    elif k == "emergency_dispatch":
                        c.preempt = bool(q.get("on", True))
                        app["store"].event("chaos", "AMBULANCE MODE " + ("ON - a medical order takes the nearest drone without a parcel "
                                           "and gets the first pad slot" if c.preempt else "OFF"))
                    elif k == "ambulance":
                        c.ambulance = bool(q.get("on", True))
                        app["store"].event("chaos", f"AMBULANCE MODE {'ON - medical drones open a corridor, others pull over' if c.ambulance else 'OFF'}")
                    elif k == "detect":
                        c.detect = bool(q.get("on", True))
                        app["store"].event("chaos", f"GNSS plausibility check {'ON' if c.detect else 'OFF'}")
                    else:
                        return self.send(400, json.dumps(dict(error="unknown chaos kind")))
                return self.send(200, json.dumps(dict(ok=True)))
            if self.path == "/api/launch":
                if not self.local():
                    return self.send(403, json.dumps(dict(error="launch is allowed on the SkyMind computer only")))
                with app["store"].lock:
                    o = next((o for o in app["store"].orders if o["id"] == q.get("order") and o["status"] == "awaiting_launch"), None)
                    if not o:
                        return self.send(400, json.dumps(dict(error="no PX4 order awaiting launch with that id")))
                    app["px4"].launch(o)
                return self.send(200, json.dumps(dict(ok=True)))
            self.send(404, "{}")

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--code", default=os.environ.get("SKYMIND_ORDER_CODE", "SKY123"))
    ap.add_argument("--city-drones", type=int, default=12)
    ap.add_argument("--no-city", action="store_true")
    ap.add_argument("--map", choices=["grid", "rak"], default="grid", help="rak = real Ras Al Khaimah district (OSM)")
    ap.add_argument("--city-speed", type=float, default=None, help="city cruise speed m/s (default 4; rak map 10)")
    ap.add_argument("--emergency-dispatch", action="store_true",
                    help="ambulance mode: a medical order takes the nearest drone without a parcel and gets the first pad slot")
    ap.add_argument("--ambulance", action="store_true", help="corridor experiment: medical drones open a corridor (default off; "
                                                               "negative result, see reports/ambulance_mode)")
    ap.add_argument("--speedup", type=int, default=1, help="city simulation steps per wall step")
    a = ap.parse_args()
    global MAP, CITY_HUBS, CITY_SPEED, SPEEDUP, ALT
    SPEEDUP = max(1, a.speedup)
    if a.map == "rak":
        from rak_map import RakMap
        MAP = RakMap(); CITY_HUBS = dict(MAP.hubs); CITY_SPEED = 10.0; ALT = 20.0
    if a.city_speed:
        CITY_SPEED = a.city_speed
    store = Store()
    city = None if a.no_city else City(store, a.city_drones, ambulance=a.ambulance, preempt=a.emergency_dispatch)
    px4 = PX4(store)
    app = dict(store=store, city=city, px4=px4, orders=Orders(store, city, px4))
    srv = ThreadingHTTPServer((a.bind, a.port), make_handler(app, a.code))
    print(f"SkyMind Order on http://{a.bind}:{a.port}/  (dispatcher: http://127.0.0.1:{a.port}/dispatch, access code {a.code})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
