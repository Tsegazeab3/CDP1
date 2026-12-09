"""Flight authorisation: route, 4-D trajectory, strategic deconfliction, signed approval.

A flight is a list of pads: [origin, stop1, ..., destination]. The drone climbs vertically at the origin, cruises at its
assigned altitude layer along a building/zone-free route, descends at each stop (dwell), and lands at the destination.

Deconfliction: the new 4-D trajectory is sampled every second and compared with every approved or flying trajectory.
Two flights conflict when, at the same time, they are closer than SEPARATION_M horizontally AND closer than VSEP_M
vertically. The planner searches departure delays and altitude layers and takes the first conflict-free plan.
Medical flights are planned first against flying traffic and other priority flights; normal flights that are approved
but not yet airborne and are in the way are re-planned later (or cancelled with a reason if no slot remains).
"""
import json
import math
import secrets
import threading

import numpy as np

from . import airspace, audit, config, db, security
from .geo import to_ll, to_ne

LAYERS_M = [40.0, 55.0, 70.0, 85.0]       # cruise altitude layers (all inside 30..120 m)
VSEP_M = 10.0                              # vertical separation between layers (layers are 15 m apart)
CLIMB_MS, DESCENT_MS = 3.0, 2.0          # PX4 MPC_Z_VEL_MAX_UP 3 / MPC_Z_VEL_MAX_DN 2 (set by the simulation launcher)
DWELL_S = 20.0                             # time at an intermediate stop (pickup): the drone hovers low while the parcel is
STOP_HOVER_M = 3.0                         # attached (winch-style pickup), so it does not disarm and re-arm
DELAY_STEP_S = 15.0
MAX_DELAY_S = {"normal": 30 * 60.0, "medical": 3 * 60.0, "emergency": 60.0}
RESERVE = 1.3                              # flight time x 1.3 must fit in the drone's endurance
LIVE_STATES = ("accepted", "activated", "nonconforming", "contingent")

_lock = threading.Lock()                  # one planner at a time: decisions are made against a consistent picture


class Rejected(Exception):
    pass


# ---------------------------------------------------------------- trajectory
A_HOR = 1.5                                # m/s^2 horizontal acceleration of the plan (= the fleet follower's carrot)
V_CORNER_MIN = 2.5                         # m/s slowest corner speed (a 90 degree turn or sharper)
TAKEOFF_SPINUP_S = 3.5                     # approved departure -> leaving the pad: PX4 SITL reached 2 m on average 4.3 s
                                           # after the departure time in 8 test flights (2026-12-08)
LAND_MS = 1.0                              # last 3 m in PX4 Land mode (MPC_LAND_SPEED, set by the simulation launcher)
LAND_HANDOVER_M = 3.0
V_RAMP_S = 1.0                             # extra time per climb/descent for the vertical speed to build up and settle


def corner_speeds(pts, speed):
    """Allowed speed at each vertex of a cruise polyline: 0 at both ends, cruise*cos(turn) at a corner (at least
    V_CORNER_MIN), then limited so that the speed can change at A_HOR between vertices (forward and backward pass)."""
    n = len(pts); v = [speed] * n; v[0] = v[-1] = 0.0
    for i in range(1, n - 1):
        u = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); w = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        nu, nw = math.hypot(*u), math.hypot(*w)
        c = (u[0] * w[0] + u[1] * w[1]) / (nu * nw) if nu > 1e-6 and nw > 1e-6 else 1.0
        v[i] = max(V_CORNER_MIN, speed * c) if c > 0 else V_CORNER_MIN
    for i in range(1, n):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * A_HOR * math.dist(pts[i - 1], pts[i])))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * A_HOR * math.dist(pts[i], pts[i + 1])))
    return v


def _segment_profile(a, b, va, vb, vmax):
    """Points (dt, n, e) along a->b flown with speed va -> (accelerate) -> <= vmax -> (decelerate) -> vb at A_HOR.
    Ramps are split into short pieces so that linear interpolation of the trajectory follows the real speed."""
    L = math.dist(a, b)
    if L < 1e-6:
        return []
    d_acc = max(0.0, (vmax ** 2 - va ** 2) / (2 * A_HOR)); d_dec = max(0.0, (vmax ** 2 - vb ** 2) / (2 * A_HOR))
    if d_acc + d_dec > L:                      # no cruise part: peak speed below vmax
        vp = math.sqrt(max(0.0, (2 * A_HOR * L + va ** 2 + vb ** 2) / 2))
        d_acc = max(0.0, (vp ** 2 - va ** 2) / (2 * A_HOR)); d_dec = L - d_acc
    else:
        vp = vmax

    def speed_at(x):
        if x < d_acc:
            return math.sqrt(va ** 2 + 2 * A_HOR * x)
        if x > L - d_dec:
            return math.sqrt(max(0.0, vb ** 2 + 2 * A_HOR * (L - x)))
        return vp
    marks = sorted({0.0, L, *[d_acc * k / 6 for k in range(1, 7)], *[L - d_dec * k / 6 for k in range(0, 6)]})
    marks = [m for m in marks if 0.0 <= m <= L]
    keep = [marks[0]]
    for m in marks[1:]:                      # no sub-metre pieces (they round to "no movement" in the 1 cm receipt)
        if m - keep[-1] >= 0.5:
            keep.append(m)
    keep[-1] = L
    marks = keep
    out, t = [], 0.0
    for x0, x1 in zip(marks, marks[1:]):
        if x1 - x0 < 1e-6:
            continue
        vm = (speed_at(x0) + speed_at(x1)) / 2            # trapezoid in speed: exact for constant accel
        t += (x1 - x0) / max(vm, 0.3)
        f = x1 / L
        out.append((t, a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
    return out


def build_trajectory(paths, alt, speed, t0, dwell=DWELL_S, start_alt=0.0):
    """paths: list of polylines (one per leg) in (n, e). Returns array [[t, n, e, alt], ...].
    start_alt > 0: the drone is already airborne (an amended plan starts where the drone is).
    Timing follows what a PX4 drone really does (measured 2026-12-08 in SITL): rotor spin-up before leaving the pad, the
    horizontal speed builds up and comes down at A_HOR, corners are flown slower, climbs and descents need a moment to
    reach their speed. The fleet follower flies the same profile, so the drone stays at its planned position in time."""
    T = []
    t = t0
    for k, pts in enumerate(paths):
        n, e = pts[0]
        z0 = start_alt if k == 0 else STOP_HOVER_M
        T.append((t, n, e, z0))
        if k == 0 and start_alt <= 0.5:
            t += TAKEOFF_SPINUP_S
            T.append((t, n, e, z0))
        t += abs(alt - z0) / (CLIMB_MS if alt >= z0 else DESCENT_MS) + V_RAMP_S
        T.append((t, n, e, alt))
        vs = corner_speeds(pts, speed)
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            for dt_, pn, pe in _segment_profile(a, b, vs[i], vs[i + 1], speed):
                T.append((t + dt_, pn, pe, alt))
            t = T[-1][0]
        n, e = pts[-1]
        last = k == len(paths) - 1
        z1 = 0.0 if last else STOP_HOVER_M
        if last:                                 # descent, then the final 3 m at PX4's land speed
            t += (alt - LAND_HANDOVER_M) / DESCENT_MS + V_RAMP_S
            T.append((t, n, e, LAND_HANDOVER_M))
            t += LAND_HANDOVER_M / LAND_MS
        else:
            t += (alt - z1) / DESCENT_MS + V_RAMP_S
        T.append((t, n, e, z1))
        if not last:
            t += dwell
            T.append((t, n, e, z1))
    return np.array(T)


def sample(traj, times):
    """Position at the given times (clamped to the trajectory's span)."""
    tt = traj[:, 0]
    return np.stack([np.interp(times, tt, traj[:, i]) for i in (1, 2, 3)], axis=1)


def conflict(a, b, sep=config.SEPARATION_M, vsep=VSEP_M, dt=1.0, buffer_s=None, shift_step=2.0):
    """First time two trajectories are closer than sep horizontally and vsep vertically, or None.
    Both trajectories occupy airspace only while airborne (altitude > 0.5 m) - on the ground they are on a pad.
    Time buffer: b is also tested shifted by up to +-buffer_s (a drone that is a few seconds early or late must still be
    separated), so an approved plan tolerates small timing errors without relying on the tactical layer."""
    B = config.STRATEGIC_TIME_BUFFER_S if buffer_s is None else buffer_s
    t0 = max(a[0, 0], b[0, 0] - B); t1 = min(a[-1, 0], b[-1, 0] + B)
    if t1 < t0:
        return None
    ts = np.arange(t0, t1 + dt, dt)
    pa = sample(a, ts)
    a_air = (ts >= a[0, 0]) & (ts <= a[-1, 0])
    best = None
    for s_ in np.arange(-B, B + 1e-9, shift_step) if B > 0 else [0.0]:
        tb = ts - s_
        b_in = (tb >= b[0, 0]) & (tb <= b[-1, 0])
        pb = sample(b, tb)
        h = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1]); v = np.abs(pa[:, 2] - pb[:, 2])
        # a drone sitting on a pad still blocks that pad: count ground time when both are at the same pad
        bad = a_air & b_in & (h < sep) & (v < vsep) & ((pa[:, 2] > 0.5) | (pb[:, 2] > 0.5) | (h < 2.0))
        if bad.any():
            i = int(np.argmax(bad))
            c = dict(t=float(ts[i]), horizontal_m=round(float(h[i]), 1), vertical_m=round(float(v[i]), 1),
                     time_shift_s=float(s_))
            if best is None or abs(s_) < abs(best["time_shift_s"]):
                best = c
    return best


def min_separation(a, b, dt=1.0):
    t0 = max(a[0, 0], b[0, 0]); t1 = min(a[-1, 0], b[-1, 0])
    if t1 < t0:
        return None
    ts = np.arange(t0, t1 + dt, dt)
    pa, pb = sample(a, ts), sample(b, ts)
    air = (pa[:, 2] > 0.5) & (pb[:, 2] > 0.5)
    if not air.any():
        return None
    d = np.sqrt((pa[:, 0] - pb[:, 0]) ** 2 + (pa[:, 1] - pb[:, 1]) ** 2 + (pa[:, 2] - pb[:, 2]) ** 2)
    return float(d[air].min())


# ---------------------------------------------------------------- store helpers
def _traj_of(f):
    return np.array(json.loads(f["plan"])["traj"])


def live_flights(conn, exclude=None):
    out = []
    for f in db.rows(conn.execute(f"SELECT * FROM flights WHERE state IN ({','.join('?' * len(LIVE_STATES))})", LIVE_STATES)):
        if f["id"] != exclude and f["plan"]:
            out.append(f)
    return out


def public(f):
    if f is None:
        return None
    f = dict(f)
    for k in ("plan", "receipt"):
        if f.get(k):
            f[k] = json.loads(f[k])
    f["stops"] = json.loads(f.pop("origin"))
    return f


def _new_id():
    return "FL-" + secrets.token_hex(4).upper()


# ---------------------------------------------------------------- planning
def plan(conn, drone, stops, depart_at, priority, ignore_ids=(), layers=None, start_alt=0.0, max_delay=None,
         allow_conflict=False, ignore_zones=()):
    """stops: resolved locations (dicts with n, e), the first is where the drone is now.
    Search (delay, layer) for a conflict-free plan. Returns dict(traj, alt, legs, depart, delay) or raises Rejected.
    layers: restrict to these altitude layers (operator request, or the current layer of an airborne drone).
    allow_conflict (amendments of airborne flights only): if no conflict-free plan exists, return the first routable one
    with p["conflict"] set - a drone in the air must get a route; the tactical layer protects the encounter."""
    layers = list(layers or LAYERS_M)
    A = airspace.get()
    if len(stops) < 2:
        raise Rejected("a flight needs at least one destination")
    pads = [(s_["n"], s_["e"]) for s_ in stops]
    for k, (p, q) in enumerate(zip(pads, pads[1:])):
        if math.dist(p, q) < 20 and not (k == 0 and start_alt > 0.5):    # an airborne drone already close to its new
            raise Rejected("two consecutive stops are less than 20 m apart")   # stop (land now) just goes down there
    speed = drone["cruise_speed_ms"]
    others = [(f, _traj_of(f)) for f in live_flights(conn) if f["id"] not in ignore_ids]
    routes = {}                                   # (alt, active zone ids) -> legs or failure text
    reasons = []
    max_delay = MAX_DELAY_S[priority] if max_delay is None else max_delay
    fallback = None
    delay = 0.0
    while delay <= max_delay:
        t0 = depart_at + delay
        zones = [z for z in A.active_zones(conn, t0, t0 + drone["endurance_s"]) if z["id"] not in ignore_zones]
        zkey = tuple(sorted(z["id"] for z in zones))
        for alt in layers:
            key = (alt, zkey)
            if key not in routes:
                try:
                    legs = [A.route(a, b, alt, zones) for a, b in zip(pads, pads[1:])]
                    bad = [q for leg in legs for q in A.check_path(leg, alt, zones)]
                    routes[key] = legs if not bad else f"route {bad[0]}"
                except airspace.NoRoute as e:
                    routes[key] = str(e)
                if isinstance(routes[key], str):
                    reasons.append(f"{alt:.0f} m layer: {routes[key]}")
            legs = routes[key]
            if isinstance(legs, str):
                continue
            traj = build_trajectory(legs, alt, speed, t0, start_alt=start_alt)
            dur = traj[-1, 0] - traj[0, 0]
            if dur * RESERVE > drone["endurance_s"]:
                raise Rejected(f"flight time {dur / 60:.1f} min x {RESERVE} reserve exceeds endurance "
                               f"{drone['endurance_s'] / 60:.1f} min")
            hit = None
            for f, ot in others:
                c = conflict(traj, ot)
                if c:
                    hit = (f, c); break
            if hit is None:
                return dict(traj=traj, alt=alt, legs=legs, depart=t0, delay=delay)
            if fallback is None:
                fallback = dict(traj=traj, alt=alt, legs=legs, depart=t0, delay=delay,
                                conflict=dict(hit[1], flight=hit[0]["id"]))
            reasons.append(f"{alt:.0f} m layer at +{delay:.0f} s: conflicts with {hit[0]['id']}")
        if routes and all(isinstance(v, str) for v in routes.values()) and delay == 0.0 and not any(
                z["active_from"] or z["active_to"] for z in zones):
            break                                     # no route at all and nothing time-limited: waiting will not help
        delay += DELAY_STEP_S
    if allow_conflict and fallback is not None:
        return fallback
    last = reasons[-1] if reasons else "no route"
    if routes and all(isinstance(v, str) for v in routes.values()):
        raise Rejected("no route: " + "; ".join(sorted(set(v for v in routes.values()))))
    raise Rejected(f"no conflict-free slot within {max_delay / 60:.0f} min of the requested time (last: {last})")


def _receipt(fid, drone, operator, stops, p, priority, amendment=0, note=None):
    pts = [[round(r[0] - p["traj"][0, 0], 1), *[round(x, 7) for x in to_ll(r[1], r[2])], round(r[3], 1)] for r in p["traj"]]
    body = dict(flight_id=fid, issuer="SkyMind UTM - Ras Al Khaimah", drone_serial=drone["serial"], operator=operator,
                priority=priority, stops=stops, altitude_m=p["alt"], depart_at=round(float(p["traj"][0, 0]), 1),
                arrive_at=round(float(p["traj"][-1, 0]), 1), separation_m=config.SEPARATION_M,
                cruise_speed_ms=drone["cruise_speed_ms"], trajectory_t_lat_lon_alt=pts, issued_at=round(db.now(), 3),
                amendment=amendment)
    if note:
        body["amendment_reason"] = note
    return body, security.sign(body)


STAND_RINGS = ((0.0, 1), (12.0, 8), (24.0, 12))    # landing stands around a place: centre, 8 at 12 m, 12 at 24 m
STAND_CLEAR_M = 10.0                                # a stand is free if no drone is parked / due within this distance


def occupied_spots(conn, drone_id, ignore_ids=()):
    """Ground positions in use by other drones: where they are parked now and where their approved flights stop."""
    spots = []
    for d in db.rows(conn.execute("SELECT id, lat, lon FROM drones WHERE active = 1 AND id != ? AND lat IS NOT NULL",
                                  (drone_id,))):
        spots.append(to_ne(d["lat"], d["lon"]))
    for f in live_flights(conn):
        if f["drone_id"] == drone_id or f["id"] in ignore_ids:
            continue
        for st in json.loads(f["origin"])[1:]:
            spots.append(to_ne(st["lat"], st["lon"]))
    return spots


def free_stand(A, stop, spots, zones):
    """Move a stop to the nearest landing stand that is clear of other drones and of buildings (pads get several
    stands so that e.g. two deliveries to AURAK do not land on the same spot). Raises Rejected if all are taken."""
    if all(math.dist((stop["n"], stop["e"]), q) >= STAND_CLEAR_M for q in spots):
        return stop
    free, lab = A.free_space(zones, 85.0)
    main = A._main_label(lab)
    for r, k in STAND_RINGS[1:]:
        for i in range(k):
            a = 2 * math.pi * i / k
            n, e = stop["n"] + r * math.cos(a), stop["e"] + r * math.sin(a)
            ci, cj = A.cell(n, e)
            if not (0 <= ci < free.shape[0] and 0 <= cj < free.shape[1] and free[ci, cj] and lab[ci, cj] == main):
                continue
            if all(math.dist((n, e), q) >= STAND_CLEAR_M for q in spots):
                lat, lon = to_ll(n, e)
                return dict(stop, n=n, e=e, lat=lat, lon=lon, moved_m=round(r, 1), stand=f"{r:.0f} m stand")
    raise Rejected(f"all landing stands at {stop['name']} are taken")


def resolve_stops(conn, drone, stops, depart_at):
    """Drone position + requested stops (place names or {lat, lon}) -> resolved stop dicts. Raises Rejected."""
    A = airspace.get()
    zones = A.active_zones(conn, depart_at, depart_at + drone["endurance_s"])
    if drone["lat"] is None:
        raise Rejected("drone has no known position")
    n, e = to_ne(drone["lat"], drone["lon"])
    out = [dict(name=drone["home_hub"] or A.label(n, e), kind="drone", n=n, e=e, lat=drone["lat"], lon=drone["lon"], moved_m=0.0)]
    for k, st in enumerate(stops):
        try:
            out.append(A.resolve(st, zones))
        except airspace.NoRoute as ex:
            raise Rejected(f"stop {k + 1}: {ex}")
    if len(out) > 2 and math.dist((out[0]["n"], out[0]["e"]), (out[1]["n"], out[1]["e"])) < 20:
        out[1] = dict(out[1], kind="drone")          # the drone is already at the first stop (e.g. pickup): start there
        out.pop(0)
    spots = occupied_spots(conn, drone["id"])
    for k in range(1, len(out)):
        out[k] = free_stand(A, out[k], spots, zones)
        spots.append((out[k]["n"], out[k]["e"]))
    return out


def _stops_public(rs):
    return [dict(name=r["name"], lat=round(r["lat"], 7), lon=round(r["lon"], 7), kind=r["kind"], moved_m=r["moved_m"]) for r in rs]


def airspace_closed(conn):
    r = conn.execute("SELECT v FROM meta WHERE k = 'airspace_closed'").fetchone()
    return r["v"] if r and r["v"] else None


def request_flight(conn, user, drone_id, stops, depart_at=None, priority="normal", order_id=None, who=None, alt_m=None):
    """Create a flight from the drone's current position through the given stops, and decide it.
    Returns the flight (accepted or rejected, with the reason)."""
    who = who or f"{user['role']}:{user['username']}"
    depart_at = max(db.now() + 5.0, depart_at or 0.0)
    with _lock:
        d = db.row(conn.execute("SELECT d.*, o.name AS operator FROM drones d JOIN operators o ON o.id = d.operator_id "
                                "WHERE d.id = ? AND d.active = 1", (drone_id,)).fetchone())
        if not d or (user["role"] == "operator" and d["operator_id"] != user["operator_id"]):
            raise LookupError("drone not found")
        fid = _new_id(); t = db.now()
        requested = [st if isinstance(st, str) else dict(st) for st in stops]

        def reject(why, rs=None):
            with db.tx(conn):
                conn.execute("""INSERT INTO flights(id, operator_id, drone_id, state, priority, origin, destination,
                                reason, order_id, created_at, updated_at) VALUES (?,?,?,'rejected',?,?,?,?,?,?,?)""",
                             (fid, d["operator_id"], d["id"], priority, json.dumps(_stops_public(rs) if rs else requested),
                              json.dumps(requested[-1]) if requested else "", why, order_id, t, t))
                audit.log(conn, who, "flight_rejected", fid, drone=d["serial"], stops=requested, reason=why)
            return get(conn, fid)

        closed = airspace_closed(conn)
        if closed and priority != "emergency":
            return reject(f"airspace closed by the authority: {closed}")
        if alt_m is not None and alt_m not in LAYERS_M:
            return reject(f"altitude {alt_m} m is not a flight layer ({', '.join(f'{x:.0f}' for x in LAYERS_M)} m)")
        if d["status"] == "grounded":
            return reject("drone is grounded")
        if d["status"] != "idle":
            return reject(f"drone is {d['status']} (one flight at a time)")
        try:
            rs = resolve_stops(conn, d, stops, depart_at)
            ignore = ()
            if priority in ("medical", "emergency"):
                ignore = tuple(f["id"] for f in live_flights(conn) if f["state"] == "accepted" and f["priority"] == "normal")
            p = plan(conn, d, rs, depart_at, priority, ignore_ids=ignore, layers=[alt_m] if alt_m else None)
        except Rejected as e:
            return reject(str(e))
        body, sig = _receipt(fid, d, d["operator"], _stops_public(rs), p, priority)
        with db.tx(conn):
            conn.execute("""INSERT INTO flights(id, operator_id, drone_id, state, priority, origin, destination, plan, alt_m,
                            depart_at, arrive_at, receipt, signature, order_id, created_at, updated_at)
                            VALUES (?,?,?,'accepted',?,?,?,?,?,?,?,?,?,?,?,?)""",
                         (fid, d["operator_id"], d["id"], priority, json.dumps(_stops_public(rs)), rs[-1]["name"],
                          _plan_json(p), p["alt"], body["depart_at"], body["arrive_at"], db.dumps(body), sig, order_id, t, t))
            conn.execute("UPDATE drones SET status = 'reserved' WHERE id = ?", (d["id"],))
            audit.log(conn, who, "flight_accepted", fid, drone=d["serial"], stops=[r["name"] for r in rs],
                      altitude_m=p["alt"], delay_s=p["delay"], priority=priority)
        if priority in ("medical", "emergency"):
            for f in live_flights(conn, exclude=fid):
                if f["state"] == "accepted" and f["priority"] == "normal" and conflict(p["traj"], _traj_of(f)):
                    _replan_bumped(conn, f["id"], fid)
    return get(conn, fid)


def _plan_json(p):
    return db.dumps(dict(traj=p["traj"].round(3).tolist(), legs=[[[float(x) for x in q] for q in leg] for leg in p["legs"]],
                         delay_s=p["delay"]))


def get(conn, fid):
    return public(db.row(conn.execute("SELECT f.*, d.serial FROM flights f JOIN drones d ON d.id = f.drone_id WHERE f.id = ?",
                                      (fid,)).fetchone()))


def _replan_bumped(conn, fid, by):
    f = db.row(conn.execute("SELECT * FROM flights WHERE id = ?", (fid,)).fetchone())
    d = db.row(conn.execute("SELECT d.*, o.name AS operator FROM drones d JOIN operators o ON o.id = d.operator_id WHERE d.id = ?",
                            (f["drone_id"],)).fetchone())
    stops = json.loads(f["origin"])
    rs = [dict(st, n=to_ne(st["lat"], st["lon"])[0], e=to_ne(st["lat"], st["lon"])[1]) for st in stops]
    try:
        p = plan(conn, d, rs, f["depart_at"], "normal", ignore_ids=(fid,))
    except Rejected as e:
        with db.tx(conn):
            conn.execute("UPDATE flights SET state = 'cancelled', reason = ?, updated_at = ? WHERE id = ?",
                         (f"cancelled for priority flight {by}; no new slot: {e}", db.now(), fid))
            conn.execute("UPDATE drones SET status = 'idle' WHERE id = ?", (d["id"],))
            audit.log(conn, "system", "flight_cancelled", fid, reason=f"priority flight {by}")
        return
    body, sig = _receipt(fid, d, d["operator"], stops, p, f["priority"])
    with db.tx(conn):
        conn.execute("""UPDATE flights SET plan = ?, alt_m = ?, depart_at = ?, arrive_at = ?, receipt = ?, signature = ?,
                        reason = ?, updated_at = ? WHERE id = ?""",
                     (_plan_json(p), p["alt"], body["depart_at"], body["arrive_at"], db.dumps(body), sig,
                      f"re-planned for priority flight {by}", db.now(), fid))
        audit.log(conn, "system", "flight_replanned", fid, reason=f"priority flight {by}", altitude_m=p["alt"],
                  depart_at=body["depart_at"])


def cancel(conn, fid, who, reason):
    with _lock:
        f = db.row(conn.execute("SELECT * FROM flights WHERE id = ?", (fid,)).fetchone())
        if not f:
            raise LookupError("flight not found")
        if f["state"] != "accepted":
            raise ValueError(f"only approved flights that have not taken off can be cancelled (state: {f['state']})")
        with db.tx(conn):
            conn.execute("UPDATE flights SET state = 'cancelled', reason = ?, updated_at = ? WHERE id = ?", (reason, db.now(), fid))
            conn.execute("UPDATE drones SET status = 'idle' WHERE id = ?", (f["drone_id"],))
            audit.log(conn, who, "flight_cancelled", fid, reason=reason)
            if f["order_id"]:
                conn.execute("UPDATE orders SET state = 'cancelled', note = ?, updated_at = ? WHERE id = ?",
                             (f"flight cancelled: {reason}", db.now(), f["order_id"]))
    return get(conn, fid)


def verify_receipt(receipt, signature):
    return security.verify(receipt, signature)


# ---------------------------------------------------------------- amendments (airborne re-planning)
def amend(conn, fid, stops, reason, who, here):
    """Re-plan an airborne (or holding) flight from where the drone is now through `stops` (resolved stop dicts).
    here = dict(n, e, alt). A new signed receipt with amendment + 1 replaces the old one; the fleet flies it at once.
    A drone in the air must always get a route: the current altitude layer is preferred, no departure delay is possible,
    and if every option conflicts with another plan the least-bad one is issued and flagged (the tactical layer protects
    the encounter). If the drone is inside a zone (e.g. one just closed around it) that zone is ignored so it can leave."""
    with _lock:
        f = db.row(conn.execute("SELECT * FROM flights WHERE id = ?", (fid,)).fetchone())
        if not f:
            raise LookupError("flight not found")
        d = db.row(conn.execute("SELECT d.*, o.name AS operator FROM drones d JOIN operators o ON o.id = d.operator_id "
                                "WHERE d.id = ?", (f["drone_id"],)).fetchone())
        A = airspace.get(); t = db.now()
        lat, lon = to_ll(here["n"], here["e"])
        start = dict(name="position at amendment", kind="drone", n=here["n"], e=here["e"], lat=lat, lon=lon, moved_m=0.0)
        rs = [start] + list(stops)
        inside = [z["id"] for z in A.active_zones(conn, t, t + 60) if A.zone_hit(z, here["n"], here["e"], 0.0)]
        layers = [f["alt_m"]] + [x for x in LAYERS_M if x != f["alt_m"]] if f["alt_m"] else None
        p = plan(conn, d, rs, t, f["priority"], ignore_ids=(fid,), layers=layers, start_alt=max(0.0, here["alt"]),
                 max_delay=0.0, allow_conflict=True, ignore_zones=inside)
        n_am = (f["amendment"] or 0) + 1
        body, sig = _receipt(fid, d, d["operator"], _stops_public(rs), p, f["priority"], amendment=n_am, note=reason)
        with db.tx(conn):
            conn.execute("""UPDATE flights SET plan = ?, alt_m = ?, arrive_at = ?, receipt = ?, signature = ?, origin = ?,
                            destination = ?, amendment = ?, leg = 0, hold = 0, reason = ?, updated_at = ? WHERE id = ?""",
                         (_plan_json(p), p["alt"], body["arrive_at"], db.dumps(body), sig, json.dumps(_stops_public(rs)),
                          rs[-1]["name"], n_am, reason, t, fid))
            audit.log(conn, who, "flight_amended", fid, amendment=n_am, reason=reason, stops=[r["name"] for r in rs[1:]],
                      altitude_m=p["alt"], conflict=p.get("conflict"))
        return dict(flight=get(conn, fid), conflict=p.get("conflict"))
