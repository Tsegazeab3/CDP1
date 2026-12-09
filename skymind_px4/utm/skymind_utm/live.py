"""Live operations (Day 3+): tracks, conformance and proximity monitoring, lost-link contingencies, control actions.

Telemetry arrives from the PX4 fleet service (fleet link, see app.py /api/fleet/*) and from the in-server virtual fleet.
Every report updates the in-memory track of its drone; the server's monitor loop (1 Hz) then checks:

* flight state      accepted -> activated on take-off, -> ended on landing at the last stop (order delivered)
* conformance       horizontal distance from the approved route, height vs the approved layer, and time vs the approved
                    4-D plan (early/late). Over the limits the flight becomes 'nonconforming' (back to 'activated' when
                    it is within them again). Holding and amended flights are judged against their current plan.
* proximity         every pair of airborne tracks (registered, virtual, and detected unregistered drones)
* link loss         an airborne drone without telemetry for TRACK_STALE_S -> 'contingent', and a protected circle
                    (contingency zone) around its last position that the planner keeps every new plan out of
* unregistered      a detected track that belongs to no registered drone -> alert to the authority

Alerts are stored (table alerts) with a key, so a condition raises one alert and clears it when it ends.
"""
import json
import math
import threading
import time
from collections import deque

import numpy as np

from . import airspace, audit, config, db, flights, orders
from .geo import to_ll, to_ne

AIRBORNE = ("takeoff", "climb", "cruise", "descend", "stop", "hold", "landing", "avoid", "return", "emergency")
_lock = threading.RLock()
TRACKS = {}               # key (serial or detected id) -> dict
_conf = {}                # flight id -> dict(idx, lateral, vertical, time, status)
_stale_zone = {}          # serial -> zone id


def now():
    return db.now()


# ---------------------------------------------------------------- alerts
def raise_alert(conn, key, kind, severity, text, flight_id=None, drone=None, other=None, value=None):
    """Raise (or update) the alert with this key. Returns True if it is new."""
    r = conn.execute("SELECT id, severity FROM alerts WHERE key = ? AND active = 1", (key,)).fetchone()
    if r:
        if r["severity"] != severity or value is not None:
            conn.execute("UPDATE alerts SET severity = ?, text = ?, value = ? WHERE id = ?", (severity, text, value, r["id"]))
        return False
    conn.execute("""INSERT INTO alerts(t, kind, severity, key, flight_id, drone, other, text, value)
                    VALUES (?,?,?,?,?,?,?,?,?)""", (now(), kind, severity, key, flight_id, drone, other, text, value))
    if severity == "alert":
        audit.log(conn, "system:monitor", f"alert_{kind}", flight_id or drone, text=text)
    return True


def clear_alert(conn, key, note=None):
    r = conn.execute("SELECT id, text FROM alerts WHERE key = ? AND active = 1", (key,)).fetchone()
    if r:
        conn.execute("UPDATE alerts SET active = 0, cleared_at = ?, text = ? WHERE id = ?",
                     (now(), r["text"] + (f" — {note}" if note else ""), r["id"]))
        return True
    return False


def event(conn, kind, text, flight_id=None, drone=None, severity="info"):
    """A one-off log entry shown in the live event list (not an ongoing condition)."""
    conn.execute("""INSERT INTO alerts(t, kind, severity, key, flight_id, drone, text, active, cleared_at)
                    VALUES (?,?,?,?,?,?,?,0,?)""", (now(), kind, severity, f"event:{now():.3f}", flight_id, drone, text, now()))


# ---------------------------------------------------------------- telemetry in
def ingest(conn, reports, source):
    """reports: list of dicts {serial|track_id, t, lat, lon, alt, vn, ve, vd, battery, phase, flight_id, leg, offset_m,
    detected (bool), note}. source: 'px4' | 'virtual'. Returns the number accepted."""
    n = 0
    with _lock:
        drones = {d["serial"]: d for d in db.rows(conn.execute("SELECT * FROM drones WHERE active = 1"))}
        for r in reports:
            try:
                lat, lon, alt = float(r["lat"]), float(r["lon"]), float(r.get("alt", 0.0))
            except (KeyError, TypeError, ValueError):
                continue
            if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt)):
                continue
            detected = bool(r.get("detected"))
            key = r.get("track_id") if detected else r.get("serial")
            if not key or (not detected and key not in drones):
                continue
            t = float(r.get("t") or now())
            tr = TRACKS.get(key)
            if tr is None:
                tr = TRACKS[key] = dict(key=key, trail=deque(maxlen=int(config.LIVE_TRAIL_S * 2)), first_t=t, last_db=0.0)
            n_, e_ = to_ne(lat, lon)
            tr.update(serial=None if detected else key, drone_id=None if detected else drones[key]["id"],
                      source="detected" if detected else source, t=t, rx=now(), lat=lat, lon=lon, n=n_, e=e_, alt=alt,
                      vn=float(r.get("vn") or 0.0), ve=float(r.get("ve") or 0.0), vd=float(r.get("vd") or 0.0),
                      battery=r.get("battery"), phase=r.get("phase") or "unknown", flight_id=r.get("flight_id"),
                      leg=int(r.get("leg") or 0), offset_m=float(r.get("offset_m") or 0.0), note=r.get("note"),
                      model=r.get("model") or (drones[key]["model"] if not detected else "unknown"))
            if not tr["trail"] or t - tr["trail"][-1][0] >= 0.5:
                tr["trail"].append((t, round(lat, 7), round(lon, 7), round(alt, 1)))
            if not detected and t - tr["last_db"] >= 1.0:
                tr["last_db"] = t
                conn.execute("""INSERT INTO telemetry(drone_id, flight_id, t, lat, lon, alt_m, vn, ve, vd, battery, source)
                                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                             (tr["drone_id"], tr["flight_id"], t, lat, lon, alt, tr["vn"], tr["ve"], tr["vd"], tr["battery"],
                              source))
                conn.execute("UPDATE drones SET lat = ?, lon = ? WHERE id = ?", (lat, lon, tr["drone_id"]))
            n += 1
    return n


def flight_event(conn, fid, kind, serial, detail=None):
    """Discrete flight events from the fleet: 'takeoff', 'leg_done' (reached stop k), 'landed' (last stop), 'aborted'."""
    detail = detail or {}
    f = db.row(conn.execute("SELECT * FROM flights WHERE id = ?", (fid,)).fetchone())
    if not f:
        return None
    t = now()
    with db.tx(conn):
        if kind == "takeoff" and f["state"] == "accepted":
            conn.execute("UPDATE flights SET state = 'activated', actual_depart = ?, updated_at = ? WHERE id = ?", (t, t, fid))
            conn.execute("UPDATE drones SET status = 'flying' WHERE id = ?", (f["drone_id"],))
            late = t - f["depart_at"]
            audit.log(conn, f"fleet:{serial}", "flight_activated", fid, late_s=round(late, 1))
            event(conn, "takeoff", f"{serial} took off ({fid}){f', {late:.0f} s late' if late > config.CONF_TIME_WARN_S else ''}",
                  fid, serial)
            if f["order_id"]:
                conn.execute("UPDATE orders SET state = 'in_flight', note = ?, updated_at = ? WHERE id = ?",
                             (f"{serial} is on its way", t, f["order_id"]))
        elif kind == "leg_done":
            leg = int(detail.get("leg", 0))
            conn.execute("UPDATE flights SET leg = ?, updated_at = ? WHERE id = ?", (leg + 1, t, fid))
            stops = json.loads(f["origin"])
            nm = stops[leg + 1]["name"] if leg + 1 < len(stops) else "stop"
            event(conn, "stop", f"{serial} reached {nm} ({fid})", fid, serial)
            if f["order_id"] and leg + 1 < len(stops) - 1:
                conn.execute("UPDATE orders SET note = ?, updated_at = ? WHERE id = ?", (f"parcel picked up at {nm}", t, f["order_id"]))
        elif kind == "landed" and f["state"] in ("activated", "nonconforming", "contingent", "accepted"):
            stops = json.loads(f["origin"])
            last = stops[-1]
            conn.execute("UPDATE flights SET state = 'ended', ended_at = ?, updated_at = ? WHERE id = ?", (t, t, fid))
            conn.execute("UPDATE drones SET status = 'idle', home_hub = ?, lat = ?, lon = ? WHERE id = ?",
                         (last["name"], detail.get("lat", last["lat"]), detail.get("lon", last["lon"]), f["drone_id"]))
            audit.log(conn, f"fleet:{serial}", "flight_ended", fid, at=last["name"])
            event(conn, "landed", f"{serial} landed at {last['name']} ({fid})", fid, serial)
            if f["order_id"]:
                o = db.row(conn.execute("SELECT * FROM orders WHERE id = ?", (f["order_id"],)).fetchone())
                drop = json.loads(o["dropoff"]) if o else None
                ok = drop and math.dist(to_ne(drop["lat"], drop["lon"]), to_ne(last["lat"], last["lon"])) < 30
                conn.execute("UPDATE orders SET state = ?, note = ?, updated_at = ? WHERE id = ?",
                             ("delivered" if ok else "failed",
                              "delivered" if ok else f"flight diverted to {last['name']}: {f['reason'] or 'control action'}",
                              t, f["order_id"]))
            for k in [k for k in _conf if k == fid]:
                _conf.pop(k, None)
            for a in conn.execute("SELECT key FROM alerts WHERE active = 1 AND flight_id = ?", (fid,)).fetchall():
                clear_alert(conn, a["key"], "flight ended")
        elif kind == "aborted":
            conn.execute("UPDATE flights SET state = 'contingent', reason = ?, updated_at = ? WHERE id = ?",
                         (detail.get("reason", "aborted by the drone"), t, fid))
            raise_alert(conn, f"abort:{fid}", "abort", "alert", f"{serial} aborted: {detail.get('reason', '')}", fid, serial)
    return flights.get(conn, fid)


# ---------------------------------------------------------------- monitor
def _route_pts(f):
    legs = json.loads(f["plan"])["legs"]
    return [p for leg in legs for p in leg]


def _lateral(p, pts):
    from .geo import dist_point_segment
    return min(dist_point_segment(p, a, b) for a, b in zip(pts, pts[1:])) if len(pts) > 1 else math.dist(p, pts[0])


def conformance(f, tr, t):
    """Lateral (m), vertical (m) and time (s, + = late) deviation of a track from its flight's current 4-D plan."""
    traj = np.array(json.loads(f["plan"])["traj"])
    st = _conf.setdefault(f["id"], dict(idx=0, amendment=f["amendment"]))
    if st["amendment"] != f["amendment"]:
        st.update(idx=0, amendment=f["amendment"])
    ts = np.arange(traj[0, 0], traj[-1, 0] + 0.5, 0.5)
    P = flights.sample(traj, ts)
    lo = max(0, st["idx"] - 20); hi = min(len(ts), st["idx"] + 1200)
    d = np.hypot(P[lo:hi, 0] - tr["n"], P[lo:hi, 1] - tr["e"]) + 0.5 * np.abs(P[lo:hi, 2] - tr["alt"])
    k = lo + int(np.argmin(d)); st["idx"] = k
    lateral = _lateral((tr["n"], tr["e"]), _route_pts(f))
    vertical = abs(tr["alt"] - P[k, 2])
    tdev = t - ts[k]
    return lateral, vertical, tdev


def monitor_once(conn):
    t = now()
    with _lock:
        live = {f["id"]: f for f in flights.live_flights(conn)}
        tracks = list(TRACKS.values())
        # drop very old detected tracks (they left / landed)
        for k in [k for k, tr in TRACKS.items() if tr["source"] == "detected" and t - tr["rx"] > 30]:
            TRACKS.pop(k, None)
    serials = {d["id"]: d["serial"] for d in db.rows(conn.execute("SELECT id, serial FROM drones"))}
    for f in live.values():
        f["serial"] = serials.get(f["drone_id"])
    with db.tx(conn):
        # late departures (approved, not yet airborne)
        for f in live.values():
            if f["state"] == "accepted" and t - f["depart_at"] > config.CONF_TIME_WARN_S:
                sev = "alert" if t - f["depart_at"] > config.CONF_TIME_BAD_S else "warn"
                raise_alert(conn, f"late:{f['id']}", "late", sev,
                            f"{f['serial']} has not taken off: {t - f['depart_at']:.0f} s behind its approved slot",
                            f["id"], f["serial"], value=round(t - f["depart_at"], 1))
            elif f["state"] != "accepted":
                clear_alert(conn, f"late:{f['id']}", "took off")
        for tr in tracks:
            air = tr["phase"] in AIRBORNE or tr["alt"] > 2.0
            stale = t - tr["rx"] > config.TRACK_STALE_S
            ser = tr["serial"]
            # ---- link loss
            if ser and air and stale:
                if raise_alert(conn, f"link:{ser}", "link_lost", "alert",
                               f"lost contact with {ser} ({t - tr['rx']:.0f} s); protected area around its last position",
                               tr["flight_id"], ser):
                    _contingency_zone(conn, tr)
                    if tr["flight_id"] in live:
                        conn.execute("UPDATE flights SET state = 'contingent', reason = 'link lost', updated_at = ? "
                                     "WHERE id = ?", (t, tr["flight_id"]))
                continue
            if ser and not stale and clear_alert(conn, f"link:{ser}", "contact restored"):
                _remove_contingency_zone(conn, ser)
                if tr["flight_id"] in live and live[tr["flight_id"]]["state"] == "contingent":
                    conn.execute("UPDATE flights SET state = 'activated', reason = 'link restored', updated_at = ? "
                                 "WHERE id = ?", (t, tr["flight_id"]))
            # ---- unregistered aircraft
            if tr["source"] == "detected":
                if not stale:
                    raise_alert(conn, f"rogue:{tr['key']}", "unregistered", "alert",
                                f"unregistered drone {tr['key']} detected at {tr['alt']:.0f} m: no approved flight",
                                None, tr["key"])
                continue
            # ---- conformance
            f = live.get(tr["flight_id"])
            if not f or f["state"] == "accepted" or not air or f["hold"]:
                continue
            lat_, ver_, tdev = conformance(f, tr, t)
            c = _conf[f["id"]]; c.update(lateral=lat_, vertical=ver_, time=tdev)
            bad = []; warn = []
            if lat_ > config.CONF_LATERAL_BAD_M: bad.append(f"{lat_:.0f} m off route")
            elif lat_ > config.CONF_LATERAL_WARN_M: warn.append(f"{lat_:.0f} m off route")
            if ver_ > config.CONF_VERTICAL_BAD_M and tr["phase"] == "cruise": bad.append(f"{ver_:.0f} m off its altitude")
            if abs(tdev) > config.CONF_TIME_BAD_S: bad.append(f"{abs(tdev):.0f} s {'late' if tdev > 0 else 'early'}")
            elif abs(tdev) > config.CONF_TIME_WARN_S: warn.append(f"{abs(tdev):.0f} s {'late' if tdev > 0 else 'early'}")
            c["status"] = "bad" if bad else "warn" if warn else "ok"
            key = f"conf:{f['id']}"
            if bad:
                raise_alert(conn, key, "nonconforming", "alert", f"{ser} not conforming to its approval: {', '.join(bad + warn)}",
                            f["id"], ser)
                if f["state"] == "activated":
                    conn.execute("UPDATE flights SET state = 'nonconforming', updated_at = ? WHERE id = ?", (t, f["id"]))
                    audit.log(conn, "system:monitor", "flight_nonconforming", f["id"], why=bad)
            elif warn:
                raise_alert(conn, key, "conformance", "warn", f"{ser}: {', '.join(warn)}", f["id"], ser)
            else:
                clear_alert(conn, key, "back within its approval")
            if not bad and f["state"] == "nonconforming":
                conn.execute("UPDATE flights SET state = 'activated', updated_at = ? WHERE id = ?", (t, f["id"]))
        # ---- proximity (airborne, fresh tracks)
        air = [tr for tr in tracks if (tr["phase"] in AIRBORNE or tr["alt"] > 2.0) and t - tr["rx"] <= config.TRACK_STALE_S]
        seen = set()
        for i in range(len(air)):
            for j in range(i + 1, len(air)):
                a, b = air[i], air[j]
                h = math.hypot(a["n"] - b["n"], a["e"] - b["e"]); v = abs(a["alt"] - b["alt"])
                key = "prox:" + "|".join(sorted((a["key"], b["key"])))
                if v < config.PROX_VSEP_M and h < config.PROX_WARN_M:
                    seen.add(key)
                    sev = "alert" if h < config.PROX_ALERT_M else "warn"
                    raise_alert(conn, key, "proximity", sev, f"{a['key']} and {b['key']} {h:.0f} m apart "
                                f"(vertical {v:.0f} m)", a.get("flight_id"), a["key"], b["key"], value=round(h, 1))
                    r = conn.execute("SELECT id, value FROM alerts WHERE key = ? AND active = 1", (key,)).fetchone()
                    if r and (r["value"] is None or h < r["value"]):
                        conn.execute("UPDATE alerts SET value = ? WHERE id = ?", (round(h, 1), r["id"]))
        for r in conn.execute("SELECT key FROM alerts WHERE active = 1 AND kind = 'proximity'").fetchall():
            if r["key"] not in seen:
                clear_alert(conn, r["key"], "separated")
        for r in conn.execute("SELECT key, drone FROM alerts WHERE active = 1 AND kind = 'unregistered'").fetchall():
            if r["drone"] not in TRACKS:
                clear_alert(conn, r["key"], "no longer detected")
    # waiting orders: try again (a drone may be free now)
    for o in conn.execute("SELECT id FROM orders WHERE state = 'placed' AND updated_at < ?", (t - 10,)).fetchall():
        orders.dispatch(conn, o["id"])


def _contingency_zone(conn, tr):
    lat, lon = to_ll(tr["n"], tr["e"])
    zid = conn.execute("""INSERT INTO zones(kind, name, shape, geometry, floor_m, ceiling_m, active_from, reason, created_at)
                          VALUES ('temporary', ?, 'circle', ?, 0, 10000, ?, ?, ?)""",
                       (f"Contingency {tr['serial']}", db.dumps(dict(lat=lat, lon=lon, radius_m=config.CONTINGENCY_RADIUS_M)),
                        now(), f"lost contact with {tr['serial']}: keep clear", now())).lastrowid
    _stale_zone[tr["serial"]] = zid
    audit.log(conn, "system:monitor", "zone_created", zid, name=f"Contingency {tr['serial']}", reason="link lost")


def _remove_contingency_zone(conn, serial):
    zid = _stale_zone.pop(serial, None)
    if zid:
        conn.execute("UPDATE zones SET active = 0 WHERE id = ?", (zid,))
        audit.log(conn, "system:monitor", "zone_removed", zid, reason="contact restored")


class Monitor(threading.Thread):
    def __init__(self, period=1.0):
        super().__init__(daemon=True, name="skymind-monitor")
        self.period = period; self.stop = threading.Event(); self.errors = 0

    def run(self):
        conn = db.open_conn()
        while not self.stop.wait(self.period):
            try:
                monitor_once(conn)
            except Exception as e:                       # never let the monitor die; log and continue
                self.errors += 1
                if self.errors < 20:
                    import traceback; traceback.print_exc()


# ---------------------------------------------------------------- control actions
def _here(serial):
    tr = TRACKS.get(serial)
    if not tr or now() - tr["rx"] > config.TRACK_STALE_S:
        raise ValueError(f"no current position for {serial}")
    return dict(n=tr["n"], e=tr["e"], alt=max(tr["alt"], 0.0))


def nearest_pad(conn, n, e, exclude=()):
    A = airspace.get(); t = now()
    zones = A.active_zones(conn, t, t + 3600)
    busy = {f["destination"] for f in flights.live_flights(conn)}
    best = None
    for name, (pn, pe) in A.pads.items():
        if name in exclude or name in busy:
            continue
        if any(A._applies(z, 85.0) and A.zone_hit(z, pn, pe, 0.0) for z in zones):
            continue
        dd = math.dist((n, e), (pn, pe))
        if best is None or dd < best[0]:
            best = (dd, name)
    if not best:
        raise ValueError("no free landing pad")
    return A.resolve(best[1], zones)


def command(conn, fid, action, who, reason=None):
    """Control action on a live flight: hold | resume | land_now | return. Returns a result dict."""
    f = db.row(conn.execute("SELECT f.*, d.serial FROM flights f JOIN drones d ON d.id = f.drone_id WHERE f.id = ?",
                            (fid,)).fetchone())
    if not f:
        raise LookupError("flight not found")
    if f["state"] not in ("activated", "nonconforming", "contingent", "accepted"):
        raise ValueError(f"flight is {f['state']}")
    t = now(); reason = reason or action.replace("_", " ")
    if f["state"] == "accepted":                  # not airborne yet: hold = keep on the ground; land/return = cancel
        if action == "hold":
            with db.tx(conn):
                conn.execute("UPDATE flights SET hold = 1, reason = ?, updated_at = ? WHERE id = ?", (reason, t, fid))
                audit.log(conn, who, "flight_hold", fid, reason=reason)
        elif action == "resume":
            return command_resume_ground(conn, f, who)
        else:
            return dict(action=action, flight=flights.cancel(conn, fid, who, reason))
        _log_cmd(conn, fid, action, who, reason, "ok")
        return dict(action=action, flight=flights.get(conn, fid))
    if action == "hold":
        with db.tx(conn):
            conn.execute("UPDATE flights SET hold = 1, reason = ?, updated_at = ? WHERE id = ?", (f"holding: {reason}", t, fid))
            audit.log(conn, who, "flight_hold", fid, reason=reason)
            event(conn, "hold", f"{f['serial']} ordered to hold position ({who.split(':')[0]}): {reason}", fid, f["serial"], "warn")
        res = dict(action=action, flight=flights.get(conn, fid))
    else:
        here = _here(f["serial"])
        stops = json.loads(f["origin"])
        A = airspace.get(); zones = A.active_zones(conn, t, t + 3600)
        if action == "resume":
            rest = [A.resolve({"lat": s["lat"], "lon": s["lon"], "name": s["name"]}, []) for s in stops[(f["leg"] or 0) + 1:]]
            rest = [dict(r, name=s["name"]) for r, s in zip(rest, stops[(f["leg"] or 0) + 1:])]
            if not rest:
                raise ValueError("no remaining stops")
        elif action == "land_now":
            rest = [nearest_pad(conn, here["n"], here["e"])]
        elif action == "return":
            o = stops[0]
            rest = [A.resolve({"lat": o["lat"], "lon": o["lon"], "name": o["name"]}, zones)]
            rest[0]["name"] = o["name"]
        else:
            raise ValueError(f"unknown action {action}")
        out = flights.amend(conn, fid, rest, f"{reason} ({who.split(':')[0]})", who, here)
        with db.tx(conn):
            event(conn, action, f"{f['serial']}: {reason} → {rest[-1]['name']}"
                  + (f" (amended route conflicts with {out['conflict']['flight']}; tactical layer protects)" if out["conflict"] else ""),
                  fid, f["serial"], "warn")
        res = dict(action=action, **out)
    _log_cmd(conn, fid, action, who, reason, "ok")
    return res


def command_resume_ground(conn, f, who):
    with db.tx(conn):
        conn.execute("UPDATE flights SET hold = 0, reason = NULL, updated_at = ? WHERE id = ?", (now(), f["id"]))
        audit.log(conn, who, "flight_resume", f["id"])
    _log_cmd(conn, f["id"], "resume", who, None, "ok")
    return dict(action="resume", flight=flights.get(conn, f["id"]))


def _log_cmd(conn, fid, action, who, reason, result):
    conn.execute("INSERT INTO commands(t, flight_id, action, by, reason, result) VALUES (?,?,?,?,?,?)",
                 (now(), fid, action, who, reason, result))


def zone_created(conn, zid, who):
    """A new no-fly zone: every airborne flight whose remaining route crosses it is re-routed around it now; approved
    flights that have not taken off are re-planned (or cancelled with the reason)."""
    A = airspace.get(); t = now()
    z = db.row(conn.execute("SELECT * FROM zones WHERE id = ?", (zid,)).fetchone())
    z["geometry"] = json.loads(z["geometry"])
    out = []
    for f in flights.live_flights(conn):
        legs = json.loads(f["plan"])["legs"]
        hit = A.check_path([p for leg in legs[(f["leg"] or 0):] for p in leg], f["alt_m"] or 40.0, [z])
        if not hit:
            continue
        serial = db.row(conn.execute("SELECT serial FROM drones WHERE id = ?", (f["drone_id"],)).fetchone())["serial"]
        if f["state"] == "accepted":
            flights._replan_bumped(conn, f["id"], f"zone {z['name']}")
            out.append(dict(flight=f["id"], action="replanned"))
            continue
        try:
            here = _here(serial)
            stops = json.loads(f["origin"])[(f["leg"] or 0) + 1:]
            zones = A.active_zones(conn, t, t + 3600)
            rest = []
            for s in stops:
                try:
                    r = A.resolve({"lat": s["lat"], "lon": s["lon"], "name": s["name"]}, zones); r["name"] = s["name"]
                except airspace.NoRoute:
                    r = nearest_pad(conn, here["n"], here["e"])        # destination closed: land at the nearest pad
                rest.append(r)
            res = flights.amend(conn, f["id"], rest, f"re-routed around new zone '{z['name']}'", who, here)
            with db.tx(conn):
                event(conn, "reroute", f"{serial} re-routed around '{z['name']}' → {rest[-1]['name']}", f["id"], serial, "warn")
            out.append(dict(flight=f["id"], action="rerouted", conflict=res["conflict"]))
        except (ValueError, flights.Rejected, airspace.NoRoute) as e:
            with db.tx(conn):
                raise_alert(conn, f"reroute:{f['id']}", "reroute_failed", "alert", f"{serial}: could not re-route around "
                            f"'{z['name']}': {e}", f["id"], serial)
            out.append(dict(flight=f["id"], action="failed", reason=str(e)))
    return out


def close_airspace(conn, who, reason):
    """Ground-all: no new flights (except emergency), every airborne drone lands at the nearest free pad now, approved
    flights that have not taken off are cancelled."""
    with db.tx(conn):
        conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES ('airspace_closed', ?)", (reason,))
        audit.log(conn, who, "airspace_closed", None, reason=reason)
        raise_alert(conn, "airspace_closed", "airspace_closed", "alert", f"airspace closed by the authority: {reason}")
    out = []
    used = []
    for f in flights.live_flights(conn):
        if f["state"] == "accepted":
            flights.cancel(conn, f["id"], who, f"airspace closed: {reason}")
            out.append(dict(flight=f["id"], action="cancelled"))
            continue
        serial = db.row(conn.execute("SELECT serial FROM drones WHERE id = ?", (f["drone_id"],)).fetchone())["serial"]
        try:
            here = _here(serial)
            pad = nearest_pad(conn, here["n"], here["e"], exclude=used); used.append(pad["name"])
            flights.amend(conn, f["id"], [pad], f"airspace closed: land now ({reason})", who, here)
            with db.tx(conn):
                event(conn, "land_now", f"{serial}: airspace closed → landing at {pad['name']}", f["id"], serial, "warn")
            out.append(dict(flight=f["id"], action="land_now", pad=pad["name"]))
        except ValueError as e:
            out.append(dict(flight=f["id"], action="failed", reason=str(e)))
    return out


def reopen_airspace(conn, who):
    with db.tx(conn):
        conn.execute("DELETE FROM meta WHERE k = 'airspace_closed'")
        audit.log(conn, who, "airspace_reopened", None)
        clear_alert(conn, "airspace_closed", "re-opened")
    return dict(ok=True)


# ---------------------------------------------------------------- live picture
def snapshot(conn, user, trail=True):
    t = now()
    with _lock:
        tracks = [dict(tr) for tr in TRACKS.values()]
    fl = flights.live_flights(conn)
    serials = {d["id"]: d["serial"] for d in db.rows(conn.execute("SELECT id, serial FROM drones"))}
    visible_flights = None
    if user["role"] == "customer":
        mine = db.rows(conn.execute("SELECT flight_id FROM orders WHERE customer_id = ? AND flight_id IS NOT NULL",
                                    (user["id"],)))
        visible_flights = {r["flight_id"] for r in mine}
    out_tracks = []
    for tr in tracks:
        if visible_flights is not None and tr.get("flight_id") not in visible_flights:
            continue
        c = _conf.get(tr.get("flight_id")) or {}
        out_tracks.append(dict(key=tr["key"], serial=tr["serial"], source=tr["source"], lat=tr["lat"], lon=tr["lon"],
                               alt=round(tr["alt"], 1), speed=round(math.hypot(tr["vn"], tr["ve"]), 1),
                               heading=round(math.degrees(math.atan2(tr["ve"], tr["vn"])) % 360, 0),
                               phase=tr["phase"], flight_id=tr["flight_id"], battery=tr["battery"], age=round(t - tr["rx"], 1),
                               offset_m=round(tr["offset_m"], 1), note=tr["note"], model=tr.get("model"),
                               conformance=dict(lateral=round(c.get("lateral", 0), 1), vertical=round(c.get("vertical", 0), 1),
                                                time=round(c.get("time", 0), 1), status=c.get("status", "ok")) if c else None,
                               trail=[p[1:3] for p in tr["trail"] if t - p[0] < config.LIVE_TRAIL_S] if trail else []))
    out_flights = []
    for f in fl:
        if visible_flights is not None and f["id"] not in visible_flights:
            continue
        pf = flights.public(f)
        out_flights.append(dict(id=f["id"], serial=serials.get(f["drone_id"]), state=f["state"], priority=f["priority"],
                                stops=pf["stops"], alt_m=f["alt_m"], depart_at=f["depart_at"], arrive_at=f["arrive_at"],
                                hold=bool(f["hold"]), amendment=f["amendment"], reason=f["reason"], leg=f["leg"],
                                route=[r[1:3] for r in pf["receipt"]["trajectory_t_lat_lon_alt"]] if pf.get("receipt") else []))
    al = db.rows(conn.execute("SELECT * FROM alerts WHERE active = 1 ORDER BY t DESC LIMIT 50"))
    ev = db.rows(conn.execute("SELECT * FROM alerts WHERE active = 0 ORDER BY id DESC LIMIT 40"))
    if user["role"] == "customer":
        al, ev = [], []
    return dict(t=t, tracks=out_tracks, flights=out_flights, alerts=al, events=ev,
                airspace_closed=flights.airspace_closed(conn))
