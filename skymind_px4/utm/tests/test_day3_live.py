"""Day 3-5: live operations - fleet link, tracking, conformance, proximity, lost link, control actions, zones."""
import json
import math

import numpy as np
import pytest

from skymind_utm import airspace, app as appmod, db, demo, flights, live, virtual
from skymind_utm.geo import to_ll, to_ne

HCT = "HCT Ras Al Khaimah (Higher Colleges of Technology)"
AURAK = "American University of Ras Al Khaimah"


class Clock:
    def __init__(self):
        self.t = db.time.time()

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    clk = Clock()
    monkeypatch.setattr(db, "now", clk)
    demo.reset(db.connect())
    live.TRACKS.clear(); live._conf.clear(); live._stale_zone.clear()
    yield clk
    live.TRACKS.clear()


KEY = lambda: {"x-fleet-key": appmod.fleet_key()}


def drone(client, serial):
    return next(d for d in client.get("/api/drones").json() if d["serial"] == serial)


def request(client, serial, stops, **kw):
    r = client.post("/api/flights", json={"drone_id": drone(client, serial)["id"], "stops": stops, **kw})
    assert r.status_code == 201, r.text
    f = r.json(); assert f["state"] == "accepted", f["reason"]
    return f


def at(f, t_rel, dn=0.0, de=0.0):
    """Planned position of flight f at t_rel seconds after its departure, optionally displaced."""
    traj = np.array(f["plan"]["traj"])
    p = flights.sample(traj, np.array([traj[0, 0] + t_rel]))[0]
    return p[0] + dn, p[1] + de, p[2]


def report(client, serial, f, clk, t_rel, phase="cruise", dn=0.0, de=0.0, **extra):
    n, e, z = at(f, t_rel, dn, de)
    lat, lon = to_ll(n, e)
    r = client.post("/api/fleet/report", headers=KEY(), json={"reports": [dict(serial=serial, t=clk.t, lat=lat, lon=lon, alt=z,
                    vn=0, ve=12, vd=0, phase=phase, flight_id=f["id"], **extra)], "events": []})
    assert r.status_code == 200, r.text


def ev(client, f, kind, serial, **detail):
    r = client.post("/api/fleet/report", headers=KEY(), json={"reports": [], "events": [dict(flight_id=f["id"], kind=kind,
                    serial=serial, detail=detail)]})
    assert r.status_code == 200, r.text


def state(fid):
    return flights.get(db.connect(), fid)["state"]


def active_alerts(kind=None):
    rs = db.rows(db.connect().execute("SELECT * FROM alerts WHERE active = 1"))
    return [a for a in rs if kind is None or a["kind"] == kind]


def test_fleet_link_needs_the_key(anon):
    assert anon.get("/api/fleet/tasks").status_code == 401
    assert anon.get("/api/fleet/tasks", headers={"x-fleet-key": "wrong"}).status_code == 401
    assert anon.get("/api/fleet/tasks", headers=KEY()).status_code == 200


def test_lifecycle_tracking_conformance_and_delivery(operator, anon, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-02", [AURAK])
    tasks = anon.get("/api/fleet/tasks", headers=KEY()).json()["tasks"]
    task = next(t for t in tasks if t["id"] == f["id"])
    assert task["instance"] == 1 and flights.verify_receipt(task["receipt"], task["signature"])
    clk.t = f["depart_at"] + 2
    report(anon, "SM-PX4-02", f, clk, 2, "climb"); ev(anon, f, "takeoff", "SM-PX4-02")
    assert state(f["id"]) == "activated"
    conn = db.connect()
    for k in range(10, 40, 2):                                  # on plan
        clk.t = f["depart_at"] + k; report(anon, "SM-PX4-02", f, clk, k); live.monitor_once(conn)
    assert state(f["id"]) == "activated" and not active_alerts("nonconforming")
    clk.t = f["depart_at"] + 42; report(anon, "SM-PX4-02", f, clk, 42, dn=45); live.monitor_once(conn)   # 45 m off route
    assert state(f["id"]) == "nonconforming"
    assert any("off route" in a["text"] for a in active_alerts("nonconforming"))
    clk.t = f["depart_at"] + 44; report(anon, "SM-PX4-02", f, clk, 44); live.monitor_once(conn)
    assert state(f["id"]) == "activated" and not active_alerts("nonconforming")
    snap = operator.get("/api/live").json()
    tr = next(t for t in snap["tracks"] if t["serial"] == "SM-PX4-02")
    assert tr["source"] == "px4" and tr["trail"] and tr["conformance"]["status"] == "ok"
    ev(anon, f, "landed", "SM-PX4-02")
    assert state(f["id"]) == "ended"
    d = drone(operator, "SM-PX4-02")
    assert d["status"] == "idle" and d["home_hub"] == AURAK


def test_late_takeoff_is_flagged(operator, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-03", [HCT])
    conn = db.connect()
    clk.t = f["depart_at"] + 30; live.monitor_once(conn)
    a = active_alerts("late")
    assert a and a[0]["severity"] == "alert" and "30 s behind" in a[0]["text"]


def test_order_delivered_by_px4_drone(customer, anon, fresh):
    clk = fresh
    r = customer.post("/api/orders", json={"pickup": "Al Manar Mall", "dropoff": AURAK, "item": "Books"})
    assert r.status_code == 201, r.text
    o = r.json(); assert o["state"] == "scheduled", o["note"]
    f = flights.get(db.connect(), o["flight_id"])
    assert f["serial"] == "SM-PX4-01"                        # the drone waiting at Al Manar Mall
    ev(anon, f, "takeoff", "SM-PX4-01")
    assert customer.get("/api/orders").json()[0]["state"] == "in_flight"
    clk.t = f["depart_at"] + 30; report(anon, "SM-PX4-01", f, clk, 30)
    snap = customer.get("/api/live").json()                     # a customer sees only their own drone
    assert [t["serial"] for t in snap["tracks"]] == ["SM-PX4-01"] and snap["alerts"] == []
    ev(anon, f, "landed", "SM-PX4-01")
    assert customer.get("/api/orders").json()[0]["state"] == "delivered"


def test_proximity_and_unregistered_drone(operator, anon, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-02", [AURAK])
    clk.t = f["depart_at"] + 40; report(anon, "SM-PX4-02", f, clk, 40); ev(anon, f, "takeoff", "SM-PX4-02")
    n, e, z = at(f, 40, de=12)
    lat, lon = to_ll(n, e)
    anon.post("/api/fleet/report", headers=KEY(), json={"reports": [dict(track_id="UNKNOWN-1", detected=True, t=clk.t,
              lat=lat, lon=lon, alt=z, vn=0, ve=-10, vd=0)], "events": []})
    live.monitor_once(db.connect())
    assert active_alerts("unregistered")
    p = active_alerts("proximity")
    assert p and p[0]["severity"] == "alert" and "UNKNOWN-1" in (p[0]["drone"] + p[0]["other"])


def test_lost_link_contingency_zone(operator, anon, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-02", [AURAK])
    clk.t = f["depart_at"] + 40; report(anon, "SM-PX4-02", f, clk, 40); ev(anon, f, "takeoff", "SM-PX4-02")
    live.TRACKS["SM-PX4-02"]["rx"] = clk.t
    clk.t += 8; live.monitor_once(db.connect())
    assert state(f["id"]) == "contingent" and active_alerts("link_lost")
    zones = [z for z in operator.get("/api/zones").json() if z["name"] == "Contingency SM-PX4-02"]
    assert zones and zones[0]["geometry"]["radius_m"] == 150.0
    other = request(operator, "SM-PX4-01", [AURAK])        # a new plan keeps out of the protected circle
    A = airspace.get(); zz = dict(zones[0], active_from=None, active_to=None)
    assert all(not A.check_path([tuple(p) for p in leg], other["alt_m"], [zz]) for leg in other["plan"]["legs"])
    report(anon, "SM-PX4-02", f, clk, 48); live.monitor_once(db.connect())
    assert state(f["id"]) == "activated" and not active_alerts("link_lost")
    assert not [z for z in operator.get("/api/zones").json() if z["name"] == "Contingency SM-PX4-02"]


def test_hold_resume_land_now_are_signed_amendments(operator, anon, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-01", [AURAK])
    clk.t = f["depart_at"] + 60; report(anon, "SM-PX4-01", f, clk, 60); ev(anon, f, "takeoff", "SM-PX4-01")
    r = operator.post(f"/api/flights/{f['id']}/command", json={"action": "hold", "reason": "police request"})
    assert r.status_code == 200, r.text
    t = next(x for x in anon.get("/api/fleet/tasks", headers=KEY()).json()["tasks"] if x["id"] == f["id"])
    assert t["hold"] == 1
    r = operator.post(f"/api/flights/{f['id']}/command", json={"action": "resume"}).json()
    g = r["flight"]
    assert g["amendment"] == 1 and g["hold"] == 0 and g["stops"][-1]["name"] == AURAK
    assert flights.verify_receipt(g["receipt"], g["signature"]) and g["receipt"]["amendment"] == 1
    clk.t += 5; report(anon, "SM-PX4-01", f, clk, 65)
    r = operator.post(f"/api/flights/{f['id']}/command", json={"action": "land_now", "reason": "battery"}).json()
    g = r["flight"]
    assert g["amendment"] == 2 and g["stops"][-1]["name"] in airspace.get().pads
    first = g["receipt"]["trajectory_t_lat_lon_alt"][0]
    here = live.TRACKS["SM-PX4-01"]
    assert math.dist(to_ne(first[1], first[2]), (here["n"], here["e"])) < 1.0 and first[3] > 30   # starts in the air, here


def test_new_zone_reroutes_airborne_flight(authority, operator, anon, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-01", [AURAK])
    clk.t = f["depart_at"] + 30; report(anon, "SM-PX4-01", f, clk, 30); ev(anon, f, "takeoff", "SM-PX4-01")
    n, e, _ = at(f, 140)                                        # a point the drone has not reached yet
    lat, lon = to_ll(n, e)
    r = authority.post("/api/zones", json={"name": "Police operation", "shape": "circle", "lat": lat, "lon": lon,
                                           "radius_m": 120, "reason": "incident", "kind": "temporary",
                                           "active_from": clk.t, "active_to": clk.t + 3600})
    assert r.status_code == 201, r.text
    assert r.json()["affected"][0]["action"] == "rerouted"
    g = flights.get(db.connect(), f["id"])
    assert g["amendment"] == 1
    A = airspace.get(); z = [x for x in operator.get("/api/zones").json() if x["name"] == "Police operation"][0]
    zz = dict(z, active_from=None, active_to=None)
    assert all(not A.check_path([tuple(p) for p in leg], g["alt_m"], [zz]) for leg in g["plan"]["legs"])


def test_close_and_reopen_airspace(authority, operator, anon, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-01", [AURAK])
    w = request(operator, "SM-PX4-03", [HCT], depart_at=clk.t + 600)
    clk.t = f["depart_at"] + 30; report(anon, "SM-PX4-01", f, clk, 30); ev(anon, f, "takeoff", "SM-PX4-01")
    r = authority.post("/api/airspace/close", json={"reason": "VIP movement"}).json()["affected"]
    acts = {x["flight"]: x["action"] for x in r}
    assert acts[f["id"]] == "land_now" and acts[w["id"]] == "cancelled"
    assert operator.post("/api/flights", json={"drone_id": drone(operator, "SM-PX4-04")["id"], "stops": [HCT]}).json()["state"] == "rejected"
    authority.post("/api/airspace/reopen")
    assert operator.post("/api/flights", json={"drone_id": drone(operator, "SM-PX4-04")["id"], "stops": [HCT]}).json()["state"] == "accepted"


def test_virtual_fleet_flies_a_plan_to_the_end(operator, fresh):
    clk = fresh
    f = request(operator, "SM-V01", ["RAK Mall"])
    vf = virtual.VirtualFleet(); conn = db.connect()
    clk.t = f["depart_at"]
    seen_air = False
    for _ in range(4000):
        clk.t += 0.5; vf.step(conn, 0.5)
        tr = live.TRACKS.get("SM-V01")
        seen_air |= bool(tr and tr["alt"] > 30)
        if state(f["id"]) == "ended":
            break
    assert seen_air and state(f["id"]) == "ended"
    assert drone(operator, "SM-V01")["home_hub"] == "RAK Mall"


def test_time_buffer_in_strategic_check():
    a = np.array([[0, 0, -500, 40], [100, 0, 500, 40]], float)       # east at 10 m/s
    b = np.array([[0, -500, 0, 40], [100, 500, 0, 40]], float)       # north at 10 m/s: both at the centre at t = 50
    assert flights.conflict(a, b) is not None
    b2 = b.copy(); b2[:, 0] += 8                                        # 8 s later: still within the 10 s buffer
    assert flights.conflict(a, b2) is not None
    b3 = b.copy(); b3[:, 0] += 14                                       # 14 s later: separated in time
    assert flights.conflict(a, b3) is None


def test_two_drones_to_one_place_get_separate_landing_stands(operator, fresh):
    a = request(operator, "SM-PX4-01", [AURAK])
    b = request(operator, "SM-PX4-02", [AURAK])
    pa, pb = a["stops"][-1], b["stops"][-1]
    assert pa["name"] == pb["name"] == AURAK
    assert math.dist(to_ne(pa["lat"], pa["lon"]), to_ne(pb["lat"], pb["lon"])) >= 10.0
    land_a = a["receipt"]["trajectory_t_lat_lon_alt"][-1]; land_b = b["receipt"]["trajectory_t_lat_lon_alt"][-1]
    assert math.dist(to_ne(*land_a[1:3]), to_ne(*land_b[1:3])) >= 10.0       # the signed plans land apart too
    A = airspace.get()
    assert A.check_path([to_ne(pb["lat"], pb["lon"])] * 2, 40.0, []) == []    # the stand is clear of buildings


def test_land_now_right_above_a_pad(operator, anon, fresh):
    clk = fresh
    f = request(operator, "SM-PX4-01", [AURAK])
    traj = np.array(f["plan"]["traj"])
    t_end = traj[-1, 0] - traj[0, 0]
    clk.t = f["depart_at"] + t_end - 8; report(anon, "SM-PX4-01", f, clk, t_end - 8); ev(anon, f, "takeoff", "SM-PX4-01")
    r = operator.post(f"/api/flights/{f['id']}/command", json={"action": "land_now", "reason": "test"})
    assert r.status_code == 200, r.text
    assert r.json()["flight"]["amendment"] == 1
