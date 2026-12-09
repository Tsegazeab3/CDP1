import itertools

import pytest

from skymind_utm import airspace, db, flights
from skymind_utm.geo import to_ll


@pytest.fixture(autouse=True)
def clean():
    yield
    conn = db.connect()
    conn.execute("UPDATE flights SET state = 'cancelled' WHERE state IN ('accepted','activated','nonconforming','contingent')")
    conn.execute("UPDATE drones SET status = 'idle'")


def drones(client):
    return {d["serial"]: d for d in client.get("/api/drones").json()}


def fly(client, serial, stops, **kw):
    d = drones(client)[serial]
    r = client.post("/api/flights", json={"drone_id": d["id"], "stops": stops, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def home(client, serial):
    return drones(client)[serial]["home_hub"]


def assert_separated():
    live = [(f["id"], flights._traj_of(f)) for f in flights.live_flights(db.connect())]
    for (ia, a), (ib, b) in itertools.combinations(live, 2):
        assert flights.conflict(a, b) is None, f"{ia} vs {ib}"


def test_accept_and_signed_receipt(operator, anon):
    f = fly(operator, "SM-PX4-01", ["RAK Mall"])
    assert f["state"] == "accepted", f["reason"]
    assert f["stops"][0]["name"] == home(operator, "SM-PX4-01") and f["stops"][-1]["name"] == "RAK Mall"
    assert anon.post("/api/receipts/verify", json={"receipt": f["receipt"], "signature": f["signature"]}).json()["valid"]
    bad = dict(f["receipt"], altitude_m=f["receipt"]["altitude_m"] + 15)
    assert not anon.post("/api/receipts/verify", json={"receipt": bad, "signature": f["signature"]}).json()["valid"]
    assert drones(operator)["SM-PX4-01"]["status"] == "reserved"
    again = fly(operator, "SM-PX4-01", ["Lulu Center"])
    assert again["state"] == "rejected" and "reserved" in again["reason"]


def test_route_avoids_buildings(operator):
    f = fly(operator, "SM-V01", ["Al Naeem City Center", "RAK Hospital"])
    assert f["state"] == "accepted", f["reason"]
    A = airspace.get()
    for leg in f["plan"]["legs"]:
        assert A.check_path([tuple(p) for p in leg], f["alt_m"], []) == []


def test_any_location_on_the_map(operator):
    A = airspace.get()
    # a point on a mapped road far from buildings
    import numpy as np
    pts = [p for r in A.roads for p in r["pts"] if A.in_map(*p)]
    pt = next(to_ll(*p) for p in pts[len(pts) // 3:] if A.bdist[A.cell(*p)] > 40
              and not any(A.zone_hit(z, p[0], p[1], 0) for z in A.map_zones))
    loc = operator.get("/api/locate", params={"lat": pt[0], "lon": pt[1]}).json()
    assert loc["ok"], loc
    f = fly(operator, "SM-V02", [{"lat": pt[0], "lon": pt[1]}])
    assert f["state"] == "accepted", f["reason"]
    # a point on a building roof -> moved to a safe spot nearby (or refused with the distance)
    b = max(A.buildings, key=lambda p: len(p))
    c = to_ll(sum(p[0] for p in b) / len(b), sum(p[1] for p in b) / len(b))
    r = operator.get("/api/locate", params={"lat": c[0], "lon": c[1]}).json()
    assert (r["ok"] and r["moved_m"] > 0) or "buildings" in r["reason"]


def test_bad_locations_refused(operator):
    z = next(z for z in airspace.get().map_zones if z["kind"] == "airport")
    r = operator.get("/api/locate", params={"lat": z["geometry"]["lat"], "lon": z["geometry"]["lon"]}).json()
    assert not r["ok"] and "Al Saqr Airfield" in r["reason"]
    f = fly(operator, "SM-V03", [{"lat": z["geometry"]["lat"], "lon": z["geometry"]["lon"]}])
    assert f["state"] == "rejected" and "Al Saqr Airfield" in f["reason"]
    r = operator.get("/api/locate", params={"lat": 25.60, "lon": 55.80}).json()
    assert not r["ok"] and "outside" in r["reason"]


def test_head_on_traffic_is_separated(operator):
    a = fly(operator, "SM-PX4-01", [home(operator, "SM-PX4-02")])
    b = fly(operator, "SM-PX4-02", [home(operator, "SM-PX4-01")])
    assert a["state"] == b["state"] == "accepted", (a["reason"], b["reason"])
    assert_separated()


def test_many_flights_never_conflict(operator):
    serials = ["SM-PX4-01", "SM-PX4-02"] + [f"SM-V{k:02d}" for k in range(1, 7)]
    homes = [home(operator, s) for s in serials]
    for k, s in enumerate(serials):
        f = fly(operator, s, [homes[(k + 3) % len(homes)]])
        assert f["state"] == "accepted", f["reason"]
    assert_separated()


def test_temporary_zone_reroutes_or_blocks(authority, operator):
    A = airspace.get()
    a, b = A.pads[home(operator, "SM-PX4-01")], A.pads["RAK Mall"]
    mid = to_ll((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    z = authority.post("/api/zones", json={"name": "Road accident", "shape": "circle", "lat": mid[0], "lon": mid[1],
                                           "radius_m": 80, "reason": "Emergency services on scene"}).json()["id"]
    f = fly(operator, "SM-PX4-01", ["RAK Mall"])
    assert f["state"] == "accepted", f["reason"]
    zones = A.active_zones(db.connect(), 0, 1e12)
    assert any(z_["name"] == "Road accident" for z_ in zones)
    for leg in f["plan"]["legs"]:
        assert A.check_path([tuple(p) for p in leg], f["alt_m"], zones) == []
    dest = to_ll(*A.pads["Al Naeem City Center"])
    z2 = authority.post("/api/zones", json={"name": "Mall closed", "shape": "circle", "lat": dest[0], "lon": dest[1],
                                            "radius_m": 40, "reason": "VIP visit"}).json()["id"]
    g = fly(operator, "SM-PX4-02", ["Al Naeem City Center"])
    assert g["state"] == "rejected" and "Mall closed" in g["reason"]
    authority.delete(f"/api/zones/{z}"); authority.delete(f"/api/zones/{z2}")


def test_medical_priority_bumps_normal(operator):
    n = fly(operator, "SM-PX4-01", [home(operator, "SM-PX4-02")])
    m = fly(operator, "SM-PX4-02", [home(operator, "SM-PX4-01")], priority="medical")
    assert m["state"] == "accepted" and m["plan"]["delay_s"] <= flights.MAX_DELAY_S["medical"]
    assert operator.get(f"/api/flights/{n['id']}").json()["state"] in ("accepted", "cancelled")
    assert_separated()
    assert operator.post("/api/flights", json={"drone_id": drones(operator)["SM-V01"]["id"], "stops": ["RAK Bank"],
                                               "priority": "emergency"}).status_code == 403


def test_cancel_frees_drone(operator):
    f = fly(operator, "SM-V04", ["RAK Bank"])
    assert f["state"] == "accepted", f["reason"]
    assert operator.post(f"/api/flights/{f['id']}/cancel", json={"reason": "customer changed mind"}).json()["state"] == "cancelled"
    assert drones(operator)["SM-V04"]["status"] == "idle"
    assert operator.post(f"/api/flights/{f['id']}/cancel", json={"reason": "again"}).status_code == 409


def test_conflict_math():
    a = flights.build_trajectory([[(0, 0), (500, 0)]], 40, 5, 0)
    b = flights.build_trajectory([[(500, 0), (0, 0)]], 40, 5, 0)
    c = flights.build_trajectory([[(500, 0), (0, 0)]], 55, 5, 0)
    assert flights.conflict(a, b) is not None
    assert flights.conflict(a, c) is None
    assert flights.min_separation(a, c) >= 14.9


def test_customer_order_any_location(customer, operator):
    A = airspace.get()
    pts = [p for r in A.roads for p in r["pts"] if A.in_map(*p) and A.bdist[A.cell(*p)] > 40
           and not any(A.zone_hit(z, p[0], p[1], 0) for z in A.map_zones)]
    drop = to_ll(*pts[len(pts) // 2])
    r = customer.post("/api/orders", json={"pickup": "Lulu hypermarket Rak", "dropoff": {"lat": drop[0], "lon": drop[1]},
                                           "item": "Groceries", "mass_kg": 1.2})
    assert r.status_code == 201, r.text
    o = r.json()
    assert o["state"] == "scheduled", o
    f = operator.get(f"/api/flights/{o['flight_id']}").json()
    assert "Lulu hypermarket Rak" in [s["name"] for s in f["stops"]][:2] and f["order_id"] == o["id"]
    mine = customer.get("/api/orders").json()
    assert mine[0]["id"] == o["id"] and mine[0]["flight"]["state"] == "accepted"
    assert customer.post(f"/api/orders/{o['id']}/cancel").json()["state"] == "cancelled"
    assert customer.post("/api/orders", json={"pickup": "RAK Mall", "dropoff": "RAK Mall"}).status_code == 422
    assert customer.post("/api/orders", json={"pickup": "RAK Mall", "dropoff": "Lulu Center", "mass_kg": 5}).status_code == 422


def test_drone_already_at_pickup(operator):
    h = home(operator, "SM-PX4-01")
    f = fly(operator, "SM-PX4-01", [h, "RAK Mall"])
    assert f["state"] == "accepted", f["reason"]
    assert [s["name"] for s in f["stops"]] == [h, "RAK Mall"]
