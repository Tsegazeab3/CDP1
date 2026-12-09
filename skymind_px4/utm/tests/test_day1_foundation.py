from skymind_utm import audit, db, security


def test_health(anon):
    assert anon.get("/api/health").json()["ok"]


def test_wrong_password_and_lockout(anon, creds):
    for _ in range(5):
        assert anon.post("/api/login", json={"username": "skymind.ops", "password": "wrong-password"}).status_code == 401
    assert anon.post("/api/login", json={"username": "skymind.ops", "password": creds["operator"][1]}).status_code == 429
    from skymind_utm import app as appmod
    appmod._fails.clear()


def test_needs_login(anon):
    assert anon.get("/api/drones").status_code == 401
    assert anon.get("/api/airspace").status_code == 401


def test_roles_enforced(operator, customer):
    assert operator.get("/api/operators").status_code == 403
    assert customer.get("/api/drones").status_code == 403
    assert operator.post("/api/zones", json={"name": "x", "shape": "circle", "lat": 25.79, "lon": 55.95,
                                             "radius_m": 50, "reason": "test"}).status_code == 403


def test_operator_sees_only_own_drones(authority, operator):
    r = authority.post("/api/operators", json={"name": "Other Co", "licence_no": "RAK-0002", "username": "other.ops",
                                               "password": "longpassword1"})
    assert r.status_code == 201
    oid = r.json()["id"]
    assert authority.post("/api/drones", json={"serial": "OTHER-1", "model": "Quad", "mass_kg": 1.5, "max_speed_ms": 10,
                                               "cruise_speed_ms": 5, "endurance_s": 600, "operator_id": oid,
                                               "home": "RAK Mall"}).status_code == 201
    mine = operator.get("/api/drones").json()
    assert mine and all(d["serial"].startswith("SM-") for d in mine)
    assert any(d["serial"] == "OTHER-1" for d in authority.get("/api/drones").json())


def test_drone_validation(operator):
    H = {"home": "RAK Mall"}
    bad = {"serial": "BAD 1", "model": "Quad", "mass_kg": 1, "max_speed_ms": 10, "cruise_speed_ms": 5, "endurance_s": 600, **H}
    assert operator.post("/api/drones", json=bad).status_code == 422
    bad = {"serial": "BAD-2", "model": "Quad", "mass_kg": 1, "max_speed_ms": 5, "cruise_speed_ms": 9, "endurance_s": 600, **H}
    assert operator.post("/api/drones", json=bad).status_code == 422
    dup = {"serial": "SM-V01", "model": "Quad", "mass_kg": 1, "max_speed_ms": 10, "cruise_speed_ms": 5, "endurance_s": 600, **H}
    assert operator.post("/api/drones", json=dup).status_code == 409


def test_airspace_has_buildings_pads_airport(customer):
    g = customer.get("/api/airspace").json()
    kinds = {f["properties"]["kind"] for f in g["features"]}
    assert {"building", "road", "pad", "zone"} <= kinds
    import json
    from skymind_utm import config
    osm = json.load(open(config.OSM_PATH))["elements"]
    n_osm = sum(1 for e in osm if e["type"] == "way" and len(e.get("geometry") or []) >= 3 and "building" in e.get("tags", {}))
    assert sum(f["properties"]["kind"] == "building" for f in g["features"]) == n_osm   # every mapped building is a keep-out
    names = {f["properties"]["name"] for f in g["features"] if f["properties"]["kind"] in ("pad", "zone")}
    assert {"RAK Hospital", "RAK Police General Office", "Al Saqr Airfield (OMRS)", "Al Manar Mall",
            "American University of Ras Al Khaimah", "HCT Ras Al Khaimah (Higher Colleges of Technology)"} <= names


def test_zone_create_and_airport_protected(authority):
    r = authority.post("/api/zones", json={"name": "Police event", "shape": "circle", "lat": 25.79, "lon": 55.945,
                                           "radius_m": 120, "reason": "Public event"})
    assert r.status_code == 201
    zs = authority.get("/api/zones").json()
    airport = next(z for z in zs if z["kind"] == "airport")
    assert authority.delete(f"/api/zones/{airport['id']}").status_code == 409
    assert authority.delete(f"/api/zones/{r.json()['id']}").status_code == 200


def test_customer_self_registration(anon):
    r = anon.post("/api/register", json={"username": "new.customer", "display_name": "Amna", "password": "abcdefgh1"})
    assert r.status_code == 201
    assert anon.post("/api/register", json={"username": "new.customer", "display_name": "A",
                                            "password": "abcdefgh1"}).status_code == 409


def test_signature_and_audit_chain(authority):
    body = {"flight": "F1", "route": [[1, 2], [3, 4]]}
    sig = security.sign(body)
    assert security.verify(body, sig)
    assert not security.verify({**body, "flight": "F2"}, sig)
    assert security.verify(body, sig, authority.get("/api/public-key").json()["public_key_pem"])
    assert authority.get("/api/audit/verify").json()["ok"]
    conn = db.connect()
    rid = conn.execute("SELECT id FROM audit ORDER BY id LIMIT 1 OFFSET 2").fetchone()[0]
    conn.execute("UPDATE audit SET detail = '{\"tampered\":1}' WHERE id = ?", (rid,))
    v = audit.verify(conn)
    assert not v["ok"] and v["broken_at"] == rid
