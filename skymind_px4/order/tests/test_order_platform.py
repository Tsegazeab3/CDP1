"""SkyMind Order - end-to-end tests against a live server (city backend, fleet physics from the CDP1 group)."""
import hashlib, hmac, json, os, socket, subprocess, sys, time, urllib.request, urllib.error
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRV = os.path.join(HERE, "..", "skymind_order.py")
PY = os.path.expanduser("~/cdp1_group/.venv/bin/python")


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.fixture(scope="module")
def srv():
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.Popen([PY, SRV, "--port", str(port), "--city-drones", "6", "--code", "T3ST"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1); break
        except Exception:
            time.sleep(0.2)
    yield f"http://127.0.0.1:{port}"
    p.terminate(); p.wait(5)


def post(url, body, headers=None):
    r = urllib.request.Request(url, json.dumps(body).encode(), headers or {}, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=5) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def state(base):
    return json.load(urllib.request.urlopen(base + "/api/state", timeout=5))


def wait(base, pred, t=90):
    end = time.time() + t
    while time.time() < end:
        s = state(base)
        if pred(s):
            return s
        time.sleep(0.5)
    raise AssertionError("timeout")


def order(base, a, b, prio="normal", backend="city"):
    st, j = post(base + "/api/order", dict(customer="pytest", pickup=a, dropoff=b, priority=prio, backend=backend))
    assert st == 200, j
    return j["order"]["id"]


def test_invalid_orders_rejected(srv):
    assert post(srv + "/api/order", dict(pickup="Lab", dropoff="Lab"))[0] == 400
    assert post(srv + "/api/order", dict(pickup="Nowhere", dropoff="Lab"))[0] == 400
    assert post(srv + "/api/order", dict(pickup="Lab", dropoff="Mall", priority="vip"))[0] == 400


def test_order_is_assigned_signed_and_delivered(srv):
    oid = order(srv, "Lab", "Mall")
    s = wait(srv, lambda s: next(o for o in s["orders"] if o["id"] == oid)["status"] == "delivered")
    o = next(o for o in s["orders"] if o["id"] == oid)
    assert o["drone"] and o["delivered_t"] > o["created_t"]
    rc = json.load(urllib.request.urlopen(f"{srv}/api/receipt/{oid}"))
    key = bytes.fromhex(open(os.path.expanduser("~/skymind_recovery/order_platform/signing_key.hex")).read().strip())
    body = {k: v for k, v in rc.items() if k != "signature"}
    assert rc["signature"] == hmac.new(key, json.dumps(body, sort_keys=True, separators=(",", ":")).encode(), hashlib.sha256).hexdigest()
    assert rc["pickup"] == "Lab" and rc["dropoff"] == "Mall" and rc["drone"] == o["drone"]


def test_tampered_receipt_fails_signature(srv):
    oid = order(srv, "Clinic", "Depot")
    wait(srv, lambda s: next(o for o in s["orders"] if o["id"] == oid).get("drone"))
    rc = json.load(urllib.request.urlopen(f"{srv}/api/receipt/{oid}"))
    key = bytes.fromhex(open(os.path.expanduser("~/skymind_recovery/order_platform/signing_key.hex")).read().strip())
    body = {k: v for k, v in rc.items() if k != "signature"}; body["dropoff"] = "Hospital"
    assert rc["signature"] != hmac.new(key, json.dumps(body, sort_keys=True, separators=(",", ":")).encode(), hashlib.sha256).hexdigest()


def test_medical_is_served_first_when_fleet_busy(srv):
    wait(srv, lambda s: all(d["state"] == "idle" for d in s["drones"] if d["backend"] == "city"), 120)
    hubs = ["Hospital", "Lab", "Mall", "Pharmacy", "Campus", "Clinic"]
    ids = [order(srv, hubs[i], hubs[(i + 2) % 6]) for i in range(6)]          # 6 drones -> all busy
    late = [order(srv, "Tower", "Depot"), order(srv, "Depot", "Hospital", "medical")]
    s = wait(srv, lambda s: any(o["id"] in late and o.get("drone") for o in s["orders"]), 120)
    first = next(o for o in s["orders"] if o["id"] in late and o.get("drone"))
    assert first["priority"] == "medical", "a queued medical order must be assigned before an earlier normal one"


def test_city_separation_kept(srv):
    s = wait(srv, lambda s: s["stats"]["delivered"] >= 6, 180)
    assert s["stats"]["min_sep"] is None or s["stats"]["min_sep"] >= 2.0
    assert s["stats"]["near_miss_ticks"] == 0


def test_access_code_required_from_other_computers(srv):
    out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"], capture_output=True, text=True).stdout.split()
    ip = next((w.split("/")[0] for i, w in enumerate(out) if out[i - 1] == "inet"), "127.0.0.1")
    if ip.startswith("127."):
        pytest.skip("no non-loopback address")
    base = srv.replace("127.0.0.1", ip)
    assert post(base + "/api/order", dict(pickup="Lab", dropoff="Mall"))[0] == 403
    assert post(base + "/api/order", dict(pickup="Lab", dropoff="Mall", code="T3ST"))[0] == 200
    try:
        urllib.request.urlopen(base + "/dispatch", timeout=5); assert False
    except urllib.error.HTTPError as e:
        assert e.code == 403
    assert post(base + "/api/launch", dict(order="P0001"))[0] == 403


def test_px4_orders_wait_for_operator_and_share_one_receipt(srv):
    a = order(srv, "West", "North-East", backend="px4")
    b = order(srv, "East", "North-West", backend="px4")
    c = order(srv, "Centre", "North-East", backend="px4")                # shares a hub with order a -> must wait
    s = wait(srv, lambda s: all(next(o for o in s["orders"] if o["id"] == x)["status"] == "awaiting_launch" for x in (a, b)), 20)
    oa, ob = (next(o for o in s["orders"] if o["id"] == x) for x in (a, b))
    assert {oa["drone"], ob["drone"]} == {"X1", "X2"} and oa["drone"] == "X1"
    time.sleep(2)
    st = state(srv)
    assert next(o for o in st["orders"] if o["id"] == c)["status"] == "queued", "hub conflict -> waits"
    assert next(o for o in st["orders"] if o["id"] == a)["status"] == "awaiting_launch", "never auto-launches"
    rc = json.load(urllib.request.urlopen(srv + "/api/px4_preview"))
    assert set(rc["drones"]) == {"1", "2"} and rc["authorisation_id"].startswith("SKM-")
    t1, t2 = rc["drones"]["1"]["trajectory"], rc["drones"]["2"]["trajectory"]
    assert t1[0][1:3] == [0.0, 0.0] and t2[0][1:3] == [0.0, 10.0]               # homes = controller's spawn positions
    assert t1[-1][1:3] == [14.0, 10.0] and t2[-1][1:3] == [14.0, 0.0]
    assert all(r[3] == -3.0 for r in t1 + t2) and all(len(r) == 7 for r in t1 + t2)
    # the controller's load_plan() rules (skymind_controller.py): >= 2 rows, 7 columns, strictly increasing time,
    # finite values, every point above 0.5 m
    import math
    for rows in (t1, t2):
        assert len(rows) >= 2 and all(len(r) == 7 for r in rows)
        assert all(b[0] > a_[0] for a_, b in zip(rows, rows[1:]))
        assert all(math.isfinite(x) for r in rows for x in r) and all(r[3] <= -0.5 for r in rows)
