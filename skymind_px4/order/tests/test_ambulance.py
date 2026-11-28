"""Ambulance mode (emergency dispatch + pad priority, and the corridor experiment) - headless unit tests on the city
simulator with a simulated clock. Run with the group venv:  env -u PYTHONPATH ~/cdp1_group/.venv/bin/python -m pytest order/tests"""
import os, sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import skymind_order as so


@pytest.fixture
def world(tmp_path, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(so, "now", lambda: clock[0])
    monkeypatch.setattr(so, "STATE_DIR", str(tmp_path))
    monkeypatch.setattr(so, "MAP", None)

    def make(n=6, **kw):
        st = so.Store()
        city = so.City(st, n=n, seed=1, autostart=False, **kw)
        orders = so.Orders(st, city, None, autostart=False)

        def run(sec):
            for _ in range(int(sec / 0.05)):
                city.step(0.05); clock[0] += 0.05
        return st, city, orders, run
    return make


def fly_out(orders, city, run, a="Lab", b="Mall"):
    o, _ = orders.create("t", a, b, "normal", "city"); orders.dispatch_once(); run(1.0)
    d = next(x for x in city.drones if x["order"] is o)
    return o, d


def test_off_by_default(world):
    st, city, orders, run = world()
    assert not city.preempt and not city.ambulance


def test_emergency_takes_a_drone_without_parcel_and_requeues_its_order(world):
    st, city, orders, run = world(n=2, preempt=True)
    o1, d1 = fly_out(orders, city, run, "Mall", "Tower")          # drones start at Hospital and Lab: both fly out
    o2, d2 = fly_out(orders, city, run, "Clinic", "Depot")
    assert d1["state"] == d2["state"] == "to_pickup"
    em, _ = orders.create("EMERGENCY", "Hospital", "Campus", "medical", "city"); orders.dispatch_once()
    taken = next(d for d in city.drones if d["order"] is em)
    assert taken["medical"] and city.preempted == 1
    prev = o1 if taken is d1 else o2
    assert prev["status"] == "queued" and prev["drone"] is None
    assert all(u[2] != prev["id"] for v in st.pads.values() for u in v), "its pad slots must be freed"


def test_emergency_never_takes_a_drone_carrying_a_parcel(world):
    st, city, orders, run = world(n=1, preempt=True)
    o, d = fly_out(orders, city, run, "Hospital", "Lab")       # picks up at once (starts at the Hospital)
    run(8.0)
    assert d["state"] == "to_dropoff"
    em, _ = orders.create("EMERGENCY", "Hospital", "Campus", "medical", "city"); orders.dispatch_once()
    assert em["status"] == "queued" and d["order"] is o and city.preempted == 0


def test_without_emergency_dispatch_busy_drones_are_not_taken(world):
    st, city, orders, run = world(n=1, preempt=False)
    o, d = fly_out(orders, city, run, "Lab", "Mall")
    em, _ = orders.create("EMERGENCY", "Hospital", "Campus", "medical", "city"); orders.dispatch_once()
    assert em["status"] == "queued" and d["order"] is o


def test_pad_priority_moves_normal_slot_back_and_keeps_other_emergency(world):
    st, city, orders, run = world(n=4, preempt=True)
    o, d = fly_out(orders, city, run, "Lab", "Hospital")
    t_norm = next(u[0] for u in st.pads["Hospital"] if u[2] == o["id"])
    t = city._claim_pad("Hospital", t_norm + 1.0, "EM1")
    assert t == t_norm + 1.0
    assert next(u[0] for u in st.pads["Hospital"] if u[2] == o["id"]) >= t + so.PAD_GAP_S
    assert d["pad_wait"]["Hospital"] >= t + so.PAD_GAP_S
    st.orders.append(dict(id="EM1", priority="medical", status="assigned"))
    t2 = city._claim_pad("Hospital", t + 1.0, "EM2")             # a second emergency queues behind the first
    assert t2 >= t + so.PAD_GAP_S


def test_stale_slot_of_a_finished_order_does_not_block_an_emergency(world):
    st, city, orders, run = world(n=2, preempt=True)
    st.orders.append(dict(id="OLD", priority="medical", status="delivered"))
    st.pads["Hospital"] = [(so.now() + 10.0, so.now() + 22.0, "OLD")]
    assert city._claim_pad("Hospital", so.now() + 11.0, "EM") == so.now() + 11.0


def test_corridor_pushes_a_drone_out_sideways(world):
    st, city, orders, run = world(n=2, ambulance=True)
    m, d = city.drones
    m.update(medical=True, state="to_dropoff", legs=[(60.0, 0.0, "dropoff")], est=[0.0, 0.0])
    d.update(state="to_pickup", legs=[(30.0, 30.0, "pickup")], est=[20.0, 2.0])
    d["phys"].z = -3.0
    pref = {m["id"]: (4.0, 0.0, 0.0), d["id"]: (0.0, 4.0, 0.0)}
    city._apply_corridors(pref, 0.05)
    assert d["yield"] == "pull_over" and pref[d["id"]][1] > 0 and abs(pref[d["id"]][0]) < 1e-6
