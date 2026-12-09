"""Level 1-2 tests of the fleet service's pure parts (no ROS, no PX4): coordinate conversion, receipt following and the
city-scale tactical layer, with a simple kinematic drone (12 m/s cruise, 14 m/s and 3 m/s^2 limits like PX4)."""
import math

import pytest

from skymind_fleet import follower as fw
from skymind_fleet import tactical as tac
from skymind_fleet.geo import px4_project, px4_reproject, to_ll, to_ne


class Kin:
    """Point-mass drone: velocity command = K*(setpoint - pos) + feed-forward, limited speed and acceleration."""
    def __init__(self, pos):
        self.p = list(pos); self.v = [0.0, 0.0, 0.0]

    def step(self, sp, ff, dt, k=0.95, vmax=14.0, vz_up=3.0, vz_dn=2.0, amax=3.0):
        want = [k * (sp[i] - self.p[i]) + (ff[i] if ff else 0.0) for i in range(3)]
        h = math.hypot(want[0], want[1])
        if h > vmax:
            want[0] *= vmax / h; want[1] *= vmax / h
        want[2] = max(-vz_dn, min(vz_up, want[2]))
        for i in range(3):
            dv = want[i] - self.v[i]
            lim = amax * dt
            self.v[i] += max(-lim, min(lim, dv))
            self.p[i] += self.v[i] * dt


def test_px4_projection_round_trip():
    ref = (25.7857, 55.9654)
    for lat, lon in [(25.7885, 55.9944), (25.7700, 55.9300), (25.8100, 56.0150)]:
        x, y = px4_project(*ref, lat, lon)
        la, lo = px4_reproject(*ref, x, y)
        assert abs(la - lat) < 1e-9 and abs(lo - lon) < 1e-9
    # the fleet always converts through lat/lon: shared frame -> PX4 local -> shared frame returns the same point
    # (the two frames use different Earth radii, so their metres differ by ~0.1 %; lat/lon is the common reference)
    for n, e in [(949.8, 3449.6), (-1350.0, 1662.0), (3800.0, 5900.0)]:
        x, y = px4_project(*ref, *to_ll(n, e))
        n2, e2 = to_ne(*px4_reproject(*ref, x, y))
        assert math.hypot(n2 - n, e2 - e) < 0.01


def _receipt(points, alt=40.0, pickup=True):
    """A receipt in the server's format: climb, cruise through points, (hover pickup), cruise, land."""
    T = []; t = 0.0
    def add(n, e, z):
        nonlocal t
        if T:
            pn, pe, pz = T[-1][1:]
            h = math.hypot(n - pn, e - pe)
            t += h / 12.0 if h > 0.05 else (abs(z - pz) / (3.0 if z > pz else 2.0) if abs(z - pz) > 0.05 else 20.0)
        T.append((t, n, e, z))
    (n0, e0) = points[0]
    add(n0, e0, 0.0); add(n0, e0, alt)
    mid = len(points) // 2
    for k, (n, e) in enumerate(points[1:], 1):
        add(n, e, alt)
        if pickup and k == mid:
            add(n, e, 3.0); add(n, e, 3.0); add(n, e, alt)
    n, e = points[-1]
    add(n, e, 0.0)
    return dict(trajectory_t_lat_lon_alt=[[r[0], *to_ll(r[1], r[2]), r[3]] for r in T], cruise_speed_ms=12.0)


def fly(receipt, dt=0.1, t_max=900):
    segs = fw.segments(receipt, 12.0)
    f = fw.Follower(segs, 12.0)
    d = Kin(segs[0].a); t = 0.0; worst = 0.0; events = []
    pts = [s for s in segs if s.kind == "horizontal"]
    while t < t_max and not f.landing:
        c, ff = f.step(tuple(d.p), dt)
        d.step(c, ff, dt); t += dt
        events += f.events; f.events.clear()
        if d.p[2] > 35:
            from skymind_utm.geo import dist_point_segment
            worst = max(worst, min(dist_point_segment(d.p[:2], s.a[:2], s.b[:2]) for s in pts))
    return f, d, t, worst, events


def test_follower_flies_receipt_with_pickup_and_lands():
    rc = _receipt([(634, 598), (700, 1500), (469, 2750), (950, 3450)])
    f, d, t, worst, events = fly(rc)
    assert f.landing, "the follower must reach the final descent"
    assert ("leg_done", 0) in events                                  # pickup reached
    assert math.hypot(d.p[0] - 950, d.p[1] - 3450) < 3.0 and d.p[2] < 4.0
    assert worst < 6.0, f"cross-track error {worst:.1f} m"            # corners cut by less than the building margin
    planned = rc["trajectory_t_lat_lon_alt"][-1][0]
    assert t < planned + 25, f"flight took {t:.0f} s vs planned {planned:.0f} s"


def test_follower_carrot_waits_for_a_slow_drone():
    rc = _receipt([(0, 0), (0, 1000)], pickup=False)
    segs = fw.segments(rc, 12.0); f = fw.Follower(segs, 12.0)
    d = Kin(segs[0].a)
    for _ in range(600):                      # drone is held back (e.g. strong head wind): never moves horizontally
        c, ff = f.step(tuple(d.p), 0.1)
        d.step((d.p[0], d.p[1], c[2]), None, 0.1)
    assert math.hypot(f.carrot[0] - d.p[0], f.carrot[1] - d.p[1]) <= fw.LEAD_H_M + 1.3


def _encounter(tracks0, coop, steps=500, dt=0.1, layer=True):
    """Straight-line drones (12 m/s) through the same point; returns the minimum 3-D distance."""
    T = tac.Tactical(); ds = {}
    for k, (p, v) in tracks0.items():
        ds[k] = dict(nom=list(p), v=v, kin=Kin(p))
        ds[k]["kin"].v = list(v)
    dmin = 1e9; t = 0.0
    for _ in range(steps):
        tr = []
        for k, d in ds.items():
            off = T.offsets.get(k, (0, 0, 0))
            tr.append(tac.Track(k, tuple(d["kin"].p), tuple(d["kin"].v), (d["kin"].p[0] - off[0], d["kin"].p[1] - off[1]),
                                coop=coop[k]))
        if layer:
            T.step(tr, t, dt)
        for k, d in ds.items():
            for i in range(3):
                d["nom"][i] += d["v"][i] * dt
            off = T.offsets.get(k, (0, 0, 0)) if coop[k] else (0, 0, 0)
            sp = [d["nom"][i] + off[i] for i in range(3)]
            d["kin"].step(sp, d["v"], dt)
        ks = list(ds)
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                dmin = min(dmin, math.dist(ds[ks[a]]["kin"].p, ds[ks[b]]["kin"].p))
        t += dt
    return dmin, T.trips


def test_head_on_two_skymind_drones():
    base = {"A": ((0, -300, 40), (0, 12, 0)), "B": ((0, 300, 40), (0, -12, 0))}
    off, _ = _encounter(base, {"A": True, "B": True}, layer=False)
    on, trips = _encounter(base, {"A": True, "B": True})
    assert off < 1.0 and on > 10.0 and trips >= 1, (off, on)


def test_crossing_at_right_angles():
    base = {"A": ((-300, 0, 55), (12, 0, 0)), "B": ((0, -300, 55), (0, 12, 0))}
    on, _ = _encounter(base, {"A": True, "B": True})
    assert on > 10.0, on


def test_unregistered_drone_does_not_cooperate():
    base = {"A": ((0, -300, 40), (0, 12, 0)), "R": ((-250, 250, 40), (-7.07 * 1.0, -7.07, 0))}
    # R heads to the same point as A: A must take the whole manoeuvre
    base["R"] = ((300 * 0.7071, 300 * 0.7071 - 0, 40), (-10 * 0.7071, -10 * 0.7071, 0))
    base["A"] = ((0, -300 * 12 / 10, 40), (0, 12, 0))
    off, _ = _encounter(base, {"A": True, "R": False}, layer=False)
    on, trips = _encounter(base, {"A": True, "R": False})
    assert off < 3.0 and on > 8.0 and trips >= 1, (off, on)


def test_different_layers_do_not_interact():
    base = {"A": ((0, -300, 40), (0, 12, 0)), "B": ((0, 300, 55), (0, -12, 0))}
    T = tac.Tactical()
    _, trips = _encounter(base, {"A": True, "B": True})
    assert trips == 0


def test_fleet_and_server_frames_are_identical():
    from skymind_utm import geo as sg
    from skymind_fleet import geo as fg
    for lat, lon in [(25.7885, 55.9944), (25.75, 55.93), (25.81, 56.02)]:
        assert sg.to_ne(lat, lon) == pytest.approx(fg.to_ne(lat, lon), abs=1e-9)

