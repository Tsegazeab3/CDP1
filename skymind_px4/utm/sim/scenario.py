"""SkyMind UTM demo scenario: real users (customer, operator, authority) use the website API while the PX4 drones fly.

Steps (run all in order, or one with --step):
  order     customer at AURAK orders books from Al Manar Mall          -> SM-PX4-01 (strategic approval, delivery)
  rogue     operator books SM-PX4-02 HCT -> AURAK in 2 min; an unregistered drone crosses its route (tactical, non-coop)
  late      two crossing SkyMind flights on the same layer, one leaves the pad late (conformance + tactical, coop)
  zone      authority closes airspace (police operation) ahead of SM-PX4-01 -> signed re-route in flight
  hold      authority holds SM-PX4-04 for 20 s, then resumes it
  close     authority closes the whole airspace: everything still flying lands at the nearest safe place; re-open

The DEMO hooks (late take-off, rogue drone) go to the fleet service through its --demo-ctl file; the UTM never sees them.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from client import Client                     # noqa: E402
from skymind_utm.geo import to_ll, to_ne      # noqa: E402
from skymind_utm import simclock              # noqa: E402

AURAK = "American University of Ras Al Khaimah"
HCT = "HCT Ras Al Khaimah (Higher Colleges of Technology)"
CTL = None
LOG = []


def say(msg):
    line = f"{time.strftime('%H:%M:%S')} [scenario] {msg}"
    print(line, flush=True); LOG.append((simclock.now(), msg))


def ctl(**kw):
    c = json.load(open(CTL)) if Path(CTL).exists() else {}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)
        else:
            c[k] = v
    json.dump(c, open(CTL, "w"))


def traj(f):
    return np.array(f["plan"]["traj"])


def _dense(T, step=5.0):
    """Cruise part of a trajectory resampled every `step` metres: rows (t, n, e)."""
    out = []
    for a, b in zip(T, T[1:]):
        if a[3] < 30 or b[3] < 30:
            continue
        L = math.hypot(b[1] - a[1], b[2] - a[2]); k = max(1, int(L / step))
        for i in range(k):
            f = i / k
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f))
    return np.array(out)


def crossing(fa, fb):
    """Closest point of two planned cruise paths in space: (distance, time A is there, time B is there, point)."""
    a, b = _dense(traj(fa)), _dense(traj(fb))
    D = np.hypot(a[:, None, 1] - b[None, :, 1], a[:, None, 2] - b[None, :, 2])
    i, j = np.unravel_index(int(np.argmin(D)), D.shape)
    crossing.points = ((float(a[i, 1]), float(a[i, 2])), (float(b[j, 1]), float(b[j, 2])))
    return float(D[i, j]), float(a[i, 0]), float(b[j, 0]), (float(a[i, 1]), float(a[i, 2]))


def wait_state(c, fid, states, timeout=900):
    t0 = simclock.now()
    while simclock.now() - t0 < timeout:
        f = c.call("GET", f"/api/flights/{fid}")
        if f["state"] in states:
            return f
        simclock.sleep(2)
    raise SystemExit(f"{fid} did not reach {states}")


def step_order(S):
    cu = S["customer"]
    o = cu.call("POST", "/api/orders", {"pickup": "Al Manar Mall", "dropoff": AURAK, "item": "Textbooks for AURAK library",
                                         "mass_kg": 1.2})
    say(f"customer order #{o['id']} Al Manar Mall -> AURAK: {o['state']} ({o['note']})")
    S["order"] = o
    if o.get("flight_id"):
        S["f_order"] = S["operator"].call("GET", f"/api/flights/{o['flight_id']}")


def step_rogue(S, depart_in=200):
    ctl(rogue={"target": "SM-PX4-02"})
    f = S["operator"].fly("SM-PX4-02", [AURAK], depart_at=simclock.now() + depart_in)
    say(f"operator: SM-PX4-02 HCT -> AURAK {f['state']} at {f['alt_m']} m, departs in {depart_in} s (an unregistered drone "
        f"will cross its route)")
    S["f_rogue"] = f


LATE_PAIR = (("SM-PX4-04", AURAK), ("SM-PX4-03", HCT))


def step_late(S, lead=60, pair=None):
    op = S["operator"]; (sa, da), (sb, db) = pair or LATE_PAIR
    a = op.fly(sa, [da], depart_at=simclock.now() + lead, alt_m=40)
    b = op.fly(sb, [db], depart_at=simclock.now() + lead, alt_m=40)
    say(f"operator: {sa} -> {da} {a['state']} ({a['alt_m']} m); {sb} -> {db} {b['state']} "
        f"({b['alt_m']} m, moved {b['plan'].get('delay_s', 0):.0f} s by the strategic layer)")
    d, ta, tb, X = crossing(a, b)
    if d > 20:
        say(f"WARNING: these routes do not cross (closest {d:.0f} m apart)")
    first, gap = (sa, tb - ta) if ta < tb else (sb, ta - tb)
    pa, pb = crossing.points
    if first == sb:        # B is planned first at X: B leaves late, timed by A's real progress to A's point
        partner, Xp, Xs, t_x = sa, pa, pb, tb - b["depart_at"]
    else:
        partner, Xp, Xs, t_x = sb, pb, pa, ta - a["depart_at"]
    say(f"the two approved routes cross ({d:.0f} m) at N{X[0]:.0f} E{X[1]:.0f}; planned {abs(tb - ta):.0f} s apart there "
        f"(strategic separation). DEMO: {first} will leave its pad about {gap:.0f} s late, timed to meet {partner} there")
    ctl(late_meet={first: dict(partner=partner, X=[round(Xp[0], 2), round(Xp[1], 2)],
                               X_self=[round(Xs[0], 2), round(Xs[1], 2)], t_x=round(t_x, 2))})
    S["f_late"] = (a, b, first, gap)


def _seg_dist(p, a, b):
    ab = (b[0] - a[0], b[1] - a[1]); l2 = ab[0] ** 2 + ab[1] ** 2
    f = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2))
    return math.hypot(p[0] - a[0] - f * ab[0], p[1] - a[1] - f * ab[1])


def step_zone(S, radius=120.0, clear=200.0):
    """A police operation closes a circle on SM-PX4-01's route, ahead of the drone, where no other flight's route passes
    (so the demo shows one clean in-flight re-route)."""
    au, op = S["authority"], S["operator"]
    f = op.call("GET", f"/api/flights/{S['f_order']['id']}")
    T = traj(f); now = simclock.now()
    others = [x for x in op.call("GET", "/api/flights?limit=60") if x["id"] != f["id"] and x["state"] in
              ("accepted", "activated", "nonconforming", "contingent") and x.get("plan")]
    segs = [(tuple(a), tuple(b)) for x in others for leg in x["plan"]["legs"] for a, b in zip(leg, leg[1:])]
    best = None
    for ahead in range(45, 150, 5):
        t_at = now + ahead
        if not (T[0, 0] < t_at < T[-1, 0] - 40):
            continue
        i = int(np.searchsorted(T[:, 0], t_at)); n, e = T[i, 1], T[i, 2]
        if T[i, 3] < 30:
            continue
        dmin = min((_seg_dist((n, e), a, b) for a, b in segs), default=1e9)
        if dmin > radius + clear:
            best = (ahead, n, e, dmin); break
        if best is None or dmin > best[3]:
            best = (ahead, n, e, dmin)
    ahead, n, e, dmin = best
    lat, lon = to_ll(n, e)
    r = au.call("POST", "/api/zones", {"name": "Police operation", "reason": "police helicopter operating", "shape": "circle",
                                       "lat": lat, "lon": lon, "radius_m": radius, "kind": "temporary",
                                       "active_from": now, "active_to": now + 3600})
    say(f"authority: no-fly zone 'Police operation' ({radius:.0f} m) on SM-PX4-01's route {ahead} s ahead of it "
        f"({dmin:.0f} m from other routes); affected: {r.get('affected')}")
    S["zone"] = dict(r, lat=lat, lon=lon, radius=radius)


def step_hold(S, hold_s=20):
    au = S["authority"]; fid = S["f_late"][0]["id"]
    wait_state(au, fid, ("activated", "nonconforming"))
    simclock.sleep(25)
    au.call("POST", f"/api/flights/{fid}/command", {"action": "hold", "reason": "police request: wait"})
    say(f"authority: HOLD {fid} (SM-PX4-04)"); simclock.sleep(hold_s)
    au.call("POST", f"/api/flights/{fid}/command", {"action": "resume", "reason": "resume"})
    say(f"authority: RESUME {fid} (new signed plan from where it is)")


def step_close(S):
    au = S["authority"]
    r = au.call("POST", "/api/airspace/close", {"reason": "Emergency: all drones land"})
    say(f"authority: AIRSPACE CLOSED; affected {r['affected']}")
    simclock.sleep(40)
    au.call("POST", "/api/airspace/reopen")
    say("authority: airspace re-opened")


def step_last(S):
    f = S["operator"].fly("SM-PX4-05", ["Lulu Center"], depart_at=simclock.now() + 5)
    say(f"operator: SM-PX4-05 Saad Bin Jubair School -> Lulu Center {f['state']} at {f['alt_m']} m")
    S["f_last"] = f


def full(S, t0):
    """The demo, about 7 minutes of real time."""
    def at(sec):
        while simclock.now() < t0 + sec:
            simclock.sleep(0.2)
    at(0); step_order(S)
    at(8); step_rogue(S)
    at(16); step_late(S)
    at(75); step_zone(S)
    step_hold(S)                           # waits for SM-PX4-04 to fly, holds 20 s, resumes
    at(200); step_last(S)
    wait_state(S["operator"], S["f_order"]["id"], ("ended", "cancelled", "contingent"), 900)
    say("customer: order delivered at AURAK")
    at(max(simclock.now() - t0 + 5, 0)); step_close(S)


def main():
    global CTL
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--step", action="append")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    CTL = a.ctl
    S = {r: Client(r) for r in ("customer", "operator", "authority")}
    if not a.step or a.step == ["full"]:
        full(S, simclock.now())
    else:
        for st in a.step:
            globals()[f"step_{st}"](S)
    if a.log:
        json.dump(dict(log=LOG, flights={k: v["id"] for k, v in S.items() if k.startswith("f_") and isinstance(v, dict)}),
                  open(a.log, "w"), indent=1)


if __name__ == "__main__":
    main()
