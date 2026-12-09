#!/usr/bin/env python3
"""Ambulance mode A/B on the SkyMind Order city fleet (group physics, ORCA + SkyMind priority, simulated clock).
Same seeded background stream (normal orders only) in every condition; at T_EV an EMERGENCY order (defibrillator from the
Hospital to a far hub) enters. Up to T_EV the conditions are identical (no medical drone -> no corridor).
  none      : medical drone treated like any other (radius factor 1)
  priority  : today's SkyMind - others keep a wider berth (MED_R)
  corridor  : priority + corridor (others pull over / wait at the edge / stay on the pad)
  dispatch  : priority + emergency dispatch (the medical order may take the nearest drone that carries no parcel yet -
              one flying out to its pickup; that normal order is re-queued)
Separation uses TRUE positions. Optional frame recording for the side-by-side video (ambulance_video.py).
    env -u PYTHONPATH nice -n 19 ~/cdp1_group/.venv/bin/python order/ambulance_experiment.py OUTDIR [seeds] [grid|rak]"""
import json, math, os, random, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skymind_order as so

DT = 0.05
CONDS = ("none", "priority", "corridor", "dispatch")


def setup(world):
    if world == "rak":
        from rak_map import RakMap
        so.MAP = RakMap(); so.CITY_HUBS = dict(so.MAP.hubs); so.CITY_SPEED, so.ALT = 10.0, 20.0
        return dict(n=16, gap=4.0, warm=150.0, pick="Hospital", drop="Casper supermarket", after=60.0, horizon=320.0)
    return dict(n=16, gap=2.0, warm=90.0, pick="Hospital", drop="Clinic", after=40.0, horizon=150.0)


def run(cond, seed, outdir, world="grid", frames=None, frame_dt=0.2):
    cfg = setup(world)
    clock = [1_000_000.0]
    so.now = lambda: clock[0]
    so.MED_R = 1.0 if cond == "none" else 1.6
    so.STATE_DIR = os.path.join(outdir, "state", f"{world}_{cond}_s{seed}")
    store = so.Store(); store.max_events = 10 ** 6
    city = so.City(store, n=cfg["n"], seed=seed, autostart=False, ambulance=(cond == "corridor"), preempt=(cond == "dispatch"))
    orders = so.Orders(store, city, None, autostart=False)
    rng = random.Random(2000 + seed)
    hubs = list(so.CITY_HUBS)
    t, nxt, k = 0.0, 0.0, 0
    em, med, t_pick, t_end, t_assign, dep = None, None, None, None, None, None
    speeds, prefs, path, trail = [], [], 0.0, []
    sep_win, med_sep, last = 1e9, 1e9, None
    yield_drones = set()
    while True:
        if t >= nxt:
            a, b = rng.sample(hubs, 2)
            orders.create("bg", a, b, "normal", "city"); nxt = t + rng.expovariate(1 / cfg["gap"])
        if em is None and t >= cfg["warm"]:
            em, _ = orders.create("EMERGENCY", cfg["pick"], cfg["drop"], "medical", "city")
            t_em = t
        if k % 10 == 0:
            orders.dispatch_once()
        if em is not None and med is None and em.get("drone"):
            t_assign = t
            med = next(d for d in city.drones if d["id"] == em["drone"])
        city.step(DT); t += DT; clock[0] += DT; k += 1
        if med is not None and em["status"] in ("flying", "landing", "assigned"):
            if t_pick is None and em["status"] == "flying":
                t_pick = t
            if med["z"] < -1.0 and med["state"] in ("to_pickup", "to_dropoff"):
                speeds.append(math.hypot(med["vx"], med["vy"]))
                if last:
                    path += math.dist(last, (med["x"], med["y"]))
                last = (med["x"], med["y"])
            air = [d for d in city.drones if d["z"] < -1.0]
            for i in range(len(air)):
                for j in range(i + 1, len(air)):
                    s = math.dist((air[i]["x"], air[i]["y"], air[i]["z"]), (air[j]["x"], air[j]["y"], air[j]["z"]))
                    sep_win = min(sep_win, s)
                    if air[i] is med or air[j] is med:
                        med_sep = min(med_sep, s)
            yield_drones |= {d["id"] for d in city.drones if d.get("yield")}
        if em is not None and em.get("receipt") and dep is None:
            dep = em["receipt"]["departure_delay_s"]
        if em is not None and em["status"] == "delivered" and t_end is None:
            t_end = t
        if frames is not None and em is not None and t >= t_em - 3 and (t_end is None or t < t_end + 1) and (k % max(1, round(frame_dt / DT)) == 0):
            frames.append(dict(t=round(t - t_em, 2), med=med["id"] if med else None, status=em["status"],
                               drones=[(d["id"], round(d["x"], 1), round(d["y"], 1), round(-d["z"], 1), d["medical"],
                                        d.get("yield"), d["avoiding"], d["state"], bool(d.get("pad_hold"))) for d in city.drones],
                               corr=[c["pts"] for c in city.corridors]))
        if em is not None and t > t_em + cfg["horizon"]:          # same fixed window in every condition
            break
    cruise = [v for v in speeds]
    slow = sum(1 for v in cruise if v < 0.7 * so.CITY_SPEED) * DT
    straight = None
    r = dict(world=world, cond=cond, seed=seed, med_drone=med["id"] if med else None,
             response_s=round(t_end - t_em, 2) if t_end else None,
             defib_flight_s=round(t_end - t_pick, 2) if t_end and t_pick else None,
             med_path_m=round(path, 1), med_slow_s=round(slow, 2),
             med_avoid_ticks=None, min_sep_window_m=round(sep_win, 2), min_sep_med_m=round(med_sep, 2),
             near_miss_events=city.near_miss_events, yield_drone_s=round(city.yield_s, 1),
             yielding_drones=len(yield_drones), yield_blocked=city.yield_blocked, preempted=city.preempted, pads_bumped=getattr(city, "bumped", 0),
             wait_s=round(t_assign - t_em, 2) if t_assign else None, pad_delay_s=dep,
             to_hospital_s=round(t_pick - t_assign, 2) if t_pick and t_assign else None,
             delivered=sum(o["status"] == "delivered" and o["priority"] == "normal" and o["created_t"] >= 1_000_000.0 + t_em - 60 and o["delivered_t"] <= 1_000_000.0 + t_em + cfg["horizon"]
                           for o in store.orders), orders=len(store.orders))
    return r


def table(rs):
    rows = ["| condition | wait for a drone s (mean) | response s (mean) | defib flight s | med drone slowed s | min sep window m (min) | min sep med m (min) | near-miss events | drones yielding | yield drone-s | normal orders delivered | re-queued |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        x = [r for r in rs if r["cond"] == c and r["response_s"]]
        if not x:
            continue
        m = lambda f: statistics.mean(r[f] for r in x)
        rows.append(f"| {c} | {m('wait_s'):.1f} | {m('response_s'):.1f} | {m('defib_flight_s'):.1f} | {m('med_slow_s'):.1f} | "
                    f"{min(r['min_sep_window_m'] for r in x):.2f} | {min(r['min_sep_med_m'] for r in x):.2f} | "
                    f"{sum(r['near_miss_events'] for r in x)} | {m('yielding_drones'):.1f} | {m('yield_drone_s'):.0f} | {sum(r['delivered'] for r in x)} | {sum(r['preempted'] for r in x)} |")
    return "\n".join(rows)


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    world = sys.argv[3] if len(sys.argv) > 3 else "grid"
    rs = []
    for s in range(n):
        for c in CONDS:
            r = run(c, s, out, world); rs.append(r); print(json.dumps(r), flush=True)
    json.dump(rs, open(f"{out}/ambulance_{world}.json", "w"), indent=1)
    open(f"{out}/ambulance_{world}.md", "w").write(table(rs) + "\n")
    print(table(rs))
