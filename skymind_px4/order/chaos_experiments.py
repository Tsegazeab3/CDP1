#!/usr/bin/env python3
"""Challenge-Map chaos experiments on the SkyMind Order city fleet (16 drones, group physics, ORCA + SkyMind priority).
Simulated clock (faster than real time); same seeded order stream per seed across conditions; the event fires at T_EV.
Separation and near misses use TRUE positions. Output: JSON + CSV + Markdown table.
    env -u PYTHONPATH nice -n 19 ~/cdp1_group/.venv/bin/python order/chaos_experiments.py OUTDIR [seeds]"""
import csv, json, math, os, random, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skymind_order as so

T_SIM, T_EV, T_UP, DT = 300.0, 120.0, 180.0, 0.05
MED_P = 0.15
CONDS = {
    "baseline":            dict(),
    "spoof_jump_nocheck":  dict(spoof="jump", detect=False),
    "spoof_jump_check":    dict(spoof="jump", detect=True),
    "spoof_drift_nocheck": dict(spoof="drift", detect=False),
    "spoof_drift_check":   dict(spoof="drift", detect=True),
    "land_all":            dict(land_all=True),
    "central_down_none":   dict(central="none"),
    "central_down_hold":   dict(central="hold"),
    "central_down_v2v":    dict(central="v2v"),
}


def run(cond, seed, outdir):
    cfg = CONDS[cond]
    clock = [1_000_000.0]
    so.now = lambda: clock[0]
    so.STATE_DIR = os.path.join(outdir, "state", f"{cond}_s{seed}")
    store = so.Store(); store.max_events = 10**6
    city = so.City(store, n=16, seed=seed, autostart=False, detect=cfg.get("detect", True))
    orders = so.Orders(store, city, None, autostart=False)
    rng = random.Random(1000 + seed)
    hubs = list(so.CITY_HUBS)
    next_order, t, fired, upped = 0.0, 0.0, False, False
    target, t_det, track = None, None, []
    sep_after, nm_before, sep_win = 1e9, 0, 1e9
    land_done_t = None
    while t < T_SIM:
        if t >= next_order and t < T_SIM - 40:
            a, b = rng.sample(hubs, 2)
            orders.create("exp", a, b, "medical" if rng.random() < MED_P else "normal", "city")
            next_order = t + rng.expovariate(1 / 3.0)
        if int(t / DT) % 10 == 0:
            orders.dispatch_once()
        if not fired and t >= T_EV:
            fired, nm_before = True, city.near_miss_events
            if cfg.get("spoof"):
                fly = [d for d in city.drones if d["state"] in ("to_pickup", "to_dropoff") and d["z"] < -2]
                def nn(d):
                    o = [math.hypot(d["x"] - e["x"], d["y"] - e["y"]) for e in city.drones if e is not d and e["z"] < -1]
                    return min(o) if o else 1e9
                target = min(fly, key=nn)
                city.spoof(target["id"], cfg["spoof"], 15.0, 0.6)
            if cfg.get("land_all"):
                city.land_all()
            if cfg.get("central"):
                city.central_down(cfg["central"])
        if fired and not upped and t >= T_UP:
            if cfg.get("central"):
                city.central_up()
            if cfg.get("land_all"):
                city.reopen()
            upped = True
        city.step(DT)
        t += DT; clock[0] += DT
        if fired:
            air = [d for d in city.drones if d["z"] < -1.0]
            for i in range(len(air)):
                for j in range(i + 1, len(air)):
                    dd = math.dist((air[i]["x"], air[i]["y"], air[i]["z"]), (air[j]["x"], air[j]["y"], air[j]["z"]))
                    sep_after = min(sep_after, dd)
                    if t <= T_UP:
                        sep_win = min(sep_win, dd)
            if target is not None:
                if t_det is None and target["uncertain"]:
                    t_det = t - T_EV
                if target["z"] < -1.0:
                    track.append(math.hypot(target["x"] - target["est"][0], target["y"] - target["est"][1]))
            if cfg.get("land_all") and land_done_t is None and not air:
                land_done_t = t - T_EV
    ev = store.events
    nm_after = [e["text"] for e in ev if e["kind"] == "near_miss" and e["t"] >= 1_000_000.0 + T_EV]
    nm_target = sum(1 for x in nm_after if target and target["id"] in x)
    nm_win = sum(1 for e in ev if e["kind"] == "near_miss" and 1_000_000.0 + T_EV <= e["t"] <= 1_000_000.0 + T_UP)
    delivered = sum(o["status"] == "delivered" for o in store.orders)
    off_pad = [o.get("landing_error_m", 0) for o in store.orders if o["status"] == "delivered" and o.get("landing_error_m", 0) > 2]
    return dict(condition=cond, seed=seed, orders=len(store.orders), delivered=delivered,
                aborted=sum(o["status"] == "aborted" for o in store.orders),
                min_sep_whole_m=round(city.min_sep, 2), min_sep_event_window_m=round(sep_win, 2) if sep_win < 1e8 else None,
                near_miss_event_window=nm_win, min_sep_after_event_m=round(sep_after, 2) if sep_after < 1e8 else None,
                near_miss_events=city.near_miss_events, near_miss_after_event=city.near_miss_events - nm_before,
                near_miss_with_target=nm_target if target else None,
                spoof_target=target["id"] if target else None, detected=t_det is not None if target else None,
                detect_delay_s=round(t_det, 2) if t_det is not None else None,
                max_nav_error_m=round(max(track), 1) if track else None,
                delivered_off_pad=len(off_pad), worst_off_pad_m=round(max(off_pad), 1) if off_pad else 0.0,
                land_all_time_s=round(land_done_t, 1) if land_done_t is not None else None,
                chaos_events=[e["text"] for e in ev if e["kind"] in ("chaos", "detect", "near_miss")][:12])


def main():
    out = sys.argv[1]; seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    os.makedirs(out, exist_ok=True)
    rows = []
    for cond in CONDS:
        for s in range(seeds):
            t0 = time.time(); r = run(cond, s, out); rows.append(r)
            print(f"{cond:22s} seed {s}: min_sep_after {r['min_sep_after_event_m']}  near_miss_after {r['near_miss_after_event']}  "
                  f"detected {r['detected']} ({r['detect_delay_s']} s)  nav_err {r['max_nav_error_m']}  off_pad {r['delivered_off_pad']}  "
                  f"land_all {r['land_all_time_s']}  [{time.time() - t0:.0f} s]", flush=True)
    json.dump(rows, open(f"{out}/chaos_results.json", "w"), indent=1)
    keys = [k for k in rows[0] if k != "chaos_events"]
    with open(f"{out}/chaos_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    md = ["| Condition | Runs | Min separation during event window 120-180 s (worst / median) | Near misses in window | Min separation after event, incl. recovery (worst / median) | Near misses after event (total) | …involving spoofed drone | Detected | Detection delay (median) | Max navigation error | Delivered off-pad | Land-all time (median) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond in CONDS:
        rs = [r for r in rows if r["condition"] == cond]
        seps = [r["min_sep_after_event_m"] for r in rs if r["min_sep_after_event_m"] is not None]
        det = [r for r in rs if r["detected"] is not None]
        dd = [r["detect_delay_s"] for r in rs if r["detect_delay_s"] is not None]
        ne = [r["max_nav_error_m"] for r in rs if r["max_nav_error_m"] is not None]
        la = [r["land_all_time_s"] for r in rs if r["land_all_time_s"] is not None]
        sw = [r["min_sep_event_window_m"] for r in rs if r["min_sep_event_window_m"] is not None]
        md.append(f"| {cond} | {len(rs)} | " + (f"{min(sw):.2f} / {statistics.median(sw):.2f} m" if sw else "no drones airborne") + f" | {sum(r['near_miss_event_window'] for r in rs)} | {min(seps):.2f} / {statistics.median(seps):.2f} m | {sum(r['near_miss_after_event'] for r in rs)} | "
                  + (f"{sum(r['near_miss_with_target'] for r in rs)}" if rs[0]['near_miss_with_target'] is not None else "–") + " | "
                  + (f"{sum(r['detected'] for r in det)}/{len(det)}" if det else "–") + " | "
                  + (f"{statistics.median(dd):.1f} s" if dd else "–") + " | " + (f"{max(ne):.1f} m" if ne else "–") + " | "
                  + f"{sum(r['delivered_off_pad'] for r in rs)} | " + (f"{statistics.median(la):.1f} s" if la else "–") + " |")
    open(f"{out}/chaos_results.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
