#!/usr/bin/env python3
"""
ESP-NOW link emulator: the drone-to-drone messages a SkyMind flight WOULD exchange, logged message by message.

Input is a flight: the controller's telemetry.csv from a PX4 run (measured positions), or a strategic receipt
(planned positions, no PX4 needed). Each drone broadcasts the 40-byte state message of the final report (Section 6.2):

    id u32 | lat i32 1e-7 deg | lon i32 1e-7 deg | alt i32 mm | vN vE vD i16 cm/s | GNSS time-of-week u32 ms |
    seq u16 | flags u8 | reciprocity u8 | sigma u8 (0.1 m) | key no. u8 | HMAC-SHA256 tag 8 B (truncated)

at 20 Hz while another drone is within the alert range and as a 1 Hz beacon otherwise. One 2.4 GHz channel is shared
by all drones (802.11 broadcast: carrier sense + random back-off, no ACK, no retry); a frame is lost when two drones
start in the same slot (collision) or with a distance-dependent probability (range). Every transmission and every
reception (or loss, with its reason) is logged.

    python3 sim/espnow_emulator.py --telemetry ~/skymind_logs/<run>/telemetry.csv        # a PX4 run
    python3 sim/espnow_emulator.py --receipt ~/skymind_plans/receipt_rak_ops.json         # a plan, no PX4
    python3 sim/espnow_emulator.py --sweep 2,5,10,20,50,100                               # Test 1: drones -> delay

Outputs (in --out, default: next to the input):
    espnow_tx.csv          one row per transmitted frame (with the 40-byte payload in hex)
    espnow_rx.csv          one row per (frame, receiver within --log-range-m): delivered or lost, latency
    espnow_timeseries.csv  per second: frames, channel use, delivery, latency p95, drones in 20 Hz mode
    espnow_summary.json    totals, latency percentiles, delivery by distance, data age at receivers, model constants
    espnow_sweep.csv       (--sweep) per number of drones: delivery, latency p50/p95/p99, channel use

THIS IS A MODEL, NOT A MEASUREMENT. The constants (MODEL below) are stated in the summary; replace them with values
measured on ESP32-S3 nodes when available. Standard library + numpy only.
"""
import argparse
import bisect
import csv
import datetime as dt
import hashlib
import heapq
import hmac
import json
import math
import os
import random
import struct
import sys

import numpy as np

MODEL = dict(
    phy_rate_mbps=1.0,          # ESP-NOW default PHY rate (802.11b 1 Mbps, long preamble)
    preamble_us=192.0,          # 802.11b long PLCP preamble + header
    overhead_bytes=43,          # MAC header + vendor action frame + FCS around the payload (Decision Brief 3: 39 B -> 848 us)
    difs_us=50.0, slot_us=20.0, cw=31,   # 802.11b DCF; broadcast frames always back off, never retried
    tx_stack_ms=(0.6, 1.0),     # esp_now_send() to radio, uniform (ASSUMPTION; small-network reports ~0.8 ms)
    rx_stack_ms=(0.1, 0.3),     # radio to receive callback, uniform (ASSUMPTION)
    timer_jitter_ms=0.5,        # +- jitter of each drone's send timer
    range_d50_m=80.0, range_w_m=8.5,     # delivery 1/(1+exp((d-d50)/w)): 95 % at 55 m (Decision Brief 3 reliable range)
    alert_range_m=60.0,         # 20 Hz while any other drone is closer than this (true distance), else 1 Hz beacon
    rate_hi_hz=20.0, rate_lo_hz=1.0,
    sigma_m=3.3,                # horizontal sigma written into the message (standard GNSS design value, report 7.2)
    payload_bytes=40,
    tx_queue=4,                 # frames a drone can hold waiting for the channel; a new frame is dropped when full
                                # (esp_now_send() fails with no memory) - ASSUMPTION
)
HUB_LATLON = (25.7800 + 588.0 / 6347500.0 * 180 / math.pi,            # drone 1's pad on the RAK map (Gazebo 0,0 =
              55.9946 - 284.0 / (6382160.0 * math.cos(math.radians(25.78))) * 180 / math.pi)   # 25.7800 N 55.9946 E)


# ----------------------------------------------------------------------------------------------- flight input
def load_telemetry(path):
    """-> times (s), drones {id: dict(t, n, e, d, vn, ve, vd, avoid, airborne)}, utc0"""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ids = sorted({int(k[3:].split("_")[0]) for k in rows[0] if k.startswith("uav") and k.endswith("_n")})
    out, utc0 = {}, None
    for r in rows:
        if utc0 is None and r.get("wall_utc"):
            utc0 = dt.datetime.fromisoformat(r["wall_utc"]) - dt.timedelta(seconds=float(r["t_s"]))
    for i in ids:
        t, cols = [], {k: [] for k in ("n", "e", "d", "vn", "ve", "vd")}
        avoid, air = [], []
        for r in rows:
            try:
                vals = {k: float(r[f"uav{i}_{k}"]) for k in cols}
            except (ValueError, KeyError):
                continue
            t.append(float(r["t_s"]))
            for k in cols:
                cols[k].append(vals[k])
            avoid.append(r.get(f"uav{i}_coord", "") in ("AVOIDING", "RETURNING"))
            air.append(r.get(f"uav{i}_landed", "1") in ("0", "False"))
        if len(t) > 1:
            out[i] = dict(t=np.array(t), **{k: np.array(v) for k, v in cols.items()},
                          avoid=np.array(avoid), airborne=np.array(air))
    return out, utc0


def load_receipt(path):
    p = json.load(open(path))
    out = {}
    for k, v in p["drones"].items():
        a = np.array(v["trajectory"])
        out[int(k)] = dict(t=a[:, 0], n=a[:, 1], e=a[:, 2], d=a[:, 3], vn=a[:, 4], ve=a[:, 5], vd=a[:, 6],
                           avoid=np.array(v["avoiding"], bool) if len(v.get("avoiding", [])) == len(a) else np.zeros(len(a), bool),
                           airborne=np.ones(len(a), bool),
                           emergency=v.get("priority") == "EMERGENCY")
    return out, None


def state(dr, t):
    i = min(max(bisect.bisect_right(dr["t"], t) - 1, 0), len(dr["t"]) - 1)
    f = lambda k: float(np.interp(t, dr["t"], dr[k]))
    return f("n"), f("e"), f("d"), f("vn"), f("ve"), f("vd"), bool(dr["avoid"][i]), bool(dr["airborne"][i])


# ----------------------------------------------------------------------------------------------- the message
def gps_tow_ms(utc):
    gps = utc + dt.timedelta(seconds=18)                                    # GPS - UTC leap seconds
    sunday = (gps - dt.timedelta(days=(gps.weekday() + 1) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int((gps - sunday).total_seconds() * 1000) % (7 * 86400 * 1000)


def ne_to_latlon(n, e):
    lat0, lon0 = HUB_LATLON
    s = math.sin(math.radians(lat0)); w = 1 - 6.69437999014e-3 * s * s
    m_rad = 6378137.0 * (1 - 6.69437999014e-3) / w ** 1.5
    n_rad = 6378137.0 / math.sqrt(w)
    return lat0 + math.degrees(n / m_rad), lon0 + math.degrees(e / (n_rad * math.cos(math.radians(lat0))))


def pack(key, drone, st, tow, seq, emergency):
    n, e, d, vn, ve, vd, avoid, air = st
    lat, lon = ne_to_latlon(n, e)
    c16 = lambda v: max(-32768, min(32767, int(round(v * 100))))
    flags = (1 if emergency else 0) | (2 if avoid else 0) | (4 if air else 0)
    body = struct.pack("<IiiihhhIHBBBB", drone, int(round(lat * 1e7)), int(round(lon * 1e7)), int(round(-d * 1000)),
                       c16(vn), c16(ve), c16(vd), tow, seq & 0xFFFF, flags, 0 if emergency else 128,
                       min(255, int(round(MODEL["sigma_m"] * 10))), 1)
    return body + hmac.new(key, body, hashlib.sha256).digest()[:8]


# ----------------------------------------------------------------------------------------------- the channel
BINS = [(0, 20), (20, 40), (40, 55), (55, 80), (80, 120), (120, 1e9)]


def airtime_us(payload):
    return MODEL["preamble_us"] + 8.0 * (payload + MODEL["overhead_bytes"]) / MODEL["phy_rate_mbps"]


def p_deliver(d):
    return 1.0 / (1.0 + math.exp((d - MODEL["range_d50_m"]) / MODEL["range_w_m"]))


def run(drones, utc0, out, seed, log_range, emergency_ids, t_end=None, quiet=False, write=True):
    rng = random.Random(seed)
    key = bytes(rng.getrandbits(8) for _ in range(16))                      # TEST key, written to the summary
    ids = sorted(drones)
    t0 = max(float(d["t"][0]) for d in drones.values())
    t1 = t_end if t_end is not None else min(float(d["t"][-1]) for d in drones.values())
    utc0 = utc0 or dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.timezone.utc)
    A = airtime_us(MODEL["payload_bytes"]) / 1e6
    DIFS, SLOT = MODEL["difs_us"] / 1e6, MODEL["slot_us"] / 1e6
    pos_cache = {}

    def st(i, t):
        k = (i, round(t, 2))
        if k not in pos_cache:
            pos_cache[k] = state(drones[i], t)
        return pos_cache[k]

    def nearest(i, t):
        a = st(i, t)
        return min((math.dist(a[:3], st(j, t)[:3]) for j in ids if j != i), default=1e9)

    # frame generation: per drone, timer at 20 Hz or 1 Hz depending on the alert range
    gen = []                                                                # heap of (t_ready, drone, t_gen)
    for i in ids:
        tg = t0 + rng.uniform(0, 1.0 / MODEL["rate_hi_hz"])
        heapq.heappush(gen, (tg + rng.uniform(*MODEL["tx_stack_ms"]) / 1e3, i, tg))
    seq = {i: 0 for i in ids}
    contenders = {}                                                         # drone -> [t_gen, t_ready, slots, count_from]
    queue = {i: [] for i in ids}                                            # frames waiting behind the one contending
    medium_free = t0
    tx_rows, rx_rows = [], []
    cnt = dict(rx=0, ok=0, qdrop=0, gen=0)
    dbin = {}
    near_rx = [0, 0]
    lat_all, last_rx = [], {}
    age_samples = []
    per_sec = {}

    def schedule_next(i, t_gen):
        rate = MODEL["rate_hi_hz"] if nearest(i, t_gen) < MODEL["alert_range_m"] else MODEL["rate_lo_hz"]
        tn = t_gen + 1.0 / rate + rng.uniform(-1, 1) * MODEL["timer_jitter_ms"] / 1e3
        if tn < t1:
            heapq.heappush(gen, (tn + rng.uniform(*MODEL["tx_stack_ms"]) / 1e3, i, tn))
        return rate

    rates = {}
    next_age = t0
    while True:
        # earliest finishing contender
        fin = None
        for i, c in contenders.items():
            f = max(c[3], medium_free + DIFS) + c[2] * SLOT
            if fin is None or f < fin[0] - 1e-12:
                fin = (f, [i])
            elif abs(f - fin[0]) <= 1e-12:
                fin[1].append(i)
        if gen and (fin is None or gen[0][0] < fin[0]):
            t_ready, i, t_gen = heapq.heappop(gen)
            rates[i] = schedule_next(i, t_gen)
            item = [t_gen, t_ready, rng.randint(0, MODEL["cw"]), t_ready]
            cnt["gen"] += 1
            if i in contenders and len(queue[i]) + 1 >= MODEL["tx_queue"]:
                cnt["qdrop"] += 1                                           # send queue full: frame dropped
            elif i in contenders:
                queue[i].append(item)
            else:
                contenders[i] = item
            continue
        if fin is None:
            break
        ts = fin[0]
        if ts > t1:
            break
        winners = fin[1]
        collided = len(winners) > 1
        te = ts + A
        for j, c in contenders.items():                                     # others freeze their back-off
            if j in winners:
                continue
            start = max(c[3], medium_free + DIFS)
            if ts > start:
                c[2] = max(0, c[2] - int((ts - start) / SLOT + 1e-9))
            c[3] = te
        medium_free = te
        sec = int(ts - t0)
        ps = per_sec.setdefault(sec, dict(frames=0, busy=0.0, sent=0, ok=0, lat=[], hi=0))
        for w in winners:
            t_gen, t_ready = contenders[w][0], contenders[w][1]
            s = st(w, t_gen)
            seq[w] += 1
            tow = gps_tow_ms(utc0 + dt.timedelta(seconds=t_gen))
            payload = pack(key, w, s, tow, seq[w], w in emergency_ids)
            tx_rows.append([f"{t_gen:.6f}", w, seq[w], int(rates.get(w, 1)), f"{ts:.6f}", f"{(ts - t_ready) * 1e3:.3f}",
                            f"{A * 1e6:.0f}", int(collided), payload.hex()])
            ps["frames"] += 1
            for r in ids:
                if r == w:
                    continue
                d = math.dist(st(w, ts)[:3], st(r, ts)[:3])
                if d > log_range:
                    continue
                ok = (not collided) and rng.random() < p_deliver(d)
                reason = "ok" if ok else ("collision" if collided else "range")
                lat = (te - t_gen) + rng.uniform(*MODEL["rx_stack_ms"]) / 1e3
                if write:
                    rx_rows.append([f"{te:.6f}", w, r, seq[w], f"{d:.1f}", f"{lat * 1e3:.3f}" if ok else "", int(ok), reason])
                cnt["rx"] += 1; cnt["ok"] += ok
                b = next(f"{lo:g}-{hi:g} m" if hi < 1e9 else f">{lo:g} m" for lo, hi in BINS if lo <= d < hi)
                bb = dbin.setdefault(b, [0, 0]); bb[0] += 1; bb[1] += ok
                if d < 55:
                    near_rx[0] += 1; near_rx[1] += ok
                ps["sent"] += 1
                if ok:
                    ps["ok"] += 1
                    ps["lat"].append(lat * 1e3)
                    lat_all.append((lat * 1e3, d))
                    last_rx[(r, w)] = t_gen
            if rates.get(w) == MODEL["rate_hi_hz"]:
                ps["hi"] += 1
            nxt = queue[w].pop(0) if queue[w] else None
            if nxt:
                nxt[3] = te
                contenders[w] = nxt
            else:
                del contenders[w]
        ps["busy"] += A
        while next_age <= ts:                                               # data age at receivers, 10 Hz samples
            for r in ids:
                for w in ids:
                    if r != w and (r, w) in last_rx:
                        dd = math.dist(st(w, next_age)[:3], st(r, next_age)[:3])
                        if dd < MODEL["alert_range_m"]:
                            age_samples.append((next_age, r, w, (next_age - last_rx[(r, w)]) * 1e3, dd))
            next_age += 0.1

    # ---------------------------------------------------------------- summary
    lats = np.array([l for l, _ in lat_all]) if lat_all else np.array([0.0])
    n_rx, n_ok = cnt["rx"], cnt["ok"]
    n_col = sum(1 for r in tx_rows if r[7])
    by_d = {k: dict(receptions=v[0], delivery=round(v[1] / v[0], 4)) for k, v in dbin.items()}
    ages = np.array([a[3] for a in age_samples]) if age_samples else np.array([0.0])
    pair_age = {}
    for a in age_samples:
        pair_age.setdefault(f"{a[2]}->{a[1]}", []).append(a[3])
    worst_pairs = sorted(((k, float(np.percentile(v, 95)), len(v)) for k, v in pair_age.items()), key=lambda x: -x[1])[:5]
    pct = lambda a, q: round(float(np.percentile(a, q)), 3)
    summary = dict(
        note="MODEL output (sim/espnow_emulator.py), not a hardware measurement",
        drones=ids, emergency=sorted(emergency_ids), duration_s=round(t1 - t0, 1), seed=seed,
        frames_sent=len(tx_rows), frames_collided=n_col,
        collision_rate=round(n_col / max(1, len(tx_rows)), 5),
        channel_use_mean=round(sum(p["busy"] for p in per_sec.values()) / max(1e-9, t1 - t0), 5),
        receptions_logged=n_rx, delivered=n_ok, delivery_ratio=round(n_ok / max(1, n_rx), 5),
        delivery_ratio_within_55m=round(near_rx[1] / max(1, near_rx[0]), 5),
        frames_generated=cnt["gen"], frames_dropped_queue_full=cnt["qdrop"],
        queue_drop_rate=round(cnt["qdrop"] / max(1, cnt["gen"]), 5),
        delivery_by_distance=by_d,
        latency_ms=dict(p50=pct(lats, 50), p95=pct(lats, 95), p99=pct(lats, 99), max=round(float(lats.max()), 3),
                        share_over_10ms=round(float((lats > 10).mean()), 5)),
        data_age_ms_within_alert_range=dict(p50=pct(ages, 50), p95=pct(ages, 95), max=round(float(ages.max()), 1),
                                            worst_pairs_p95=[dict(pair=k, p95_ms=round(v, 1), samples=n)
                                                             for k, v, n in worst_pairs]),
        message_bytes=MODEL["payload_bytes"], airtime_us=round(A * 1e6, 1),
        test_hmac_key_hex=key.hex(), model=MODEL,
    )
    if write:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "espnow_tx.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_gen_s", "src", "seq", "rate_hz", "t_tx_start_s", "access_delay_ms", "airtime_us", "collided",
                        "payload_hex"])
            w.writerows(tx_rows)
        with open(os.path.join(out, "espnow_rx.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_rx_s", "src", "dst", "seq", "dist_m", "latency_ms", "delivered", "reason"])
            w.writerows(rx_rows)
        with open(os.path.join(out, "espnow_timeseries.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "frames", "channel_use", "receptions", "delivery", "latency_p95_ms", "frames_20hz"])
            for s in sorted(per_sec):
                p = per_sec[s]
                w.writerow([s, p["frames"], round(p["busy"], 4), p["sent"],
                            round(p["ok"] / p["sent"], 4) if p["sent"] else "",
                            round(float(np.percentile(p["lat"], 95)), 3) if p["lat"] else "", p["hi"]])
        json.dump(summary, open(os.path.join(out, "espnow_summary.json"), "w"), indent=2)
    if not quiet:
        print(f"{len(tx_rows)} frames, {n_rx} receptions logged, delivery {summary['delivery_ratio']:.4f}, "
              f"latency p50/p95/max {summary['latency_ms']['p50']}/{summary['latency_ms']['p95']}/"
              f"{summary['latency_ms']['max']} ms, collisions {n_col}, channel use {summary['channel_use_mean']:.3%}")
        print(f"data age within {MODEL['alert_range_m']:.0f} m: p50 {summary['data_age_ms_within_alert_range']['p50']} ms, "
              f"p95 {summary['data_age_ms_within_alert_range']['p95']} ms")
        if write:
            print(f"logs in {out}")
    return summary


def sweep(counts, seconds, seeds, out):
    """Test 1 on the model: N drones hovering in a 40 m cluster (all in the alert range -> all at 20 Hz)."""
    rows = []
    for n in counts:
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s)
            drones = {}
            for i in range(1, n + 1):
                r, a = 20 * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
                p = (r * math.cos(a), r * math.sin(a), -20.0)
                drones[i] = dict(t=np.array([0.0, seconds]), n=np.full(2, p[0]), e=np.full(2, p[1]), d=np.full(2, p[2]),
                                 vn=np.zeros(2), ve=np.zeros(2), vd=np.zeros(2), avoid=np.zeros(2, bool),
                                 airborne=np.ones(2, bool))
            sm = run(drones, None, out, 7 + s, 1e9, set(), quiet=True, write=False)
            rows.append([n, s, sm["frames_sent"], sm["channel_use_mean"], sm["collision_rate"], sm["queue_drop_rate"],
                         sm["delivery_ratio"],
                         sm["latency_ms"]["p50"], sm["latency_ms"]["p95"], sm["latency_ms"]["p99"], sm["latency_ms"]["max"],
                         sm["latency_ms"]["share_over_10ms"]])
            print(f"N={n:4d} seed {s}: channel use {sm['channel_use_mean']:.1%}, collisions {sm['collision_rate']:.2%}, "
                  f"queue drops {sm['queue_drop_rate']:.1%}, "
                  f"delivery {sm['delivery_ratio']:.3f}, latency p50/p95/p99 {sm['latency_ms']['p50']}/"
                  f"{sm['latency_ms']['p95']}/{sm['latency_ms']['p99']} ms")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "espnow_sweep.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drones", "seed", "frames", "channel_use", "collision_rate", "queue_drop_rate", "delivery", "latency_p50_ms",
                    "latency_p95_ms", "latency_p99_ms", "latency_max_ms", "share_over_10ms"])
        w.writerows(rows)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--telemetry", help="controller telemetry.csv of a PX4 run")
    g.add_argument("--receipt", help="strategic receipt JSON (planned positions)")
    g.add_argument("--sweep", help="comma-separated drone counts, e.g. 2,5,10,20,50,100")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--emergency", type=int, action="append", default=[], help="drone id with the emergency flag")
    ap.add_argument("--log-range-m", type=float, default=200.0, help="log receptions only for receivers this close")
    ap.add_argument("--rate-hi", type=float, default=MODEL["rate_hi_hz"])
    ap.add_argument("--alert-m", type=float, default=MODEL["alert_range_m"])
    ap.add_argument("--sigma", type=float, default=MODEL["sigma_m"])
    ap.add_argument("--seconds", type=float, default=20.0, help="--sweep: simulated seconds per drone count")
    ap.add_argument("--seeds", type=int, default=3, help="--sweep: seeds per drone count")
    a = ap.parse_args()
    MODEL.update(rate_hi_hz=a.rate_hi, alert_range_m=a.alert_m, sigma_m=a.sigma)
    if a.sweep:
        sweep([int(x) for x in a.sweep.split(",")], a.seconds, a.seeds,
              a.out or os.path.expanduser("~/skymind_logs/espnow_sweep"))
        return
    if a.telemetry:
        drones, utc0 = load_telemetry(os.path.expanduser(a.telemetry))
        out = a.out or os.path.dirname(os.path.abspath(os.path.expanduser(a.telemetry)))
        emerg = set(a.emergency)
        meta = os.path.join(out, "run_meta.json")
        if not emerg and os.path.isfile(meta):
            e = json.load(open(meta)).get("args", {}).get("emergency")
            emerg = {int(e)} if e else set()
    else:
        drones, utc0 = load_receipt(os.path.expanduser(a.receipt))
        out = a.out or os.path.splitext(os.path.expanduser(a.receipt))[0] + "_espnow"
        emerg = set(a.emergency) or {i for i, d in drones.items() if d.get("emergency")}
    if len(drones) < 2:
        sys.exit("need at least two drones with telemetry")
    run(drones, utc0, out, a.seed, a.log_range_m, emerg)


if __name__ == "__main__":
    main()
