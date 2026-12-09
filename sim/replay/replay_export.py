#!/usr/bin/env python3
"""
Turn a SkyMind run (~/skymind_logs/<run>/) into replay.json for the photorealistic viewer (sim/replay/index.html):
every drone's flown track and, if the run flew a plan, its planned path, in real latitude / longitude.

    python3 sim/replay/replay_export.py ~/skymind_logs/<run>          # writes sim/replay/replay.json
    python3 sim/replay/replay_export.py ~/skymind_logs/<run> -o x.json
    python3 sim/replay/replay_export.py --receipt ~/skymind_plans/modelled_rak_ops.json   # modelled flight, no PX4

ESP-NOW logs (sim/espnow_emulator.py) found in the run directory or <receipt>_espnow are added for the data-stream view.

Real-world scenarios only (gz_world in SCENARIOS, a world made by sim/make_world.py): the world file's
<spherical_coordinates> is the real place at Gazebo (0, 0), the scenario's gz_origin is drone 1's pad in Gazebo,
and the logged positions are North/East metres from that pad. Heights are metres above the pad.
"""
import argparse
import csv
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WGS84_A, WGS84_E2 = 6378137.0, 6.69437999014e-3


def load_scenario(name):
    src = open(os.path.join(REPO, "skymind_px4", "skymind_controller.py")).read()
    s = src.index("SCENARIOS = {")
    e = src.index("SCENARIO = ", s)
    ns = {}
    exec(src[s:e], {"dict": dict}, ns)
    if name not in ns["SCENARIOS"]:
        sys.exit(f"unknown scenario {name!r}")
    return ns["SCENARIOS"][name]


def world_anchor(sdf_path):
    s = open(os.path.expanduser(sdf_path)).read()
    sc = re.search(r"<spherical_coordinates>(.*?)</spherical_coordinates>", s, re.S)
    if not sc:
        sys.exit(f"{sdf_path} has no <spherical_coordinates>: not a real-world map")
    get = lambda tag: float(re.search(rf"<{tag}>([^<]+)</{tag}>", sc.group(1)).group(1))
    heading = re.search(r"<heading_deg>([^<]+)</heading_deg>", sc.group(1))
    if heading and abs(float(heading.group(1))) > 1e-6:
        sys.exit("world has a non-zero heading_deg: not supported")
    return get("latitude_deg"), get("longitude_deg")


class Geo:
    """Gazebo x (East), y (North) in metres -> latitude, longitude (local tangent plane, fine over a few km)."""
    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        s2 = math.sin(math.radians(lat0)) ** 2
        self.m = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s2) ** 1.5      # metres per radian of latitude
        self.n = WGS84_A / math.sqrt(1 - WGS84_E2 * s2) * math.cos(math.radians(lat0))   # ... of longitude

    def __call__(self, x, y):
        return (round(self.lat0 + math.degrees(y / self.m), 8), round(self.lon0 + math.degrees(x / self.n), 8))


def espnow_streams(d, ll):
    """ESP-NOW logs (sim/espnow_emulator.py) -> compact arrays for the viewer."""
    import collections
    tx = list(csv.DictReader(open(os.path.join(d, "espnow_tx.csv"))))
    rx = collections.defaultdict(lambda: ([], [], []))          # (src, seq) -> ok dsts, lost dsts, latencies
    for r in csv.DictReader(open(os.path.join(d, "espnow_rx.csv"))):
        if float(r["dist_m"]) > 120:                                # far receivers: not drawn
            continue
        e = rx[(r["src"], r["seq"])]
        if r["delivered"] == "1":
            e[0].append(int(r["dst"])); e[2].append(round(float(r["latency_ms"]), 2))
        else:
            e[1].append([int(r["dst"]), "c" if r["reason"] == "collision" else "r"])
    frames = []
    for r in tx:
        ok, lost, lat = rx.get((r["src"], r["seq"]), ([], [], []))
        frames.append([round(float(r["t_tx_start_s"]), 4), int(r["src"]), int(r["seq"]), int(float(r["rate_hz"])),
                       ok, lat, lost, int(r["collided"]), r["payload_hex"]])
    ts = [[float(r["t_s"]), int(r["frames"]), float(r["channel_use"]), float(r["delivery"] or 1),
           float(r["latency_p95_ms"] or 0), int(r["frames_20hz"])] for r in csv.DictReader(open(os.path.join(d, "espnow_timeseries.csv")))]
    summary = json.load(open(os.path.join(d, "espnow_summary.json")))
    return dict(frames=frames, timeseries=ts, summary=summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", help="a PX4 run directory (~/skymind_logs/<run>)")
    ap.add_argument("--receipt", help="instead of a run: a receipt / modelled flight JSON (sim/tactical_replay.py --write)")
    ap.add_argument("--espnow", help="ESP-NOW log directory (default: the run dir, or <receipt>_espnow)")
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "replay.json"))
    a = ap.parse_args()
    if bool(a.run_dir) == bool(a.receipt):
        sys.exit("give a run directory or --receipt")
    rec, meta = None, None
    if a.receipt:
        rec = json.load(open(os.path.expanduser(a.receipt)))
        scenario = rec["scenario"]
        run_id = os.path.splitext(os.path.basename(a.receipt))[0]
        date = (rec.get("issued_utc") or "2026-12-09")[:10]
        esp_dir = a.espnow or os.path.splitext(os.path.expanduser(a.receipt))[0] + "_espnow"
    else:
        run = os.path.expanduser(a.run_dir)
        meta = json.load(open(os.path.join(run, "run_meta.json")))
        scenario, run_id = meta["args"]["scenario"], meta["run_id"]
        date = f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}"
        esp_dir = a.espnow or run
    sc = load_scenario(scenario)
    if not sc.get("gz_world"):
        sys.exit(f"scenario {scenario} has no real-world map (gz_world) - nothing to place on the globe")
    geo = Geo(*world_anchor(sc["gz_world"]))
    ox, oy = (float(v) for v in sc.get("gz_origin", "0,0").split(",")[:2])
    ll = lambda n, e: geo(e + ox, n + oy)                      # shared North/East from drone 1's pad -> lat, lon

    tracks, avoiding = {}, {}
    if rec:
        for k, dr in rec["drones"].items():
            tr, av = dr["trajectory"], dr.get("avoiding")
            step = max(1, round(0.2 / max(1e-6, tr[1][0] - tr[0][0])))    # 5 Hz is plenty for the viewer
            tracks[int(k)] = [[round(r[0], 2), *ll(r[1], r[2]), round(-r[3], 2)] for r in tr[::step]]
            if av:
                avoiding[k] = [round(tr[i][0], 1) for i in range(1, len(av)) if av[i] != av[i - 1]]   # toggle times
    else:
        ids = sorted(int(k) for k in sc["routes_ne"])
        tracks = {k: [] for k in ids}
        with open(os.path.join(run, "telemetry.csv")) as f:
            rows = list(csv.DictReader(f))
        dt_est = float(rows[1]["t_s"]) - float(rows[0]["t_s"]) if len(rows) > 1 else 0.1
        step = max(1, round(0.2 / max(1e-6, dt_est)))          # 5 Hz is plenty for the viewer
        for r in rows[::step]:
            t = float(r["t_s"])
            for k in ids:
                n, e, h = r.get(f"uav{k}_n"), r.get(f"uav{k}_e"), r.get(f"uav{k}_alt")
                if n and e and h:
                    lat, lon = ll(float(n), float(e))
                    tracks[k].append([round(t, 2), lat, lon, round(float(h), 2)])

    plan, planner, plan_json = {}, None, None
    plan_path = rec.get("plan_receipt") if rec else meta["args"].get("plan")
    if plan_path and not os.path.isfile(plan_path):
        for cand_dir in ([os.path.dirname(os.path.abspath(os.path.expanduser(a.receipt)))] if rec else []) + [
            os.path.join(REPO, "results", scenario)
        ]:
            cand = os.path.join(cand_dir, os.path.basename(plan_path))
            if os.path.isfile(cand):
                plan_path = cand
                break
    if plan_path and os.path.isfile(plan_path):
        plan_json = json.load(open(plan_path))
        planner = plan_json.get("planner")
        for k, dr in plan_json["drones"].items():
            pts, last = [], None
            for row in dr["trajectory"]:
                if last is None or math.dist(row[1:3], last) >= 2.0:        # thin to ~2 m steps
                    pts.append([*ll(row[1], row[2]), round(-row[3], 2)]); last = row[1:3]
            row = dr["trajectory"][-1]
            pts.append([*ll(row[1], row[2]), round(-row[3], 2)])
            plan[int(k)] = pts

    pad_lat, pad_lon = ll(0.0, 0.0)
    out = dict(run_id=run_id, date=date, scenario=scenario, planner=planner, pad=[pad_lat, pad_lon],
               source=(rec or {}).get("source", "PX4 SITL + Gazebo run"),
               tracks={str(k): v for k, v in tracks.items() if v}, plan={str(k): v for k, v in plan.items()},
               avoiding=avoiding, emergency=(rec or {}).get("emergency") or (meta or {}).get("args", {}).get("emergency"))
    route_t0 = 0.0
    if rec:
        out["events"] = rec.get("events", [])
    else:
        ev = os.path.join(run, "events.csv")
        if os.path.isfile(ev):
            out["events"] = []
            av_active = {}
            for r in csv.DictReader(open(ev)):
                t_ev = round(float(r["t_s"]), 1)
                if r["kind"] == "STATE" and r.get("detail", "").endswith("-> ROUTE") and route_t0 == 0.0:
                    route_t0 = t_ev
                elif r["kind"].startswith(("TAC_", "CPA", "EMERG")):
                    dr = r.get("drone", "")
                    txt = r.get("detail", "") if dr in ("", "fleet") else f"{dr}: {r.get('detail', '')}"
                    out["events"].append([t_ev, r["kind"], txt])
                elif r["kind"] == "COORD" and r.get("drone", "").startswith("UAV "):
                    k = r["drone"].split()[1]
                    is_av = r.get("detail") in ("AVOIDING", "RETURNING")
                    if is_av != av_active.get(k, False):
                        avoiding.setdefault(k, []).append(t_ev)
                        av_active[k] = is_av
            for k, active in av_active.items():
                if active:
                    avoiding[k].append(round(float(rows[-1]["t_s"]), 1) if rows else route_t0)
    m = (rec.get("mission") if rec else None) or (plan_json.get("mission") if plan_json else None)
    if m:
        import copy
        m = copy.deepcopy(m)
        for r in m.get("stage1_requests", []):
            r["destination_ll"] = list(ll(*r["destination_ne"]))
        c = m.get("stage3_injected_conflict")
        if c:
            c["crossing_ll"] = list(ll(*c["crossing_ne"]))
            if not rec and c.get("launch_s") is not None and route_t0 > 0:
                c["launch_s"] = round(c["launch_s"] + route_t0, 1)
        out["mission"] = m
    if os.path.isfile(os.path.join(esp_dir, "espnow_tx.csv")):
        out["espnow"] = espnow_streams(esp_dir, ll)
    json.dump(out, open(a.out, "w"), separators=(",", ":"))
    n_pts = sum(len(v) for v in tracks.values())
    print(f"{run_id}: {len(out['tracks'])} drones, {n_pts} track points"
          f"{f', plan {planner}' if planner else ''}"
          f"{', ESP-NOW ' + str(len(out['espnow']['frames'])) + ' frames' if 'espnow' in out else ', no ESP-NOW logs'}"
          f" -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
