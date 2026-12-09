#!/usr/bin/env python3
"""
SkyMind Flight Authorisation Service (Phase 6: request -> receipt). Standard library HTTP server + the CDP1 group's code.

  registration  : the group's registration fields (pre-flight_registration/, D13-D14); two PX4 x500 drones registered
  request       : ONLY drone ID, start and destination (group requirement R5); the drone adds SoC and payload
  planning      : the group's strategic_optimizer.py (prioritised SIPP by default), re-planned in REQUEST ORDER so every
                  earlier approval stays unchanged (first-come-first-served, U-space style); a new request whose plan
                  would change an approved flight or break separation is REJECTED
  receipt       : the group's Appendix B fields + HMAC-SHA256 signature (tamper-evident, group requirement R6)
  mission file  : /mission.json = all approved receipts in the format skymind_controller.py --plan flies on PX4

The service never starts a flight. Flying an approved mission is a separate operator step (controller + typed FLY).

    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python platform/skymind_fas.py --port 8090 --state ~/skymind_recovery/platform
"""
import argparse
import hashlib
import hmac
import html
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

GROUP = os.path.expanduser("~/cdp1_group")
sys.path.insert(0, os.path.join(GROUP, "uav_deconfliction"))
import numpy as np                                                   # noqa: E402
import airspace                                                      # noqa: E402  group
from strategic_optimizer import StrategicTrajectoryOptimizer         # noqa: E402  group

ALT_M = 3.0
# Vertiports in the shared NED frame of the PX4 simulation (Drone 1 spawn = origin; Gazebo: x=East, y=North)
VERTIPORTS = {"V1": (0.0, 0.0), "V2": (0.0, 10.0), "V3": (14.0, 10.0), "V4": (14.0, 0.0), "V5": (7.0, 5.0),
              "V6": (24.0, 7.2), "V7": (24.0, 2.8)}
# Registration records (group template fields). The x500 is not in the group dataset; dji_mini_4_pro is used as the
# planner's class proxy (speed/accel are overridden to the PX4 cruise limits below; separation = UWB profile 2.5 m).
REGISTRY = {
    "SKM-PX4-1": dict(drone_id="SKM-PX4-1", operator_id="HCT-SKYMIND", model_name="Holybro X500 (PX4 SITL x500)",
                      drone_class="SCOUT", empty_mass_kg=2.0, rotor_count=4, rotor_diameter_m=0.254,
                      battery_capacity_wh=74.0, max_speed_ms=1.5, max_accel_ms2=1.0, max_climb_ms=1.0,
                      physical_radius_m=0.39, sensor_profile="UWB", planner_class_proxy="dji_mini_4_pro",
                      px4_instance=1, start_vertiport="V1"),
    "SKM-PX4-2": dict(drone_id="SKM-PX4-2", operator_id="HCT-SKYMIND", model_name="Holybro X500 (PX4 SITL x500)",
                      drone_class="SCOUT", empty_mass_kg=2.0, rotor_count=4, rotor_diameter_m=0.254,
                      battery_capacity_wh=74.0, max_speed_ms=1.5, max_accel_ms2=1.0, max_climb_ms=1.0,
                      physical_radius_m=0.39, sensor_profile="UWB", planner_class_proxy="dji_mini_4_pro",
                      px4_instance=2, start_vertiport="V2"),
}


class FAS:
    def __init__(self, state_dir, method="sipp"):
        self.dir = state_dir
        os.makedirs(os.path.join(state_dir, "receipts"), exist_ok=True)
        kp = os.path.join(state_dir, "signing_key.hex")
        if not os.path.exists(kp):
            with open(kp, "w") as f:
                f.write(secrets.token_hex(32))
            os.chmod(kp, 0o600)
        self.key = bytes.fromhex(open(kp).read().strip())
        self.method = method
        self.lock = threading.Lock()
        self.log_path = os.path.join(state_dir, "requests.jsonl")
        self.approved = []          # list of (request, receipt) in approval order
        self.decisions = []
        try:
            self.version = subprocess.run(["git", "-C", GROUP, "rev-parse", "--short", "HEAD"], capture_output=True,
                                          text=True).stdout.strip()
        except Exception:
            self.version = "unknown"

    def sign(self, body):
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        return hmac.new(self.key, raw, hashlib.sha256).hexdigest()

    def verify(self, receipt):
        body = {k: v for k, v in receipt.items() if k != "signature"}
        return hmac.compare_digest(self.sign(body), receipt.get("signature", ""))

    def _plan(self, reqs):
        opt = StrategicTrajectoryOptimizer(sensor_profile_id="UWB", dt=0.25, horizon_steps=160, max_speed_ms=1.5,
                                           max_accel_ms2=1.0, lock_altitude=True, time_budget_s=60,
                                           airspace_config=airspace.AirspaceConfig(floor_m=1.0, ceiling_m=10.0))
        s = np.array([[*VERTIPORTS[r["start"]], -ALT_M, 0, 0, 0] for r in reqs], float)
        g = np.array([[*VERTIPORTS[r["destination"]], -ALT_M, 0, 0, 0] for r in reqs], float)
        res = opt.plan(s, g, method=self.method, agent_classes=[REGISTRY[r["drone_id"]]["planner_class_proxy"]
                                                                 for r in reqs], seed=1)
        return res, opt

    def request(self, drone_id, start, destination, soc=1.0, payload_kg=0.0):
        with self.lock:
            t_req = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            req = dict(drone_id=drone_id, start=start, destination=destination, request_time=t_req,
                       battery_soc=soc, payload_kg=payload_kg)

            def decide(status, reason, receipt=None):
                d = dict(request=req, status=status, reason=reason,
                         authorisation_id=receipt["authorisation_id"] if receipt else None)
                self.decisions.append(d)
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(d) + "\n")
                return d, receipt
            if drone_id not in REGISTRY:
                return decide("REJECTED", "drone not registered")
            if start not in VERTIPORTS or destination not in VERTIPORTS or start == destination:
                return decide("REJECTED", "unknown vertiport or start = destination")
            if any(r["drone_id"] == drone_id for r, _ in self.approved):
                return decide("REJECTED", "drone already holds an approved flight")
            reg = REGISTRY[drone_id]
            if math.dist(VERTIPORTS[start], VERTIPORTS[reg["start_vertiport"]]) > 0.5:
                return decide("REJECTED", f"drone is parked at {reg['start_vertiport']}, not at {start}")
            dist = math.dist(VERTIPORTS[start], VERTIPORTS[destination])
            energy_wh = (dist / reg["max_speed_ms"] + 30) / 3600 * 350          # ~350 W hover-class, +30 s margin
            if energy_wh > reg["battery_capacity_wh"] * soc * 0.8:               # 20 % reserve (group R4)
                return decide("REJECTED", f"battery: needs {energy_wh:.1f} Wh, has {reg['battery_capacity_wh'] * soc:.0f} Wh")
            reqs = [r for r, _ in self.approved] + [req]
            res, opt = self._plan(reqs)
            tr = res.trajectories
            # earlier approvals must be unchanged (first-come-first-served)
            for k, (_, rc) in enumerate(self.approved):
                old = np.array([row[1:7] for row in rc["trajectory"]])
                if old.shape != tr[:, k, :].shape or np.max(np.abs(old - tr[:, k, :])) > 1e-3:
                    return decide("REJECTED", "planning this request would change an approved flight")
            n = len(reqs)
            seps = [float(np.min(np.linalg.norm(tr[:, n - 1, :3] - tr[:, k, :3], axis=1))) for k in range(n - 1)]
            min_sep = min(seps) if seps else None
            if res.failed_agents or (min_sep is not None and min_sep < opt.sensor_profile.safe_separation_radius_m):
                return decide("REJECTED", f"no conflict-free plan (min separation {min_sep} m)")
            goal_err = float(np.linalg.norm(tr[-1, n - 1, :2] - np.array(VERTIPORTS[destination])))
            if goal_err > 0.5:
                return decide("REJECTED", f"plan does not reach the destination (error {goal_err:.2f} m)")
            rows = [[round(k * res.dt, 3)] + [round(float(v), 4) for v in tr[k, n - 1]] for k in range(tr.shape[0])]
            dep = next((r[0] for r in rows if math.dist(r[1:3], rows[0][1:3]) > 0.05), 0.0)
            body = dict(receipt_schema="skymind-receipt/1 (CDP I Appendix B)", drone_id=drone_id,
                        operator_id=reg["operator_id"], request=req, planner=self.method,
                        planner_version=f"CDP1 group strategic_optimizer.py @ {self.version}",
                        departure_time_s=dep, validity_window_s=[0.0, rows[-1][0] + 60.0],
                        deviation_thresholds=dict(horizontal_m=0.5, vertical_m=0.5),
                        expected_energy_wh=round(energy_wh, 2), reserve_pct=20, separation_radius_m=
                        opt.sensor_profile.safe_separation_radius_m, min_separation_to_approved_m=min_sep,
                        frame="shared NED (V1 = origin), down relative to ground", dt=res.dt, trajectory=rows,
                        state="Planned", issued_utc=t_req)
            body["authorisation_id"] = "SKM-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
            receipt = dict(body, signature=self.sign(body))
            with open(os.path.join(self.dir, "receipts", receipt["authorisation_id"] + ".json"), "w") as f:
                json.dump(receipt, f, indent=1)
            self.approved.append((req, receipt))
            self._write_mission()
            return decide("APPROVED", f"planned with {self.method}; min separation to approved flights {min_sep} m",
                          receipt)

    def _write_mission(self):
        drones = {}
        for req, rc in self.approved:
            inst = str(REGISTRY[req["drone_id"]]["px4_instance"])
            drones[inst] = dict(start_ne=list(VERTIPORTS[req["start"]]), goal_ne=list(VERTIPORTS[req["destination"]]),
                                trajectory=rc["trajectory"], authorisation_id=rc["authorisation_id"])
        mission = dict(planner=self.method, planner_source=f"SkyMind FAS + CDP1 planner @ {self.version}",
                       authorisation_id="+".join(rc["authorisation_id"] for _, rc in self.approved),
                       dt=0.25, drones=drones, plan_metrics=dict(
                           min_separation_m=self._pair_min(), conflict_count=0),
                       receipts=[rc["authorisation_id"] for _, rc in self.approved])
        with open(os.path.join(self.dir, "mission.json"), "w") as f:
            json.dump(mission, f, indent=1)

    def _pair_min(self):
        if len(self.approved) < 2:
            return None
        a = np.array([r[1:4] for r in self.approved[0][1]["trajectory"]])
        b = np.array([r[1:4] for r in self.approved[1][1]["trajectory"]])
        return round(float(np.min(np.linalg.norm(a - b, axis=1))), 3)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SkyMind Flight Authorisation</title><style>
body{{font:15px system-ui,sans-serif;margin:0;background:#f3f5f7;color:#18212b;padding:20px max(16px,4vw)}}
h1{{font-size:1.4rem;margin:0 0 4px}} .sub{{color:#5d6b78;margin:0 0 18px}} .grid{{display:grid;gap:16px;
grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}} .card{{background:#fff;border:1px solid #cfd7de;
border-radius:8px;padding:14px}} label{{display:block;font-size:13px;color:#5d6b78;margin:8px 0 2px}}
select,button{{font:inherit;padding:6px 8px}} button{{margin-top:12px;background:#1f6fd1;color:#fff;border:0;
border-radius:6px;padding:8px 14px;cursor:pointer}} table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{border-bottom:1px solid #e2e7ec;padding:5px;text-align:left}} .APPROVED{{color:#1d8a55;font-weight:600}}
.REJECTED{{color:#c62f2f;font-weight:600}} code{{font-size:12px}}</style></head><body>
<h1>SkyMind Flight Authorisation Service</h1>
<p class="sub">Request = drone ID + start + destination only. Plans: CDP1 group planner ({method}), first-come-first-served.
Receipts are signed (HMAC-SHA256). Approving a flight does not launch it.</p>
<div class="grid"><div class="card"><h2>New flight request</h2><form method="post" action="/request">
<label for="d">Drone</label><select id="d" name="drone_id">{drones}</select>
<label for="s">Start</label><select id="s" name="start">{vports}</select>
<label for="g">Destination</label><select id="g" name="destination">{vports}</select><br>
<button type="submit">Request authorisation</button></form></div>
<div class="card"><h2>Registered drones</h2><table><tr><th>ID</th><th>Model</th><th>Parked</th><th>Max speed</th></tr>{reg}</table></div></div>
<div class="card" style="margin-top:16px"><h2>Decisions</h2><table><tr><th>Time</th><th>Drone</th><th>Route</th><th>Status</th>
<th>Reason</th><th>Receipt</th></tr>{dec}</table></div></body></html>"""


def make_handler(fas):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="text/html; charset=utf-8"):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/":
                vp = "".join(f'<option value="{k}">{k} (N={v[0]:.1f}, E={v[1]:.1f})</option>' for k, v in VERTIPORTS.items())
                dr = "".join(f'<option value="{k}">{k}</option>' for k in REGISTRY)
                reg = "".join(f"<tr><td>{k}</td><td>{html.escape(v['model_name'])}</td><td>{v['start_vertiport']}</td>"
                              f"<td>{v['max_speed_ms']} m/s</td></tr>" for k, v in REGISTRY.items())
                dec = "".join(
                    f"<tr><td>{d['request']['request_time']}</td><td>{d['request']['drone_id']}</td>"
                    f"<td>{d['request']['start']} &rarr; {d['request']['destination']}</td><td class='{d['status']}'>"
                    f"{d['status']}</td><td>{html.escape(d['reason'])}</td><td>"
                    + (f"<a href='/receipt/{d['authorisation_id']}.json'><code>{d['authorisation_id']}</code></a>"
                       if d['authorisation_id'] else "") + "</td></tr>" for d in reversed(fas.decisions))
                return self._send(200, PAGE.format(method=fas.method, drones=dr, vports=vp, reg=reg, dec=dec))
            if self.path == "/mission.json":
                p = os.path.join(fas.dir, "mission.json")
                return self._send(200, open(p).read(), "application/json") if os.path.exists(p) else self._send(404, "{}")
            if self.path.startswith("/receipt/"):
                p = os.path.join(fas.dir, "receipts", os.path.basename(self.path[len("/receipt/"):]))
                return self._send(200, open(p).read(), "application/json") if os.path.exists(p) else self._send(404, "{}")
            if self.path == "/decisions.json":
                return self._send(200, json.dumps(fas.decisions, indent=1), "application/json")
            self._send(404, "not found")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n).decode()
            if self.path == "/request":
                if self.headers.get("Content-Type", "").startswith("application/json"):
                    q = json.loads(raw)
                else:
                    q = {k: v[0] for k, v in parse_qs(raw).items()}
                d, rc = fas.request(q.get("drone_id", ""), q.get("start", ""), q.get("destination", ""))
                if "json" in self.headers.get("Accept", "") or self.headers.get("Content-Type", "").startswith("application/json"):
                    return self._send(200, json.dumps(dict(decision=d, receipt=rc), indent=1), "application/json")
                self.send_response(303)
                self.send_header("Location", "/")
                self.end_headers()
                return
            if self.path == "/verify":
                rc = json.loads(raw)
                return self._send(200, json.dumps(dict(valid=fas.verify(rc))), "application/json")
            self._send(404, "not found")

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--state", default=os.path.expanduser("~/skymind_recovery/platform"))
    ap.add_argument("--method", default="sipp")
    a = ap.parse_args()
    fas = FAS(a.state, a.method)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(fas))
    print(f"SkyMind FAS on http://127.0.0.1:{a.port}  (state: {a.state})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
