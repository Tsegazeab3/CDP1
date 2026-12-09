#!/usr/bin/env python3
"""
SkyMind fleet service: flies the PX4 SITL drones of the Ras Al Khaimah UTM.

One ROS 2 node for all PX4 instances (uXRCE-DDS topics /fmu, /uav_1/fmu, ...). For each drone it

  1. polls the UTM server (fleet link, /api/fleet/tasks) for its approved flight and VERIFIES the Ed25519 signature of
     the receipt with the server's public key - an unsigned or altered approval is never flown;
  2. at the approved departure time: streams setpoints, switches PX4 to Offboard, arms (retries like the controller);
  3. follows the receipt's 4-D path with a carrot and velocity feed-forward (follower.py), hovers at pickups, and hands
     over to PX4 Land for the last 3 m; obeys holds and signed amendments (land now, return, re-route) at once;
  4. runs the tactical layer (tactical.py) over all airborne PX4 drones, the virtual drones and detected unregistered
     drones, and the reactive guard (3-D distance < 6 m: brake);
  5. reports telemetry (2 Hz) and flight events (take-off, stop reached, landed) to the server.

Demo options (both clearly logged as such):
  --rogue TARGET        PX4 instance 5 is flown as an UNREGISTERED drone that ignores SkyMind: it waits at its pad and
                        dashes across TARGET's approved route timed to meet it. SkyMind only "detects" it (reported as
                        a detected track, like ground radar / Remote ID would), and the tactical layer avoids it.
  --late SERIAL:SEC     SERIAL takes off SEC seconds after its approved departure (its 4-D slot no longer holds).

Run (ROS 2 environment):  python3 -m skymind_fleet.fleet --log-dir DIR [--rogue SM-PX4-02] [--late SM-PX4-03:40]
"""
import argparse
import base64
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from px4_msgs.msg import (BatteryStatus, OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLandDetected,
                          VehicleLocalPosition, VehicleStatus)

from . import follower as fw
from . import tactical as tac
from .geo import px4_project, px4_reproject, to_ll, to_ne
from skymind_utm import simclock as clock     # SkyMind time: the simulation clock in SITL (SKYMIND_CLOCK=sim), else wall

SUB_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                     history=HistoryPolicy.KEEP_LAST, depth=5)
PUB_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
NAN = float("nan")
RATE_HZ = 10.0
PRESTREAM_LEAD_S = 6.0          # start streaming this long before the approved departure
PRESTREAM_S, PRESTREAM_MSGS = 2.5, 20
OFFBOARD_RETRY_S, ARM_RETRY_S, MAX_TRIES = 1.5, 2.0, 8
STALE_POS_S = 1.0
BRAKE_S = 2.0
NAV_OFFBOARD, NAV_LAND, ARMED = 14, 18, 2
UTM = os.environ.get("SKYMIND_UTM", "http://127.0.0.1:8800")
KEY_FILE = os.path.expanduser(os.environ.get("SKYMIND_FLEET_KEY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "fleet_key.txt")))


def log(tag, msg):
    print(f"{time.strftime('%H:%M:%S')} [{tag}] {msg}", flush=True)


# ---------------------------------------------------------------- UTM link
class Link:
    def __init__(self):
        self.key = open(KEY_FILE).read().strip()
        self.pub = None
        self.lock = threading.Lock()
        self.tasks = {}; self.traffic = []; self.ok = False; self.t_tasks = 0.0
        self.reports = {}; self.events = deque()

    def _req(self, path, body=None, timeout=3.0):
        r = urllib.request.Request(UTM + path, data=json.dumps(body).encode() if body is not None else None,
                                   headers={"x-fleet-key": self.key, "Content-Type": "application/json"},
                                   method="POST" if body is not None else "GET")
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return json.load(f)

    def public_key(self):
        from cryptography.hazmat.primitives import serialization
        pem = self._req("/api/public-key")["public_key_pem"]
        self.pub = serialization.load_pem_public_key(pem.encode())

    def verify(self, receipt, sig):
        try:
            self.pub.verify(base64.b64decode(sig), json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode())
            return True
        except Exception:
            return False

    def run(self, stop):
        last_poll = 0.0
        while not stop.is_set():
            t = time.time(); reps, evs = [], []
            try:
                with self.lock:
                    reps = list(self.reports.values()); self.reports.clear()
                    evs = [self.events.popleft() for _ in range(min(len(self.events), 50))]
                if reps or evs:
                    self._req("/api/fleet/report", dict(reports=reps, events=evs))
                if t - last_poll >= 1.0:
                    d = self._req("/api/fleet/tasks")
                    with self.lock:
                        self.tasks = {x["serial"]: x for x in d["tasks"]}
                        self.traffic = d["traffic"]; self.t_tasks = t; self.ok = True
                    last_poll = t
            except Exception as e:
                if self.ok:
                    log("link", f"UTM server not reachable: {e}")
                self.ok = False
                with self.lock:
                    for e_ in reversed(evs):              # keep events for the next attempt (telemetry is replaced anyway)
                        self.events.appendleft(e_)
            stop.wait(0.5)

    def report(self, rep):
        with self.lock:
            self.reports[rep.get("serial") or rep.get("track_id")] = rep

    def event(self, **e):
        with self.lock:
            self.events.append(e)


# ---------------------------------------------------------------- one PX4 vehicle
class Vehicle:
    def __init__(self, node, instance, serial, label=None):
        self.node, self.i, self.serial = node, instance, serial
        self.label = label or serial
        self.sys_id = instance + 1
        ns = "/fmu" if instance == 0 else f"/uav_{instance}/fmu"
        node.create_subscription(VehicleLocalPosition, f"{ns}/out/vehicle_local_position_v1", self._pos, SUB_QOS)
        node.create_subscription(VehicleStatus, f"{ns}/out/vehicle_status_v5", self._status, SUB_QOS)
        node.create_subscription(VehicleLandDetected, f"{ns}/out/vehicle_land_detected", self._land, SUB_QOS)
        node.create_subscription(BatteryStatus, f"{ns}/out/battery_status_v1", self._bat, SUB_QOS)
        self.pub_mode = node.create_publisher(OffboardControlMode, f"{ns}/in/offboard_control_mode", PUB_QOS)
        self.pub_sp = node.create_publisher(TrajectorySetpoint, f"{ns}/in/trajectory_setpoint", PUB_QOS)
        self.pub_cmd = node.create_publisher(VehicleCommand, f"{ns}/in/vehicle_command_v1", PUB_QOS)
        self.lp = None; self.lp_t = 0.0; self.st = None; self.landed = True; self.battery = None
        self.state = "idle"; self.task = None; self.flw = None; self.fid = None; self.amendment = None
        self.t_state = 0.0; self.t_try = 0.0; self.tries = 0; self.n_stream = 0
        self.hold_pt = None; self.brake_until = 0.0; self.brake_pt = None
        self.ground_xy = None; self.yaw = 0.0; self.phase = "idle"; self.leg = 0; self.took_off = False
        self.rejected = set(); self.late_s = 0.0; self.go_at = 0.0; self.t_plan0 = 0.0; self.late_meet = None
        self.meet = None; self.cruise0 = 12.0

    # ---- telemetry
    def _pos(self, m):
        self.lp = m; self.lp_t = time.time()

    def _status(self, m):
        self.st = m

    def _land(self, m):
        self.landed = bool(m.landed)

    def _bat(self, m):
        self.battery = round(100.0 * m.remaining, 0) if m.remaining >= 0 else None

    def fresh(self):
        return self.lp is not None and time.time() - self.lp_t < STALE_POS_S and self.lp.xy_valid and self.lp.z_valid

    def shared(self):
        """(N, E, UP) in the shared frame, velocity (N, E, UP), lat, lon."""
        m = self.lp
        lat, lon = px4_reproject(m.ref_lat, m.ref_lon, m.x, m.y)
        n, e = to_ne(lat, lon)
        return (n, e, -m.z), (m.vx, m.vy, -m.vz), lat, lon

    def to_local(self, n, e, up):
        lat, lon = to_ll(n, e)
        x, y = px4_project(self.lp.ref_lat, self.lp.ref_lon, lat, lon)
        return x, y, -up

    def armed(self):
        return self.st is not None and self.st.arming_state == ARMED

    def nav(self):
        return self.st.nav_state if self.st is not None else None

    # ---- commands / setpoints
    def _stamp(self):
        return int(self.node.get_clock().now().nanoseconds // 1000)

    def command(self, cmd, p1=0.0, p2=0.0):
        c = VehicleCommand()
        c.timestamp = self._stamp(); c.command = int(cmd); c.param1 = float(p1); c.param2 = float(p2)
        c.param3 = c.param4 = c.param5 = c.param6 = c.param7 = 0.0
        c.target_system = self.sys_id; c.target_component = 1; c.source_system = 1; c.source_component = 1
        c.confirmation = 0; c.from_external = True
        self.pub_cmd.publish(c)

    def stream(self, pos=None, vel=None, ground=False):
        m = OffboardControlMode()
        m.timestamp = self._stamp(); m.position = True; m.velocity = ground or vel is not None
        m.acceleration = m.attitude = m.body_rate = False
        for a in ("thrust_and_torque", "direct_actuator"):
            if hasattr(m, a):
                setattr(m, a, False)
        self.pub_mode.publish(m)
        s = TrajectorySetpoint()
        s.timestamp = self._stamp()
        if ground:        # on the ground before take-off: hold xy, zero vertical speed, no height target
            s.position = [float(self.ground_xy[0]), float(self.ground_xy[1]), NAN]; s.velocity = [NAN, NAN, 0.0]
        else:
            s.position = [float(pos[0]), float(pos[1]), float(pos[2])]
            s.velocity = [float(vel[0]), float(vel[1]), float(vel[2])] if vel is not None else [NAN, NAN, NAN]
        s.acceleration = [NAN, NAN, NAN]; s.jerk = [NAN, NAN, NAN]; s.yaw = float(self.yaw); s.yawspeed = NAN
        self.pub_sp.publish(s)
        self.n_stream += 1

    def set_state(self, s):
        if s != self.state:
            log(self.label, f"{self.state} -> {s}")
        self.state = s; self.t_state = clock.now(); self.t_try = 0.0; self.tries = 0


# ---------------------------------------------------------------- the fleet node
class Fleet(Node):
    def __init__(self, a):
        super().__init__("skymind_fleet")
        self.a = a
        self.link = Link(); self.link.public_key()
        self.stop_ev = threading.Event()
        threading.Thread(target=self.link.run, args=(self.stop_ev,), daemon=True).start()
        fleet = [("SM-PX4-01", 0), ("SM-PX4-02", 1), ("SM-PX4-03", 2), ("SM-PX4-04", 3), ("SM-PX4-05", 4)]
        self.v = {s: Vehicle(self, i, s) for s, i in fleet}
        self.rogue = None
        if a.rogue:
            self.rogue = Rogue(Vehicle(self, 5, None, "ROGUE"), a.rogue, a.rogue_alt)
        for s in a.late or []:
            ser, sec = s.split(":"); self.v[ser].late_s = float(sec)
            log("demo", f"{ser} will take off {sec} s after its approved departure (late take-off demo)")
        self.ctl = a.demo_ctl; self.ctl_mtime = 0.0; self.t_ctl = 0.0
        self.tac = tac.Tactical()
        self.log_dir = a.log_dir; os.makedirs(self.log_dir, exist_ok=True)
        self.csv = open(os.path.join(self.log_dir, "fleet_track.csv"), "a")
        if self.csv.tell() == 0:
            self.csv.write("wall,serial,state,phase,flight,n,e,up,vn,ve,vup,carrot_n,carrot_e,carrot_up,off_n,off_e,off_up\n")
        self.evlog = open(os.path.join(self.log_dir, "fleet_events.jsonl"), "a")
        self.t_prev = clock.now(); self.t_rep = 0.0
        self.create_timer(1.0 / RATE_HZ, self.tick)
        log("fleet", f"fleet service up: {len(self.v)} SkyMind drones" + (", rogue drone ARMED FOR DEMO" if self.rogue else ""))

    def demo_control(self):
        """DEMO hooks for the simulation (not part of SkyMind): a JSON file the demo script writes, e.g.
        {"late": {"SM-PX4-03": 25}, "rogue": {"target": "SM-PX4-02"}}. Read again whenever it changes."""
        try:
            m = os.path.getmtime(self.ctl)
        except OSError:
            return
        if m == self.ctl_mtime:
            return
        self.ctl_mtime = m
        try:
            c = json.load(open(self.ctl))
        except ValueError:
            self.ctl_mtime = 0.0; return
        for ser, sec in (c.get("late") or {}).items():
            if ser in self.v and self.v[ser].state == "idle":
                self.v[ser].late_s = float(sec)
                log("demo", f"{ser} will take off {sec} s after its approved departure (late take-off demo)")
        for ser, pr in (c.get("late_meet") or {}).items():
            # DEMO: stay on the pad until `partner` (flying) is as far from the crossing point X as this drone's own
            # planned time to X - so the two meet there (a late take-off that breaks the strategic time separation)
            if ser in self.v and self.v[ser].state == "idle":
                self.v[ser].late_meet = (pr["partner"], tuple(pr["X"]), float(pr["t_x"]))
                self.v[ser].meet = (pr["partner"], tuple(pr["X"]), tuple(pr.get("X_self", pr["X"])))
                log("demo", f"{ser} will leave its pad late, timed to meet {pr['partner']} at N{pr['X'][0]:.0f} "
                            f"E{pr['X'][1]:.0f} (late take-off demo)")
        r = c.get("rogue")
        if r and (self.rogue is None or self.rogue.stage == "done"):
            self.rogue = Rogue(self.rogue.v if self.rogue else Vehicle(self, 5, None, "ROGUE"), r["target"], r.get("alt"))
            log("demo", f"rogue drone armed for demo against {r['target']}")

    def ev(self, kind, text, serial=None, severity="info", **kw):
        rec = dict(wall=clock.now(), kind=kind, serial=serial, text=text, **kw)
        self.evlog.write(json.dumps(rec) + "\n"); self.evlog.flush()
        log(serial or "fleet", f"{kind}: {text}")
        self.link.event(kind="log", type=kind, text=text, serial=serial, severity=severity)

    # ------------------------------------------------------------ main loop (10 Hz)
    def tick(self):
        now = clock.now(); dt = min(0.3, now - self.t_prev); self.t_prev = now
        with self.link.lock:
            tasks = dict(self.link.tasks); traffic = list(self.link.traffic)
        # ---- tactical picture
        tracks = []
        for s, v in self.v.items():
            if v.fresh() and v.state in ("airborne",) and v.shared()[0][2] > 5.0:
                p, vel, _, _ = v.shared()
                off = self.tac.offsets.get(s, (0.0, 0.0, 0.0))
                tracks.append(tac.Track(s, p, vel, (p[0] - off[0], p[1] - off[1]), coop=True))
        if self.rogue and self.rogue.v.fresh() and self.rogue.v.shared()[0][2] > 5.0:
            p, vel, _, _ = self.rogue.v.shared()
            tracks.append(tac.Track("UNKNOWN-1", p, vel, (p[0], p[1]), coop=False))
        for tr in traffic:
            if tr["alt"] > 5.0:
                n, e = to_ne(tr["lat"], tr["lon"])
                tracks.append(tac.Track(tr["key"], (n, e, tr["alt"]), (tr["vn"], tr["ve"], -tr["vd"]), (n, e), coop=False))
        if dt <= 0.0:
            return
        for kind, text in self.tac.step(tracks, now, dt):
            ids = text.split(":")[0].split("/")
            self.ev(kind, text, ids[0] if ids[0] in self.v else (ids[1] if len(ids) > 1 and ids[1] in self.v else None),
                    "warn" if kind == "TAC_AVOID" else "info")
        for i_, j_, d in tac.critical(tracks):
            for s in (i_, j_):
                v = self.v.get(s)
                if v and v.brake_until < now:
                    v.brake_pt = None
                    self.ev("CRITICAL", f"{i_}/{j_} only {d:.1f} m apart: brake and hold", s, "alert")
                if v:
                    v.brake_until = now + BRAKE_S
        # ---- each drone
        for s, v in self.v.items():
            try:
                self.drive(v, tasks.get(s), now, dt)
            except Exception as e:
                import traceback; traceback.print_exc()
                self.ev("error", f"{s}: {e}", s, "alert")
        if self.rogue:
            self.rogue.tick(self, tasks, now, dt)
        if self.ctl and now - self.t_ctl > 1.0:
            self.t_ctl = now; self.demo_control()
        if now - self.t_rep >= 0.5:
            self.t_rep = now
            self.send_reports(now)

    def send_reports(self, now):
        for s, v in self.v.items():
            if not v.fresh():
                continue
            p, vel, lat, lon = v.shared()
            off = self.tac.offsets.get(s, (0.0, 0.0, 0.0))
            self.link.report(dict(serial=s, t=now, lat=lat, lon=lon, alt=round(p[2], 2), vn=vel[0], ve=vel[1], vd=-vel[2],
                                  battery=v.battery, phase=v.phase, flight_id=v.fid, leg=v.leg,
                                  offset_m=round(math.hypot(off[0], off[1]), 1),
                                  note=("tactical avoidance" if self.tac.active_for(s) else None)))
            self.csv.write(f"{now:.2f},{s},{v.state},{v.phase},{v.fid or ''},{p[0]:.2f},{p[1]:.2f},{p[2]:.2f},{vel[0]:.2f},"
                           f"{vel[1]:.2f},{vel[2]:.2f},{','.join(f'{c:.2f}' for c in (v.flw.carrot if v.flw else (NAN,)*3))},"
                           f"{off[0]:.2f},{off[1]:.2f},{off[2]:.2f}\n")
        self.csv.flush()
        if self.rogue and self.rogue.v.fresh():
            p, vel, lat, lon = self.rogue.v.shared()
            self.csv.write(f"{now:.2f},UNKNOWN-1,{self.rogue.stage},rogue,,{p[0]:.2f},{p[1]:.2f},{p[2]:.2f},{vel[0]:.2f},"
                           f"{vel[1]:.2f},{vel[2]:.2f},nan,nan,nan,0.00,0.00,0.00\n")
            if p[2] > 1.0:     # detected only once it is flying
                self.link.report(dict(track_id="UNKNOWN-1", detected=True, t=now, lat=lat, lon=lon, alt=round(p[2], 2),
                                      vn=vel[0], ve=vel[1], vd=-vel[2], phase="unknown", model="unknown multirotor"))

    # ------------------------------------------------------------ per-drone state machine
    def drive(self, v, task, now, dt):
        if not v.fresh():
            if v.state == "airborne" and now - v.lp_t > 3.0:
                v.phase = "no position"
            return
        p, vel, lat, lon = v.shared()
        if v.state == "idle":
            v.phase = "idle"
            if v.lp is not None:
                v.yaw = v.lp.heading if math.isfinite(v.lp.heading) else 0.0
            if not task or task["state"] != "accepted" or task["hold"] or task["id"] in v.rejected:
                return
            if v.late_meet:
                partner, X, t_x = v.late_meet
                pv = self.v.get(partner)
                rem = Rogue._remaining(pv, X) if pv and pv.flw and pv.state == "airborne" else None
                if rem is None or rem > t_x + PRESTREAM_LEAD_S or now < task["depart_at"]:
                    return
                v.late_s = max(0.0, now + (rem - t_x) - task["depart_at"])
            if now < task["depart_at"] - PRESTREAM_LEAD_S + v.late_s:
                return
            if not self.link.verify(task["receipt"], task["signature"]):
                v.rejected.add(task["id"])
                self.ev("receipt_invalid", f"{task['id']}: receipt signature does NOT verify - not flying it", v.serial, "alert")
                return
            if task["receipt"]["drone_serial"] != v.serial:
                v.rejected.add(task["id"]); self.ev("receipt_invalid", f"{task['id']}: receipt is for another drone", v.serial, "alert")
                return
            v.task = task; v.fid = task["id"]; v.amendment = task["amendment"]; v.took_off = False; v.leg = 0
            v.go_at = task["depart_at"] + v.late_s          # leave the pad exactly at the approved time (or late, demo)
            v.t_plan0 = task["receipt"]["depart_at"]
            v.flw = fw.Follower(fw.segments(task["receipt"], task["receipt"].get("cruise_speed_ms", 12.0)),
                                task["receipt"].get("cruise_speed_ms", 12.0))
            v.cruise0 = v.flw.cruise
            v.ground_xy = (v.lp.x, v.lp.y); v.n_stream = 0
            if v.late_s and not v.late_meet:
                self.ev("late_takeoff", f"{v.serial} is taking off {v.late_s:.0f} s after its approved departure (demo)",
                        v.serial, "warn")
                v.late_s = 0.0
            self.ev("receipt_ok", f"{task['id']}: signed approval verified (Ed25519), amendment {task['amendment']}", v.serial)
            v.set_state("prestream")
            return
        if v.state == "prestream":
            v.phase = "preflight"; v.stream(ground=True)
            if now - v.t_state >= PRESTREAM_S and v.n_stream >= PRESTREAM_MSGS:
                v.set_state("offboard")
            return
        if v.state == "offboard":
            v.phase = "preflight"; v.stream(ground=True)
            if v.nav() == NAV_OFFBOARD:
                v.set_state("arming"); return
            if now - v.t_try > OFFBOARD_RETRY_S:
                v.tries += 1; v.t_try = now; v.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                if v.tries > MAX_TRIES:
                    self.abort_ground(v, "PX4 did not enter Offboard")
            return
        if v.state == "arming":
            v.phase = "preflight"; v.stream(ground=True)
            if v.armed():
                if v.late_meet:                           # DEMO: release exactly when the partner is t_x from X
                    partner, X, t_x = v.late_meet
                    pv = self.v.get(partner)
                    rem = Rogue._remaining(pv, X) if pv and pv.flw and pv.state == "airborne" else None
                    v.go_at = now + max(0.0, rem - t_x) if rem is not None else now
                if now >= v.go_at:                        # armed early, rotors idle; climb starts at the approved time
                    if v.late_meet:
                        self.ev("late_takeoff", f"{v.serial} leaves its pad {now - task['depart_at']:.0f} s after its "
                                                f"approved departure (demo)", v.serial, "warn")
                        v.late_meet = None
                    v.set_state("airborne"); v.phase = "takeoff"
                return
            if now - v.t_try > ARM_RETRY_S:
                v.tries += 1; v.t_try = now; v.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                if v.tries > MAX_TRIES:
                    self.abort_ground(v, "PX4 refused to arm")
            return
        if v.state == "airborne":
            self.fly(v, task, p, vel, now, dt); return
        if v.state == "landing":
            v.phase = "landing"
            if v.nav() != NAV_LAND and now - v.t_try > 2.0 and v.armed():
                v.t_try = now; v.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            if v.landed and not v.armed():
                self.link.event(flight_id=v.fid, kind="landed", serial=v.serial, detail=dict(lat=lat, lon=lon))
                self.ev("landed", f"{v.fid}: landed and disarmed", v.serial)
                v.set_state("idle"); v.task = None; v.flw = None; v.fid = None; v.phase = "idle"
            return

    def abort_ground(self, v, why):
        self.ev("abort", f"{v.fid}: {why} - flight not started", v.serial, "alert")
        self.link.event(flight_id=v.fid, kind="aborted", serial=v.serial, detail=dict(reason=why))
        v.rejected.add(v.fid); v.set_state("idle"); v.task = None; v.flw = None; v.fid = None

    def fly(self, v, task, p, vel, now, dt):
        if not v.took_off and p[2] > 1.0:
            v.took_off = True
            self.link.event(flight_id=v.fid, kind="takeoff", serial=v.serial)
            self.ev("takeoff", f"{v.fid}: airborne", v.serial)
        # amendment (land now / return / re-route / resume): a new signed receipt replaces the plan from here
        if task and task["id"] == v.fid and task["amendment"] != v.amendment:
            if self.link.verify(task["receipt"], task["signature"]):
                v.amendment = task["amendment"]; v.leg = 0; v.t_plan0 = task["receipt"]["depart_at"]
                v.flw = fw.Follower(fw.segments(task["receipt"], task["receipt"].get("cruise_speed_ms", 12.0)),
                                    task["receipt"].get("cruise_speed_ms", 12.0))
                v.hold_pt = None
                self.ev("amended", f"{v.fid}: amendment {v.amendment} verified - {task['receipt'].get('amendment_reason', '')}",
                        v.serial, "warn")
            else:
                self.ev("receipt_invalid", f"{v.fid}: amendment signature does NOT verify - ignored", v.serial, "alert")
        if v.meet and v.flw:
            # DEMO: match the partner's arrival at the crossing point by changing this drone's cruise speed
            partner, Xp, Xs = v.meet
            pv = self.v.get(partner)
            mine = Rogue._remaining(v, Xs)
            theirs = Rogue._remaining(pv, Xp) if pv and pv.flw and pv.state == "airborne" else None
            if mine is None or theirs is None or mine < 5.0:
                v.flw.cruise = v.cruise0; v.meet = None
            elif v.flw.seg and v.flw.seg.kind == "horizontal":
                v.flw.cruise = max(8.0, min(13.5, v.flw.cruise * mine / max(theirs, 0.5)))
        hold = bool(task and task["id"] == v.fid and task["hold"])
        off = self.tac.offsets.get(v.serial, (0.0, 0.0, 0.0))
        nominal = (p[0] - off[0], p[1] - off[1], p[2] - off[2])
        if hold:
            if v.hold_pt is None:
                v.hold_pt = nominal; self.ev("hold", f"{v.fid}: holding position on SkyMind's order", v.serial, "warn")
            carrot, ff = v.hold_pt, (0.0, 0.0, 0.0)
            v.phase = "hold"
        else:
            if v.hold_pt is not None:
                v.hold_pt = None
            carrot, ff = v.flw.step(nominal, dt, t_rel=now - v.t_plan0)
            sg = v.flw.seg
            v.phase = ("landing" if v.flw.landing else "cruise" if sg and sg.kind == "horizontal" else
                       "stop" if sg and sg.kind == "dwell" else
                       ("climb" if sg and sg.b[2] > sg.a[2] else "descend") if sg else "landing")
            if self.tac.active_for(v.serial):
                v.phase = "avoid"
            for kind, leg in v.flw.events:
                v.leg = leg + 1
                self.link.event(flight_id=v.fid, kind="leg_done", serial=v.serial, detail=dict(leg=leg))
                self.ev("stop", f"{v.fid}: reached stop {leg + 1}", v.serial)
            v.flw.events.clear()
        if now < v.brake_until:                  # reactive guard: hold the current position
            if v.brake_pt is None:
                v.brake_pt = p
            sp = v.to_local(*v.brake_pt)
            v.stream(sp, (0.0, 0.0, 0.0)); v.phase = "brake"
            return
        v.brake_pt = None
        if v.flw.landing and not hold:
            v.set_state("landing"); v.t_try = 0.0
            v.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self.ev("land", f"{v.fid}: final 3 m handed to PX4 Land", v.serial)
            return
        tgt = (carrot[0] + off[0], carrot[1] + off[1], carrot[2] + off[2])
        sp = v.to_local(*tgt)
        v.stream(sp, (ff[0], ff[1], -ff[2]) if any(abs(c) > 1e-6 for c in ff) else None)

    def shutdown(self):
        """Ctrl+C: every airborne drone is commanded to land where it is (PX4 Land)."""
        for v in list(self.v.values()) + ([self.rogue.v] if self.rogue else []):
            if v.armed():
                v.command(VehicleCommand.VEHICLE_CMD_NAV_LAND); log(v.label, "shutdown: LAND commanded")
        self.stop_ev.set()


# ---------------------------------------------------------------- demo: unregistered drone
class Rogue:
    """PX4 instance 5 flown as an unregistered drone that ignores SkyMind (demo of detection + tactical avoidance).
    It climbs at its pad to the target's layer and hovers; when the target's remaining time to the crossing point equals
    its own flight time to it, it dashes straight across the target's approved route at 10 m/s, continues 300 m, returns
    and lands at its pad. It never yields."""
    SPEED = 10.0
    STAGE_M = 250.0

    def __init__(self, v, target, alt):
        self.v, self.target, self.alt = v, target, alt
        self.stage = "wait"; self.X = None; self.path = None; self.s = 0.0; self.t_stage = 0.0; self.home = None
        self.t_cross_plan = 0.0; self.S = None; self.sig = None

    def tick(self, fleet, tasks, now, dt):
        v = self.v
        if not v.fresh():
            return
        p, vel, lat, lon = v.shared()
        tv = fleet.v.get(self.target)
        task = tasks.get(self.target)
        if self.stage in ("transit", "staged") and task and task.get("receipt") and \
                self._key(task["receipt"]) != self.sig:
            # the target's plan was changed (re-planned around a new zone, moved): take the new crossing point
            old = self.X
            if self._plan(task["receipt"], p, now):
                fleet.ev("rogue", f"DEMO: {self.target}'s route changed - unregistered drone re-aims at "
                                  f"N{self.X[0]:.0f} E{self.X[1]:.0f}", None, "warn")
                if old != self.X:
                    self.path = [p[:2], self.S]; self.s = 0.0; self.stage = "transit"
        if self.stage == "wait":
            if task and task["state"] in ("accepted", "activated") and task.get("receipt"):
                if not self._plan(task["receipt"], p, now):
                    return
                self.home = p; v.ground_xy = (v.lp.x, v.lp.y); v.yaw = 0.0; v.n_stream = 0
                fleet.ev("rogue", f"DEMO: unregistered drone starts at its pad, will cross {self.target}'s route "
                                  f"(N{self.X[0]:.0f} E{self.X[1]:.0f}) at its height {self.alt:.0f} m", None, "warn")
                self.stage = "prestream"; self.t_stage = now
            return
        if self.stage in ("prestream", "offboard", "arming"):
            v.stream(ground=True)
            if self.stage == "prestream" and now - self.t_stage > PRESTREAM_S and v.n_stream >= PRESTREAM_MSGS:
                self.stage = "offboard"
            elif self.stage == "offboard":
                if v.nav() == NAV_OFFBOARD:
                    self.stage = "arming"
                elif now - v.t_try > OFFBOARD_RETRY_S:
                    v.t_try = now; v.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            elif self.stage == "arming":
                if v.armed():
                    self.stage = "climb"
                elif now - v.t_try > ARM_RETRY_S:
                    v.t_try = now; v.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            return
        if self.stage == "climb":
            v.stream(v.to_local(self.home[0], self.home[1], self.alt))
            if p[2] > self.alt - 1.5:
                self.path = [p[:2], self.S]; self.s = 0.0; self.stage = "transit"
            return
        if self.stage == "transit":
            a, b = self.path; L = max(1e-6, math.dist(a, b))
            lead = math.dist(p[:2], self._at(self.s / L))
            if lead < 18.0:
                self.s = min(L, self.s + self.SPEED * dt)
            c = self._at(self.s / L); u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
            v.stream(v.to_local(c[0], c[1], self.alt), (u[0] * self.SPEED, u[1] * self.SPEED, 0.0) if self.s < L else None)
            if self.s >= L and math.dist(p[:2], b) < 5.0:
                self.stage = "staged"
            return
        if self.stage == "staged":
            v.stream(v.to_local(self.S[0], self.S[1], self.alt))
            # time for the target to reach X: from its follower once it flies, from its plan before that
            flying = bool(tv and tv.flw and tv.state == "airborne")
            rem = self._remaining(tv, self.X) if flying else self.t_cross_plan - now
            if (flying and rem is None) or (not flying and rem < -5.0):
                fleet.ev("rogue", "DEMO: the target already passed the crossing point - unregistered drone returns",
                         None, "warn")
                self.path = [p[:2], self.home[:2]]; self.s = 0.0; self.stage = "back"
                return
            mine = math.dist(p[:2], self.X) / self.SPEED
            if rem is not None and rem <= mine + 2.0:
                d = (self.X[0] - p[0], self.X[1] - p[1]); L = math.hypot(*d)
                u = (d[0] / L, d[1] / L)
                self.path = [p[:2], (self.X[0] + u[0] * 250, self.X[1] + u[1] * 250)]
                self.s = 0.0; self.stage = "dash"
                fleet.ev("rogue", f"DEMO: unregistered drone dashes across the route (target {rem:.0f} s from the crossing)",
                         None, "warn")
            return
        if self.stage in ("dash", "back"):
            a, b = self.path; L = math.dist(a, b)
            spd = self.SPEED
            if self.stage == "dash" and tv and tv.flw and tv.state == "airborne":
                # collision course: adjust the speed so that it reaches X when the target does (a worst-case intruder)
                rem = self._remaining(tv, self.X); to_x = math.dist(p[:2], self.X)
                ahead = ((self.X[0] - p[0]) * (b[0] - a[0]) + (self.X[1] - p[1]) * (b[1] - a[1])) > 0
                if rem is not None and ahead and to_x > 15.0:
                    spd = max(6.0, min(13.0, to_x / max(rem, 0.5)))
            lead = math.dist((v.lp.x, v.lp.y), v.to_local(*(self._at(self.s / L) + (self.alt,)))[:2])
            if lead < 18.0:
                self.s = min(L, self.s + spd * dt)
            c = self._at(self.s / L)
            u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
            v.stream(v.to_local(c[0], c[1], self.alt), (u[0] * spd, u[1] * spd, 0.0) if self.s < L else None)
            if self.s >= L and math.dist(p[:2], b) < 5.0:
                if self.stage == "dash":
                    self.path = [p[:2], self.home[:2]]; self.s = 0.0; self.stage = "back"
                else:
                    self.stage = "down"
            return
        if self.stage == "down":
            v.stream(v.to_local(self.home[0], self.home[1], max(3.0, p[2] - 2.0)))
            if p[2] < 3.6:
                v.command(VehicleCommand.VEHICLE_CMD_NAV_LAND); self.stage = "landing"
            return
        if self.stage == "landing":
            if v.landed and not v.armed():
                fleet.ev("rogue", "DEMO: unregistered drone landed at its pad", None)
                self.stage = "done"
            elif now - v.t_try > 2.0 and v.nav() != NAV_LAND and v.armed():
                v.t_try = now; v.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)

    @staticmethod
    def _key(rc):
        return (rc.get("issued_at"), rc.get("depart_at"), rc.get("amendment"), len(rc["trajectory_t_lat_lon_alt"]))

    def _plan(self, rc, p, now):
        """Crossing point X (halfway along the target's cruise, by distance) and staging point S, from receipt rc."""
        t_dep = rc["depart_at"]
        self.alt = self.alt if self.alt is not None else float(rc["altitude_m"])
        pts = [(t_dep + r[0], *to_ne(r[1], r[2]), r[3]) for r in rc["trajectory_t_lat_lon_alt"]]
        cruise = [q for q in pts if q[3] >= rc["altitude_m"] - 0.5]
        if len(cruise) < 3:
            return False
        cum = [0.0]
        for q0, q1 in zip(cruise, cruise[1:]):
            cum.append(cum[-1] + math.dist(q0[1:3], q1[1:3]))
        k = min(range(len(cruise)), key=lambda i_: abs(cum[i_] - 0.5 * cum[-1]))
        k = max(1, min(len(cruise) - 2, k))
        q = cruise[k]; d = (cruise[k + 1][1] - cruise[k - 1][1], cruise[k + 1][2] - cruise[k - 1][2])
        L = math.hypot(*d) or 1.0; nrm = (-d[1] / L, d[0] / L)
        ref = self.home or p
        if (ref[0] - q[1]) * nrm[0] + (ref[1] - q[2]) * nrm[1] < 0:        # stage on the side of the rogue's pad
            nrm = (-nrm[0], -nrm[1])
        self.X = (q[1], q[2]); self.S = (q[1] + nrm[0] * self.STAGE_M, q[2] + nrm[1] * self.STAGE_M)
        self.t_cross_plan = q[0]; self.sig = self._key(rc)
        return True

    def _at(self, f):
        a, b = self.path
        return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)

    @staticmethod
    def _remaining(tv, X):
        """Seconds until the target's carrot reaches the cruise point nearest X (None if passed)."""
        flw = tv.flw; t = 0.0
        for k in range(flw.k, len(flw.segs)):
            s = flw.segs[k]
            L = math.dist(s.a, s.b)
            start = flw.s if k == flw.k else 0.0
            sp = flw.cruise if s.kind == "horizontal" else fw.CLIMB_MS
            if s.kind == "horizontal":
                ab = (s.b[0] - s.a[0], s.b[1] - s.a[1]); l2 = ab[0] ** 2 + ab[1] ** 2
                f = max(0.0, min(1.0, ((X[0] - s.a[0]) * ab[0] + (X[1] - s.a[1]) * ab[1]) / l2))
                if math.dist((s.a[0] + ab[0] * f, s.a[1] + ab[1] * f), X) < 2.0:
                    return t + max(0.0, f * L - start) / sp if f * L >= start else None
            if s.kind == "dwell":
                t += max(0.0, s.dur - start)
            else:
                t += max(0.0, L - start) / sp
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=os.path.expanduser("~/skymind_recovery/utm_runs/latest"))
    ap.add_argument("--rogue", default=None, help="DEMO: fly PX4 instance 5 as an unregistered drone across this drone's route")
    ap.add_argument("--rogue-alt", type=float, default=None, help="default: the target's approved layer")
    ap.add_argument("--demo-ctl", default=None, help="DEMO: JSON control file (late take-offs, rogue) read while running")
    ap.add_argument("--late", action="append", help="DEMO: SERIAL:SECONDS late take-off")
    a, _ = ap.parse_known_args(argv)
    rclpy.init()
    node = Fleet(a)

    def stop(*_):
        node.shutdown()
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.shutdown()
        # keep streaming nothing; PX4 Land is active. Give the commands time to go out.
        t_end = time.time() + 1.0
        while time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
