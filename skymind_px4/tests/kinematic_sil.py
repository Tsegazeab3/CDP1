#!/usr/bin/env python3
"""
SkyMind - kinematic Software-In-the-Loop harness (OFFLINE, no PX4, no Gazebo, nothing flies).

Purpose
    Run the REAL, unmodified SkyMindController class (skymind_controller.py) end to end
    (INIT -> ... -> DONE) against a simplified PX4-like vehicle model, on a simulated clock.
    This exercises the controller's actual decision logic (CPA supervisor, intersection
    coordinator, separation guard, stall/leg timeouts, landing) - which the previous
    "regression suite" never did.

What this is NOT
    It is not a flight test. The vehicle model is a first-order position loop with velocity and
    acceleration limits, not PX4's real cascaded controller + multicopter dynamics. Results here
    predict controller *logic* behaviour; only Gazebo/PX4 SITL runs count as experimental evidence.

Isolation
    * Every controller publisher is replaced by an in-process function: no DDS publish ever happens.
    * The ROS node is created in a private, localhost-only ROS domain anyway.
    * The controller's `time` module reference is replaced by a simulated clock.

Usage
    python3 tests/kinematic_sil.py --coordination cpa --priority 1
    python3 tests/kinematic_sil.py --coordination none --log-dir /tmp/runs
    python3 tests/kinematic_sil.py --spawn2 3,0          # wrong spawn -> controller must refuse to fly
"""
import argparse
import csv
import math
import os
import random
import sys
import types

os.environ.setdefault("ROS_DOMAIN_ID", "201")
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
sys.path.insert(0, WS)

import rclpy  # noqa: E402
from px4_msgs.msg import (VehicleCommand, VehicleCommandAck, VehicleLandDetected,  # noqa: E402
                          VehicleLocalPosition, VehicleStatus)


# --------------------------------------------------------------------------- simulated clock
class SimClock:
    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t


CLOCK = SimClock()
SIMT = {"t": 1000.0}        # vehicle-side simulation time (differs from CLOCK.t when --rtf != 1 and the controller uses wall time)


def _install_clock(mod):
    shim = types.SimpleNamespace(**{k: getattr(__import__("time"), k) for k in ("sleep", "time", "perf_counter")})
    shim.monotonic = CLOCK.monotonic
    mod.time = shim


# --------------------------------------------------------------------------- vehicle model
NAN_F = float("nan")
R_EARTH = 6378137.0
LAT0, LON0, ALT0 = 47.397742, 8.545594, 488.0


class FakePX4:
    """Simplified PX4 vehicle: shared-frame truth, own local origin, Offboard tracking, plus the PX4 behaviours the
    ground test depends on (transcribed from PX4 source, see skymind_recovery/reports/GROUND_HOLD_DESIGN.md):
      * mc_pos_control takeoff state machine: ready_for_takeoff -> (want_takeoff) -> flight, ZERO thrust before takeoff;
        want_takeoff = setpoint fresh and (sp.z < ESTIMATED z  or  sp.vz < 0)
      * barometric estimator drift (estimate z = true z + drift) - optional, per drone
      * land detector: "not landed" once a takeoff has started; non-forced DISARM refused (TEMPORARILY_REJECTED) when not landed
      * AUTO_LAND -> land -> landed again -> auto-disarm (COM_DISARM_LAND)"""

    XY_P = 0.95          # PX4 MPC_XY_P
    Z_P = 1.0            # PX4 MPC_Z_P
    VEL_TAU = 0.25       # velocity-loop first-order time constant (s)
    XY_VMAX = 5.0
    Z_VMAX_UP, Z_VMAX_DN = 3.0, 1.5
    ACC_MAX = 4.0
    LAND_SPEED = 0.7
    AUTO_DISARM_S = 2.0          # COM_DISARM_LAND (live 2.0)
    PRFLT_DISARM_S = 11.0        # COM_SPOOLUP_TIME + COM_DISARM_PRFLT (live 1.0 + 10.0), from arming, any mode

    def __init__(self, sys_id, origin_ne, rng, noise):
        self.sys_id = sys_id
        self.origin = (origin_ne[0], origin_ne[1], 0.0)   # local origin in shared frame
        self.p = list(self.origin)                        # truth, shared NED
        self.v = [0.0, 0.0, 0.0]
        self.armed = False
        self.was_armed = False
        self.arm_t = None
        self.taken_off_since_arm = False
        self.deny_arm = 0            # fault injection: deny this many ARM commands
        self.refuse_disarm = 0       # fault injection: refuse this many DISARM commands even when landed
        self.drift_rate = 0.0        # estimator z drift rate (m/s, NED: + = estimate sinks below truth)
        self.est_drift = 0.0
        self.sp_vel = None
        self.tko = "disarmed"        # PX4 TakeoffState: disarmed | ready | flight
        self.ground_t = None         # time on the ground while in flight state (land detection)
        self.log = []                # (t, what) - command/mode history for ordering assertions
        self.nav = VehicleStatus.NAVIGATION_STATE_AUTO_LOITER
        self.sp_local = None
        self.sp_t = -1e9
        self.max_sp_gap = 0.0                     # largest gap between setpoints received while armed (s)
        self.offboard_hb_t = -1e9
        self.landed_since = None
        self.rng, self.noise = rng, noise
        self.ref_lat = LAT0 + math.degrees(origin_ne[0] / R_EARTH)
        self.ref_lon = LON0 + math.degrees(origin_ne[1] / (R_EARTH * math.cos(math.radians(LAT0))))

    # ---- commands from the controller ----
    def on_setpoint(self, msg, t):
        if self.armed and self.sp_t > 0:
            self.max_sp_gap = max(self.max_sp_gap, t - self.sp_t)
        self.sp_local = tuple(float(x) for x in msg.position)
        self.sp_vel = tuple(float(x) for x in msg.velocity)
        self.sp_t = t

    def on_mode(self, msg, t):
        self.offboard_hb_t = t

    def on_command(self, msg, t):
        """Returns ack result."""
        A = VehicleCommandAck
        if msg.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM:
            if msg.param1 > 0.5:
                if self.deny_arm > 0:
                    self.deny_arm -= 1
                    self.log.append((t, "ARM_DENIED"))
                    return A.VEHICLE_CMD_RESULT_DENIED
                if self.landed():
                    if not self.armed:
                        self.arm_t, self.taken_off_since_arm = t, False
                        self.log.append((t, f"ARMED nav={self.nav}"))
                    self.armed = True
                    self.was_armed = True
                    self.landed_since = t
                    return A.VEHICLE_CMD_RESULT_ACCEPTED
                return A.VEHICLE_CMD_RESULT_DENIED
            if self.landed() and self.refuse_disarm > 0:
                self.refuse_disarm -= 1
                self.log.append((t, "DISARM_REFUSED (injected)"))
                return A.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED
            if self.landed():
                if self.armed:
                    self.log.append((t, "DISARMED (command)"))
                self.armed = False
                return A.VEHICLE_CMD_RESULT_ACCEPTED
            self.log.append((t, "DISARM_REFUSED (not landed)"))
            return A.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED     # PX4: "Disarming denied: not landed"
        if msg.command == VehicleCommand.VEHICLE_CMD_DO_SET_MODE:
            if t - self.sp_t < 0.5 and t - self.offboard_hb_t < 0.5:   # allowed armed OR disarmed (PX4 rule)
                if self.nav != VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                    self.log.append((t, f"OFFBOARD armed={self.armed}"))
                self.nav = VehicleStatus.NAVIGATION_STATE_OFFBOARD
                return A.VEHICLE_CMD_RESULT_ACCEPTED
            return A.VEHICLE_CMD_RESULT_DENIED
        if msg.command == VehicleCommand.VEHICLE_CMD_NAV_LAND:
            if self.armed:
                if self.nav != VehicleStatus.NAVIGATION_STATE_AUTO_LAND:
                    self.log.append((t, "AUTO_LAND"))
                self.nav = VehicleStatus.NAVIGATION_STATE_AUTO_LAND
                return A.VEHICLE_CMD_RESULT_ACCEPTED
            return A.VEHICLE_CMD_RESULT_DENIED
        return A.VEHICLE_CMD_RESULT_UNSUPPORTED

    # ---- physics ----
    def altitude(self):
        return -self.p[2]

    def landed(self):
        """Land detector: after a takeoff started (flight state) PX4 reports NOT landed until it detects landing."""
        if self.tko == "flight":
            return False
        return self.altitude() < 0.05 and math.hypot(*self.v) < 0.3

    def est_z(self):
        return self.p[2] + self.est_drift

    def want_takeoff(self, t):
        """PX4 mc_pos_control (Offboard): armed, setpoint fresh (< 1 s) and sp.z above the ESTIMATE or sp.vz upward."""
        if not (self.armed and self.sp_local is not None and t - self.sp_t < 1.0):
            return False
        spz = self.sp_local[2] + self.origin[2] if math.isfinite(self.sp_local[2]) else NAN_F
        vz = self.sp_vel[2] if self.sp_vel is not None else NAN_F
        return (math.isfinite(spz) and spz < self.est_z()) or (math.isfinite(vz) and vz < 0.0)

    def step(self, dt, t):
        vd = [0.0, 0.0, 0.0]
        self.est_drift += self.drift_rate * dt
        # PX4 takeoff state machine
        if not self.armed:
            self.tko = "disarmed"
        elif self.tko == "disarmed":
            self.tko = "ready"
        if (self.tko == "ready" and self.nav == VehicleStatus.NAVIGATION_STATE_OFFBOARD and self.want_takeoff(t)):
            self.tko = "flight"
            self.taken_off_since_arm = True
            self.log.append((t, "TAKEOFF_DETECTED"))
        if self.armed and self.tko == "flight" and self.nav == VehicleStatus.NAVIGATION_STATE_OFFBOARD \
                and self.sp_local is not None:
            if t - self.sp_t > 0.5:   # PX4 offboard loss failsafe -> hold (we just hover)
                self.nav = VehicleStatus.NAVIGATION_STATE_AUTO_LOITER
            sp = [self.sp_local[i] + self.origin[i] for i in range(3)]
            est = [self.p[0], self.p[1], self.est_z()]          # PX4 controls the ESTIMATE to the setpoint
            e = [(sp[i] - est[i]) if math.isfinite(sp[i]) else 0.0 for i in range(3)]
            vd = [self.XY_P * e[0], self.XY_P * e[1], self.Z_P * e[2]]
            if not math.isfinite(sp[2]) and self.sp_vel is not None and math.isfinite(self.sp_vel[2]):
                vd[2] = self.sp_vel[2]
            h = math.hypot(vd[0], vd[1])
            if h > self.XY_VMAX:
                vd[0] *= self.XY_VMAX / h
                vd[1] *= self.XY_VMAX / h
            vd[2] = max(-self.Z_VMAX_UP, min(self.Z_VMAX_DN, vd[2]))
        elif self.armed and self.nav == VehicleStatus.NAVIGATION_STATE_AUTO_LAND:
            vd = [0.0, 0.0, self.LAND_SPEED]
        # (armed but tko == ready: PX4 forces zero thrust -> vd stays 0, vehicle stays on the ground)
        a = [(vd[i] - self.v[i]) / self.VEL_TAU for i in range(3)]
        an = math.sqrt(sum(x * x for x in a))
        if an > self.ACC_MAX:
            a = [x * self.ACC_MAX / an for x in a]
        if not self.armed:
            a = [-self.v[i] / self.VEL_TAU for i in range(3)]
        for i in range(3):
            self.v[i] += a[i] * dt
            self.p[i] += self.v[i] * dt
        if self.p[2] > 0.0:   # ground
            self.p[2] = 0.0
            self.v[2] = min(self.v[2], 0.0)
            self.v[0] *= 0.5
            self.v[1] *= 0.5
        # land detection from the flight state: on the ground and still for 0.5 s (e.g. at the end of AUTO_LAND)
        if self.tko == "flight":
            if self.altitude() < 0.05 and math.hypot(*self.v) < 0.3 and self.nav == VehicleStatus.NAVIGATION_STATE_AUTO_LAND:
                self.ground_t = self.ground_t if self.ground_t is not None else t
                if t - self.ground_t >= 0.5:
                    self.tko = "ready" if self.armed else "disarmed"
                    self.log.append((t, "LANDING_DETECTED"))
            else:
                self.ground_t = None
        if self.landed():
            if self.landed_since is None:
                self.landed_since = t
            if self.armed and self.taken_off_since_arm and t - self.landed_since >= self.AUTO_DISARM_S:
                self.armed = False
                self.log.append((t, "DISARMED (landed)"))
        else:
            self.landed_since = None
            if self.armed:
                self.taken_off_since_arm = True
        # PX4 Commander pre-takeoff auto-disarm: from arming, in any mode, unless a takeoff was detected
        if self.armed and not self.taken_off_since_arm and self.arm_t is not None \
                and t - self.arm_t >= self.PRFLT_DISARM_S:
            self.armed = False
            self.log.append((t, "DISARMED (preflight inaction)"))

    # ---- telemetry to the controller ----
    def msg_pos(self):
        m = VehicleLocalPosition()
        n = self.noise
        m.x = self.p[0] - self.origin[0] + self.rng.gauss(0, n * 0.3)
        m.y = self.p[1] - self.origin[1] + self.rng.gauss(0, n * 0.3)
        m.z = self.est_z() - self.origin[2] + self.rng.gauss(0, n * 0.3)
        m.vx = self.v[0] + self.rng.gauss(0, n)
        m.vy = self.v[1] + self.rng.gauss(0, n)
        m.vz = self.v[2] + self.rng.gauss(0, n)
        m.heading = 0.0
        m.xy_valid = m.z_valid = True
        m.xy_global = m.z_global = True
        m.ref_lat, m.ref_lon, m.ref_alt = self.ref_lat, self.ref_lon, ALT0
        m.xy_reset_counter = m.z_reset_counter = 0
        return m

    def msg_status(self):
        m = VehicleStatus()
        m.arming_state = VehicleStatus.ARMING_STATE_ARMED if self.armed else VehicleStatus.ARMING_STATE_DISARMED
        m.nav_state = self.nav
        m.pre_flight_checks_pass = True
        m.failsafe = False
        return m

    def msg_land(self):
        m = VehicleLandDetected()
        m.landed = self.landed()
        return m


# --------------------------------------------------------------------------- harness
def run(argv=None):
    """Run one complete controller mission offline. Returns (summary, events, rows, node)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="xcross")
    ap.add_argument("--coordination", default="full", choices=["full", "cpa", "none", "tactical"])
    ap.add_argument("--allow-collision", action="store_true")
    ap.add_argument("--plan", default=None)
    ap.add_argument("--emergency", type=int, default=None)
    ap.add_argument("--priority", type=int, default=1)
    ap.add_argument("--cpa-shadow", action="store_true")
    ap.add_argument("--spawn2", default=None, help="ACTUAL Drone 2 spawn 'N,E' (default: scenario nominal)")
    ap.add_argument("--no-authorize", action="store_true", help="run without --authorize (pre-flight only)")
    ap.add_argument("--log-dir", default=None, help="also run the real RunLogger into this directory")
    ap.add_argument("--csv", default=None, help="write the harness truth log here")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.02, help="velocity telemetry noise sigma (m/s)")
    ap.add_argument("--vel-invalid-at", type=float, default=None, help="flag UAV2 velocity invalid from t (s)")
    ap.add_argument("--max-s", type=float, default=400.0)
    ap.add_argument("--rtf", type=float, default=1.0,
                    help="simulation real-time factor: vehicle (sim) time advances RTF x wall time (live: ~0.77-0.93)")
    ap.add_argument("--controller-clock", default="wall", choices=["wall", "sim"],
                    help="clock the controller reads: wall (current production behaviour) or simulation time (proposal)")
    ap.add_argument("--crash-at", type=float, default=None,
                    help="simulate a hard process kill at this time: stop without closing the run logger")
    ap.add_argument("--arm-only", action="store_true")
    ap.add_argument("--hold-s", type=float, default=15.0)
    ap.add_argument("--drop-acks", action="store_true", help="PX4 never sends command acknowledgements")
    ap.add_argument("--deny-arm", default=None, help="'ID:N' - PX4 denies the first N ARM commands of drone ID")
    ap.add_argument("--refuse-disarm", default=None, help="'ID:N' - PX4 refuses the first N DISARM commands of drone ID")
    ap.add_argument("--baro-drift", default=None,
                    help="'ID:RATE[,ID:RATE]' - estimator z drift in m/s (NED, + = estimate sinks; attempt 2 was D2 +)")
    ap.add_argument("--callback-fault-at", type=float, default=None,
                    help="UAV2 local-position callback raises from this time on (simulated controller bug)")
    ap.add_argument("--callback-fault-count", type=int, default=1, help="how many callbacks raise (0 = all)")
    ap.add_argument("--tick-fault-at", type=float, default=None,
                    help="selected controller state handlers raise on every tick from this time on")
    ap.add_argument("--tick-fault-handlers", default="_st_route",
                    help="comma list of handlers to break, e.g. _st_route,_st_abort (fault in the abort path itself)")
    ap.add_argument("--quiet", action="store_true", help="suppress controller console output")
    a = ap.parse_args(argv)

    import skymind_controller as sc
    _install_clock(sc)
    import skymind_logger
    if a.quiet:
        sc.say = lambda *args, **kw: None
    sc.apply_scenario(a.scenario, a.priority, a.coordination)
    sc.PLAN = None
    sc.EMERGENCY_UAV = a.emergency
    if a.plan:
        sc.load_plan(a.plan)

    rng = random.Random(a.seed)
    starts = dict(sc.NOMINAL_START_NE)
    if a.spawn2:
        starts[2] = tuple(float(x) for x in a.spawn2.split(","))
    px4 = {1: FakePX4(1, starts[1], rng, a.noise), 2: FakePX4(2, starts[2], rng, a.noise)}
    for i in sorted(starts):
        if i > 2:
            px4[i] = FakePX4(i, starts[i], rng, a.noise)          # N-drone scenarios (x4, plus4)

    if not rclpy.ok():
        rclpy.init(args=None)
    logger = None
    if a.log_dir:
        logger = skymind_logger.RunLogger(a.log_dir, dict(scenario=a.scenario, coordination=a.coordination,
                                                          priority=a.priority, run_label=f"SIL-seed{a.seed}"),
                                          sc.config_snapshot(), clock=CLOCK.monotonic,
                                          source="kinematic SIL harness (offline model - NOT Gazebo/PX4)")
    node = sc.SkyMindController(arm_only=a.arm_only, hold_s=a.hold_s, cpa_shadow=a.cpa_shadow,
                                authorize=not a.no_authorize, logger=logger,
                                **({'allow_collision': True} if a.allow_collision else {}))
    if a.deny_arm:
        i, n = (int(x) for x in a.deny_arm.split(":"))
        px4[i].deny_arm = n
    if a.refuse_disarm:
        i, n = (int(x) for x in a.refuse_disarm.split(":"))
        px4[i].refuse_disarm = n
    if a.baro_drift:
        for item in a.baro_drift.split(","):
            i, r = item.split(":")
            px4[int(i)].drift_rate = float(r)
    if a.tick_fault_at is not None:
        for hname in a.tick_fault_handlers.split(","):
            real = getattr(node, hname)

            def faulty(now, _real=real, _h=hname):
                if CLOCK.t - t0 >= a.tick_fault_at:
                    raise RuntimeError(f"injected control-tick fault in {_h} (test)")
                return _real(now)
            setattr(node, hname, faulty)
    cb_faults = {"left": a.callback_fault_count}
    node.timer.cancel()
    # OFFLINE ONLY: the typed authorisation is simulated. A real run always needs the operator to type it.
    node._stdin_is_tty = lambda: True
    node._read_operator_line = lambda: sc.AUTH_TOKEN + "\n"

    pending_acks = []
    for u in node.uavs:
        fp = px4[u.id]

        def _cmd(msg, fp=fp, u=u):
            res = fp.on_command(msg, SIMT["t"])
            if a.drop_acks:
                return
            ack = VehicleCommandAck()
            ack.command, ack.result = msg.command, res
            pending_acks.append((CLOCK.t + 0.05, u, ack))
        u.pub_cmd.publish = _cmd
        u.pub_sp.publish = lambda msg, fp=fp: fp.on_setpoint(msg, SIMT["t"])
        u.pub_mode.publish = lambda msg, fp=fp: fp.on_mode(msg, SIMT["t"])

    # deliver telemetry through the SAME guarded callbacks the ROS subscriptions use (DroneHandler._guard)
    cb = {u.id: dict(pos=u._guard(u._on_pos, "local_position"), status=u._guard(u._on_status, "vehicle_status"),
                     land=u._guard(u._on_land, "land_detected"), ack=u._guard(u._on_ack, "command_ack"))
          for u in node.uavs}
    rows, events = [], []
    min_sep = (1e9, None)
    PHYS_DT, TELEM_EVERY = 0.01, 2   # 100 Hz physics, 50 Hz telemetry (sim time); control 10 Hz on WALL time
    k = 0
    last_coord = {i: None for i in px4}
    t0 = CLOCK.t
    SIMT["t"] = t0          # vehicle (simulation) time; CLOCK.t is what the controller reads
    wall = t0
    next_tick = t0 + 0.1    # the controller's ROS timer fires on WALL time (10 Hz)
    crashed = False
    while not node.finished and CLOCK.t - t0 < a.max_s:
        if a.crash_at is not None and CLOCK.t - t0 >= a.crash_at:
            crashed = True
            break
        for fp in px4.values():
            fp.step(PHYS_DT, SIMT["t"])
        SIMT["t"] += PHYS_DT
        wall += PHYS_DT / a.rtf
        CLOCK.t = SIMT["t"] if a.controller_clock == "sim" else wall
        k += 1
        for item in [x for x in pending_acks if x[0] <= CLOCK.t]:
            pending_acks.remove(item)
            cb[item[1].id]["ack"](item[2])
        if k % TELEM_EVERY == 0:
            for u in node.uavs:
                m = px4[u.id].msg_pos()
                if a.vel_invalid_at is not None and u.id == 2 and CLOCK.t - t0 >= a.vel_invalid_at:
                    m.v_xy_valid = False
                else:
                    m.v_xy_valid = m.v_z_valid = True
                if (a.callback_fault_at is not None and u.id == 2 and CLOCK.t - t0 >= a.callback_fault_at
                        and (a.callback_fault_count == 0 or cb_faults["left"] > 0)):
                    cb_faults["left"] -= 1
                    m = None            # the controller's callback will raise on this (AttributeError)
                cb[u.id]["pos"](m)
        if k % 10 == 0:
            for u in node.uavs:
                cb[u.id]["status"](px4[u.id].msg_status())
                cb[u.id]["land"](px4[u.id].msg_land())
        if wall >= next_tick - 1e-9:
            next_tick += 0.1
            node.tick()
            p1, p2 = px4[1].p, px4[2].p
            sep = math.dist(p1, p2)
            if (px4[1].altitude() > 0.5 or px4[2].altitude() > 0.5) and sep < min_sep[0]:
                min_sep = (sep, CLOCK.t - t0)
            if len(px4) > 2:                                       # N drones: minimum over every pair
                ids = sorted(px4)
                for x in range(len(ids)):
                    for y in range(x + 1, len(ids)):
                        A, B = px4[ids[x]], px4[ids[y]]
                        d = math.dist(A.p, B.p)
                        if (A.altitude() > 0.5 or B.altitude() > 0.5) and d < min_sep[0]:
                            min_sep = (d, CLOCK.t - t0)
            r = node.last_cpa_res
            for u in node.uavs:
                if u.coord != last_coord[u.id]:
                    events.append((round(CLOCK.t - t0, 1), node.state, u.tag, u.coord))
                    last_coord[u.id] = u.coord
            rows.append(dict(
                t=round(CLOCK.t - t0, 2), state=node.state,
                n1=p1[0], e1=p1[1], alt1=-p1[2], n2=p2[0], e2=p2[1], alt2=-p2[2],
                sep=sep, coord1=node.uavs[0].coord, coord2=node.uavs[1].coord,
                hold1=node.uavs[0].cpa_holding, hold2=node.uavs[1].cpa_holding,
                wp1=node.uavs[0].wp_idx, wp2=node.uavs[1].wp_idx,
                cpa_d=getattr(r, "d_cpa", float("nan")), cpa_t=getattr(r, "t_cpa", float("nan")),
                v_close=getattr(r, "closing_speed", float("nan")),
                conflict=getattr(r, "conflict_predicted", ""),
                **{f"{c}{i}": v for i in sorted(px4) if i > 2 for c, v in
                   (("n", px4[i].p[0]), ("e", px4[i].p[1]), ("alt", -px4[i].p[2]), ("coord", node.uavs[i - 1].coord))},
            ))
    log_summary = logger.close(node) if (logger and not crashed) else None
    if a.csv and rows:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    route_rows = [r for r in rows if r["state"] == "ROUTE"]
    summary = dict(
        final_state=node.state, exit_code=node.exit_code, sim_time_s=round(CLOCK.t - t0, 1),
        vehicle_sim_time_s=round(SIMT["t"] - t0, 1), wall_time_s=round(wall - t0, 1),
        true_min_airborne_sep_m=round(min_sep[0], 3), min_sep_at_s=None if min_sep[1] is None else round(min_sep[1], 1),
        route_phase_s=round(route_rows[-1]["t"] - route_rows[0]["t"], 1) if route_rows else None,
        cpa_trips=node.cpa_trips, guard_trips=node.guard_trips, guard_would_trip=node.guard_would_trip,
        logger_run_dir=logger.run_dir if logger else None,
        max_setpoint_gap_s=[round(px4[i].max_sp_gap, 3) for i in sorted(px4)],
        ever_armed=[px4[i].was_armed for i in sorted(px4)],
        armed_at_end=[px4[i].armed for i in sorted(px4)],
        alt_at_end=[round(px4[i].altitude(), 3) for i in sorted(px4)],
        max_alt=[round(max(r["alt1"] for r in rows), 3) if rows else 0.0,
                 round(max(r["alt2"] for r in rows), 3) if rows else 0.0],
        px4_log={1: [(round(t - t0, 2), w) for t, w in px4[1].log], 2: [(round(t - t0, 2), w) for t, w in px4[2].log]},
        fault_count=node.fault_count, emergency=node.emergency,
        states_seen=sorted({r["state"] for r in rows}),
    )
    node.destroy_node()
    return summary, events, rows, node, log_summary


if __name__ == "__main__":
    s, ev, *_ = run(sys.argv[1:])
    print("\n================ SIL SUMMARY (kinematic model - NOT flight evidence) ================")
    for k_, v_ in s.items():
        print(f"  {k_:24s} {v_}")
    print("---------------- coordination-state changes ----------------")
    for e in ev:
        print("  ", e)
