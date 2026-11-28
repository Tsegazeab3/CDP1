"""
Test fixture: a REAL SkyMindController (production code) with injected PX4 telemetry and a simulated clock.
Publishers are replaced by recorders - nothing is sent over DDS. Used by Level-2 supervisor tests.
"""
import math
import os
import sys

os.environ.setdefault("ROS_DOMAIN_ID", "201")
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import rclpy  # noqa: E402
from px4_msgs.msg import VehicleLandDetected, VehicleLocalPosition, VehicleStatus  # noqa: E402

import kinematic_sil as ks  # noqa: E402  (SimClock + clock installer)
import skymind_controller as sc  # noqa: E402

ks._install_clock(sc)
CLOCK = ks.CLOCK
R_EARTH = 6378137.0
LAT0, LON0 = 47.397742, 8.545594


class Recorder:
    def __init__(self):
        self.msgs = []

    def __call__(self, msg):
        self.msgs.append((CLOCK.t, msg))


class Harness:
    """Holds a node plus helpers to drive its telemetry. Positions/velocities are given in the SHARED frame."""

    def __init__(self, coordination="cpa", priority=1, scenario="xcross", authorize=True, spawn2=None,
                 quiet=True, logger=None):
        if quiet:
            sc.say = lambda *a, **k: None
        sc.apply_scenario(scenario, priority, coordination)
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = sc.SkyMindController(authorize=authorize, logger=logger)
        self.node.timer.cancel()
        self.node._stdin_is_tty = lambda: True
        self.auth_line = sc.AUTH_TOKEN + "\n"
        self.node._read_operator_line = lambda: self.auth_line
        self.origin = {1: (0.0, 0.0), 2: tuple(spawn2) if spawn2 else sc.NOMINAL_START_NE[2]}
        self.rec = {}
        for u in self.node.uavs:
            self.rec[u.id] = dict(cmd=Recorder(), sp=Recorder(), mode=Recorder())
            u.pub_cmd.publish = self.rec[u.id]["cmd"]
            u.pub_sp.publish = self.rec[u.id]["sp"]
            u.pub_mode.publish = self.rec[u.id]["mode"]
        self.status = {1: dict(armed=False, nav=VehicleStatus.NAVIGATION_STATE_AUTO_LOITER),
                       2: dict(armed=False, nav=VehicleStatus.NAVIGATION_STATE_AUTO_LOITER)}
        self.kin = {1: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 2: ((*self.origin[2], 0.0), (0.0, 0.0, 0.0))}
        self.vel_valid = {1: True, 2: True}

    # ---- telemetry injection ----
    def set_kin(self, uid, pos_shared, vel=(0.0, 0.0, 0.0)):
        """Place a drone. This is a test teleport, so the production position-jump detector's history is reset
        (otherwise it would - correctly - flag the jump as contradictory telemetry)."""
        self.kin[uid] = (tuple(pos_shared), tuple(vel))
        for u in self.node.uavs:
            if u.id == uid:
                u._prev_xyz = None

    def feed(self, uid=None, landed=None):
        for u in self.node.uavs:
            if uid is not None and u.id != uid:
                continue
            o = self.origin[u.id]
            (p, v) = self.kin[u.id]
            m = VehicleLocalPosition()
            m.x, m.y, m.z = p[0] - o[0], p[1] - o[1], p[2]
            m.vx, m.vy, m.vz = v
            m.xy_valid = m.z_valid = True
            m.v_xy_valid = m.v_z_valid = self.vel_valid[u.id]
            m.xy_global = m.z_global = True
            m.ref_lat = LAT0 + math.degrees(o[0] / R_EARTH)
            m.ref_lon = LON0 + math.degrees(o[1] / (R_EARTH * math.cos(math.radians(LAT0))))
            m.ref_alt = 488.0
            m.heading = 0.0
            u._on_pos(m)
            st = VehicleStatus()
            st.arming_state = (VehicleStatus.ARMING_STATE_ARMED if self.status[u.id]["armed"]
                               else VehicleStatus.ARMING_STATE_DISARMED)
            st.nav_state = self.status[u.id]["nav"]
            st.pre_flight_checks_pass = True
            u._on_status(st)
            ld = VehicleLandDetected()
            ld.landed = (p[2] > -0.05) if landed is None else landed
            u._on_land(ld)

    def advance(self, dt=0.1, ticks=1, feed=True):
        for _ in range(ticks):
            CLOCK.t += dt
            if feed:
                self.feed()
            self.node.tick()

    # ---- jump straight into ROUTE (frames, routes and analysis done by PRODUCTION code) ----
    def to_route(self):
        n = self.node
        self.feed()
        n._finish_init(CLOCK.t)
        assert n.state == "AWAIT_AUTH", n.state
        for u in n.uavs:
            u.reported["armed"] = True
            u.reported["offboard"] = True
            u.was_airborne = True
            u.hold_point = u.takeoff_target
            u.coord = "FREE"
            self.status[u.id] = dict(armed=True, nav=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
            p = u.takeoff_target
            self.set_kin(u.id, p)
            u.snap_carrot(p)
        n.streaming = True
        n.set_state("ROUTE")
        self.feed()
        return self

    def low_high(self):
        u1, u2 = self.node.uavs
        return (u2, u1) if sc.PRIORITY_UAV == 1 else (u1, u2)

    def destroy(self):
        self.node.destroy_node()


ALT = -3.0   # cruise z (NED) in the shared frame for xcross (ground at 0)
