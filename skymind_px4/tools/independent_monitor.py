#!/usr/bin/env python3
"""SkyMind independent PX4 monitor (READ-ONLY, subscribe-only): arming/nav/failsafe/landed transitions, command acks,
altitude and horizontal-motion extremes per drone, from PX4 telemetry (estimator values). Usage: independent_monitor.py OUT.json SECONDS
First used in ground test attempt 2 (2026-11-26)."""
# READ-ONLY independent monitor (subscribe-only): arming/nav/failsafe transitions + altitude/velocity extremes per drone
import sys, time, json, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from px4_msgs.msg import VehicleLocalPosition, VehicleStatus, VehicleLandDetected, VehicleCommandAck
Q = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=50)
rclpy.init(); n = Node("skymind_independent_monitor")
assert not [p for p in n.publishers if p.topic_name not in ("/rosout", "/parameter_events")]
t0 = time.time(); out = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "drones": {}}
st = {}
for d, ns in ((1, "/fmu"), (2, "/uav_1/fmu")):
    s = st[d] = dict(z0=None, max_rise=0.0, max_hspeed=0.0, max_hdisp=0.0, xy0=None, events=[], last=None, last_land=None, acks=[], pos_n=0)
    def on_pos(m, s=s):
        s["pos_n"] += 1
        if s["z0"] is None: s["z0"], s["xy0"] = m.z, (m.x, m.y)
        s["max_rise"] = max(s["max_rise"], s["z0"] - m.z)
        s["max_hspeed"] = max(s["max_hspeed"], (m.vx ** 2 + m.vy ** 2) ** 0.5)
        s["max_hdisp"] = max(s["max_hdisp"], ((m.x - s["xy0"][0]) ** 2 + (m.y - s["xy0"][1]) ** 2) ** 0.5)
    def on_st(m, s=s):
        cur = (int(m.arming_state), int(m.nav_state), bool(m.failsafe))
        if cur != s["last"]:
            s["events"].append((round(time.time() - t0, 2), f"arming={cur[0]} nav={cur[1]} failsafe={cur[2]}")); s["last"] = cur
    def on_land(m, s=s):
        if bool(m.landed) != s["last_land"]:
            s["events"].append((round(time.time() - t0, 2), f"landed={bool(m.landed)}")); s["last_land"] = bool(m.landed)
    def on_ack(m, s=s):
        s["acks"].append((round(time.time() - t0, 2), int(m.command), int(m.result), int(m.target_system)))
    n.create_subscription(VehicleLocalPosition, f"{ns}/out/vehicle_local_position_v1", on_pos, Q)
    n.create_subscription(VehicleStatus, f"{ns}/out/vehicle_status_v5", on_st, Q)
    n.create_subscription(VehicleLandDetected, f"{ns}/out/vehicle_land_detected", on_land, Q)
    n.create_subscription(VehicleCommandAck, f"{ns}/out/vehicle_command_ack_v2", on_ack, Q)
dur = float(sys.argv[2])
while time.time() - t0 < dur: rclpy.spin_once(n, timeout_sec=0.02)
for d in (1, 2):
    s = st[d]; out["drones"][d] = {k: s[k] for k in ("max_rise", "max_hspeed", "max_hdisp", "events", "acks", "pos_n")}
json.dump(out, open(sys.argv[1], "w"), indent=1); n.destroy_node(); rclpy.shutdown()
