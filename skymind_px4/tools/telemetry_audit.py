#!/usr/bin/env python3
"""
SkyMind read-only telemetry audit (SUBSCRIBE ONLY - this script creates no publishers and sends nothing to PX4).

Samples both drones for N seconds and reports, per drone and per topic: message rate, gaps, PX4-timestamp
progression, validity flags, position/velocity statistics, land detection, arming/nav/failsafe state.

    python3 tools/telemetry_audit.py [--seconds 10] [--json out.json]
"""
import argparse
import json
import math
import statistics
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from px4_msgs.msg import VehicleCommandAck, VehicleLandDetected, VehicleLocalPosition, VehicleStatus

QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                 history=HistoryPolicy.KEEP_LAST, depth=10)
DRONES = {1: "/fmu", 2: "/uav_1/fmu"}
TOPICS = {"pos": ("out/vehicle_local_position_v1", VehicleLocalPosition),
          "status": ("out/vehicle_status_v5", VehicleStatus),
          "land": ("out/vehicle_land_detected", VehicleLandDetected),
          "ack": ("out/vehicle_command_ack_v2", VehicleCommandAck)}


class Audit(Node):
    def __init__(self):
        super().__init__("skymind_telemetry_audit")
        self.data = {d: {k: [] for k in TOPICS} for d in DRONES}
        for d, ns in DRONES.items():
            for k, (t, typ) in TOPICS.items():
                self.create_subscription(typ, f"{ns}/{t}", lambda m, d=d, k=k: self.data[d][k].append(
                    (time.monotonic(), m)), QOS)


def summarise(samples, now_end, dur):
    if not samples:
        return {"count": 0}
    t = [s[0] for s in samples]
    gaps = [b - a for a, b in zip(t, t[1:])]
    px4 = [int(s[1].timestamp) for s in samples]
    return {"count": len(samples), "rate_hz": round(len(samples) / dur, 1),
            "max_gap_s": round(max(gaps), 3) if gaps else None,
            "age_at_end_s": round(now_end - t[-1], 3),
            "px4_ts_monotonic": all(b > a for a, b in zip(px4, px4[1:])),
            "px4_ts_span_s": round((px4[-1] - px4[0]) / 1e6, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rclpy.init()
    n = Audit()
    # ROS creates /rosout and /parameter_events publishers for every node; anything else is forbidden here.
    pubs = [p.topic_name for p in n.publishers if p.topic_name not in ("/rosout", "/parameter_events")]
    assert not pubs, f"audit must not publish: {pubs}"
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        rclpy.spin_once(n, timeout_sec=0.05)
    end = time.monotonic()
    report = {}
    for d in DRONES:
        r = {k: summarise(v, end, a.seconds) for k, v in n.data[d].items()}
        P = [m for _, m in n.data[d]["pos"]]
        if P:
            last = P[-1]
            r["pos_last"] = {k: round(float(getattr(last, k)), 4) for k in
                             ("x", "y", "z", "vx", "vy", "vz", "heading")}
            r["pos_last"].update({k: bool(getattr(last, k)) for k in
                                  ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid", "xy_global", "z_global")})
            r["pos_last"].update(ref_lat=float(last.ref_lat), ref_lon=float(last.ref_lon), ref_alt=float(last.ref_alt),
                                 xy_reset_counter=int(last.xy_reset_counter), z_reset_counter=int(last.z_reset_counter))
            r["validity_all_samples"] = {k: all(bool(getattr(m, k)) for m in P)
                                         for k in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")}
            r["pos_spread_m"] = round(max(math.dist((m.x, m.y, m.z), (P[0].x, P[0].y, P[0].z)) for m in P), 4)
            sp = [math.sqrt(m.vx ** 2 + m.vy ** 2 + m.vz ** 2) for m in P]
            r["speed_mean_max_ms"] = (round(statistics.mean(sp), 4), round(max(sp), 4))
        S = [m for _, m in n.data[d]["status"]]
        if S:
            r["status_values"] = {k: sorted({int(getattr(m, k)) for m in S}) for k in
                                  ("system_id", "arming_state", "nav_state")}
            r["status_values"].update(failsafe=sorted({bool(m.failsafe) for m in S}),
                                      pre_flight_checks_pass=sorted({bool(m.pre_flight_checks_pass) for m in S}),
                                      gcs_connection_lost=sorted({bool(getattr(m, "gcs_connection_lost", False)) for m in S}))
        L = [m for _, m in n.data[d]["land"]]
        if L:
            r["land_values"] = {k: sorted({bool(getattr(m, k)) for m in L}) for k in
                                ("landed", "maybe_landed", "ground_contact", "freefall")}
        report[f"drone{d}"] = r
    n.destroy_node()
    rclpy.shutdown()
    print(json.dumps(report, indent=1))
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
