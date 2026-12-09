#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SKYMIND - central controller for two PX4 SITL quadcopters (ROS 2 Jazzy, Gazebo Harmonic).  v2

One ROS 2 node (SkyMindController) owns two DroneHandler objects:
    Drone 1 : namespace /fmu          , MAVLink system id 1
    Drone 2 : namespace /uav_1/fmu    , MAVLink system id 2

Full mission:
    INIT -> PRESTREAM -> ARMING -> OFFBOARD -> TAKEOFF -> ROUTE -> LANDING -> DISARMING -> DONE
ARM-ONLY test (no takeoff, no route):
    INIT -> PRESTREAM -> ARMING -> OFFBOARD -> ARM_HOLD -> DISARMING -> DONE
Any state after INIT may fall into ABORT (hold, land / disarm). INIT problems end in FAILED.

Usage:
    python3 skymind_controller.py                      # full mission
    python3 skymind_controller.py --arm-only           # connect, check, frame, Offboard, arm, hold, disarm
    python3 skymind_controller.py --arm-only --hold-s 30

Coordinate conventions
    PX4 local frame is NED (z negative = up). Each PX4 instance has its OWN local origin
    (horizontal AND vertical). All mission logic runs in one SHARED NED frame = Drone 1's local frame:
        shared = local + (off_n, off_e, off_d)
    The offsets of Drone 2 are measured at start-up from the EKF origins (ref_lat/ref_lon/ref_alt) and
    cross-checked against the known spawn geometry. No setpoint is ever commanded below the ground
    reference (shared z > ground_d is clamped).

Command lifecycle (never assumed):  PUBLISHED -> ACCEPTED/REJECTED by PX4 (ack) -> CONFIRMED by telemetry.
Only telemetry counts as success; acks are used for diagnostics and fast rejection reporting.

Coordination policy (deterministic, no oscillation)
    * Both routes are analysed before arming; the shared intersection is detected in advance.
    * Drone 1 has absolute right of way. Drone 2 may not fly the leg into the intersection until
      Drone 1 has passed it and is farther than CLEAR_RADIUS_M (latched).
    * Backup 3-D separation guard (shared frame) freezes Drone 2; it cannot release while the
      priority drone is inside the intersection zone, and it aborts the mission if it trips repeatedly.
"""

import argparse
import math
import select
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleLandDetected,
    VehicleLocalPosition,
    VehicleStatus,
)

from cpa_math import compute_cpa, predict_safe_to_resume, CPAResult

# =====================================================================================
# CONFIGURATION  (edit here only)
# =====================================================================================
# --- topic structure (re-check with `ros2 topic list`) ---
UAV1_NS = "/fmu"
UAV2_NS = "/uav_1/fmu"
SYS_ID_1 = 1
SYS_ID_2 = 2
UAV_NS_ALL = (UAV1_NS, UAV2_NS) + tuple(f"/uav_{i}/fmu" for i in range(2, 10))   # PX4 instances 0..9 (PX4_UXRCE_DDS_NS uav_<i>)
N_UAVS = 2                                                  # from the scenario (len(routes_ne)); > 2: tactical/none only
TOPIC_LOCAL_POSITION = "vehicle_local_position_v1"   # <ns>/out/<name>
TOPIC_STATUS = "vehicle_status_v5"                   # <ns>/out/<name>
TOPIC_LAND_DETECTED = "vehicle_land_detected"     # <ns>/out/<name>
# PX4 v1.18 publishes VehicleCommandAck MESSAGE_VERSION 2 as "vehicle_command_ack_v2" (verified in the recorded
# `ros2 topic list`, ~/skymind_diagnostic.txt). Older names kept for other PX4 versions.
TOPIC_ACK_CANDIDATES = ("vehicle_command_ack", "vehicle_command_ack_v1", "vehicle_command_ack_v2")
TOPIC_OFFBOARD_MODE = "offboard_control_mode"     # <ns>/in/<name>
TOPIC_SETPOINT = "trajectory_setpoint"            # <ns>/in/<name>
TOPIC_COMMAND = "vehicle_command_v1"              # <ns>/in/<name>

# --- geometry (SHARED NED frame = Drone 1 local frame; tuples are (North, East) metres) ---
# Gazebo worlds are ENU: PX4_GZ_MODEL_POSE="x,y" means x = EAST, y = NORTH (default.sdf:
# <world_frame_orientation>ENU</world_frame_orientation>). Drone 1 (instance 0) spawns at the world origin.
# Each scenario states the Gazebo pose Drone 2 MUST be spawned with; the controller cross-checks it against the
# EKF geodetic origins at start-up and refuses to fly on a mismatch (see _compute_frames).
CRUISE_ALT_M = 3.0                       # height above the (shared) ground reference
SCENARIOS = {
    # Experiment geometry (2026-11-26). Starts 10 m apart (outside every CPA/guard threshold). Asymmetric X:
    # Drone 1 reaches the crossing first; without coordination the predicted miss distance is a
    # loss of separation, NOT a designed collision (see skymind_recovery/EXPERIMENT_PLAN.md).
    "xcross": dict(
        gz_pose_uav2="10,0",
        nominal_start_ne={1: (0.0, 0.0), 2: (0.0, 10.0)},
        intersection_ne=(7.0, 1.5),
        routes_ne={
            1: [(0.0, 0.0), (7.0, 1.5), (14.0, 3.0)],     # WP1 = takeoff point, WP2 = crossing (leg 7.16 m)
            2: [(0.0, 10.0), (7.0, 1.5), (14.0, -7.0)],   # WP1 = takeoff point, WP2 = crossing (leg 11.01 m)
        },
    ),
    # COLLISION DEMO geometry (2026-11-26). Same spawn as xcross (Drone 2 at E=10). SYMMETRIC X: both legs to the
    # crossing are 8.60 m, so with equal speeds both drones reach N=7 E=5 at the same moment = a designed
    # collision course. Used to show the tactical layer: without it they collide, with it they do not.
    "xcollide": dict(
        gz_pose_uav2="10,0",
        nominal_start_ne={1: (0.0, 0.0), 2: (0.0, 10.0)},
        intersection_ne=(7.0, 5.0),
        routes_ne={
            1: [(0.0, 0.0), (7.0, 5.0), (14.0, 10.0)],
            2: [(0.0, 10.0), (7.0, 5.0), (14.0, 0.0)],
        },
    ),
    # 4-DRONE scenarios (27 Nov). Spawn poses for drones 2..4 (Gazebo x=East, y=North). Designed collision courses:
    # every route reaches the centre at the same moment. Only coordination tactical / none.
    "x4": dict(                                  # all four on diagonals through (N7, E5); every leg to the centre 8.60 m
        gz_pose_uav2="10,0", gz_extra_poses="0,14;10,14",
        nominal_start_ne={1: (0.0, 0.0), 2: (0.0, 10.0), 3: (14.0, 0.0), 4: (14.0, 10.0)},
        intersection_ne=(7.0, 5.0),
        routes_ne={
            1: [(0.0, 0.0), (7.0, 5.0), (14.0, 10.0)],
            2: [(0.0, 10.0), (7.0, 5.0), (14.0, 0.0)],
            3: [(14.0, 0.0), (7.0, 5.0), (0.0, 10.0)],
            4: [(14.0, 10.0), (7.0, 5.0), (0.0, 0.0)],
        },
    ),
    "plus4": dict(                               # two head-on pairs crossing at (N7, E0); every leg to the centre 7.0 m
        gz_pose_uav2="0,14", gz_extra_poses="-7,7;7,7",
        nominal_start_ne={1: (0.0, 0.0), 2: (14.0, 0.0), 3: (7.0, -7.0), 4: (7.0, 7.0)},
        intersection_ne=(7.0, 0.0),
        routes_ne={
            1: [(0.0, 0.0), (7.0, 0.0), (14.0, 0.0)],
            2: [(14.0, 0.0), (7.0, 0.0), (0.0, 0.0)],
            3: [(7.0, -7.0), (7.0, 0.0), (7.0, 7.0)],
            4: [(7.0, 7.0), (7.0, 0.0), (7.0, -7.0)],
        },
    ),
    # 6 DRONES (27 Nov): hexagon of radius 8 m around (N8, E0); each drone flies to the OPPOSITE corner through the centre;
    # every leg to the centre is 8.0 m, so all six arrive together (3 head-on pairs + 12 crossing pairs).
    "x6": dict(
        gz_pose_uav2="-6.93,4", gz_extra_poses="-6.93,12;0,16;6.93,12;6.93,4",
        nominal_start_ne={1: (0.0, 0.0), 2: (4.0, -6.93), 3: (12.0, -6.93), 4: (16.0, 0.0), 5: (12.0, 6.93), 6: (4.0, 6.93)},
        intersection_ne=(8.0, 0.0),
        routes_ne={
            1: [(0.0, 0.0), (8.0, 0.0), (16.0, 0.0)],
            2: [(4.0, -6.93), (8.0, 0.0), (12.0, 6.93)],
            3: [(12.0, -6.93), (8.0, 0.0), (4.0, 6.93)],
            4: [(16.0, 0.0), (8.0, 0.0), (0.0, 0.0)],
            5: [(12.0, 6.93), (8.0, 0.0), (4.0, -6.93)],
            6: [(4.0, 6.93), (8.0, 0.0), (12.0, -6.93)],
        },
    ),
    # Original Antigravity/Nov-5 geometry. ONLY valid with Drone 2 spawned at Gazebo pose "3,0" (E=3). The current
    # ~/run_drones.sh spawns "0,3" (N=3) - with that spawn this scenario fails the frame cross-check (by design).
    "legacy": dict(
        gz_pose_uav2="3,0",
        nominal_start_ne={1: (0.0, 0.0), 2: (0.0, 3.0)},
        intersection_ne=(5.0, 5.0),
        routes_ne={
            1: [(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)],
            2: [(2.0, 8.0), (5.0, 5.0), (8.0, 2.0)],
        },
    ),
    "ring10": dict(   # 10 drones on a 15 m vertiport ring, each to a different pad (like sim3d_server.py; seed 160)
        gz_pose_uav2="-8.82,2.86",
        gz_extra_poses="-14.27,10.36;-14.27,19.64;-8.82,27.14;0,30;8.82,27.14;14.27,19.64;14.27,10.36;8.82,2.86",
        nominal_start_ne={1: (0.0, 0.0), 2: (2.86, -8.82), 3: (10.36, -14.27), 4: (19.64, -14.27), 5: (27.14, -8.82), 6: (30.0, 0.0), 7: (27.14, 8.82), 8: (19.64, 14.27), 9: (10.36, 14.27), 10: (2.86, 8.82)},
        intersection_ne=(15.0, 0.0),   # ring centre (routes cross at many points)
        routes_ne={1: [(0.0, 0.0), (19.64, 14.27)], 2: [(2.86, -8.82), (27.14, -8.82)], 3: [(10.36, -14.27), (27.14, 8.82)], 4: [(19.64, -14.27), (10.36, -14.27)], 5: [(27.14, -8.82), (10.36, 14.27)], 6: [(30.0, 0.0), (2.86, 8.82)], 7: [(27.14, 8.82), (0.0, 0.0)], 8: [(19.64, 14.27), (2.86, -8.82)], 9: [(10.36, 14.27), (19.64, -14.27)], 10: [(2.86, 8.82), (30.0, 0.0)]},
    ),
    "hct10": dict(   # Ras Al Khaimah, around both HCT campuses (real map: sim/make_world.py). Drone hub on open ground east of
                     # the men's campus; 10 deliveries 350-780 m across the neighbourhood (stadium, mosque, homes).
                     # Fly it with a strategic plan (ring_plan_export.py --scenario hct10); pads/goals checked with sim/world_ground.py.
        gz_world="~/gz_worlds/hct_rak/hct_rak_px4.sdf",
        gz_origin="-284,588,-4.5",   # Gazebo x,y,z of drone 1's pad; every other position is relative to it
        gz_pose_uav2="8,0",
        gz_extra_poses="16,0;24,0;32,0;0,-8;8,-8;16,-8;24,-8;32,-8",
        nominal_start_ne={1: (0, 0), 2: (0, 8), 3: (0, 16), 4: (0, 24), 5: (0, 32), 6: (-8, 0), 7: (-8, 8), 8: (-8, 16), 9: (-8, 24), 10: (-8, 32)},
        intersection_ne=(-4.0, 16.0),   # the hub (routes cross just after take-off)
        routes_ne={1: [(0, 0), (292.0, 734.0)], 2: [(0, 8), (-438.0, 484.0)], 3: [(0, 16), (-238.0, 284.0)], 4: [(0, 24), (-338.0, 134.0)], 5: [(0, 32), (-338.0, -216.0)], 6: [(-8, 0), (-138.0, 634.0)], 7: [(-8, 8), (132.0, 434.0)], 8: [(-8, 16), (-588.0, 284.0)], 9: [(-8, 24), (-738.0, -16.0)], 10: [(-8, 32), (-638.0, -366.0)]},
    ),
    "rak_ops": dict(   # RAK operations mission (sim/rak_mission.py): hct10's 9 planned deliveries (drones 1-9) + drone 10 =
                       # EMERGENCY medical flight from a station 290 m north of the hub to the stadium, with a priority
                       # clearance outside the strategic plan; it meets UAV 1 head-on at 20 m (t~244 s). Fly with
                       # --plan ~/skymind_plans/receipt_rak_ops.json -- --emergency 10
        gz_world="~/gz_worlds/hct_rak/hct_rak_px4.sdf",
        gz_origin="-284,588,-4.5",
        gz_pose_uav2="8,0",
        gz_extra_poses="16,0;24,0;32,0;0,-8;8,-8;16,-8;24,-8;100,280",   # UAV 10 on a flat pad (uav10_station_pad in the world)
        nominal_start_ne={1: (0, 0), 2: (0, 8), 3: (0, 16), 4: (0, 24), 5: (0, 32), 6: (-8, 0), 7: (-8, 8), 8: (-8, 16), 9: (-8, 24), 10: (280, 100)},
        intersection_ne=(224.4, 568.4),   # where the emergency flight meets UAV 1
        routes_ne={1: [(0, 0), (292.0, 734.0)], 2: [(0, 8), (-438.0, 484.0)], 3: [(0, 16), (-238.0, 284.0)], 4: [(0, 24), (-338.0, 134.0)], 5: [(0, 32), (-338.0, -216.0)], 6: [(-8, 0), (-138.0, 634.0)], 7: [(-8, 8), (132.0, 434.0)], 8: [(-8, 16), (-588.0, 284.0)], 9: [(-8, 24), (-738.0, -16.0)], 10: [(280, 100), (210.0, 690.0)]},
    ),
}
SCENARIO = "xcross"
NOMINAL_START_NE = SCENARIOS[SCENARIO]["nominal_start_ne"]
INTERSECTION_NE = SCENARIOS[SCENARIO]["intersection_ne"]
ROUTES_NE = SCENARIOS[SCENARIO]["routes_ne"]
PRIORITY_UAV = 1                         # drone with right of way; the other one yields (--priority)
COORDINATION_MODE = "full"               # full | cpa | none   (--coordination)
# STRATEGIC PLAN / RECEIPT (--plan): a 4D receipt from the CDP1 group's planners (tools/group_plan_export.py). When set,
# each drone follows its planned trajectory IN TIME during ROUTE instead of the scenario's waypoints.
PLAN: Optional[dict] = None
EMERGENCY_UAV: Optional[int] = None
VIRTUAL_TRAFFIC = False             # --virtual-traffic: mixed fleet - virtual drones (mixed_traffic.py) share the tactical layer
VEL_FF_DECLARED = False              # --vel-ff: OffboardControlMode.velocity = True while following a receipt   # --emergency: this drone keeps its path; the other takes the full sidestep
PLAN_START_TOL_M = 1.5           # plan start must match the measured start position
PLAN_CARROT_SPEED_MS = 4.0       # setpoint may catch up with the plan at up to this speed
PLAN_END_TIMEOUT_S = 30.0        # after the plan ends, the drone must reach its final point within this


def geo_offset_ne(lat0: float, lon0: float, lat: float, lon: float) -> Tuple[float, float]:
    """North/East metres from (lat0, lon0) to (lat, lon) on the WGS-84 ellipsoid (local radii of curvature at lat0).
    A sphere of the equatorial radius over-states North distances by ~0.5 % at 25 deg N (1.4 m over 280 m)."""
    a, e2 = 6378137.0, 6.69437999014e-3
    s = math.sin(math.radians(lat0))
    w = 1.0 - e2 * s * s
    m_rad = a * (1.0 - e2) / w ** 1.5          # meridional radius (North)
    n_rad = a / math.sqrt(w)                     # prime-vertical radius (East)
    return (math.radians(lat - lat0) * m_rad, math.radians(lon - lon0) * n_rad * math.cos(math.radians(lat0)))


def plan_sample(rows, t: float):
    """Planned ((n, e, d), (vn, ve, vd)) at time t: linear between samples, held after the last (rows: t,n,e,d,vn,ve,vd)."""
    if t <= rows[0][0]:
        r = rows[0]
        return (r[1], r[2], r[3]), (0.0, 0.0, 0.0)
    if t >= rows[-1][0]:
        r = rows[-1]
        return (r[1], r[2], r[3]), (0.0, 0.0, 0.0)
    lo, hi = 0, len(rows) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rows[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    a, b = rows[lo], rows[hi]
    f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
    v = [a[i] + (b[i] - a[i]) * f for i in range(1, 7)]
    return (v[0], v[1], v[2]), (v[3], v[4], v[5])


def load_plan(path: str) -> dict:
    """Load and sanity-check a strategic receipt; sets the module-level PLAN."""
    global PLAN
    import json
    with open(path) as f:
        plan = json.load(f)
    for k in ("1", "2"):
        rows = plan["drones"][k]["trajectory"]
        if len(rows) < 2 or any(len(r) != 7 for r in rows) or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
            raise ValueError(f"receipt {path}: drone {k} trajectory malformed")
        if any(not math.isfinite(x) for r in rows for x in r) or any(r[3] > -0.5 for r in rows):
            raise ValueError(f"receipt {path}: drone {k} has non-finite values or a point below 0.5 m")
    PLAN = plan
    return plan


def apply_scenario(name: str, priority: int, coordination: str) -> None:
    """Select geometry / right of way / coordination layers. Must run before SkyMindController is created."""
    global SCENARIO, NOMINAL_START_NE, INTERSECTION_NE, ROUTES_NE, PRIORITY_UAV, COORDINATION_MODE, N_UAVS
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r} (have {sorted(SCENARIOS)})")
    if priority not in (1, 2):
        raise ValueError("priority must be 1 or 2")
    if coordination not in ("full", "cpa", "none", "tactical"):
        raise ValueError("coordination must be full, cpa, none or tactical")
    s = SCENARIOS[name]
    SCENARIO = name
    NOMINAL_START_NE = s["nominal_start_ne"]
    INTERSECTION_NE = s["intersection_ne"]
    ROUTES_NE = s["routes_ne"]
    PRIORITY_UAV = priority
    COORDINATION_MODE = coordination
    N_UAVS = len(s["routes_ne"])
    if not 2 <= N_UAVS <= len(UAV_NS_ALL):
        raise ValueError(f"scenario {name!r} has {N_UAVS} drones (supported 2..{len(UAV_NS_ALL)})")
    if N_UAVS > 2 and coordination not in ("tactical", "none"):
        raise ValueError(f"scenario {name!r} has {N_UAVS} drones: only coordination 'tactical' or 'none' supports more than 2")

# --- timing / rates ---
CONTROL_RATE_HZ = 10.0
STALE_POS_S = 1.0
STALE_STATUS_S = 5.0
LAND_STALE_S = 5.0               # vehicle_land_detected must be this fresh to allow arming
INIT_TIMEOUT_S = 60.0
INIT_STABLE_TICKS = 20
PRESTREAM_S = 2.5
PRESTREAM_MIN_MSGS = 20
ARMING_TIMEOUT_S = 120.0
ARM_RETRY_S = 2.0                # re-send ARM if no acceptance and not armed
ARM_CONFIRM_WAIT_S = 4.0         # after an ACCEPTED ack, wait this long for telemetry before re-sending
MAX_ARM_ATTEMPTS = 5
OFFBOARD_TIMEOUT_S = 20.0
OFFBOARD_RETRY_S = 1.5
OFFBOARD_CONFIRM_WAIT_S = 3.0
MAX_OFFBOARD_ATTEMPTS = 6
ACK_TIMEOUT_S = 2.0              # no ack within this time -> logged as NO ACK (telemetry still decides)
TAKEOFF_TIMEOUT_S = 45.0
LEG_TIMEOUT_S = 60.0
INTERSECTION_WAIT_TIMEOUT_S = 90.0
ROUTE_SETTLE_S = 2.0
LAND_RETRY_S = 3.0
MAX_LAND_ATTEMPTS = 5
LANDING_TIMEOUT_S = 90.0
ABORT_TIMEOUT_S = 120.0
DISARM_WAIT_S = 4.0              # after landing, give PX4 this long to auto-disarm before we command it
DISARM_RETRY_S = 2.0
MAX_DISARM_ATTEMPTS = 8
DISARM_TIMEOUT_S = 25.0
ARM_ONLY_HOLD_DEFAULT_S = 15.0

# --- motion ---
TAKEOFF_SPEED_MS = 1.0
CRUISE_SPEED_MS = 1.5
FALLBACK_DESCENT_MS = 0.5
FALLBACK_NEAR_GROUND_M = 0.15
CARROT_MAX_LEAD_M = 2.0          # setpoint may lead the real vehicle by at most this much
ALT_TOL_M = 0.3
TAKEOFF_XY_TOL_M = 0.8
TAKEOFF_STABLE_TICKS = 10
WP_ACCEPT_RADIUS_M = 0.6
WP_DWELL_TICKS = 3
AIRBORNE_ALT_M = 0.5
LANDED_ALT_M = 0.4
LAND_DEBOUNCE_TICKS = 15

# --- plausibility / safety monitors ---
VERT_TOL_M = 0.5                 # max disagreement between EKF ref_alt offset and "same ground level"
POS_JUMP_M = 2.0                 # a position jump larger than this (+ speed allowance) is contradictory
POS_JUMP_SPEED_MS = 8.0
ORIGIN_MOVE_M = 0.5              # EKF origin moved by more than this after the frame was fixed
STALL_S = 8.0                    # no progress for this long while motion is expected -> abort
STALL_MIN_PROGRESS_M = 0.3
STALL_MIN_DIST_M = 1.0
LAND_CONTRADICTION_ALT_M = 1.0   # land_detected says "landed" while this high -> contradictory
LAND_CONTRADICTION_TICKS = 10

# --- coordination ---
ZONE_RADIUS_M = 2.5              # protected circle around the intersection
CLEAR_RADIUS_M = 3.5             # a drone has "cleared" when farther than this (after passing)
CONFLICT_DIST_M = 1.5            # route segments closer than this are a conflict
CONFLICT_CLUSTER_M = 2.0         # conflicts must lie within this of INTERSECTION_NE
CRITICAL_SEP_M = 1.0             # 3-D separation below this -> abort
HARD_SEP_M = 1.6                 # backup guard trips below this 3-D separation
RELEASE_SEP_M = 2.6              # backup guard may release above this 3-D separation
GUARD_MIN_HOLD_S = 3.0           # minimum freeze time (anti-oscillation)
GUARD_MAX_TRIPS = 3              # abort if the guard has to trip more often than this
OFFSET_TOLERANCE_M = 1.5         # max disagreement between measured and nominal spawn offset

# --- predictive CPA tactical collision avoidance ---
CPA_HORIZON_S = 5.0              # lookahead time window (seconds)
CPA_TRIGGER_DIST_M = 3.5         # predicted minimum separation threshold (metres)
CPA_RELEASE_DIST_M = 4.5         # minimum instantaneous distance required before resume (metres)
CPA_RESUME_MARGIN_M = 1.0        # prospective CPA after resuming must be >= TRIGGER + MARGIN (= 4.5 m)
CPA_RELEASE_DELAY_S = 2.0        # persistent clear duration required to debounce release (seconds)
CPA_RELEASE_MAX_CLOSING_MS = 0.05  # release only if the pair is not closing faster than this
# 0.30 m/s (was 0.10): 0.10 m/s is at the level of hover velocity noise (relative noise of two EKFs), which made
# the predicate flip on noise. Genuine conflicts in these scenarios close at ~1.5-3 m/s. Slow creep below 0.3 m/s
# inside 3.5 m is still covered by the reactive guard (HARD_SEP_M / CRITICAL_SEP_M). See DEC-006.
CPA_MIN_CLOSING_SPEED_MS = 0.30
CPA_MAX_HOLD_S = 90.0            # a tactical hold longer than this cannot be resolved -> abort (land)
CPA_INVALID_WARN_S = 2.0         # rate limit for "prediction unavailable" warnings
CPA_INVALID_ABORT_S = 1.0
# --- HORIZONTAL TACTICAL AVOIDANCE (coordination=tactical; route-independent, uses ONLY live PX4 state) ---
# Trigger = the same CPA prediction (CPA_HORIZON_S, CPA_TRIGGER_DIST_M, CPA_MIN_CLOSING_SPEED_MS) on live positions and
# velocities. Resolution = BOTH drones displace HORIZONTALLY in opposite directions along the predicted miss vector
# (or perpendicular to their relative velocity when the predicted miss is ~0, i.e. a head-on/collision course).
# Altitude is never changed. The route follower keeps running in "nominal" coordinates; the tactical layer only adds
# a horizontal offset to each drone's setpoint and removes it again once the pair is clear and diverging.
TAC_OFFSET_M = 2.5               # per-drone horizontal displacement (pair opens by up to 5 m)
TAC_OFFSET_RATE_MS = 1.2         # how fast the offset is applied (m/s)
TAC_RETURN_RATE_MS = 0.6         # how fast the offset is removed after the conflict is resolved (m/s)
TAC_MISS_MIN_M = 0.5             # predicted miss below this -> use the perpendicular to the relative velocity
TAC_RELEASE_DIST_M = 5.0         # current horizontal distance required before returning to the route
TAC_RELEASE_DELAY_S = 1.0        # ... continuously, while diverging, for this long        # prediction unavailable (PX4 velocity invalid) this long in ROUTE -> abort

# --- arming sequence vs. PX4 pre-takeoff auto-disarm (I-3) ---
# PX4 Commander disarms an armed vehicle that has not been detected taking off within
# COM_SPOOLUP_TIME + COM_DISARM_PRFLT (live: 1.0 + 10.0 = 11 s), counted per vehicle from ITS arming, in ANY mode
# (Commander.cpp, auto-disarm hysteresis). The controller therefore selects Offboard while still DISARMED (PX4:
# "Always allow mode change while disarmed"), arms both drones in the same tick and starts the climb immediately,
# and enforces its own, shorter limits so the pair never ends up half-armed:
ARM_SYNC_TIMEOUT_S = 4.0         # one drone armed, the other still not armed after this -> abort (disarm both)
ARMED_ON_GROUND_MAX_S = 7.0      # armed but no lift-off (alt > AIRBORNE_ALT_M) after this -> abort (< 11 s PX4 window)

# --- controller fault handling (I-1) ---
TICK_FAULT_ESCALATE = 3          # consecutive failing control ticks -> EMERGENCY (minimal direct LAND loop)
SPIN_FAULT_LIMIT = 20            # consecutive ROS executor failures -> last-resort exit (LAND/DISARM burst)
EMERGENCY_CMD_RETRY_S = 2.0      # EMERGENCY: re-send LAND/DISARM this often until telemetry confirms
EMERGENCY_TIMEOUT_S = 120.0      # EMERGENCY: give up waiting for confirmation after this (exit, report NOT confirmed)
FAULT_TRACEBACKS_PER_SOURCE = 3  # full tracebacks printed/logged per fault source; later ones counted, rate-limited

# --- ground hold / ground reference / disarm refusal (GROUND_HOLD_DESIGN.md; ground test attempt 2) ---
GROUND_CAPTURE_MAX_AGE_S = 0.2     # F3: position used for the pre-arm ground reference must be this fresh
GROUND_CAPTURE_MAX_HSPEED_MS = 0.3  # F3: and the vehicle must be (horizontally) still
GROUND_CAPTURE_WAIT_S = 1.0        # F3: if ONLY freshness fails (transient telemetry gap), wait this long for a fresh sample
LAND_FALLBACK_TIMEOUT_S = 60.0     # F2: after a refused DISARM, LAND + auto-disarm must be confirmed within this

# --- mission authorisation ---
AUTH_TOKEN = "FLY"               # operator must type this to allow arming (only with --authorize)
AUTH_TIMEOUT_S = 120.0

# =====================================================================================
# QoS (PX4 uXRCE-DDS bridge: best-effort, keep-last)
# =====================================================================================
SUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)
PUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

NAN = float("nan")


# =====================================================================================
# small helpers
# =====================================================================================
def say(tag: str, msg: str, level: str = "") -> None:
    print(f"[{tag}]{level} {msg}", flush=True)


def finite(*vals: float) -> bool:
    return all(math.isfinite(v) for v in vals)


def dist3(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist2(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def segment_closest(p1, q1, p2, q2):
    """Closest points between 2-D segments p1q1 and p2q2. Returns (distance, c1, c2)."""
    d1 = (q1[0] - p1[0], q1[1] - p1[1])
    d2 = (q2[0] - p2[0], q2[1] - p2[1])
    r = (p1[0] - p2[0], p1[1] - p2[1])
    a = d1[0] * d1[0] + d1[1] * d1[1]
    e = d2[0] * d2[0] + d2[1] * d2[1]
    f = d2[0] * r[0] + d2[1] * r[1]
    eps = 1e-9
    if a <= eps and e <= eps:
        s = t = 0.0
    elif a <= eps:
        s = 0.0
        t = _clamp01(f / e)
    else:
        c = d1[0] * r[0] + d1[1] * r[1]
        if e <= eps:
            t = 0.0
            s = _clamp01(-c / a)
        else:
            b = d1[0] * d2[0] + d1[1] * d2[1]
            denom = a * e - b * b
            s = _clamp01((b * f - c * e) / denom) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = _clamp01(-c / a)
            elif t > 1.0:
                t = 1.0
                s = _clamp01((b - c) / a)
    c1 = (p1[0] + d1[0] * s, p1[1] + d1[1] * s)
    c2 = (p2[0] + d2[0] * t, p2[1] + d2[1] * t)
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1]), c1, c2


def verify_px4_interface() -> bool:
    """Check that the installed px4_msgs has every field/constant this controller uses."""
    required_fields = {
        OffboardControlMode: ["timestamp", "position", "velocity", "acceleration", "attitude", "body_rate"],
        TrajectorySetpoint: ["timestamp", "position", "velocity", "acceleration", "jerk", "yaw", "yawspeed"],
        VehicleCommand: ["timestamp", "param1", "param2", "param3", "param4", "param5", "param6", "param7",
                         "command", "target_system", "target_component", "source_system",
                         "source_component", "confirmation", "from_external"],
        VehicleCommandAck: ["command", "result"],
        VehicleStatus: ["arming_state", "nav_state"],
        VehicleLocalPosition: ["x", "y", "z", "vx", "vy", "vz", "heading", "xy_valid", "z_valid"],
        VehicleLandDetected: ["landed"],
    }
    required_consts = {
        VehicleCommand: ["VEHICLE_CMD_COMPONENT_ARM_DISARM", "VEHICLE_CMD_DO_SET_MODE", "VEHICLE_CMD_NAV_LAND"],
        VehicleStatus: ["ARMING_STATE_ARMED", "NAVIGATION_STATE_OFFBOARD", "NAVIGATION_STATE_AUTO_LAND"],
        VehicleCommandAck: ["VEHICLE_CMD_RESULT_ACCEPTED"],
    }
    optional_fields = {
        VehicleStatus: ["pre_flight_checks_pass", "failsafe"],
        VehicleLocalPosition: ["xy_global", "z_global", "ref_lat", "ref_lon", "ref_alt",
                               "xy_reset_counter", "z_reset_counter"],
    }
    ok = True
    for cls, names in required_fields.items():
        have = cls.get_fields_and_field_types()
        for n in names:
            if n not in have:
                say("SKYMIND", f"px4_msgs.{cls.__name__} has no field '{n}'", "[ERROR]")
                ok = False
    for cls, names in required_consts.items():
        for n in names:
            if not hasattr(cls, n):
                say("SKYMIND", f"px4_msgs.{cls.__name__} has no constant '{n}'", "[ERROR]")
                ok = False
    for cls, names in optional_fields.items():
        have = cls.get_fields_and_field_types()
        for n in names:
            if n not in have:
                say("SKYMIND", f"optional field {cls.__name__}.{n} missing - related check disabled/degraded",
                    "[WARN]")
    if ok:
        say("SKYMIND", "px4_msgs interface check OK")
    return ok


ACK_NAMES: Dict[int, str] = {
    getattr(VehicleCommandAck, n): n.replace("VEHICLE_CMD_RESULT_", "")
    for n in dir(VehicleCommandAck) if n.startswith("VEHICLE_CMD_RESULT_")
}
CMD_ARM = VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM
CMD_MODE = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
CMD_LAND = VehicleCommand.VEHICLE_CMD_NAV_LAND
CMD_NAMES = {CMD_ARM: "ARM/DISARM", CMD_MODE: "SET_MODE(offboard)", CMD_LAND: "LAND"}
INTENT_TEXT = {"arm": "ARM", "disarm": "DISARM", "offboard": "OFFBOARD-mode request", "land": "LAND"}
ARMED = VehicleStatus.ARMING_STATE_ARMED
NAV_OFFBOARD = VehicleStatus.NAVIGATION_STATE_OFFBOARD
NAV_AUTO_LAND = VehicleStatus.NAVIGATION_STATE_AUTO_LAND
ACK_ACCEPTED = VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED
ACK_IN_PROGRESS = getattr(VehicleCommandAck, "VEHICLE_CMD_RESULT_IN_PROGRESS", None)


class Waypoint:
    def __init__(self, n: float, e: float, d: float, is_intersection: bool):
        self.n, self.e, self.d, self.is_intersection = n, e, d, is_intersection

    @property
    def pos(self):
        return (self.n, self.e, self.d)


class CmdRecord:
    """Lifecycle of one command: PUBLISHED -> ACCEPTED | REJECTED | NO_ACK (telemetry decides success)."""

    def __init__(self, intent: str, cmd: int):
        self.intent = intent
        self.cmd = cmd
        self.t_pub = time.monotonic()
        self.status = "PUBLISHED"
        self.result_name = ""
        self.noack_reported = False


# =====================================================================================
# DroneHandler : everything that belongs to ONE drone
# =====================================================================================
class DroneHandler:
    def __init__(self, node: Node, uav_id: int, ns: str, sys_id: int):
        self.node = node
        self.id = uav_id
        self.tag = f"UAV {uav_id}"
        self.ns = ns
        self.sys_id = sys_id

        # telemetry
        self.pos_rx_t: Optional[float] = None
        self.local_xyz = (NAN, NAN, NAN)
        self.vel = (NAN, NAN, NAN)
        self.vel_valid = False
        self.px4_ts_us = 0                 # PX4 timestamp of the last local-position sample (SITL: simulation time)
        self.heading = NAN
        self.xy_valid = False
        self.z_valid = False
        self.ref_ll: Optional[Tuple[float, float]] = None
        self.ref_alt: Optional[float] = None
        self.reset_cnt: Tuple[Optional[int], Optional[int]] = (None, None)
        self.status_rx_t: Optional[float] = None
        self.arming_state: Optional[int] = None
        self.nav_state: Optional[int] = None
        self.preflight_ok = True
        self.failsafe = False
        self.land_rx_t: Optional[float] = None
        self.landed = False

        # plausibility monitors
        self.frame_fault: Optional[str] = None
        self.frame_locked = False
        self.reset_base: Optional[Tuple[Optional[int], Optional[int]]] = None
        self.ref_base_ll: Optional[Tuple[float, float]] = None
        self.ref_base_alt: Optional[float] = None
        self._prev_xyz: Optional[Tuple[float, float, float]] = None
        self._prev_t = 0.0

        # frame / start pose (shared frame offsets)
        self.off_n = 0.0
        self.off_e = 0.0
        self.off_d = 0.0
        self.start_n = 0.0
        self.start_e = 0.0
        self.start_local_z = 0.0
        self.ground_d = 0.0                # SHARED-frame ground reference (down)
        self.init_ground_d = 0.0           # ground reference measured at INIT (F3 drift reference)
        self.yaw0 = 0.0

        # mission state
        self.connected = False
        self.route: List[Waypoint] = []
        self.wp_idx = 0
        self.route_done = False
        self.phase = "INIT"
        self.coord = "n/a"
        self.landing = "n/a"
        self.hold_point = (0.0, 0.0, 0.0)
        self.target = (0.0, 0.0, 0.0)
        self.carrot = (0.0, 0.0, 0.0)
        self.avoid_offset = (0.0, 0.0)     # tactical layer: horizontal (N, E) displacement added to the setpoint
        self.plan_rows: Optional[list] = None   # strategic receipt trajectory (shared NED, down relative to ground)
        self.plan_ff: Optional[Tuple[float, float]] = None   # planned horizontal velocity (feed-forward)
        self.plan_err: List[float] = []    # horizontal |nominal position - planned position| while following
        self.speed_xy = CRUISE_SPEED_MS
        self.speed_z = TAKEOFF_SPEED_MS
        self.takeoff_target = (0.0, 0.0, 0.0)

        # counters / flags
        self.stream_count = 0
        self.was_airborne = False
        self.landed_ticks = 0
        self.landed_confirmed = False
        self.takeoff_ticks = 0
        self.reach_ticks = 0
        self.contra_ticks = 0
        self.leg_announced = -1
        self.leg_t0 = 0.0
        self.intersection_granted = False
        self.passed_intersection = False
        self.waited = False
        self.wait_t0 = 0.0
        self.arm_attempts = 0
        self.offboard_attempts = 0
        self.land_attempts = 0
        self.disarm_attempts = 0
        self.fallback = False
        self.freeze_point: Optional[Tuple[float, float, float]] = None
        # Ground hold (revised F1): while on the ground, stream xy = measured position, z = NO position, vz = 0.
        # PX4 mc_pos_control: want_takeoff only if sp.z < estimated z, sp.vz < 0 or sp.az < 0 -> never true here,
        # so PX4 keeps zero thrust (ready_for_takeoff) regardless of estimator drift.
        self.ground_hold = False
        self.ground_hold_xy: Optional[Tuple[float, float]] = None
        # F2: refused DISARM -> LAND fallback bookkeeping
        self.land_fallback = False
        self.land_fallback_t0 = 0.0
        self.land_fallback_attempts = 0
        self.cpa_holding = False
        self.cpa_hold_point: Optional[Tuple[float, float, float]] = None
        self.prog_ref: Optional[Tuple[float, float, float]] = None
        self.prog_t = 0.0
        self.cmds: Dict[str, CmdRecord] = {}
        self.ack_seen = False
        self.reported: Dict[str, bool] = {}
        self.landed_confirmed_t: Optional[float] = None

        # ROS interfaces
        n = node
        g = self._guard
        self.sub_pos = n.create_subscription(
            VehicleLocalPosition, f"{ns}/out/{TOPIC_LOCAL_POSITION}", g(self._on_pos, "local_position"), SUB_QOS)
        self.sub_status = n.create_subscription(
            VehicleStatus, f"{ns}/out/{TOPIC_STATUS}", g(self._on_status, "vehicle_status"), SUB_QOS)
        self.sub_land = n.create_subscription(
            VehicleLandDetected, f"{ns}/out/{TOPIC_LAND_DETECTED}", g(self._on_land, "land_detected"), SUB_QOS)
        self.sub_acks = [
            n.create_subscription(VehicleCommandAck, f"{ns}/out/{t}", g(self._on_ack, "command_ack"), SUB_QOS)
            for t in TOPIC_ACK_CANDIDATES
        ]
        self.pub_mode = n.create_publisher(OffboardControlMode, f"{ns}/in/{TOPIC_OFFBOARD_MODE}", PUB_QOS)
        self.pub_sp = n.create_publisher(TrajectorySetpoint, f"{ns}/in/{TOPIC_SETPOINT}", PUB_QOS)
        self.pub_cmd = n.create_publisher(VehicleCommand, f"{ns}/in/{TOPIC_COMMAND}", PUB_QOS)

    def _guard(self, fn, name: str):
        """Wrap a subscription callback: an exception is reported to the node (-> orderly abort) instead of
        escaping rclpy.spin_once() and killing the controller without landing the drones (audit finding I-1)."""
        def wrapped(msg):
            try:
                fn(msg)
            except Exception as exc:  # noqa: BLE001 - deliberately broad: any bug here must not kill the loop
                self.node.report_fault(f"{self.tag} {name} callback", exc)
        return wrapped

    def expected_topics(self) -> List[str]:
        return [f"{self.ns}/out/{TOPIC_LOCAL_POSITION}", f"{self.ns}/out/{TOPIC_STATUS}",
                f"{self.ns}/out/{TOPIC_LAND_DETECTED}", f"{self.ns}/in/{TOPIC_OFFBOARD_MODE}",
                f"{self.ns}/in/{TOPIC_SETPOINT}", f"{self.ns}/in/{TOPIC_COMMAND}"]

    # ----- subscription callbacks -----
    def _on_pos(self, msg) -> None:
        now = time.monotonic()
        xyz = (float(msg.x), float(msg.y), float(msg.z))
        xy_valid, z_valid = bool(msg.xy_valid), bool(msg.z_valid)
        # contradiction: sudden position jump (EKF reset / glitch)
        if (self._prev_xyz is not None and xy_valid and z_valid and finite(*xyz) and finite(*self._prev_xyz)
                and self.frame_fault is None):
            gap = now - self._prev_t
            jump = dist3(xyz, self._prev_xyz)
            if jump > POS_JUMP_M + POS_JUMP_SPEED_MS * gap:
                self.frame_fault = f"position jumped {jump:.1f} m within {gap:.2f} s"
        if xy_valid and z_valid and finite(*xyz):
            self._prev_xyz, self._prev_t = xyz, now
        self.pos_rx_t = now
        self.local_xyz = xyz
        self.vel = (float(msg.vx), float(msg.vy), float(msg.vz))
        self.vel_valid = bool(getattr(msg, "v_xy_valid", True)) and bool(getattr(msg, "v_z_valid", True))
        self.px4_ts_us = int(getattr(msg, "timestamp", 0))
        self.heading = float(msg.heading)
        self.xy_valid, self.z_valid = xy_valid, z_valid
        if bool(getattr(msg, "xy_global", False)):
            self.ref_ll = (float(msg.ref_lat), float(msg.ref_lon))
        else:
            self.ref_ll = None
        if bool(getattr(msg, "z_global", False)):
            self.ref_alt = float(msg.ref_alt)
        else:
            self.ref_alt = None
        xyc = getattr(msg, "xy_reset_counter", None)
        zc = getattr(msg, "z_reset_counter", None)
        self.reset_cnt = (None if xyc is None else int(xyc), None if zc is None else int(zc))
        if self.frame_locked and self.frame_fault is None:
            if self.reset_base is not None and self.reset_cnt != self.reset_base:
                self.frame_fault = "EKF position/height reset (reset counter changed) - shared frame invalid"
            elif self.ref_ll is not None and self.ref_base_ll is not None:
                dn = math.radians(self.ref_ll[0] - self.ref_base_ll[0]) * 6378137.0
                de = math.radians(self.ref_ll[1] - self.ref_base_ll[1]) * 6378137.0 * math.cos(
                    math.radians(self.ref_base_ll[0]))
                if math.hypot(dn, de) > ORIGIN_MOVE_M:
                    self.frame_fault = f"EKF origin moved by {math.hypot(dn, de):.1f} m"
            if (self.frame_fault is None and self.ref_alt is not None and self.ref_base_alt is not None
                    and abs(self.ref_alt - self.ref_base_alt) > ORIGIN_MOVE_M):
                self.frame_fault = f"EKF height origin moved by {abs(self.ref_alt - self.ref_base_alt):.1f} m"

    def _on_status(self, msg) -> None:
        self.status_rx_t = time.monotonic()
        self.arming_state = int(msg.arming_state)
        self.nav_state = int(msg.nav_state)
        self.preflight_ok = bool(getattr(msg, "pre_flight_checks_pass", True))
        self.failsafe = bool(getattr(msg, "failsafe", False))

    def _on_land(self, msg) -> None:
        self.land_rx_t = time.monotonic()
        self.landed = bool(msg.landed)

    def _on_ack(self, msg) -> None:
        cmd, res = int(msg.command), int(msg.result)
        if cmd not in CMD_NAMES:
            return
        now = time.monotonic()
        self.ack_seen = True
        cands = [r for r in self.cmds.values()
                 if r.cmd == cmd and r.status in ("PUBLISHED", "NO_ACK", "ACCEPTED") and now - r.t_pub <= 10.0]
        if not cands:
            return  # acknowledgement for somebody else's command
        rec = max(cands, key=lambda r: r.t_pub)
        name = ACK_NAMES.get(res, f"code {res}")
        rec.result_name = name
        lg = getattr(self.node, "logger", None)
        if lg is not None:                      # F4 evidence: every PX4 acknowledgement in the structured event log
            try:
                lg.event(now, "CMD_ACK", self.tag, f"{INTENT_TEXT[rec.intent]} {name}")
            except Exception:
                pass
        if res == ACK_ACCEPTED or (ACK_IN_PROGRESS is not None and res == ACK_IN_PROGRESS):
            rec.status = "ACCEPTED"
            say(self.tag, f"{INTENT_TEXT[rec.intent]}: ACCEPTED by PX4 ({name}) - waiting for telemetry to confirm")
        else:
            rec.status = "REJECTED"
            say(self.tag, f"{INTENT_TEXT[rec.intent]}: REJECTED by PX4 ({name})", "[WARN]")

    # ----- command lifecycle -----
    def rec_text(self, intent: str) -> str:
        r = self.cmds.get(intent)
        if r is None:
            return "never sent"
        return {"PUBLISHED": "published, no ack yet", "NO_ACK": "published, NO ack received",
                "ACCEPTED": f"accepted by PX4 ({r.result_name})",
                "REJECTED": f"REJECTED by PX4 ({r.result_name})"}[r.status]

    def can_send(self, intent: str, now: float, retry_s: float, accepted_wait_s: float) -> bool:
        r = self.cmds.get(intent)
        if r is None:
            return True
        return (now - r.t_pub) >= (accepted_wait_s if r.status == "ACCEPTED" else retry_s)

    def service_acks(self, now: float) -> None:
        for r in self.cmds.values():
            if r.status == "PUBLISHED" and now - r.t_pub > ACK_TIMEOUT_S:
                r.status = "NO_ACK"
                if not r.noack_reported:
                    r.noack_reported = True
                    say(self.tag, f"{INTENT_TEXT[r.intent]}: no acknowledgement within {ACK_TIMEOUT_S:.0f} s "
                        f"(published only - success will be decided by telemetry)", "[WARN]")

    def send_command(self, intent: str, command: int, p1: float = 0.0, p2: float = 0.0) -> None:
        c = VehicleCommand()
        c.timestamp = self._stamp()
        c.command = int(command)
        c.param1 = float(p1)
        c.param2 = float(p2)
        c.param3 = 0.0
        c.param4 = 0.0
        c.param5 = 0.0
        c.param6 = 0.0
        c.param7 = 0.0
        c.target_system = int(self.sys_id)
        c.target_component = 1
        c.source_system = 1
        c.source_component = 1
        c.confirmation = 0
        c.from_external = True
        self.cmds[intent] = CmdRecord(intent, command)
        self.pub_cmd.publish(c)

    def cmd_arm(self) -> None:
        self.send_command("arm", CMD_ARM, 1.0, 0.0)

    def cmd_disarm(self) -> None:
        self.send_command("disarm", CMD_ARM, 0.0, 0.0)   # normal (non-forced) disarm: PX4 refuses it in the air

    def cmd_offboard(self) -> None:
        # param1 = 1 (custom mode enabled), param2 = 6 (PX4_CUSTOM_MAIN_MODE_OFFBOARD)
        self.send_command("offboard", CMD_MODE, 1.0, 6.0)

    def cmd_land(self) -> None:
        self.send_command("land", CMD_LAND)

    # ----- telemetry queries -----
    def pos_fresh(self, now: float) -> bool:
        return self.pos_rx_t is not None and (now - self.pos_rx_t) <= STALE_POS_S

    def status_fresh(self, now: float) -> bool:
        return self.status_rx_t is not None and (now - self.status_rx_t) <= STALE_STATUS_S

    def land_fresh(self, now: float) -> bool:
        return self.land_rx_t is not None and (now - self.land_rx_t) <= LAND_STALE_S

    def land_ok(self, now: float) -> bool:
        """Valid, fresh landing telemetry that says: on the ground."""
        return self.land_fresh(now) and self.landed

    def pos_valid(self) -> bool:
        return self.pos_rx_t is not None and self.xy_valid and self.z_valid and finite(*self.local_xyz)

    def telemetry_ready(self, now: float) -> bool:
        return self.pos_fresh(now) and self.pos_valid() and self.status_fresh(now) and self.land_fresh(now)

    def is_armed(self) -> bool:
        return self.arming_state is not None and self.arming_state == ARMED

    def disarmed_confirmed(self, now: float) -> bool:
        return self.status_fresh(now) and not self.is_armed()

    @property
    def shared_pos(self) -> Tuple[float, float, float]:
        x, y, z = self.local_xyz
        return (x + self.off_n, y + self.off_e, z + self.off_d)

    @property
    def shared_vel(self) -> Tuple[float, float, float]:
        """Velocity in the shared frame. PX4's local frame is always North-East-Down aligned (it does not rotate
        with the vehicle), so only the ORIGINS of the two drones differ: a pure translation, which does not
        change velocities. NaN if PX4 flags the velocity estimate invalid (CPA then reports valid=False)."""
        return self.vel if self.vel_valid else (NAN, NAN, NAN)

    @property
    def altitude(self) -> float:
        """Height above the shared ground reference, metres (positive up)."""
        return self.ground_d - self.shared_pos[2]

    # ----- start pose / frame -----
    def capture_start(self) -> None:
        self.start_local_z = self.local_xyz[2]
        self.yaw0 = self.heading if math.isfinite(self.heading) else 0.0

    def set_frame(self, off_n: float, off_e: float, off_d: float) -> None:
        self.off_n, self.off_e, self.off_d = off_n, off_e, off_d
        self.start_n = self.local_xyz[0] + off_n
        self.start_e = self.local_xyz[1] + off_e
        self.ground_d = self.start_local_z + off_d
        self.init_ground_d = self.ground_d           # INIT reference: F3 drift checks always compare against this
        self.hold_point = (self.start_n, self.start_e, self.ground_d)
        self.takeoff_target = (self.start_n, self.start_e, self.ground_d - CRUISE_ALT_M)

    def lock_frame(self) -> None:
        """From now on any EKF reset / origin move / position jump is a contradiction -> abort."""
        self.frame_locked = True
        self.reset_base = self.reset_cnt
        self.ref_base_ll = self.ref_ll
        self.ref_base_alt = self.ref_alt
        self.frame_fault = None

    # ----- per-tick bookkeeping -----
    def update_flags(self, now: float) -> None:
        if not self.frame_locked:
            return
        if self.pos_valid() and self.altitude > AIRBORNE_ALT_M:
            self.was_airborne = True
        near_ground = self.pos_valid() and self.altitude < LANDED_ALT_M
        if self.was_airborne and self.land_fresh(now) and self.landed and near_ground:
            self.landed_ticks += 1
        else:
            self.landed_ticks = 0
        if self.landed_ticks >= LAND_DEBOUNCE_TICKS and not self.landed_confirmed:
            self.landed_confirmed = True
            self.landed_confirmed_t = now

    def settled(self, now: float) -> bool:
        """Safe on the ground AND disarmed (both confirmed by telemetry)."""
        if not self.disarmed_confirmed(now):
            return False
        return self.landed_confirmed or not self.was_airborne

    @property
    def nominal_pos(self) -> Tuple[float, float, float]:
        """Position in ROUTE coordinates: measured position minus the tactical avoidance offset."""
        p = self.shared_pos
        return (p[0] - self.avoid_offset[0], p[1] - self.avoid_offset[1], p[2])

    # ----- setpoint generation -----
    def snap_carrot(self, pos) -> None:
        self.target = pos
        self.carrot = pos

    def update_carrot(self, dt: float) -> None:
        t, c = self.target, self.carrot
        dn, de, dd = t[0] - c[0], t[1] - c[1], t[2] - c[2]
        dh = math.hypot(dn, de)
        max_h = self.speed_xy * dt
        max_v = self.speed_z * dt
        if dh <= max_h or dh < 1e-9:
            n, e = t[0], t[1]
        else:
            k = max_h / dh
            n, e = c[0] + dn * k, c[1] + de * k
        d = t[2] if abs(dd) <= max_v else c[2] + math.copysign(max_v, dd)
        new = (n, e, d)
        if self.pos_valid():
            a = self.nominal_pos           # == shared_pos unless the tactical layer is displacing this drone
            v = (new[0] - a[0], new[1] - a[1], new[2] - a[2])
            L = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
            if L > CARROT_MAX_LEAD_M:
                k = CARROT_MAX_LEAD_M / L
                new = (a[0] + v[0] * k, a[1] + v[1] * k, a[2] + v[2] * k)
        # hard floor: NED z is positive DOWN, so z > ground_d would be BELOW the ground reference
        self.carrot = (new[0], new[1], min(new[2], self.ground_d))

    def _stamp(self) -> int:
        return int(self.node.get_clock().now().nanoseconds // 1000)

    def stream(self, dt: float) -> None:
        if self.ground_hold:
            self._stream_ground_hold()
            return
        self.update_carrot(dt)
        ff_active = (VEL_FF_DECLARED and self.plan_ff is not None and getattr(self.node, "state", "") == "ROUTE"
                     and not self.route_done)
        m = OffboardControlMode()
        m.timestamp = self._stamp()
        m.position = True
        m.velocity = bool(ff_active)       # --vel-ff: declare velocity so PX4 uses the planned velocity as feed-forward
        m.acceleration = False
        m.attitude = False
        m.body_rate = False
        if hasattr(m, "thrust_and_torque"):
            m.thrust_and_torque = False
        if hasattr(m, "direct_actuator"):
            m.direct_actuator = False
        self.pub_mode.publish(m)
        s = TrajectorySetpoint()
        s.timestamp = self._stamp()
        z_shared = min(self.carrot[2], self.ground_d)     # second line of defence: never below ground
        s.position = [float(self.carrot[0] + self.avoid_offset[0] - self.off_n),
                      float(self.carrot[1] + self.avoid_offset[1] - self.off_e),
                      float(z_shared - self.off_d)]
        ff = self.plan_ff if (self.plan_ff is not None and getattr(self.node, "state", "") == "ROUTE"
                              and not self.route_done) else None
        s.velocity = [float(ff[0]), float(ff[1]), NAN] if ff is not None else [NAN, NAN, NAN]
        s.acceleration = [NAN, NAN, NAN]
        s.jerk = [NAN, NAN, NAN]
        s.yaw = float(self.yaw0)
        s.yawspeed = NAN
        self.pub_sp.publish(s)
        self.stream_count += 1

    def _stream_ground_hold(self) -> None:
        """Revised F1 (GROUND_HOLD_DESIGN.md): xy = measured position, NO vertical position target, vertical velocity 0.
        No offset up or down is commanded and the altitude estimate is not referenced, so estimator drift cannot make
        PX4 start a takeoff; PX4 holds zero thrust in ready_for_takeoff. Valid for PX4 (each axis has a setpoint, xy paired)."""
        if self.ground_hold_xy is None:
            self.ground_hold_xy = (self.hold_point[0], self.hold_point[1])
        m = OffboardControlMode()
        m.timestamp = self._stamp()
        m.position = True
        m.velocity = True
        m.acceleration = False
        m.attitude = False
        m.body_rate = False
        if hasattr(m, "thrust_and_torque"):
            m.thrust_and_torque = False
        if hasattr(m, "direct_actuator"):
            m.direct_actuator = False
        self.pub_mode.publish(m)
        s = TrajectorySetpoint()
        s.timestamp = self._stamp()
        s.position = [float(self.ground_hold_xy[0] - self.off_n), float(self.ground_hold_xy[1] - self.off_e), NAN]
        s.velocity = [NAN, NAN, 0.0]
        s.acceleration = [NAN, NAN, NAN]
        s.jerk = [NAN, NAN, NAN]
        s.yaw = float(self.yaw0)
        s.yawspeed = NAN
        self.pub_sp.publish(s)
        self.stream_count += 1

    def capture_ground_reference(self, now: float) -> Tuple[bool, str]:
        """F3: measured ground reference taken immediately before arming. Returns (ok, message); if not ok the caller
        aborts (nothing is armed yet)."""
        if not (self.pos_rx_t is not None and now - self.pos_rx_t <= GROUND_CAPTURE_MAX_AGE_S):
            return False, f"{self.tag}: position not fresh enough for the pre-arm ground reference (STALE)"
        if not self.pos_valid() or not self.vel_valid:
            return False, f"{self.tag}: position/velocity estimate not valid for the pre-arm ground reference"
        if not self.land_ok(now):
            return False, f"{self.tag}: land detector does not confirm landed at the pre-arm ground reference"
        if math.hypot(self.vel[0], self.vel[1]) > GROUND_CAPTURE_MAX_HSPEED_MS:
            return False, f"{self.tag}: moving ({math.hypot(self.vel[0], self.vel[1]):.2f} m/s) at the pre-arm ground reference"
        n, e, d = self.shared_pos
        if abs(d - self.init_ground_d) > VERT_TOL_M:
            return False, (f"{self.tag}: ground estimate drifted {d - self.init_ground_d:+.2f} m since start-up (tolerance "
                    f"{VERT_TOL_M:.1f} m) - restart the simulation")
        if math.hypot(n - self.start_n, e - self.start_e) > OFFSET_TOLERANCE_M:
            return False, f"{self.tag}: horizontal position moved {math.hypot(n - self.start_n, e - self.start_e):.2f} m since start-up"
        drift = d - self.init_ground_d
        self.ground_d = d
        self.ground_hold_xy = (n, e)
        self.hold_point = (n, e, d)
        self.takeoff_target = (n, e, d - CRUISE_ALT_M)
        return True, f"ground reference captured: drift since start-up {drift:+.3f} m"

    def once(self, key: str) -> bool:
        """True only the first time `key` is asked (for one-shot log lines)."""
        if self.reported.get(key):
            return False
        self.reported[key] = True
        return True


# =====================================================================================
# Intersection coordinator : the right-of-way policy
# =====================================================================================
class IntersectionCoordinator:
    def __init__(self, centre_ne, priority_id: int):
        self.centre = centre_ne
        self.priority = priority_id
        self.owner: Optional[int] = None
        self.cleared: Dict[int, bool] = {}

    def request(self, u: DroneHandler) -> bool:
        """May drone u start the leg that enters the intersection zone?"""
        if self.cleared.get(u.id):
            return True
        if u.id == self.priority:
            if self.owner in (None, u.id):
                if self.owner is None:
                    self.owner = u.id
                    say("SKYMIND", f"Intersection reserved by Drone {u.id} (right of way)")
                return True
            return False
        if self.cleared.get(self.priority) and self.owner in (None, u.id):
            if self.owner is None:
                self.owner = u.id
                say("SKYMIND", f"Intersection reserved by Drone {u.id}")
            return True
        return False

    def in_zone(self, u: DroneHandler) -> bool:
        return u.pos_valid() and dist2(u.shared_pos, self.centre) < ZONE_RADIUS_M

    def update(self, uavs: List[DroneHandler]) -> None:
        for u in uavs:
            if self.cleared.get(u.id) or not u.passed_intersection or not u.pos_valid():
                continue
            if dist2(u.shared_pos, self.centre) > CLEAR_RADIUS_M:
                self.cleared[u.id] = True
                u.coord = "CLEARED"
                if self.owner == u.id:
                    self.owner = None
                say(u.tag, "Intersection cleared")


# =====================================================================================
# SkyMindController : the single ROS 2 node
# =====================================================================================
class SkyMindController(Node):
    def __init__(self, arm_only: bool = False, hold_s: float = ARM_ONLY_HOLD_DEFAULT_S, cpa_shadow: bool = False,
                 authorize: bool = False, logger=None, allow_collision: bool = False):
        super().__init__("skymind_controller")
        # DEMO ONLY (enforced in main: coordination=none): the 1.0 m critical abort only LOGS, so the uncoordinated
        # baseline can show a real collision in simulation.
        self.allow_collision = allow_collision
        self.critical_logged = False
        self.tac_active = False
        self.tac_dir = (0.0, 0.0)
        self.tac_clear_since: Optional[float] = None
        self.tac_returning = False
        self.tac_trips = 0
        self.tac_last_t: Optional[float] = None
        self.plan = PLAN
        self.route_t0: Optional[float] = None
        self.arm_only = arm_only
        self.hold_s = hold_s
        self.coord_mode = COORDINATION_MODE
        # In the uncoordinated baseline CPA is ALWAYS shadow-only (predictions are logged, never acted upon).
        self.cpa_shadow = cpa_shadow or self.coord_mode == "none"
        if self.coord_mode == "tactical":
            self.cpa_shadow = False
        self.authorize = authorize
        self.logger = logger
        self.cpa_clear_since: Optional[float] = None
        self.cpa_hold_t0: Optional[float] = None
        self.cpa_trips = 0
        self.cpa_invalid_ticks = 0
        self.cpa_invalid_since: Optional[float] = None
        self.last_cpa_res: Optional[CPAResult] = None
        self.guard_would_trip = 0          # baseline only: times the guard WOULD have frozen a drone
        self.fault_pending: Optional[str] = None   # first unhandled fault since the last tick
        self.fault_count = 0
        self.fault_log: List[str] = []
        self._fault_seen: Dict[str, int] = {}
        self.tick_faults_consecutive = 0
        self.emergency = False
        self.emergency_reason = ""
        self.emergency_t0 = 0.0
        self._emergency_last_cmd: Dict[int, float] = {}
        self.first_armed_t: Optional[float] = None
        self.armed_px4_us: Dict[int, int] = {}        # last PX4 timestamp seen since arming
        self.armed_px4_acc: Dict[int, float] = {}     # accumulated PX4 seconds since arming (jump-free)
        self._px4_wait: Dict[str, list] = {}
        self.ground_ref_wait_t0: Optional[float] = None
        self.t_start = time.monotonic()
        self.uavs = [
            DroneHandler(self, 1, UAV1_NS, SYS_ID_1),
            DroneHandler(self, 2, UAV2_NS, SYS_ID_2),
        ] + [DroneHandler(self, i + 1, UAV_NS_ALL[i], i + 1) for i in range(2, N_UAVS)]
        self.tacn = None
        self.virt, self.virt_rx = [], None
        if VIRTUAL_TRAFFIC:
            from std_msgs.msg import String
            self._String = String
            self.create_subscription(String, "/skymind/virtual_traffic", self._on_virtual, 10)
            self.pub_virt_off = self.create_publisher(String, "/skymind/virtual_offsets", 10)
            self.pub_virt_go = self.create_publisher(String, "/skymind/virtual_go", 10)
        if N_UAVS > 2 or VIRTUAL_TRAFFIC:
            from tactical_n import TacticalN
            self.tacn = TacticalN(emergency=EMERGENCY_UAV)
        self.coord = IntersectionCoordinator(INTERSECTION_NE, PRIORITY_UAV)
        self.state = "INIT"
        self.state_t0 = time.monotonic()
        self.streaming = False
        self.finished = False
        self.exit_code = 0
        self.init_stable = 0
        self.topic_check_done = False
        self.guard_active = False
        self.guard_t0 = 0.0
        self.guard_trips = 0
        self.route_done_t: Optional[float] = None
        self.disarm_context = "mission"
        self._last_say: Dict[str, float] = {}
        self.last_tick = time.monotonic()
        self.timer = self.create_timer(1.0 / CONTROL_RATE_HZ, self.tick)
        mode = "ARM-ONLY test (no takeoff, no route)" if arm_only else "full mission"
        cpa_mode_desc = ("ACTIVE (horizontal avoidance, both drones)" if self.coord_mode == "tactical" else
                         "SHADOW (monitoring only)" if self.cpa_shadow else "ACTIVE (tactical hold/release)")
        layers = {"full": "intersection gate + CPA + separation guard",
                  "cpa": "CPA + separation guard (intersection gate OFF)",
                  "none": "NONE - uncoordinated baseline (CPA shadow, guard freeze OFF, critical abort "
                          + ("OFF - COLLISION DEMO" if allow_collision else "ON") + ")",
                  "tactical": "TACTICAL LAYER ONLY - route-independent horizontal avoidance + critical abort"}
        say("SKYMIND", f"Controller node started in {mode} mode | scenario={SCENARIO} | coordination={self.coord_mode} "
            f"({layers[self.coord_mode]}) | right of way: Drone {PRIORITY_UAV} | CPA: {cpa_mode_desc}")
        say("SKYMIND", "Flight AUTHORISATION: " + (
            f"requested (--authorize) - after pre-flight checks you must type {AUTH_TOKEN!r}" if authorize else
            "NOT given - pre-flight checks only, nothing will be armed (use --authorize to fly)"))
        say("SKYMIND", "Waiting for telemetry from both drones")

    # ----- fault handling (I-1) -----
    def report_fault(self, where: str, exc: BaseException) -> None:
        """Record an unexpected exception (traceback to console + run log). Acted upon in the next tick."""
        reason = f"{where}: {type(exc).__name__}: {exc}"
        self.fault_count += 1
        n = self._fault_seen.get(where, 0) + 1
        self._fault_seen[where] = n
        if len(self.fault_log) < 50:
            self.fault_log.append(reason)
        # Bounded output: a fault repeating at telemetry rate (50 Hz) must not flood the console or the run log.
        if n <= FAULT_TRACEBACKS_PER_SOURCE:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            try:
                print(tb, file=sys.stderr, flush=True)
                say("SKYMIND", f"CONTROLLER FAULT #{self.fault_count}: {reason}", "[ERROR]")
            except Exception:
                pass
            if self.logger is not None:
                try:
                    self.logger.exception(time.monotonic(), where, reason, tb)
                except Exception:
                    pass
        else:
            try:
                self.say_every(f"fault:{where}", 5.0, "SKYMIND", f"CONTROLLER FAULT repeating: {where} "
                               f"({n} occurrences; tracebacks after the first {FAULT_TRACEBACKS_PER_SOURCE} suppressed)",
                               "[ERROR]")
            except Exception:
                pass
        if self.fault_pending is None:
            self.fault_pending = reason

    def _act_on_fault(self) -> None:
        """Stop normal progression after a critical fault: before anything can be armed -> FAILED; otherwise ABORT
        (hold, LAND or DISARM, wait for telemetry confirmation)."""
        reason, self.fault_pending = self.fault_pending, None
        if reason is None or self.finished or self.emergency:
            return
        if self.state in ("INIT", "AWAIT_AUTH"):
            self.fail(f"controller fault before flight: {reason}")
        elif self.state != "ABORT":
            self.abort(f"controller fault: {reason}")

    def _enter_emergency(self, reason: str) -> None:
        """The normal state machine itself keeps failing. Switch to a minimal loop that only (re)sends LAND to
        airborne drones / DISARM to grounded armed drones, keeps a hold setpoint streaming, and reports landing ONLY
        when telemetry confirms it."""
        if self.emergency:
            return
        self.emergency = True
        self.emergency_reason = reason
        self.emergency_t0 = time.monotonic()
        self.streaming = True
        for u in self.uavs:
            try:
                if not u.was_airborne:
                    u.ground_hold = True
                elif u.pos_valid():
                    u.snap_carrot(u.shared_pos)
            except Exception:
                pass
        prev = self.state
        self.state = "EMERGENCY"
        try:
            say("SKYMIND", f"EMERGENCY (from {prev}): {reason}. Normal mission STOPPED. Sending LAND (airborne) / "
                "DISARM (on ground) directly and re-sending until telemetry confirms. A published command is NOT "
                "proof of landing - watch QGroundControl.", "[ERROR]")
            if self.logger is not None:
                self.logger.event(time.monotonic(), "EMERGENCY", "", f"from {prev}: {reason}")
        except Exception:
            pass

    def _emergency_tick(self, now: float, dt: float) -> None:
        settled = []
        for u in self.uavs:
            try:
                u.update_flags(now)
                done = u.settled(now)
                settled.append(done)
                if done:
                    continue
                if now - self._emergency_last_cmd.get(u.id, -1e9) >= EMERGENCY_CMD_RETRY_S:
                    self._emergency_last_cmd[u.id] = now
                    airborne = u.was_airborne or (u.pos_valid() and u.altitude > LANDED_ALT_M)
                    if airborne:
                        u.cmd_land()
                    elif u.is_armed() or not u.status_fresh(now):
                        u.cmd_disarm()
            except Exception as exc:
                settled.append(False)
                try:
                    say("SKYMIND", f"EMERGENCY: command path for {u.tag} failed: {type(exc).__name__}: {exc}", "[ERROR]")
                except Exception:
                    pass
            try:
                u.stream(dt)       # hold setpoint keeps Offboard alive if PX4 has not (yet) switched to AUTO_LAND
            except Exception:
                pass
        if self.logger is not None:
            try:
                self.logger.tick(self, now)
            except Exception:
                self.logger = None
        if settled and all(settled):
            say("SKYMIND", "EMERGENCY: both drones confirmed on the ground and disarmed BY TELEMETRY", "[ERROR]")
            self.state, self.finished, self.exit_code = "FAILED", True, 4
        elif now - self.emergency_t0 > EMERGENCY_TIMEOUT_S:
            say("SKYMIND", f"EMERGENCY: landing/disarm NOT confirmed after {EMERGENCY_TIMEOUT_S:.0f} s. Check "
                "QGroundControl now. If PX4 lost the Offboard stream it applies COM_OBL_RC_ACT (Position) and then "
                "NAV_RCL_ACT (Return) per vehicle.", "[ERROR]")
            self.state, self.finished, self.exit_code = "FAILED", True, 4

    def last_resort_exit(self, reason: str) -> None:
        """The ROS executor itself is failing: burst LAND/DISARM once (best effort), then stop. Nothing is
        confirmed here."""
        try:
            say("SKYMIND", f"LAST RESORT: {reason}. Publishing LAND/DISARM burst; landing CANNOT be confirmed by this "
                "process. PX4 failsafes take over when the stream stops - watch QGroundControl.", "[ERROR]")
            if self.logger is not None:
                self.logger.event(time.monotonic(), "LAST_RESORT", "", reason)
        except Exception:
            pass
        try:
            self.emergency_exit()
        except Exception:
            traceback.print_exc()
        self.state, self.finished, self.exit_code = "FAILED", True, 5

    # ----- utilities -----
    def say_every(self, key: str, period: float, tag: str, msg: str, level: str = "") -> None:
        now = time.monotonic()
        if now - self._last_say.get(key, -1e9) >= period:
            self._last_say[key] = now
            say(tag, msg, level)

    def set_state(self, new: str) -> None:
        say("SKYMIND", f"State: {self.state} -> {new}")
        if self.logger is not None:
            self.logger.event(time.monotonic(), "STATE", "", f"{self.state} -> {new}")
        self.state = new
        self.state_t0 = time.monotonic()
        for u in self.uavs:
            u.phase = new

    def fail(self, reason: str) -> None:
        """Pre-flight failure (nothing armed by us yet)."""
        say("SKYMIND", reason, "[ERROR]")
        say("SKYMIND", "Mission NOT started - no drone was commanded to arm", "[ERROR]")
        self.state = "FAILED"
        self.finished = True
        self.exit_code = 1

    def abort(self, reason: str) -> None:
        if self.state in ("ABORT", "FAILED", "DONE"):
            return
        say("SKYMIND", f"ABORT: {reason}", "[ERROR]")
        if self.logger is not None:
            self.logger.event(time.monotonic(), "ABORT", "", reason)
        for u in self.uavs:
            if not u.was_airborne:
                u.ground_hold = True           # on the ground: xy hold + vz 0, no altitude target (revised F1)
            elif u.pos_valid():
                u.snap_carrot(u.shared_pos)
            u.speed_xy = CRUISE_SPEED_MS
            u.coord = "ABORT"
            u.land_attempts = 0
            u.fallback = False
        self.streaming = True  # keep the Offboard stream alive (hold current position) while landing/disarming
        self.set_state("ABORT")
        say("SKYMIND", "Safe response: stop the mission, hold position, command LAND (or DISARM if still on "
            "the ground). If the ROS<->PX4 link itself is dead these commands cannot arrive; PX4's own "
            "Offboard-loss failsafe (COM_OF_LOSS_T / COM_OBL_RC_ACT) is then the only protection.", "[WARN]")

    # ----- main tick -----
    def tick(self) -> None:
        if self.finished:
            return
        now = time.monotonic()
        dt = min(max(now - self.last_tick, 0.0), 0.25)
        self.last_tick = now
        if self.emergency:
            self._emergency_tick(now, dt)
            return
        tick_ok = True
        try:
            if self.fault_pending is not None:
                self._act_on_fault()
            for u in self.uavs:
                u.update_flags(now)
                u.service_acks(now)
            handler = {
                "INIT": self._st_init, "PRESTREAM": self._st_prestream, "ARMING": self._st_arming,
                "OFFBOARD": self._st_offboard, "ARM_HOLD": self._st_arm_hold, "TAKEOFF": self._st_takeoff,
                "ROUTE": self._st_route, "LANDING": self._st_landing, "ABORT": self._st_abort,
                "DISARMING": self._st_disarming, "AWAIT_AUTH": self._st_await_auth,
            }.get(self.state)
            if handler is not None:
                handler(now)
        except Exception as exc:
            tick_ok = False
            self.report_fault(f"control tick ({self.state})", exc)
            try:
                self._act_on_fault()
            except Exception as exc2:
                self.report_fault("fault response", exc2)
        if self.streaming and not self.finished:
            for u in self.uavs:
                try:
                    u.stream(dt)
                except Exception as exc:
                    tick_ok = False
                    self.report_fault(f"{u.tag} setpoint stream", exc)
        self.tick_faults_consecutive = 0 if tick_ok else self.tick_faults_consecutive + 1
        if self.tick_faults_consecutive >= TICK_FAULT_ESCALATE and not self.finished:
            if self.state in ("INIT", "AWAIT_AUTH") or not any(u.is_armed() or u.was_airborne for u in self.uavs):
                self.fail(f"control loop failing repeatedly before flight ({self.fault_log[-1] if self.fault_log else ''})")
            else:
                self._enter_emergency(f"control loop failed {self.tick_faults_consecutive} ticks in a row "
                                      f"(last: {self.fault_log[-1] if self.fault_log else '?'})")
        if self.logger is not None:
            try:
                self.logger.tick(self, now)
            except Exception:
                traceback.print_exc()
                say("SKYMIND", "run logger failed - logging disabled for this run", "[ERROR]")
                self.logger = None

    # ----- INIT -----
    def _check_topics(self) -> None:
        self.topic_check_done = True
        names = {n for n, _ in self.get_topic_names_and_types()}
        for u in self.uavs:
            for t in u.expected_topics():
                if t not in names:
                    say("SKYMIND", f"topic {t} not visible in the ROS graph "
                        f"(check `ros2 topic list | grep fmu`)", "[WARN]")

    def _st_init(self, now: float) -> None:
        elapsed = now - self.state_t0
        if not self.topic_check_done and elapsed > 4.0:
            self._check_topics()
        ready = True
        for u in self.uavs:
            if u.telemetry_ready(now):
                if not u.connected:
                    u.connected = True
                    say("SKYMIND", f"Connected to Drone {u.id}")
            else:
                ready = False
                self.say_every(f"init{u.id}", 3.0, u.tag,
                               f"waiting for valid FRESH telemetry (position: rx={u.pos_rx_t is not None} "
                               f"xy_valid={u.xy_valid} z_valid={u.z_valid}; status: rx={u.status_rx_t is not None}; "
                               f"land_detected: rx={u.land_rx_t is not None} fresh={u.land_fresh(now)})", "[WAIT]")
        self.init_stable = self.init_stable + 1 if ready else 0
        if self.init_stable >= INIT_STABLE_TICKS:
            self._finish_init(now)
        elif elapsed > INIT_TIMEOUT_S:
            bad = []
            for u in self.uavs:
                if not u.telemetry_ready(now):
                    missing = []
                    if not (u.pos_fresh(now) and u.pos_valid()):
                        missing.append("valid position")
                    if not u.status_fresh(now):
                        missing.append("vehicle_status")
                    if not u.land_fresh(now):
                        missing.append("vehicle_land_detected")
                    bad.append(f"{u.tag} ({', '.join(missing)})")
            self.fail(f"No valid fresh telemetry after {INIT_TIMEOUT_S:.0f} s from: {'; '.join(bad)}. "
                      f"Check XRCE agent, both PX4 instances, topic names, and that vehicle_land_detected "
                      f"is published periodically (`ros2 topic hz <ns>/out/vehicle_land_detected`). "
                      f"Arming is refused without landing telemetry.")

    def _finish_init(self, now: float) -> None:
        for u in self.uavs:
            if not u.land_ok(now):
                self.fail(f"{u.tag}: vehicle_land_detected says it is NOT landed (landed={u.landed}). "
                          f"Both drones must be confirmed on the ground before arming.")
                return
            if u.is_armed():
                say(u.tag, "already armed at start-up (will be used as is)", "[WARN]")
        if not self._compute_frames():
            return
        self._build_routes()
        if not self._analyze_routes():
            return
        for u in self.uavs:
            u.lock_frame()
            u.snap_carrot(u.hold_point)
            say(u.tag, f"landed confirmed; start (shared frame) N={u.start_n:.2f} E={u.start_e:.2f}, "
                f"ground z={u.ground_d:.2f}, cruise z={u.ground_d - CRUISE_ALT_M:.2f}, "
                f"yaw={math.degrees(u.yaw0):.0f} deg")
        say("SKYMIND", "PRE-FLIGHT CHECKS PASSED: telemetry fresh on both drones, both landed, frame consistent, "
            "routes analysed")
        for u in self.uavs:
            say(u.tag, f"PX4 own arming checks (pre_flight_checks_pass): {'PASS' if u.preflight_ok else 'NOT PASSING'}"
                + ("" if u.preflight_ok else " - arming will be withheld until PX4 reports ready "
                   "(commonly: QGroundControl not connected; see PX4 console `commander check`)"),
                "" if u.preflight_ok else "[WARN]")
        if not self.authorize:
            say("SKYMIND", "Flight NOT authorised (no --authorize): ending after pre-flight checks. Nothing was "
                "armed and no Offboard setpoints were sent.")
            self.state = "PREFLIGHT_OK"
            self.finished = True
            self.exit_code = 0
            return
        if not self._stdin_is_tty():
            self.fail("--authorize needs an interactive terminal for the typed confirmation - not flying.")
            return
        self.set_state("AWAIT_AUTH")
        what = "ARM-ONLY test (arm on the ground, no takeoff)" if self.arm_only else (
            f"FULL MISSION: arm, take off to {CRUISE_ALT_M:.1f} m, fly scenario '{SCENARIO}' with coordination="
            f"{self.coord_mode}, right of way Drone {PRIORITY_UAV}, then land")
        say("SKYMIND", f"AUTHORISATION REQUIRED. Proposed action: {what}.", "[WAIT]")
        say("SKYMIND", f"Type {AUTH_TOKEN} and press ENTER to arm both drones. Anything else cancels. "
            f"Timeout {AUTH_TIMEOUT_S:.0f} s.", "[WAIT]")

    # ----- AWAIT_AUTH : explicit operator authorisation before anything is armed -----
    @staticmethod
    def _stdin_is_tty() -> bool:
        try:
            return sys.stdin.isatty()
        except Exception:
            return False

    @staticmethod
    def _read_operator_line() -> Optional[str]:
        """Non-blocking: a complete line typed by the operator, or None."""
        try:
            r, _, _ = select.select([sys.stdin], [], [], 0)
            if r:
                return sys.stdin.readline()
        except Exception:
            pass
        return None

    def _st_await_auth(self, now: float) -> None:
        for u in self.uavs:
            if not u.telemetry_ready(now) or not u.land_ok(now):
                self.fail(f"{u.tag}: telemetry lost or not landed while waiting for authorisation - not flying.")
                return
        line = self._read_operator_line()
        if line is not None:
            if line.strip() == AUTH_TOKEN:
                say("SKYMIND", "Operator AUTHORISED the flight")
                if self.logger is not None:
                    self.logger.event(now, "AUTHORISED", "", "operator typed confirmation token")
                for u in self.uavs:
                    u.ground_hold = True
                    u.ground_hold_xy = (u.start_n, u.start_e)
                self.streaming = True
                self.set_state("PRESTREAM")
                say("SKYMIND", f"Offboard pre-stream started (>= {PRESTREAM_S:.1f} s of heartbeat + GROUND-HOLD setpoints "
                    f"at {CONTROL_RATE_HZ:.0f} Hz before arming: xy = measured, no altitude target, vz = 0)")
            else:
                say("SKYMIND", "Authorisation declined by operator - nothing armed.")
                self.state = "CANCELLED"
                self.finished = True
                self.exit_code = 3
        elif now - self.state_t0 > AUTH_TIMEOUT_S:
            say("SKYMIND", "No authorisation within the timeout - nothing armed.")
            self.state = "CANCELLED"
            self.finished = True
            self.exit_code = 3

    def _compute_frames(self) -> bool:
        if len(self.uavs) > 2:
            return self._compute_frames_n()
        u1, u2 = self.uavs
        for u in self.uavs:
            u.capture_start()
        # ---------------- horizontal ----------------
        nom_n, nom_e = NOMINAL_START_NE[2]
        off_nom = (nom_n - u2.local_xyz[0], nom_e - u2.local_xyz[1])
        off_h = off_nom
        src_h = "nominal spawn offset"
        if u1.ref_ll is not None and u2.ref_ll is not None:
            d_n, d_e = geo_offset_ne(u1.ref_ll[0], u1.ref_ll[1], u2.ref_ll[0], u2.ref_ll[1])
            start_geo = (u2.local_xyz[0] + d_n, u2.local_xyz[1] + d_e)
            err = math.hypot(start_geo[0] - nom_n, start_geo[1] - nom_e)
            if err <= OFFSET_TOLERANCE_M:
                off_h = (d_n, d_e)
                src_h = "geodetic EKF reference"
            else:
                # Previously the controller IGNORED the measurement here and silently flew on the nominal
                # assumption. With ~/run_drones.sh (pose "0,3" = N+3) and the old nominal (E+3) that put the whole
                # shared frame 4.24 m wrong. A measured/assumed contradiction now stops the mission.
                self.fail(f"Frame contradiction: EKF geodetic origins put Drone 2's start at N={start_geo[0]:.2f} "
                          f"E={start_geo[1]:.2f}, but scenario '{SCENARIO}' expects N={nom_n:.2f} E={nom_e:.2f} "
                          f"({err:.1f} m apart, tolerance {OFFSET_TOLERANCE_M:.1f} m). Spawn Drone 2 with "
                          f"PX4_GZ_MODEL_POSE=\"{SCENARIOS[SCENARIO]['gz_pose_uav2']}\" (Gazebo x=East, y=North) "
                          f"or select the matching --scenario. Not flying.")
                return False
        else:
            say("SKYMIND", "EKF global xy reference not available on both drones - using nominal spawn offset",
                "[WARN]")
        # ---------------- vertical ----------------
        z1, z2 = u1.start_local_z, u2.start_local_z
        if u1.ref_alt is not None and u2.ref_alt is not None:
            off_d = u1.ref_alt - u2.ref_alt          # alt = ref_alt - z  =>  z_shared2 = z2 + (ref_alt1 - ref_alt2)
            resid = (z2 + off_d) - z1                # both drones stand on the same flat ground in Gazebo
            say("SKYMIND", f"Vertical origins: UAV 1 z0={z1:.3f} ref_alt={u1.ref_alt:.3f} | "
                f"UAV 2 z0={z2:.3f} ref_alt={u2.ref_alt:.3f} | ref_alt difference {u1.ref_alt - u2.ref_alt:+.3f} m")
            if abs(resid) > VERT_TOL_M:
                self.fail(f"Vertical references contradict each other: after aligning the EKF height origins, the "
                          f"two drones (standing on the same ground) still differ by {resid:+.2f} m "
                          f"(tolerance {VERT_TOL_M:.1f} m). Shared 3-D separation would be wrong - not flying.")
                return False
            src_d = "EKF ref_alt"
        else:
            off_d = z1 - z2
            src_d = "ASSUMED: both drones stand on the same ground level (ref_alt unavailable)"
            say("SKYMIND", f"EKF height origin (ref_alt) not available on both drones - vertical offset is only an "
                f"assumption: UAV 1 z0={z1:.3f}, UAV 2 z0={z2:.3f}", "[WARN]")
        if abs(z1 - z2) <= 0.1 and abs(off_d) <= 0.1:
            say("SKYMIND", "Vertical origins match (local z starts agree within 0.1 m)")
        else:
            say("SKYMIND", f"Vertical origins DIFFER: local z0 differ by {z2 - z1:+.2f} m; "
                f"applying vertical offset {off_d:+.3f} m to Drone 2 ({src_d})", "[WARN]")
        u1.set_frame(0.0, 0.0, 0.0)
        u2.set_frame(off_h[0], off_h[1], off_d)
        say("SKYMIND", f"Drone 2 origin offset in shared frame: N={off_h[0]:.2f} E={off_h[1]:.2f} "
            f"({src_h}), Down={off_d:+.3f} ({src_d})")
        sep = dist2((u1.start_n, u1.start_e), (u2.start_n, u2.start_e))
        say("SKYMIND", f"Initial horizontal separation {sep:.2f} m")
        if sep < 1.0:
            self.fail("Drones appear to start less than 1 m apart - frame offsets are not trustworthy.")
            return False
        return True

    def _px4_waited(self, key: str, now: float) -> float:
        """Seconds of PX4 time spent in the current state (jump-free: only 0..0.25 s steps of drone 1's PX4 clock
        count), so a timeout means the same at any real-time factor. Bounded by 3x wall time if PX4 time stalls;
        falls back to wall time without PX4 timestamps."""
        st = self._px4_wait.get(key)
        ts = self.uavs[0].px4_ts_us
        if st is None or st[0] != self.state_t0:
            st = self._px4_wait[key] = [self.state_t0, ts, 0.0]
        elif ts > 0 and st[1] > 0:
            step = (ts - st[1]) / 1e6
            if 0.0 < step <= 0.25:
                st[2] += step
            st[1] = ts
        wall = now - self.state_t0
        if ts <= 0:
            return wall
        return max(st[2], wall / 3.0)

    def _on_virtual(self, msg) -> None:
        """Mixed fleet: latest states of the virtual drones (shared NED frame) from mixed_traffic.py."""
        try:
            import json as _json
            self.virt = _json.loads(msg.data)["drones"]
            self.virt_rx = time.monotonic()
        except Exception as exc:
            self.report_fault("virtual traffic callback", exc)

    def _virtual_fresh(self, now: float):
        return self.virt if (self.virt_rx is not None and now - self.virt_rx < 0.5) else []

    def _compute_frames_n(self) -> bool:
        """N > 2: every drone k >= 2 is placed in Drone 1's frame from the EKF geodetic origins, cross-checked against
        the scenario's nominal start (same rules and tolerances as the 2-drone path)."""
        u1 = self.uavs[0]
        for u in self.uavs:
            u.capture_start()
        if u1.ref_ll is None or u1.ref_alt is None:
            self.fail("EKF global reference of Drone 1 not available - N-drone frames need geodetic origins. Not flying.")
            return False
        u1.set_frame(0.0, 0.0, 0.0)
        for u in self.uavs[1:]:
            nom_n, nom_e = NOMINAL_START_NE[u.id]
            if u.ref_ll is None or u.ref_alt is None:
                self.fail(f"EKF global reference of Drone {u.id} not available - not flying.")
                return False
            d_n, d_e = geo_offset_ne(u1.ref_ll[0], u1.ref_ll[1], u.ref_ll[0], u.ref_ll[1])
            start_geo = (u.local_xyz[0] + d_n, u.local_xyz[1] + d_e)
            err = math.hypot(start_geo[0] - nom_n, start_geo[1] - nom_e)
            if err > OFFSET_TOLERANCE_M:
                self.fail(f"Frame contradiction: Drone {u.id} starts at N={start_geo[0]:.2f} E={start_geo[1]:.2f}, scenario "
                          f"'{SCENARIO}' expects N={nom_n:.2f} E={nom_e:.2f} ({err:.1f} m apart). Not flying.")
                return False
            off_d = u1.ref_alt - u.ref_alt
            resid = (u.start_local_z + off_d) - u1.start_local_z
            if abs(resid) > VERT_TOL_M:
                self.fail(f"Vertical references of Drone 1 and Drone {u.id} contradict each other by {resid:+.2f} m "
                          f"(tolerance {VERT_TOL_M:.1f} m) - not flying.")
                return False
            u.set_frame(d_n, d_e, off_d)
            say("SKYMIND", f"Drone {u.id} origin offset in shared frame: N={d_n:.2f} E={d_e:.2f} Down={off_d:+.3f} "
                f"(geodetic EKF reference; start error {err:.2f} m)")
        seps = [dist2((a.start_n, a.start_e), (b.start_n, b.start_e)) for i, a in enumerate(self.uavs) for b in self.uavs[i + 1:]]
        say("SKYMIND", f"{len(self.uavs)} drones; smallest initial horizontal separation {min(seps):.2f} m")
        if min(seps) < 1.0:
            self.fail("Two drones appear to start less than 1 m apart - frame offsets are not trustworthy.")
            return False
        return True

    def _build_routes(self) -> None:
        if self.plan is not None:
            for u in self.uavs:
                rows = self.plan["drones"][str(u.id)]["trajectory"]
                u.plan_rows = rows
                last = rows[-1]
                u.route = [Waypoint(last[1], last[2], u.ground_d + last[3], False)]
                u.wp_idx = 0
                u.route_done = False
            return
        for u in self.uavs:
            u.route = []
            for (n, e) in ROUTES_NE[u.id]:
                is_int = math.hypot(n - INTERSECTION_NE[0], e - INTERSECTION_NE[1]) < 0.1
                u.route.append(Waypoint(n, e, u.ground_d - CRUISE_ALT_M, is_int))
            u.wp_idx = 0
            u.route_done = False

    def _analyze_routes(self) -> bool:
        if self.plan is not None:
            for u in self.uavs:
                r0 = u.plan_rows[0]
                d0 = math.hypot(r0[1] - u.start_n, r0[2] - u.start_e)
                if d0 > PLAN_START_TOL_M:
                    self.fail(f"{u.tag}: receipt starts {d0:.2f} m from the measured start position "
                              f"(> {PLAN_START_TOL_M:.1f} m) - wrong receipt or scenario")
                    return False
            pm = self.plan.get("plan_metrics", {})
            say("SKYMIND", f"STRATEGIC RECEIPT {self.plan.get('authorisation_id', '?')}: planner={self.plan.get('planner')} "
                f"({self.plan.get('planner_source', '?')}), {self.plan['drones']['1']['trajectory'][-1][0]:.1f} s, "
                f"planned min separation {pm.get('min_separation_m', '?')} m, conflicts {pm.get('conflict_count', '?')}")
            return True
        if self.coord_mode == "tactical":
            say("SKYMIND", "Route analysis: ADVISORY only (tactical layer protects any route; routes are not checked "
                "for planned/unplanned conflicts)")
            return True
        pts = {}
        for u in self.uavs:
            pts[u.id] = [(u.start_n, u.start_e)] + [(w.n, w.e) for w in u.route]
        if len(self.uavs) > 2:            # N drones (coordination none): list every pairwise conflict, advisory only
            found = []
            ids = sorted(pts)
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    A, B = pts[ids[x]], pts[ids[y]]
                    dmin = min(segment_closest(A[i], A[i + 1], B[j], B[j + 1])[0]
                               for i in range(len(A) - 1) for j in range(len(B) - 1))
                    if dmin < CONFLICT_DIST_M:
                        found.append(f"{ids[x]}-{ids[y]} ({dmin:.2f} m)")
            say("SKYMIND", f"Route analysis (N={len(ids)}, ADVISORY - no coordination in this mode): conflicting pairs: "
                + (", ".join(found) if found else "none"), "[WARN]" if found else "")
            return True
        conflicts = []
        for i in range(len(pts[1]) - 1):
            for j in range(len(pts[2]) - 1):
                d, c1, c2 = segment_closest(pts[1][i], pts[1][i + 1], pts[2][j], pts[2][j + 1])
                if d < CONFLICT_DIST_M:
                    conflicts.append(((c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0, d))
        if not conflicts:
            say("SKYMIND", "Route analysis: no conflict found between the two routes", "[WARN]")
            return True
        for (n, e, d) in conflicts:
            if math.hypot(n - INTERSECTION_NE[0], e - INTERSECTION_NE[1]) > CONFLICT_CLUSTER_M:
                self.fail(f"Route analysis found an UNPLANNED conflict near N={n:.1f} E={e:.1f} "
                          f"(path distance {d:.2f} m). Fix ROUTES_NE before flying.")
                return False
        say("SKYMIND", f"Shared intersection detected at N={INTERSECTION_NE[0]:.1f} E={INTERSECTION_NE[1]:.1f} "
            f"- Drone {PRIORITY_UAV} has right of way")
        for u in self.uavs:
            if u.id == PRIORITY_UAV:
                continue
            idx = next((k for k, w in enumerate(u.route) if w.is_intersection), None)
            if idx is None:
                self.fail(f"{u.tag} route has no intersection waypoint but conflicts with the other route.")
                return False
            hold = (u.start_n, u.start_e) if idx == 0 else (u.route[idx - 1].n, u.route[idx - 1].e)
            dh = dist2(hold, INTERSECTION_NE)
            if dh < ZONE_RADIUS_M + 0.5:
                self.fail(f"{u.tag} hold point is only {dh:.1f} m from the intersection "
                          f"(needs >= {ZONE_RADIUS_M + 0.5:.1f} m).")
                return False
            say(u.tag, f"will wait at N={hold[0]:.1f} E={hold[1]:.1f} ({dh:.1f} m from intersection) if needed")
        return True

    # ----- PRESTREAM -----
    def _st_prestream(self, now: float) -> None:
        reason = self._monitor(now)
        if reason:
            self.abort(reason)
            return
        for u in self.uavs:
            u.target = u.hold_point
        if now - self.state_t0 >= PRESTREAM_S and all(u.stream_count >= PRESTREAM_MIN_MSGS for u in self.uavs):
            say("SKYMIND", "Pre-stream complete for both drones - selecting Offboard while still DISARMED")
            self.set_state("OFFBOARD")

    # ----- ARMING -----
    def _st_arming(self, now: float) -> None:
        reason = self._monitor(now)
        if reason:
            self.abort(reason)
            return
        for u in self.uavs:
            u.target = u.hold_point
            if u.is_armed() and u.once("armed"):
                say(u.tag, f"Armed (confirmed by telemetry; ARM command: {u.rec_text('arm')})")
                if self.logger is not None:
                    self.logger.event(now, "ARMED", u.tag, f"ARM command: {u.rec_text('arm')}")
        armed = [u for u in self.uavs if u.is_armed()]
        if armed and self.first_armed_t is None:
            self.first_armed_t = now
        for u in armed:                    # PX4 clock at arming (SITL: simulation time) for the lift-off check
            if u.id not in self.armed_px4_us and u.px4_ts_us > 0:
                self.armed_px4_us[u.id] = u.px4_ts_us; self.armed_px4_acc[u.id] = 0.0
        if armed and len(armed) < len(self.uavs) and now - self.first_armed_t > ARM_SYNC_TIMEOUT_S:
            missing = [u.tag for u in self.uavs if not u.is_armed()]
            self.abort(f"arming not synchronised: {', '.join(missing)} still not armed {ARM_SYNC_TIMEOUT_S:.0f} s after "
                       f"the first drone armed (PX4 would auto-disarm the armed one at ~11 s) - disarming")
            return
        # Never arm unless BOTH drones have: fresh landed telemetry saying landed, and passing pre-flight checks.
        blockers = []
        for u in self.uavs:
            if u.is_armed():
                continue
            if not u.land_fresh(now):
                blockers.append(f"{u.tag}: vehicle_land_detected missing/stale")
            elif not u.landed:
                blockers.append(f"{u.tag}: land_detected says NOT landed")
            if not u.preflight_ok:
                blockers.append(f"{u.tag}: PX4 pre-flight checks not passing yet")
        if blockers:
            self.say_every("armblock", 4.0, "SKYMIND", "arming withheld - " + "; ".join(blockers), "[WAIT]")
        else:
            for u in self.uavs:
                if u.is_armed():
                    continue
                if u.can_send("arm", now, ARM_RETRY_S, ARM_CONFIRM_WAIT_S):
                    if u.arm_attempts >= MAX_ARM_ATTEMPTS:
                        self.abort(f"{u.tag} did not arm after {MAX_ARM_ATTEMPTS} attempts "
                                   f"(last ARM command: {u.rec_text('arm')}). Read the PX4 console of that "
                                   f"instance for the 'Arming denied' reason.")
                        return
                    u.arm_attempts += 1
                    u.cmd_arm()
                    say(u.tag, f"ARM command published (attempt {u.arm_attempts}/{MAX_ARM_ATTEMPTS}) - "
                        f"not yet armed until telemetry says so")
        if all(u.is_armed() for u in self.uavs):
            say("SKYMIND", f"Both drones armed in Offboard (confirmed by telemetry, "
                f"{now - self.first_armed_t:.1f} s apart at most)")
            if self.arm_only:
                self.set_state("ARM_HOLD")
                first = ("the controller's DISARM is expected first" if self.hold_s < 9.0 else
                         "PX4's own auto-disarm may happen first (handled)")
                say("SKYMIND", f"ARM-ONLY: both drones armed in Offboard, holding on the ground. NO takeoff will be "
                    f"commanded. Disarm in {self.hold_s:.0f} s or on ENTER. PX4 itself auto-disarms an armed vehicle "
                    f"that has not taken off after COM_SPOOLUP_TIME + COM_DISARM_PRFLT (live: 1 + 10 s); {first}.")
            else:
                for u in self.uavs:
                    u.ground_hold = False         # flight begins: normal position setpoints, climb from measured ground
                    u.snap_carrot((u.ground_hold_xy[0], u.ground_hold_xy[1], u.ground_d))
                    u.speed_z = TAKEOFF_SPEED_MS
                    u.target = u.takeoff_target
                self.set_state("TAKEOFF")
                say("SKYMIND", f"Independent takeoff commands: climbing to {CRUISE_ALT_M:.1f} m above ground")
        elif now - self.state_t0 > ARMING_TIMEOUT_S:
            self.abort(f"arming timeout ({ARMING_TIMEOUT_S:.0f} s)")

    # ----- OFFBOARD -----
    def _st_offboard(self, now: float) -> None:
        reason = self._monitor(now)
        if reason:
            self.abort(reason)
            return
        for u in self.uavs:
            u.target = u.hold_point
            if u.nav_state == NAV_OFFBOARD:
                if u.once("offboard"):
                    say(u.tag, f"Offboard mode active (confirmed by telemetry; request: {u.rec_text('offboard')})")
                continue
            if u.can_send("offboard", now, OFFBOARD_RETRY_S, OFFBOARD_CONFIRM_WAIT_S):
                if u.offboard_attempts >= MAX_OFFBOARD_ATTEMPTS:
                    self.abort(f"{u.tag} did not enter Offboard after {MAX_OFFBOARD_ATTEMPTS} attempts "
                               f"(last request: {u.rec_text('offboard')}, nav_state={u.nav_state})")
                    return
                u.offboard_attempts += 1
                u.cmd_offboard()
                say(u.tag, f"OFFBOARD request published (attempt {u.offboard_attempts}/{MAX_OFFBOARD_ATTEMPTS}) - "
                    f"not active until telemetry says so")
        if all(u.nav_state == NAV_OFFBOARD for u in self.uavs):
            if self.ground_ref_wait_t0 is None:
                self.ground_ref_wait_t0 = now
            # F3: measured ground reference immediately before arming. A purely transient freshness gap (measured live:
            # occasional 0.1-0.34 s gaps under CPU load) is waited out for up to GROUND_CAPTURE_WAIT_S; any other
            # problem, or a gap that persists, aborts (nothing is armed yet).
            results = [(u, *u.capture_ground_reference(now)) for u in self.uavs]
            stale_only = all(ok or msg.endswith("(STALE)") for _, ok, msg in results)
            if not all(ok for _, ok, _ in results) and stale_only and now - self.ground_ref_wait_t0 < GROUND_CAPTURE_WAIT_S:
                self.say_every("ground_ref_wait", 0.5, "SKYMIND", "waiting for fresh position samples for the pre-arm "
                               "ground reference", "[WAIT]")
                return
            for u, ok, msg in results:
                if self.logger is not None:
                    self.logger.event(now, "GROUND_REF" if ok else "GROUND_REF_FAILED", u.tag, msg)
                if not ok:
                    self.abort(f"pre-arm ground reference rejected: {msg}")
                    return
            for u, ok, msg in results:
                say(u.tag, f"Pre-arm {msg} (N={u.ground_hold_xy[0]:.2f} E={u.ground_hold_xy[1]:.2f} "
                    f"ground z={u.ground_d:.2f})")
            say("SKYMIND", "Both drones in Offboard mode (still disarmed) - arming both together")
            self.set_state("ARMING")
        elif now - self.state_t0 > OFFBOARD_TIMEOUT_S:
            self.abort(f"Offboard activation timeout ({OFFBOARD_TIMEOUT_S:.0f} s)")

    # ----- ARM_HOLD (arm-only test) -----
    @staticmethod
    def _enter_pressed() -> bool:
        try:
            if not sys.stdin.isatty():
                return False
            r, _, _ = select.select([sys.stdin], [], [], 0)
            if r:
                sys.stdin.readline()
                return True
        except Exception:
            pass
        return False

    def _st_arm_hold(self, now: float) -> None:
        gone = [u for u in self.uavs if self.status_ok_not_armed(u, now)]
        if gone:
            say("SKYMIND", f"{', '.join(u.tag for u in gone)} disarmed by PX4 itself while idle on the ground "
                f"(normal PX4 pre-takeoff auto-disarm: COM_SPOOLUP_TIME + COM_DISARM_PRFLT) - ending the ARM-ONLY test", "[WARN]")
            self.disarm_context = "arm-only"
            self.set_state("DISARMING")
            return
        reason = self._monitor(now)
        if reason:
            self.abort(reason)
            return
        for u in self.uavs:
            u.target = u.hold_point
            u.coord = "ARM-ONLY HOLD"
        remaining = self.hold_s - (now - self.state_t0)
        self.say_every("armhold", 3.0, "SKYMIND", f"ARM-ONLY: holding armed on the ground, disarm in "
                       f"{max(remaining, 0):.0f} s (or press ENTER)", "[STATUS]")
        self._print_status(now)
        if self._enter_pressed() or remaining <= 0:
            self.disarm_context = "arm-only"
            say("SKYMIND", "ARM-ONLY: disarming both drones")
            self.set_state("DISARMING")

    @staticmethod
    def status_ok_not_armed(u: DroneHandler, now: float) -> bool:
        return u.status_fresh(now) and not u.is_armed()

    # ----- TAKEOFF -----
    def _stall_check(self, u: DroneHandler, now: float, expect_motion: bool) -> Optional[str]:
        """'Stops responding': telemetry arrives but the vehicle makes no progress although it should."""
        if not expect_motion:
            u.prog_ref = None
            return None
        p = u.shared_pos
        if u.prog_ref is None or dist3(p, u.prog_ref) >= STALL_MIN_PROGRESS_M:
            u.prog_ref, u.prog_t = p, now
            return None
        if now - u.prog_t > STALL_S:
            return (f"{u.tag} is not responding to setpoints (moved < {STALL_MIN_PROGRESS_M:.1f} m in "
                    f"{STALL_S:.0f} s while {dist3(p, u.target):.1f} m from its target)")
        return None

    def _st_takeoff(self, now: float) -> None:
        reason = self._monitor(now)
        if reason:
            self.abort(reason)
            return
        for u in self.uavs:
            u.target = u.takeoff_target
            u.speed_z = TAKEOFF_SPEED_MS
            p = u.shared_pos
            alt_ok = abs(p[2] - u.takeoff_target[2]) <= ALT_TOL_M
            xy_ok = dist2(p, u.takeoff_target) <= TAKEOFF_XY_TOL_M
            u.takeoff_ticks = u.takeoff_ticks + 1 if (alt_ok and xy_ok) else 0
            if u.takeoff_ticks >= TAKEOFF_STABLE_TICKS and u.once("at_alt"):
                say(u.tag, f"Reached cruise altitude ({u.altitude:.2f} m)")
        reason = self._separation_guard(now)
        if reason:
            self.abort(reason)
            return
        grounded = [u.tag for u in self.uavs if not u.was_airborne]
        # Measured on PX4's clock (the auto-disarm it protects against is PX4-timed): at a real-time factor of 0.4 a
        # wall-clock 7 s is only 2.8 s of PX4 time. Wall time is the fallback when PX4 timestamps are unavailable.
        # PX4 timestamps can JUMP (27 Nov, 6 drones: one instance re-synchronised +13.8 s right after arming), so the
        # elapsed PX4 time is accumulated from normal sample-to-sample steps only (0..0.25 s each); jumps are ignored.
        for u in self.uavs:
            if u.id in self.armed_px4_us and u.px4_ts_us > 0:
                step = (u.px4_ts_us - self.armed_px4_us[u.id]) / 1e6
                if 0.0 < step <= 0.25:
                    self.armed_px4_acc[u.id] += step
                self.armed_px4_us[u.id] = u.px4_ts_us
        el = [self.armed_px4_acc[u.id] for u in self.uavs if not u.was_airborne and u.id in self.armed_px4_acc]
        waited = max(el) if el else (now - self.first_armed_t if self.first_armed_t is not None else 0.0)
        if grounded and self.first_armed_t is not None and waited > ARMED_ON_GROUND_MAX_S:
            self.abort(f"no lift-off of {', '.join(grounded)} within {ARMED_ON_GROUND_MAX_S:.0f} s of arming "
                       f"(PX4 pre-takeoff auto-disarm at ~11 s would split the pair) - landing/disarming both")
            return
        for u in self.uavs:
            r = self._stall_check(u, now, dist3(u.shared_pos, u.target) > STALL_MIN_DIST_M)
            if r:
                self.abort(r)
                return
        self._print_status(now)
        if all(u.takeoff_ticks >= TAKEOFF_STABLE_TICKS for u in self.uavs):
            say("SKYMIND", "Both drones at cruise altitude - starting independent routes")
            for u in self.uavs:
                u.hold_point = u.takeoff_target
                u.coord = "FREE"
                u.prog_ref = None
            self.route_t0 = now
            self.set_state("ROUTE")
            if VIRTUAL_TRAFFIC:
                self.pub_virt_go.publish(self._String(data="ROUTE"))
        elif now - self.state_t0 > TAKEOFF_TIMEOUT_S:
            self.abort(f"takeoff timeout ({TAKEOFF_TIMEOUT_S:.0f} s)")

    # ----- ROUTE -----
    def _st_route(self, now: float) -> None:
        reason = self._monitor(now)
        if reason:
            self.abort(reason)
            return
        if self.coord_mode == "tactical":
            self._tactical_supervisor(now)
        else:
            self._cpa_supervisor(now)
        if self.state != "ROUTE":      # the supervisor may abort (unresolvable hold)
            return
        for u in self.uavs:
            r = self._route_step(u, now)
            if r:
                self.abort(r)
                return
        self.coord.update(self.uavs)
        reason = self._separation_guard(now)
        if reason:
            self.abort(reason)
            return
        for u in self.uavs:
            moving = (not u.route_done and u.coord not in ("WAITING", "FROZEN (separation guard)", "CPA HOLD")
                      and dist3(u.shared_pos, u.target) > STALL_MIN_DIST_M)
            r = self._stall_check(u, now, moving)
            if r:
                self.abort(r)
                return
        self._print_status(now)
        if all(u.route_done for u in self.uavs):
            if self.route_done_t is None:
                self.route_done_t = now
                say("SKYMIND", "Both drones have completed their routes")
            if now - self.route_done_t >= ROUTE_SETTLE_S:
                for u in self.uavs:
                    u.land_attempts = 0
                    u.landing = "REQUESTING"
                self.set_state("LANDING")

    def _route_step(self, u: DroneHandler, now: float) -> Optional[str]:
        if u.cpa_holding and u.cpa_hold_point is not None:
            u.target = u.cpa_hold_point
            u.leg_t0 = now  # prevent leg timeout accumulation while authorized holding
            return None
        if u.route_done:
            u.target = u.hold_point
            u.plan_ff = None
            if u.coord not in ("CLEARED", "ROUTE COMPLETE"):
                u.coord = "ROUTE COMPLETE"
            return None
        if u.plan_rows is not None:
            return self._plan_step(u, now)
        wp = u.route[u.wp_idx]
        # --- right-of-way gate in front of the intersection leg (strategic layer, coordination=full only) ---
        if self.coord_mode == "full" and wp.is_intersection and not u.intersection_granted:
            if self.coord.request(u):
                u.intersection_granted = True
                u.coord = "PROCEEDING"
                if u.waited:
                    say(u.tag, "RESUME ROUTE")
            else:
                u.target = u.hold_point
                u.speed_xy = CRUISE_SPEED_MS
                if not u.waited:
                    u.waited = True
                    u.wait_t0 = now
                    u.coord = "WAITING"
                    say(u.tag, f"HOLD - Drone {PRIORITY_UAV} has right of way "
                        f"(holding at N={u.hold_point[0]:.1f} E={u.hold_point[1]:.1f})")
                if now - u.wait_t0 > INTERSECTION_WAIT_TIMEOUT_S:
                    return f"{u.tag} waited more than {INTERSECTION_WAIT_TIMEOUT_S:.0f} s for the intersection"
                return None
        # --- fly the leg ---
        if u.leg_announced != u.wp_idx:
            u.leg_announced = u.wp_idx
            u.leg_t0 = now
            u.reach_ticks = 0
            extra = " (shared intersection)" if wp.is_intersection else ""
            say(u.tag, f"Following waypoint {u.wp_idx + 1}/{len(u.route)}{extra} "
                f"-> N={wp.n:.1f} E={wp.e:.1f}")
        u.target = wp.pos
        u.speed_xy = CRUISE_SPEED_MS
        if dist3(u.nominal_pos, wp.pos) <= WP_ACCEPT_RADIUS_M:
            u.reach_ticks += 1
        else:
            u.reach_ticks = 0
        if u.reach_ticks >= WP_DWELL_TICKS:
            say(u.tag, f"Reached waypoint {u.wp_idx + 1}/{len(u.route)}")
            u.hold_point = wp.pos
            if wp.is_intersection:
                u.passed_intersection = True
                if u.coord != "CLEARED":
                    u.coord = "IN INTERSECTION"
            u.wp_idx += 1
            u.reach_ticks = 0
            if u.wp_idx >= len(u.route):
                u.route_done = True
                say(u.tag, "Route complete")
            return None
        if now - u.leg_t0 > LEG_TIMEOUT_S:
            return f"{u.tag} did not reach waypoint {u.wp_idx + 1} within {LEG_TIMEOUT_S:.0f} s"
        return None

    def _plan_step(self, u: DroneHandler, now: float) -> Optional[str]:
        """Follow the strategic receipt in time: setpoint = planned position at t (plus planned velocity as feed-forward).
        The tactical layer (if enabled) adds its horizontal offset on top in DroneHandler.stream()."""
        t = now - (self.route_t0 if self.route_t0 is not None else now)
        t_end = u.plan_rows[-1][0]
        (n, e, d), (vn, ve, _) = plan_sample(u.plan_rows, t)
        u.target = (n, e, u.ground_d + d)
        u.speed_xy = PLAN_CARROT_SPEED_MS
        u.plan_ff = (vn, ve)
        if u.leg_announced != -2:
            u.leg_announced = -2
            say(u.tag, f"Following strategic receipt ({t_end:.1f} s, planner {self.plan.get('planner')})")
        if u.coord not in ("AVOIDING", "RETURNING"):
            u.coord = "ON PLAN"
        if u.pos_valid():
            p = u.nominal_pos
            u.plan_err.append(math.hypot(p[0] - n, p[1] - e))
        if t < t_end:
            return None
        final = u.route[0]
        u.reach_ticks = u.reach_ticks + 1 if dist3(u.nominal_pos, final.pos) <= WP_ACCEPT_RADIUS_M else 0
        if u.reach_ticks >= WP_DWELL_TICKS:
            u.hold_point = final.pos
            u.route_done = True
            u.plan_ff = None
            say(u.tag, "Strategic receipt complete (final point reached)")
            return None
        if t - t_end > PLAN_END_TIMEOUT_S:
            return f"{u.tag} did not reach the end of its receipt within {PLAN_END_TIMEOUT_S:.0f} s of the plan end"
        return None

    @property
    def plan_tracking_summary(self) -> Optional[dict]:
        if self.plan is None:
            return None
        out = {"planner": self.plan.get("planner"), "authorisation_id": self.plan.get("authorisation_id")}
        for u in self.uavs:
            e = sorted(u.plan_err)
            if e:
                out[u.tag] = dict(samples=len(e), mean_m=round(sum(e) / len(e), 3),
                                  p95_m=round(e[int(0.95 * (len(e) - 1))], 3), max_m=round(e[-1], 3))
        return out

    # ----- CPA PREDICTIVE SUPERVISOR (tactical layer) -----
    def _cpa_event(self, now: float, kind: str, drone: str, detail: str) -> None:
        if self.logger is not None:
            self.logger.event(now, kind, drone, detail)

    def _cpa_supervisor(self, now: float) -> None:
        if len(self.uavs) > 2:          # N > 2: no CPA hold / shadow (coordination none or tactical only)
            return
        """Runs every ROUTE tick (CONTROL_RATE_HZ), BEFORE _route_step, so a hold engaged here suspends the yielding
        drone's waypoint progression in the same tick. Only the non-priority drone is ever held.
        Fail-safe rules: stale/invalid telemetry or an invalid prediction can never START a release (the clear
        timer is reset) and never ends an existing hold."""
        u1, u2 = self.uavs
        low, high = (u2, u1) if PRIORITY_UAV == 1 else (u1, u2)
        fresh = u1.pos_valid() and u2.pos_valid() and u1.pos_fresh(now) and u2.pos_fresh(now)
        if not fresh:
            # _monitor() aborts on stale/invalid position before we get here; this is a second line of defence.
            self.cpa_clear_since = None
            self.last_cpa_res = None
            return

        res = compute_cpa(
            p1=u1.shared_pos, p2=u2.shared_pos, v1=u1.shared_vel, v2=u2.shared_vel,
            horizon_s=CPA_HORIZON_S, cpa_distance_m=CPA_TRIGGER_DIST_M, v_close_min_ms=CPA_MIN_CLOSING_SPEED_MS,
        )
        self.last_cpa_res = res

        if not res.valid:
            self.cpa_invalid_ticks += 1
            self.cpa_clear_since = None
            if self.cpa_invalid_since is None:
                self.cpa_invalid_since = now
            elif now - self.cpa_invalid_since > CPA_INVALID_ABORT_S:
                self.abort(f"conflict prediction unavailable for > {CPA_INVALID_ABORT_S:.1f} s "
                           f"(PX4 velocity estimate invalid: UAV1={u1.vel_valid} UAV2={u2.vel_valid})")
                return
            self.say_every("cpa_invalid", CPA_INVALID_WARN_S, "CPA",
                           f"prediction UNAVAILABLE (velocity flagged invalid by PX4: UAV1={u1.vel_valid} "
                           f"UAV2={u2.vel_valid}) - existing holds are kept, no release possible", "[WARN]")
            if low.cpa_holding:
                low.target = low.cpa_hold_point
                low.coord = "CPA HOLD"
            return
        self.cpa_invalid_since = None

        if self.cpa_shadow:
            self.say_every("cpa_shadow", 2.0, "CPA-SHADOW",
                           f"sep={res.current_distance:.2f}m d_cpa={res.d_cpa:.2f}m t_cpa={res.t_cpa:.1f}s "
                           f"v_close={res.closing_speed:+.2f}m/s conflict={res.conflict_predicted}")
            return

        if not low.cpa_holding:
            if res.conflict_predicted and not low.route_done:
                low.cpa_holding = True
                low.cpa_hold_point = low.shared_pos
                low.snap_carrot(low.cpa_hold_point)
                low.target = low.cpa_hold_point
                low.coord = "CPA HOLD"
                self.cpa_clear_since = None
                self.cpa_hold_t0 = now
                self.cpa_trips += 1
                msg = (f"{low.tag} holds at N={low.cpa_hold_point[0]:.1f} E={low.cpa_hold_point[1]:.1f} "
                       f"(Drone {high.id} has right of way) | sep={res.current_distance:.2f}m "
                       f"d_cpa={res.d_cpa:.2f}m in {res.t_cpa:.1f}s v_close={res.closing_speed:+.2f}m/s "
                       f"(trip {self.cpa_trips})")
                say("SKYMIND", "CPA CONFLICT PREDICTED - TACTICAL HOLD: " + msg, "[WARN]")
                self._cpa_event(now, "CPA_HOLD", low.tag, msg)
            return

        # ---- holding: keep the hold point and evaluate release continuously ----
        low.target = low.cpa_hold_point
        low.coord = "CPA HOLD"
        if self.cpa_hold_t0 is not None and now - self.cpa_hold_t0 > CPA_MAX_HOLD_S:
            self.abort(f"CPA hold of {low.tag} could not be released within {CPA_MAX_HOLD_S:.0f} s")
            return
        # Project the resume along the first route waypoint that is > 1 m away: WP1 is the takeoff point, so the
        # current target can be a zero-length leg that would hide the real direction of travel after release.
        next_wp = low.cpa_hold_point
        for w in low.route[low.wp_idx:]:
            if dist3(w.pos, low.shared_pos) > 1.0:
                next_wp = w.pos
                break
        safe_resume, _ = predict_safe_to_resume(
            p1=high.shared_pos, p2=low.shared_pos, v1=high.shared_vel, next_waypoint=next_wp,
            cruise_speed_ms=CRUISE_SPEED_MS, horizon_s=CPA_HORIZON_S,
            safe_distance_m=CPA_TRIGGER_DIST_M + CPA_RESUME_MARGIN_M,
        )
        cond_sep = res.current_distance >= CPA_RELEASE_DIST_M
        cond_div = res.closing_speed <= CPA_RELEASE_MAX_CLOSING_MS
        if cond_sep and cond_div and safe_resume and not res.conflict_predicted:
            if self.cpa_clear_since is None:
                self.cpa_clear_since = now
                self._cpa_event(now, "CPA_CLEAR_START", low.tag,
                                f"release conditions met (sep={res.current_distance:.2f}m "
                                f"v_close={res.closing_speed:+.2f}m/s) - debounce {CPA_RELEASE_DELAY_S:.1f}s")
            elif now - self.cpa_clear_since >= CPA_RELEASE_DELAY_S:
                held = now - self.cpa_hold_t0 if self.cpa_hold_t0 is not None else float("nan")
                low.cpa_holding = False
                low.cpa_hold_point = None
                self.cpa_clear_since = None
                self.cpa_hold_t0 = None
                low.coord = "PROCEEDING"
                low.prog_ref = None
                msg = (f"{low.tag} resumes after {held:.1f}s hold | sep={res.current_distance:.2f}m >= "
                       f"{CPA_RELEASE_DIST_M:.1f}m, v_close={res.closing_speed:+.2f}m/s, prospective CPA verified")
                say("SKYMIND", "CPA CONFLICT CLEARED - RELEASE: " + msg)
                self._cpa_event(now, "CPA_RELEASE", low.tag, msg)
        else:
            if self.cpa_clear_since is not None:
                self._cpa_event(now, "CPA_CLEAR_RESET", low.tag, "release conditions lost during debounce")
            self.cpa_clear_since = None

    def _separation_guard_n(self, now: float) -> Optional[str]:
        """N > 2: last-resort CRITICAL check over every pair (shared-frame 3-D). No freeze guard (tactical/none only)."""
        ok = [u for u in self.uavs if u.pos_valid()]
        class _V:                                          # virtual drone as a guard participant
            def __init__(self, v):
                self.shared_pos, self.tag = (v["n"], v["e"], v["d"]), f"VIRTUAL {int(v['id']) - 100}"
        if self.state in ("ROUTE", "TAKEOFF", "LANDING"):
            ok = ok + [_V(v) for v in self._virtual_fresh(now)]
        worst = None
        for i, a in enumerate(ok):
            for b in ok[i + 1:]:
                sep = dist3(a.shared_pos, b.shared_pos)
                if worst is None or sep < worst[0]:
                    worst = (sep, a, b)
        if worst and worst[0] < CRITICAL_SEP_M:
            sep, a, b = worst
            if self.allow_collision and self.coord_mode == "none":
                if not self.critical_logged:
                    self.critical_logged = True
                    say("SKYMIND", f"COLLISION DEMO: {a.tag}-{b.tag} 3-D separation {sep:.2f} m < {CRITICAL_SEP_M:.1f} m - "
                        "critical abort DISABLED for this run, not acting", "[WARN]")
                    if self.logger is not None:
                        self.logger.event(now, "CRITICAL_SEP_IGNORED_DEMO", "fleet", f"{a.tag}-{b.tag} sep={sep:.2f}m")
                return None
            return f"CRITICAL 3-D separation {a.tag}-{b.tag} {sep:.2f} m (< {CRITICAL_SEP_M:.1f} m)"
        return None

    # ----- HORIZONTAL TACTICAL LAYER (route-independent) -----
    def _tactical_supervisor(self, now: float) -> None:
        """Uses ONLY live PX4 position/velocity of both drones - no route, intersection or priority information.
        Conflict predicted -> both drones are displaced horizontally in opposite directions (same altitude).
        Resolved (far enough apart and diverging for TAC_RELEASE_DELAY_S) -> the displacement is removed slowly and
        the route follower continues from where it is. Fail-safe: invalid telemetry never starts a return."""
        if len(self.uavs) > 2 or VIRTUAL_TRAFFIC:
            return self._tactical_supervisor_n(now)
        u1, u2 = self.uavs
        dt = 0.0 if self.tac_last_t is None else min(max(now - self.tac_last_t, 0.0), 0.5)
        self.tac_last_t = now
        if not (u1.pos_valid() and u2.pos_valid() and u1.pos_fresh(now) and u2.pos_fresh(now)):
            self.tac_clear_since = None
            return
        p1, p2, v1, v2 = u1.shared_pos, u2.shared_pos, u1.shared_vel, u2.shared_vel
        res = compute_cpa(p1=p1, p2=p2, v1=v1, v2=v2, horizon_s=CPA_HORIZON_S, cpa_distance_m=CPA_TRIGGER_DIST_M,
                          v_close_min_ms=CPA_MIN_CLOSING_SPEED_MS)
        self.last_cpa_res = res
        if not res.valid:
            self.tac_clear_since = None
            if self.cpa_invalid_since is None:
                self.cpa_invalid_since = now
            elif now - self.cpa_invalid_since > CPA_INVALID_ABORT_S:
                self.abort(f"conflict prediction unavailable for > {CPA_INVALID_ABORT_S:.1f} s "
                           f"(PX4 velocity estimate invalid: UAV1={u1.vel_valid} UAV2={u2.vel_valid})")
            return
        self.cpa_invalid_since = None
        hdist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

        if res.conflict_predicted and (not self.tac_active or self.tac_returning):
            # Direction drone 2 moves (drone 1 moves the opposite way): PERPENDICULAR to the horizontal relative
            # velocity. Displacing along the closing direction does not help (shifted crossing routes still cross);
            # displacing across it opens the miss distance directly. Sign: widen the predicted miss at the true
            # (unclamped) CPA; on a collision course (miss ~0) use a fixed handedness.
            rn, re_ = v2[0] - v1[0], v2[1] - v1[1]
            r = math.hypot(rn, re_)
            if r < 1e-6:
                mn, me, m = p2[0] - p1[0], p2[1] - p1[1], max(hdist, 1e-6)
            else:
                mn, me, m = -re_, rn, r
                t = max(res.t_cpa, 0.0)
                xn = (p2[0] + v2[0] * t) - (p1[0] + v1[0] * t)
                xe = (p2[1] + v2[1] * t) - (p1[1] + v1[1] * t)
                if math.hypot(xn, xe) >= TAC_MISS_MIN_M and (xn * mn + xe * me) < 0.0:
                    mn, me = -mn, -me
            if not self.tac_active:
                self.tac_dir = (mn / m, me / m)
                self.tac_trips += 1
                msg = (f"sep={res.current_distance:.2f}m d_cpa={res.d_cpa:.2f}m in {res.t_cpa:.1f}s "
                       f"v_close={res.closing_speed:+.2f}m/s -> UAV 1 moves ({-self.tac_dir[0]:+.2f}N,"
                       f"{-self.tac_dir[1]:+.2f}E), UAV 2 moves ({self.tac_dir[0]:+.2f}N,{self.tac_dir[1]:+.2f}E), "
                       f"up to {TAC_OFFSET_M:.1f} m each, same altitude (trip {self.tac_trips})")
                say("SKYMIND", "TACTICAL CONFLICT PREDICTED - HORIZONTAL AVOIDANCE: " + msg, "[WARN]")
                self._cpa_event(now, "TAC_AVOID", "pair", msg)
            elif self.tac_returning:
                say("SKYMIND", "TACTICAL: conflict predicted again while returning - avoidance re-applied", "[WARN]")
                self._cpa_event(now, "TAC_REAPPLY", "pair", f"sep={res.current_distance:.2f}m d_cpa={res.d_cpa:.2f}m")
            self.tac_active, self.tac_returning, self.tac_clear_since = True, False, None
            for u in self.uavs:
                u.coord = "AVOIDING"

        if not self.tac_active:
            return
        if not self.tac_returning:
            # Return only when going back to the routes is itself safe: the NOMINAL (offset-free) positions must be
            # far enough apart, and the real pair must be diverging. Otherwise removing the offsets would steer the
            # drones back into each other (e.g. both still at a shared route point).
            n1, n2 = u1.nominal_pos, u2.nominal_pos
            ndist = math.hypot(n2[0] - n1[0], n2[1] - n1[1])
            clear = hdist >= TAC_RELEASE_DIST_M and ndist >= TAC_RELEASE_DIST_M and res.closing_speed < 0.0
            if not clear:
                self.tac_clear_since = None
            elif self.tac_clear_since is None:
                self.tac_clear_since = now
            elif now - self.tac_clear_since >= TAC_RELEASE_DELAY_S:
                self.tac_returning = True
                msg = f"sep={hdist:.2f}m >= {TAC_RELEASE_DIST_M:.1f}m, diverging ({res.closing_speed:+.2f}m/s)"
                say("SKYMIND", "TACTICAL CONFLICT RESOLVED - returning to routes: " + msg)
                self._cpa_event(now, "TAC_RESOLVED", "pair", msg)
                for u in self.uavs:
                    u.coord = "RETURNING"
        sign = {1: -1.0, 2: 1.0}
        if EMERGENCY_UAV in (1, 2):                    # unequal effort: emergency drone 0, the other drone 2x
            sign = {k: (0.0 if k == EMERGENCY_UAV else 2.0 * v) for k, v in sign.items()}
        all_zero = True
        for u in self.uavs:
            goal = (0.0, 0.0) if self.tac_returning else (sign[u.id] * self.tac_dir[0] * TAC_OFFSET_M,
                                                          sign[u.id] * self.tac_dir[1] * TAC_OFFSET_M)
            rate = TAC_RETURN_RATE_MS if self.tac_returning else TAC_OFFSET_RATE_MS
            on, oe = u.avoid_offset
            dn, de = goal[0] - on, goal[1] - oe
            d = math.hypot(dn, de)
            step = rate * dt
            u.avoid_offset = goal if d <= step else (on + dn * step / d, oe + de * step / d)
            all_zero = all_zero and math.hypot(*u.avoid_offset) < 1e-6
            u.leg_t0 = now                     # avoidance time does not count against the leg timeout
        if self.tac_returning and all_zero:
            self.tac_active = self.tac_returning = False
            for u in self.uavs:
                u.coord = "FREE"
            say("SKYMIND", "TACTICAL: both drones back on their routes")
            self._cpa_event(now, "TAC_RETURNED", "pair", "offsets removed")

    def _tactical_supervisor_n(self, now: float) -> None:
        """N > 2: every pair runs the 2-drone rule (tactical_n.py); each drone's displacement is the capped sum of its
        pairs' sidesteps. Invalid position/velocity for > CPA_INVALID_ABORT_S aborts (lands all)."""
        from tactical_n import Drone
        dt = 0.0 if self.tac_last_t is None else min(max(now - self.tac_last_t, 0.0), 0.5)
        self.tac_last_t = now
        ds, bad = [], []
        for u in self.uavs:
            ok = u.pos_valid() and u.pos_fresh(now) and u.vel_valid
            if not ok:
                bad.append(u.tag)
            ds.append(Drone(id=u.id, pos=tuple(u.shared_pos), vel=tuple(u.shared_vel),
                            nominal=(u.nominal_pos[0], u.nominal_pos[1]), valid=ok))
        for v in self._virtual_fresh(now):            # mixed fleet: the same tactical layer for virtual drones
            ds.append(Drone(id=int(v["id"]), pos=(v["n"], v["e"], v["d"]), vel=(v["vn"], v["ve"], v["vd"]),
                            nominal=(v["n"] - v["off_n"], v["e"] - v["off_e"]), valid=True))
        if bad:
            if self.cpa_invalid_since is None:
                self.cpa_invalid_since = now
            elif now - self.cpa_invalid_since > CPA_INVALID_ABORT_S:
                self.abort(f"conflict prediction unavailable for > {CPA_INVALID_ABORT_S:.1f} s (invalid: {', '.join(bad)})")
            return
        self.cpa_invalid_since = None
        for kind, text in self.tacn.step(ds, now, dt):
            say("SKYMIND", ("TACTICAL CONFLICT PREDICTED - HORIZONTAL AVOIDANCE: " if kind == "TAC_AVOID"
                            else "TACTICAL PAIR RESOLVED: ") + text, "[WARN]" if kind == "TAC_AVOID" else "")
            self._cpa_event(now, kind, "fleet", text)
        self.tac_trips = self.tacn.trips
        self.tac_active = self.tacn.any_active()
        if VIRTUAL_TRAFFIC:
            import json as _json
            self.pub_virt_off.publish(self._String(data=_json.dumps(
                {str(k): [round(o[0], 3), round(o[1], 3)] for k, o in self.tacn.offsets.items() if k > 100})))
        busy = {i for (a, b), p in self.tacn.pairs.items() if p.active for i in (a, b)}
        for u in self.uavs:
            u.avoid_offset = self.tacn.offsets.get(u.id, (0.0, 0.0))
            moving = math.hypot(*u.avoid_offset) > 1e-3
            u.coord = "AVOIDING" if u.id in busy else ("RETURNING" if moving else "FREE")
            if moving or u.id in busy:
                u.leg_t0 = now                 # avoidance time does not count against the leg timeout

    def _separation_guard(self, now: float) -> Optional[str]:
        """Backup only. Uses SHARED-frame 3-D positions (horizontal offsets AND vertical offset applied).
        Returns an abort reason or None."""
        if len(self.uavs) > 2 or VIRTUAL_TRAFFIC:
            return self._separation_guard_n(now)
        u1, u2 = self.uavs
        if not (u1.pos_valid() and u2.pos_valid()):
            return None  # _monitor aborts on invalid/stale position before this matters
        low, high = (u2, u1) if PRIORITY_UAV == 1 else (u1, u2)
        sep = dist3(u1.shared_pos, u2.shared_pos)
        if sep < CRITICAL_SEP_M:
            # Last-resort safety net: active in EVERY coordination mode, including the uncoordinated baseline -
            # except the explicit simulation collision demo (--allow-collision, coordination=none only).
            if self.allow_collision and self.coord_mode == "none":
                if not self.critical_logged:
                    self.critical_logged = True
                    say("SKYMIND", f"COLLISION DEMO: 3-D separation {sep:.2f} m < {CRITICAL_SEP_M:.1f} m - critical "
                        "abort DISABLED for this run, not acting", "[WARN]")
                    if self.logger is not None:
                        self.logger.event(now, "CRITICAL_SEP_IGNORED_DEMO", "pair", f"sep={sep:.2f}m")
            else:
                return f"CRITICAL 3-D separation {sep:.2f} m (< {CRITICAL_SEP_M:.1f} m)"
        if self.coord_mode == "tactical":
            return None
        both_in_zone = self.coord.in_zone(u1) and self.coord.in_zone(u2)
        if self.coord_mode == "none":
            # Baseline: no coordinating intervention; only record when the guard WOULD have frozen a drone.
            would = sep < HARD_SEP_M or both_in_zone
            if would and not self.guard_active:
                self.guard_would_trip += 1
                say("SKYMIND", f"BASELINE: separation guard WOULD trip here (3-D sep {sep:.2f} m, both in zone="
                    f"{both_in_zone}) - not acting (coordination disabled)", "[WARN]")
                if self.logger is not None:
                    self.logger.event(now, "GUARD_WOULD_TRIP", low.tag, f"sep={sep:.2f}m both_in_zone={both_in_zone}")
            self.guard_active = would
            return None
        if not self.guard_active:
            if sep < HARD_SEP_M or both_in_zone:
                self.guard_trips += 1
                if self.guard_trips > GUARD_MAX_TRIPS:
                    return f"separation guard tripped {self.guard_trips} times - cannot resolve safely"
                self.guard_active = True
                self.guard_t0 = now
                low.freeze_point = low.shared_pos
                low.snap_carrot(low.freeze_point)
                why = "both drones inside the intersection zone" if both_in_zone else f"3-D separation {sep:.2f} m"
                say("SKYMIND", f"SEPARATION GUARD: {why} - {low.tag} frozen in place "
                    f"(trip {self.guard_trips}/{GUARD_MAX_TRIPS})", "[WARN]")
                if self.logger is not None:
                    self.logger.event(now, "GUARD_TRIP", low.tag, f"{why} (trip {self.guard_trips})")
        else:
            if (now - self.guard_t0 >= GUARD_MIN_HOLD_S and sep > RELEASE_SEP_M and not both_in_zone
                    and not self.coord.in_zone(high)):
                self.guard_active = False
                low.freeze_point = None
                say("SKYMIND", f"Separation guard released (3-D separation {sep:.2f} m, intersection not occupied)")
                if self.logger is not None:
                    self.logger.event(now, "GUARD_RELEASE", low.tag, f"sep={sep:.2f}m")
        if self.guard_active and low.freeze_point is not None:
            low.target = low.freeze_point
            low.coord = "FROZEN (separation guard)"
        return None

    # ----- LANDING / ABORT -----
    def _landing_step(self, u: DroneHandler, now: float, aborting: bool) -> None:
        if u.landed_confirmed:
            u.landing = "LANDED (confirmed)"
            return
        if aborting and not u.was_airborne:
            if u.disarmed_confirmed(now):
                u.landing = "DISARMED on ground"
                self._land_fallback_note_disarmed(u, now)
                return
            if u.land_fallback or self._disarm_refused(u):
                self._land_fallback_step(u, now)
                u.landing = "LAND FALLBACK (disarm refused)"
                return
            if u.can_send("disarm", now, DISARM_RETRY_S, DISARM_RETRY_S) and u.disarm_attempts < MAX_DISARM_ATTEMPTS:
                u.disarm_attempts += 1
                u.cmd_disarm()
                say(u.tag, "DISARM command published (never left the ground)")
            u.landing = "DISARMING"
            return
        if u.nav_state == NAV_AUTO_LAND:
            if u.once("land_mode"):
                say(u.tag, f"Landing (AUTO_LAND mode confirmed by telemetry; LAND command: {u.rec_text('land')})")
            u.landing = "LANDING"
            return
        if u.fallback:
            self._fallback_descent(u, now)
            return
        if u.land_attempts < MAX_LAND_ATTEMPTS:
            if u.can_send("land", now, LAND_RETRY_S, LAND_RETRY_S):
                u.land_attempts += 1
                u.cmd_land()
                say(u.tag, f"LAND command published (attempt {u.land_attempts}/{MAX_LAND_ATTEMPTS})")
            u.landing = "REQUESTED"
        elif u.nav_state == NAV_OFFBOARD and u.pos_valid():
            u.fallback = True
            say(u.tag, f"PX4 never entered AUTO_LAND (last LAND command: {u.rec_text('land')}). "
                f"Fallback: slow Offboard descent that stops AT the ground reference", "[WARN]")
        else:
            u.landing = "LAND FAILED"
            self.say_every(f"lf{u.id}", 5.0, u.tag, "LAND not effective and Offboard not active - cannot "
                           "descend under our control", "[ERROR]")

    def _fallback_descent(self, u: DroneHandler, now: float) -> None:
        """Descend slowly to the ground reference. NED: z grows DOWNWARD, so the lowest legal setpoint is
        z == ground_d. The setpoint is never commanded below it (also clamped in update_carrot/stream)."""
        u.landing = "FALLBACK DESCENT"
        u.target = (u.carrot[0], u.carrot[1], u.ground_d)
        u.speed_z = FALLBACK_DESCENT_MS
        # keep offering PX4 the normal landing path, and (once at the ground) a normal disarm.
        # PX4 only accepts a non-forced disarm when its own land detector says "landed".
        if u.can_send("land", now, 6.0, 6.0):
            u.cmd_land()
        if u.pos_valid() and u.altitude < FALLBACK_NEAR_GROUND_M:
            self.say_every(f"fb{u.id}", 5.0, u.tag, "at the ground reference - waiting for PX4 land detector "
                           "(confirmation still required)", "[WAIT]")
            if u.can_send("disarm", now, 3.0, 3.0) and u.disarm_attempts < MAX_DISARM_ATTEMPTS:
                u.disarm_attempts += 1
                u.cmd_disarm()

    def _st_landing(self, now: float) -> None:
        reason = self._contradiction_check(now, landing=True)
        if reason:
            self.abort(reason)
            return
        for u in self.uavs:
            self._landing_step(u, now, aborting=False)
            if u.landed_confirmed and u.once("landed"):
                say(u.tag, "Landing confirmed by vehicle_land_detected")
        self._print_status(now)
        if all(u.landed_confirmed for u in self.uavs):
            self.disarm_context = "mission"
            say("SKYMIND", "Both drones landed (confirmed) - waiting for disarm confirmation")
            self.set_state("DISARMING")
        elif self._px4_waited("landing", now) > LANDING_TIMEOUT_S:
            bad = [u.tag for u in self.uavs if not u.landed_confirmed]
            say("SKYMIND", f"Landing NOT confirmed for {', '.join(bad)} within {LANDING_TIMEOUT_S:.0f} s - "
                f"mission NOT complete", "[ERROR]")
            self.state = "FAILED"
            self.finished = True
            self.exit_code = 1

    def _st_abort(self, now: float) -> None:
        for u in self.uavs:
            self._landing_step(u, now, aborting=True)
            if u.landed_confirmed and u.once("landed"):
                say(u.tag, "Landing confirmed by vehicle_land_detected")
            if (u.landed_confirmed and u.is_armed() and u.landed_confirmed_t is not None
                    and now - u.landed_confirmed_t >= DISARM_WAIT_S
                    and u.can_send("disarm", now, DISARM_RETRY_S, DISARM_RETRY_S)
                    and u.disarm_attempts < MAX_DISARM_ATTEMPTS):
                u.disarm_attempts += 1
                u.cmd_disarm()
                say(u.tag, "Landed but still armed - DISARM command published")
        self._print_status(now)
        if all(u.settled(now) for u in self.uavs):
            say("SKYMIND", "Mission aborted - both drones confirmed on the ground and disarmed", "[ERROR]")
            self.state = "FAILED"
            self.finished = True
            self.exit_code = 1
        elif now - self.state_t0 > ABORT_TIMEOUT_S:
            bad = [u.tag for u in self.uavs if not u.settled(now)]
            say("SKYMIND", f"Abort timeout: {', '.join(bad)} NOT confirmed landed+disarmed - check Gazebo/QGC manually",
                "[ERROR]")
            self.state = "FAILED"
            self.finished = True
            self.exit_code = 1

    # ----- F2: refused DISARM -> LAND fallback, confirmed by telemetry -----
    def _disarm_refused(self, u: DroneHandler) -> bool:
        r = u.cmds.get("disarm")
        return r is not None and r.status == "REJECTED"

    def _land_fallback_step(self, u: DroneHandler, now: float) -> None:
        """PX4 refused a (non-forced) DISARM - typically "Disarming denied: not landed". Never force-disarm: command LAND,
        verify AUTO_LAND by telemetry, and let PX4 land + auto-disarm (COM_DISARM_LAND). Success = telemetry says disarmed."""
        if not u.land_fallback:
            u.land_fallback = True
            u.land_fallback_t0 = now
            u.land_fallback_attempts = 0
            say(u.tag, f"DISARM REFUSED by PX4 ({u.rec_text('disarm')}) - commanding LAND and waiting for PX4 to land "
                "and auto-disarm (no forced disarm)", "[WARN]")
            if self.logger is not None:
                self.logger.event(now, "DISARM_REFUSED", u.tag, u.rec_text("disarm"))
        if u.nav_state == NAV_AUTO_LAND:
            if u.once("land_fallback_active") and self.logger is not None:
                self.logger.event(now, "LAND_FALLBACK_ACTIVE", u.tag, "AUTO_LAND confirmed by telemetry")
            if u.once("land_fallback_active_say"):
                say(u.tag, "LAND fallback: AUTO_LAND confirmed by telemetry")
        elif u.land_fallback_attempts < MAX_LAND_ATTEMPTS and u.can_send("land", now, LAND_RETRY_S, LAND_RETRY_S):
            u.land_fallback_attempts += 1
            u.cmd_land()
            say(u.tag, f"LAND command published (fallback attempt {u.land_fallback_attempts}/{MAX_LAND_ATTEMPTS})")
            if self.logger is not None:
                self.logger.event(now, "LAND_FALLBACK_SENT", u.tag, f"attempt {u.land_fallback_attempts}")
        # once PX4 reports landed again, a normal DISARM is allowed (PX4 also auto-disarms after COM_DISARM_LAND)
        if (u.land_fresh(now) and u.landed and u.is_armed() and u.disarm_attempts < MAX_DISARM_ATTEMPTS + MAX_LAND_ATTEMPTS
                and u.can_send("disarm", now, DISARM_RETRY_S + 1.0, DISARM_RETRY_S + 1.0)):
            u.disarm_attempts += 1
            u.cmd_disarm()
            say(u.tag, "landed again (land detector) - DISARM re-sent")

    def _land_fallback_note_disarmed(self, u: DroneHandler, now: float) -> None:
        if u.land_fallback and u.once("land_fallback_disarmed"):
            say(u.tag, f"Disarmed after LAND fallback (confirmed by telemetry, {now - u.land_fallback_t0:.1f} s after "
                "the refusal)")
            if self.logger is not None:
                self.logger.event(now, "DISARMED_AFTER_LAND", u.tag, f"{now - u.land_fallback_t0:.1f} s after refusal")

    # ----- DISARMING (end of mission and end of arm-only test) -----
    def _st_disarming(self, now: float) -> None:
        elapsed = now - self.state_t0
        wait = DISARM_WAIT_S if self.disarm_context == "mission" else 0.0
        for u in self.uavs:
            if u.disarmed_confirmed(now):
                if u.once("disarmed"):
                    say(u.tag, "Disarmed (confirmed by telemetry)")
                self._land_fallback_note_disarmed(u, now)
                continue
            if u.land_fallback or self._disarm_refused(u):
                self._land_fallback_step(u, now)
                continue
            if elapsed >= wait and u.can_send("disarm", now, DISARM_RETRY_S, DISARM_RETRY_S):
                if u.disarm_attempts >= MAX_DISARM_ATTEMPTS:
                    continue
                u.disarm_attempts += 1
                u.cmd_disarm()
                say(u.tag, f"DISARM command published (attempt {u.disarm_attempts}/{MAX_DISARM_ATTEMPTS}; "
                    f"previous: {u.rec_text('disarm')})")
        fallback_used = [u.tag for u in self.uavs if u.land_fallback]
        if all(u.disarmed_confirmed(now) for u in self.uavs) and fallback_used:
            self.streaming = False
            say("SKYMIND", f"Both drones disarmed (confirmed by telemetry), but DISARM was refused for "
                f"{', '.join(fallback_used)} and recovered by the LAND fallback - reporting FAILED, not completed.",
                "[ERROR]")
            self.state, self.finished, self.exit_code = "FAILED", True, 6
        elif all(u.disarmed_confirmed(now) for u in self.uavs):
            self.streaming = False
            if self.disarm_context == "mission":
                say("SKYMIND", "Mission completed - both drones landed and disarmed (confirmed by telemetry)")
            else:
                say("SKYMIND", "ARM-ONLY test completed - both drones connected, preflight-checked, landed-confirmed, "
                    "armed in Offboard and disarmed. No takeoff was commanded.")
            self.state = "DONE"
            self.finished = True
        elif any(u.land_fallback for u in self.uavs) and all(
                now - u.land_fallback_t0 <= LAND_FALLBACK_TIMEOUT_S for u in self.uavs if u.land_fallback):
            pass                                   # LAND fallback in progress: its own timeout applies
        elif elapsed > DISARM_TIMEOUT_S:
            bad = [u.tag for u in self.uavs if not u.disarmed_confirmed(now)]
            say("SKYMIND", f"{', '.join(bad)} still armed (or status stale) after {DISARM_TIMEOUT_S:.0f} s - "
                f"NOT reporting completion. In QGroundControl command LAND for that vehicle (PX4 then lands and "
                f"auto-disarms); do not force-disarm.", "[ERROR]")
            self.state = "FAILED"
            self.finished = True
            self.exit_code = 1

    # ----- monitoring -----
    def _contradiction_check(self, now: float, landing: bool = False) -> Optional[str]:
        for u in self.uavs:
            if u.frame_fault:
                return f"{u.tag}: contradictory/invalid position information - {u.frame_fault}"
            if not landing:
                if (u.land_fresh(now) and u.landed and u.pos_valid() and u.altitude > LAND_CONTRADICTION_ALT_M):
                    u.contra_ticks += 1
                else:
                    u.contra_ticks = 0
                if u.contra_ticks >= LAND_CONTRADICTION_TICKS:
                    return (f"{u.tag}: land_detected says LANDED while position says {u.altitude:.1f} m "
                            f"above ground (contradictory telemetry)")
        return None

    def _monitor(self, now: float) -> Optional[str]:
        for u in self.uavs:
            if not u.pos_fresh(now):
                return f"{u.tag}: position telemetry lost (no message for > {STALE_POS_S:.1f} s)"
            if not u.status_fresh(now):
                return f"{u.tag}: vehicle_status telemetry lost (no message for > {STALE_STATUS_S:.1f} s)"
            if not u.pos_valid():
                return f"{u.tag}: position estimate became invalid (xy_valid={u.xy_valid}, z_valid={u.z_valid})"
            if u.reported.get("armed") and self.state in ("ARMING", "OFFBOARD", "TAKEOFF", "ROUTE") \
                    and not u.is_armed():
                return f"{u.tag}: unexpectedly disarmed"
            if u.reported.get("offboard") and self.state in ("OFFBOARD", "ARMING", "TAKEOFF", "ROUTE", "ARM_HOLD") \
                    and u.nav_state != NAV_OFFBOARD:
                return f"{u.tag}: left Offboard mode unexpectedly (nav_state={u.nav_state})"
            if self.state in ("OFFBOARD", "ARMING", "TAKEOFF", "ROUTE", "ARM_HOLD") and u.failsafe:
                return f"{u.tag}: PX4 failsafe active"
            if self.state in ("TAKEOFF", "ROUTE") and u.nav_state != NAV_OFFBOARD:
                return f"{u.tag}: not in Offboard mode (nav_state={u.nav_state})"
        return self._contradiction_check(now)

    def _print_status(self, now: float) -> None:
        for u in self.uavs:
            if not u.pos_valid():
                continue
            p = u.shared_pos
            wp = f"{min(u.wp_idx + 1, len(u.route))}/{len(u.route)}" if u.route else "-"
            extra = f" landing={u.landing}" if self.state in ("LANDING", "ABORT") else f" coord={u.coord}"
            self.say_every(f"st{u.id}", 2.0, u.tag,
                           f"N={p[0]:6.2f} E={p[1]:6.2f} alt={u.altitude:5.2f} m wp={wp}{extra}", "[STATUS]")

    # ----- Ctrl+C -----
    def emergency_exit(self) -> None:
        """Ctrl+C: airborne drones are told to LAND, drones still on the ground are DISARMED."""
        if self.state in ("DONE", "FAILED", "INIT") or self.finished:
            return
        todo = [u for u in self.uavs if u.is_armed() or u.was_airborne]
        if not todo:
            return
        say("SKYMIND", "Emergency exit (Ctrl+C or last resort) - airborne drones: LAND, drones on the ground: "
            "DISARM. Published only; this process cannot confirm the outcome - watch QGroundControl.", "[WARN]")
        for _ in range(5):
            for u in todo:
                try:
                    if u.was_airborne or (u.pos_valid() and u.altitude > LANDED_ALT_M):
                        u.cmd_land()
                    else:
                        u.cmd_disarm()
                except Exception:
                    pass
            # Bounded by iteration count, not by the clock: the last-resort path must terminate even if time or the
            # executor misbehaves (6 x 0.05 s ~ 0.3 s between bursts).
            for _spin in range(6):
                try:
                    rclpy.spin_once(self, timeout_sec=0.05)
                except Exception:
                    break


def parse_args(argv):
    p = argparse.ArgumentParser(description="SkyMind two-drone PX4 controller")
    p.add_argument("--arm-only", action="store_true",
                   help="test mode: preflight checks, landed check, frame, Offboard, arm, hold, disarm - NO takeoff")
    p.add_argument("--hold-s", type=float, default=ARM_ONLY_HOLD_DEFAULT_S,
                   help="ARM-ONLY: seconds to stay armed before automatic disarm (ENTER disarms earlier)")
    p.add_argument("--cpa-shadow", action="store_true",
                   help="CPA shadow mode: compute and log predictive CPA metrics without commanding dynamic holds")
    p.add_argument("--authorize", action="store_true",
                   help=f"allow arming/flight; still requires typing {AUTH_TOKEN!r} after pre-flight checks. "
                        "Without it the controller only runs pre-flight checks and exits.")
    p.add_argument("--scenario", default=SCENARIO, choices=sorted(SCENARIOS), help="route/spawn geometry")
    p.add_argument("--coordination", default=COORDINATION_MODE, choices=["full", "cpa", "none", "tactical"],
                   help="full = intersection gate + CPA + guard; cpa = CPA + guard; none = uncoordinated baseline; "
                        "tactical = route-independent horizontal avoidance only")
    p.add_argument("--plan", default=None,
                   help="strategic receipt JSON from tools/group_plan_export.py (CDP1 group planners); the drones follow "
                        "it in time instead of the scenario waypoints")
    p.add_argument("--emergency", type=int, default=None, choices=list(range(1, 11)),
                   help="tactical layer: this drone has declared an emergency (e.g. medical) and keeps its path; "
                        "the other drone takes the full sidestep")
    p.add_argument("--virtual-traffic", action="store_true",
                   help="mixed fleet: include virtual drones from mixed_traffic.py (/skymind/virtual_traffic) in the "
                        "tactical layer and the critical guard; their sidesteps are published on /skymind/virtual_offsets")
    p.add_argument("--vel-ff", action="store_true",
                   help="while following a receipt, declare velocity in OffboardControlMode so PX4 applies the planned "
                        "velocity as feed-forward (A/B-tested against the default position-only declaration)")
    p.add_argument("--allow-collision", action="store_true",
                   help="SIMULATION COLLISION DEMO, only with --coordination none: the 1.0 m critical abort logs "
                        "instead of aborting so the drones can actually collide")
    p.add_argument("--priority", type=int, default=PRIORITY_UAV, choices=[1, 2], help="drone with right of way")
    p.add_argument("--log-dir", default=None, help="write structured run logs (CSV/JSON) under this directory")
    p.add_argument("--run-label", default="", help="free-text label stored in the run metadata (e.g. A-run1)")
    args, unknown = p.parse_known_args(argv)
    if "--ros-args" in unknown:                       # ROS 2 may append its own arguments; those are allowed
        unknown = unknown[:unknown.index("--ros-args")]
    if unknown:
        # A mistyped flag (e.g. --coordinaton) must not silently fly the default condition.
        p.error(f"unrecognised arguments: {' '.join(unknown)}")
    if args.plan and args.coordination not in ("none", "tactical"):
        p.error("--plan (strategic receipt) is supported with --coordination none or tactical")
    if args.emergency and args.coordination != "tactical":
        p.error("--emergency is used by the tactical layer: use --coordination tactical")
    if args.allow_collision and args.coordination != "none":
        p.error("--allow-collision is only allowed with --coordination none (collision demo baseline)")
    return args


def main() -> int:
    args = parse_args(sys.argv[1:])
    apply_scenario(args.scenario, args.priority, args.coordination)
    if args.plan:
        load_plan(args.plan)
    global EMERGENCY_UAV, VEL_FF_DECLARED, VIRTUAL_TRAFFIC
    EMERGENCY_UAV = args.emergency
    VEL_FF_DECLARED = bool(args.vel_ff)
    VIRTUAL_TRAFFIC = bool(args.virtual_traffic)
    if VIRTUAL_TRAFFIC and args.coordination != "tactical":
        say("SKYMIND", "--virtual-traffic needs --coordination tactical", "[ERROR]"); return 2
    if VEL_FF_DECLARED:
        say("SKYMIND", "Velocity feed-forward DECLARED to PX4 while following receipts (--vel-ff)")
    if EMERGENCY_UAV:
        say("SKYMIND", f"EMERGENCY declared by UAV {EMERGENCY_UAV}: it keeps its path; the other drone takes the full "
            f"sidestep (up to {2 * TAC_OFFSET_M:.1f} m)", "[WARN]")
    logger = None
    if args.log_dir:
        from skymind_logger import RunLogger
        logger = RunLogger(args.log_dir, vars(args), config_snapshot())
        say("SKYMIND", f"Run logging to {logger.run_dir}")
    rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
    if not verify_px4_interface():
        say("SKYMIND", "Installed px4_msgs does not match what this controller needs - not starting.", "[ERROR]")
        rclpy.shutdown()
        return 2
    node = SkyMindController(arm_only=args.arm_only, hold_s=max(args.hold_s, 1.0), cpa_shadow=args.cpa_shadow,
                             authorize=args.authorize, logger=logger, allow_collision=args.allow_collision)
    try:
        run_loop(node)
    except KeyboardInterrupt:
        node.emergency_exit()
        node.exit_code = 130
    except BaseException as exc:      # anything that still escapes: never leave without trying to land
        node.report_fault("main loop", exc)
        node.last_resort_exit(f"unexpected {type(exc).__name__} in main loop")
    finally:
        if logger is not None:
            try:
                logger.close(node)
                say("SKYMIND", f"Run log closed: {logger.run_dir}")
            except Exception:
                traceback.print_exc()
    code = node.exit_code
    try:
        node.destroy_node()
        rclpy.shutdown()
    except Exception:
        pass
    return code


def run_loop(node, spin=None, ok=None) -> None:
    """Drive the node. Executor exceptions are recorded and survived; a persistently failing executor (the timer that
    runs the control tick can no longer execute) triggers the last-resort LAND/DISARM burst."""
    spin = spin or (lambda n: rclpy.spin_once(n, timeout_sec=0.05))
    ok = ok or rclpy.ok
    consecutive = 0
    while ok() and not node.finished:
        try:
            spin(node)
            consecutive = 0
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            consecutive += 1
            node.report_fault("ROS executor (spin_once)", exc)
            if consecutive >= SPIN_FAULT_LIMIT:
                node.last_resort_exit(f"ROS executor failed {consecutive} times in a row")
                return


def config_snapshot() -> dict:
    """Every tunable that affects coordination, for the run metadata."""
    keys = ["SCENARIO", "NOMINAL_START_NE", "INTERSECTION_NE", "ROUTES_NE", "PRIORITY_UAV", "COORDINATION_MODE",
            "CRUISE_ALT_M", "CRUISE_SPEED_MS", "CONTROL_RATE_HZ", "STALE_POS_S", "CPA_HORIZON_S", "CPA_TRIGGER_DIST_M",
            "CPA_RELEASE_DIST_M", "CPA_RESUME_MARGIN_M", "CPA_RELEASE_DELAY_S", "CPA_RELEASE_MAX_CLOSING_MS",
            "CPA_MIN_CLOSING_SPEED_MS", "CPA_MAX_HOLD_S", "ZONE_RADIUS_M", "CLEAR_RADIUS_M", "CRITICAL_SEP_M",
            "HARD_SEP_M", "RELEASE_SEP_M", "GUARD_MIN_HOLD_S", "GUARD_MAX_TRIPS", "WP_ACCEPT_RADIUS_M",
            "CARROT_MAX_LEAD_M", "LEG_TIMEOUT_S", "TAC_OFFSET_M", "TAC_OFFSET_RATE_MS", "TAC_RETURN_RATE_MS",
            "TAC_MISS_MIN_M", "TAC_RELEASE_DIST_M", "TAC_RELEASE_DELAY_S"]
    g = globals()
    return {k: g[k] for k in keys}


if __name__ == "__main__":
    sys.exit(main())
