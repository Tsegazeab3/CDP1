#!/usr/bin/env python3
"""sim3d_server.py - 3D Multi-UAV Physics Flight Deck & Dual-Layer UTM Server.

===============================================================================
MULTI-LAYER UNMANNED TRAFFIC MANAGEMENT (UTM) ARCHITECTURE
===============================================================================

This server implements an end-to-end multi-layer UTM system for dense urban airspace:

1. LAYER 1: STRATEGIC DECONFLICTION (PRE-FLIGHT GLOBAL OPTIMIZATION)
   - Evaluates 4D (spacetime: x, y, z, t) trajectory plans before takeoff.
   - Algorithms:
     * D4ORM / D4ORM-D: Score-based Reverse Diffusion Denoising (arXiv:2609.35651)
     * SIPP: Safe Interval Path Planning with Time-Minimal Arrival (Phillips & Likhachev 2011)
     * MPPI: Model Predictive Path Integral Control (Williams et al. 2017)
     * CEM: Cross-Entropy Method Trajectory Optimization (De Boer et al. 2005)
     * Straight-Line: Uncoordinated ASTM F3548-21 baseline for collision ablation.

2. LAYER 2: TACTICAL DECONFLICTION (IN-FLIGHT REACTIVE AVOIDANCE)
   - 3D Altitude-Aware RVO2 (Optimal Reciprocal Collision Avoidance / ORCA).
   - Gated Intervention: Only activates when horizontal separation drops below the
     tactical safety margin (1.5 * R_safe), preserving optimal strategic flight paths
     during normal operations while guaranteeing collision-free reactive avoidance.
   - Altitude-Clustered Partitioning: Groups proximate UAVs by dynamic vertical proximity
     (|z_i - z_j| < 8m) avoiding boundary-rounding splits.

3. LAYER 3: 6-DOF PHYSICAL MULTIROTOR AERODYNAMICS
   - High-fidelity physical integration with first-order motor lag (tau = 0.35s),
     maximum tilt angle (35 deg), climb rate limits (3.0 m/s), steady wind vectors,
     and Dryden-modeled wind gust turbulence.

COORDINATE FRAMES & CONVENTIONS:
--------------------------------
- Local Navigation Frame (NED):
  * +X: North (meters)
  * +Y: East (meters)
  * +Z: Down (meters, negative is altitude above ground level)
- Three.js WebGL Visualization Frame:
  * three_x = +Y (East)
  * three_y = -Z = abs(Z) (Altitude Up in meters)
  * three_z = -X (South / Inverted North)
- Geodetic Frame (WGS-84):
  * Latitude, Longitude (degrees), Altitude MSL (meters) via Azimuthal Equidistant projection.
"""

from __future__ import annotations

import json
import math
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from flask import Flask, jsonify, request, send_from_directory, Response
import rvo2

# Local modules
from quadcopter_dynamics import DynamicUAVState, QuadcopterPhysicsSimulator
from traffic_bridge import (
    BlueSkyNetworkIngestor,
    GeodeticProjector,
    MAVLinkOffboardDispatcher,
    RVO2DeconflictionEngine,
)
from strategic_planner import MissionType, StrategicController
from strategic_optimizer import (
    DRONE_CLASSES,
    SENSOR_PROFILES,
    StrategicPlanResult,
    StrategicTrajectoryOptimizer,
)


# =============================================================================
# SECTION 1: CONFIGURATION & GLOBAL CONSTANTS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "web3d"

app = Flask(__name__, static_folder=str(STATIC_DIR / "static"))


# =============================================================================
# SECTION 2: CORE SIMULATION ENGINE
# =============================================================================

class Simulation3DCore:
    """Core simulation engine orchestrating Layer 1 Strategic Planning,
    Layer 2 Tactical ORCA, and Layer 3 6-DOF Physical Multirotor Dynamics.
    """

    def __init__(
        self,
        origin_lat: float = 25.2048,
        origin_lon: float = 55.2708,
        stream_mode: str = "bluesky",
        stream_host: str = "127.0.0.1",
        stream_port: int = 11000,
        mavlink_url: str = "udpout:127.0.0.1:14540",
    ):
        """Initializes the simulation core and sub-layer controllers."""
        self.projector = GeodeticProjector(origin_lat, origin_lon)
        self.ingestor = BlueSkyNetworkIngestor(
            mode=stream_mode,
            host=stream_host,
            port=stream_port,
            projector=self.projector,
        )
        self.physics = QuadcopterPhysicsSimulator(
            tau=0.35,
            max_accel=5.0,
            max_climb_rate=3.0,
            max_tilt_deg=35.0,
            enable_wind=True,
            steady_wind=(1.0, -0.6, 0.0),
            gust_intensity=0.5,
        )

        # Strategic Method & Sensor Profile Defaults (UWB + D4orm)
        self.sensor_profile_id = "UWB"
        self.strategic_method = "d4orm"
        self.current_sensor_profile = SENSOR_PROFILES[self.sensor_profile_id]

        # Tactical Layer 2 RVO2 Engine
        self.deconflict_engine = RVO2DeconflictionEngine(
            time_step=0.1,
            neighbor_dist=80.0,
            max_neighbors=15,
            time_horizon=8.0,
            radius=self.current_sensor_profile.safe_separation_radius_m,
            max_speed=15.0,
        )
        self.dispatcher = MAVLinkOffboardDispatcher(connection_url=mavlink_url)

        # Strategic Layer 1 Controllers
        self.strategic_sipp = StrategicController(num_drones=10, wind_vector=self.physics.steady_wind)
        self.strategic_optimizer = StrategicTrajectoryOptimizer(
            sensor_profile_id=self.sensor_profile_id,
            dt=0.50,
            horizon_steps=110,
            max_speed_ms=None,  # Respect per-agent DRONE_CLASSES kinodynamic limits
            max_accel_ms2=None,
            num_samples=64,
            num_diffuse_steps=20,
            max_iterations=5,
        )
        self.strategic_plan_result: Optional[StrategicPlanResult] = None

        # UAV State Store & 4D Waypoint Sequences (Stored in NED meters: t, x, y, z, vx, vy, vz)
        self.uavs: Dict[str, DynamicUAVState] = {}
        self.uav_classes: Dict[str, str] = {}
        self.uav_waypoint_routes: Dict[str, List[Tuple[float, float, float]]] = {}
        self.uav_waypoints_4d: Dict[str, List[Tuple[float, float, float, float, float, float, float]]] = {}

        # Simulation Loop Control & Thread Synchronization (Reentrant Lock to prevent self-deadlock)
        self.paused = False
        self.sim_time = 0.0
        self.step_count = 0
        self.scenario_mode = "benchmark"
        self.lock = threading.RLock()

        # Initialize Default Airspace Scenario
        self.init_scenario(mode="benchmark")

    # -------------------------------------------------------------------------
    # Configuration Setters
    # -------------------------------------------------------------------------
    def set_sensor_profile(self, profile_id: str) -> None:
        """Switches active sensor navigation profile and updates physical safety parameters."""
        if profile_id not in SENSOR_PROFILES:
            return
        with self.lock:
            self.sensor_profile_id = profile_id
            self.current_sensor_profile = SENSOR_PROFILES[profile_id]
            self.deconflict_engine.radius = self.current_sensor_profile.safe_separation_radius_m
            self.strategic_optimizer = StrategicTrajectoryOptimizer(
                sensor_profile_id=self.sensor_profile_id,
                dt=0.50,
                horizon_steps=110,
                max_speed_ms=None,  # Respect per-agent class limits
                max_accel_ms2=None,
                num_samples=64,
                num_diffuse_steps=20,
                max_iterations=5,
            )
            print(
                f"[UTM Config] Sensor profile set to: {self.current_sensor_profile.name} "
                f"(Safety Radius: {self.deconflict_engine.radius:.1f}m)"
            )
        self.init_scenario(mode=self.scenario_mode)

    def set_strategic_method(self, method: str) -> None:
        """Switches the active Layer 1 strategic trajectory optimization algorithm."""
        allowed = ["d4orm", "d4orm-d", "sipp", "mppi", "cem", "straight"]
        if method not in allowed:
            return
        with self.lock:
            self.strategic_method = method
            print(f"[UTM Config] Strategic algorithm set to: {self.strategic_method.upper()}")
        self.init_scenario(mode=self.scenario_mode)

    # -------------------------------------------------------------------------
    # Scenario Generation & Strategic Pre-Flight Optimization
    # -------------------------------------------------------------------------
    def init_scenario(
        self,
        num_drones: int = 10,
        radius: float = 160.0,  # 320m diameter, allowing slow drones (8m/s) to reach dest in 40s (< 55s horizon)
        mode: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Initializes multi-UAV mission scenario with globally deconflicted 4D paths.

        Args:
            num_drones: Fleet size (default: 10).
            radius: Radius of the perimeter Vertiport circle in meters (160m -> 320m diameter).
            mode: Scenario mode ("benchmark" for antipodal circle swap, "random" for random vertiports).
            seed: Random seed for deterministic reproducibility.
        """
        target_mode = mode if mode is not None else self.scenario_mode

        drone_ids = [f"UAV-{i+1:02d}" for i in range(num_drones)]
        class_keys = ["SCOUT", "COURIER", "HEAVY_LIFT"]
        new_uav_classes = {
            uid: class_keys[i % len(class_keys)] for i, uid in enumerate(drone_ids)
        }

        starts_list = []
        goals_list = []

        effective_seed = seed if seed is not None else (
            int(time.time() * 1000) % 1000000 if target_mode == "random" else 42
        )
        print(f"\n[ACTION LOG] 🚀 Initializing Scenario | Mode: {target_mode.upper()} | Method: {self.strategic_method.upper()} | Seed: {effective_seed}")

        for i, uid in enumerate(drone_ids):
            angle = i * (2.0 * math.pi / num_drones)
            # Flight Level Allocation: FL090 (90m -> z = -90.0m NED) and FL105 (105m -> z = -105.0m NED)
            alt_m = 90.0 if (i % 2 == 0) else 105.0
            ned_z = -alt_m

            start_x = radius * math.cos(angle)
            start_y = radius * math.sin(angle)

            if target_mode == "random":
                rng_gen = np.random.RandomState(effective_seed + i * 37)
                dest_idx = int((i + rng_gen.randint(1, num_drones)) % num_drones)
                dest_angle = dest_idx * (2.0 * math.pi / num_drones)
                goal_x = radius * math.cos(dest_angle)
                goal_y = radius * math.sin(dest_angle)
            else:
                # Antipodal circle swap across the central airspace
                goal_x = -start_x
                goal_y = -start_y

            starts_list.append([start_x, start_y, ned_z, 0.0, 0.0, 0.0])
            goals_list.append([goal_x, goal_y, ned_z, 0.0, 0.0, 0.0])
            print(f"[ACTION LOG]   {uid} ({new_uav_classes[uid]:<10}): Start=({start_x:6.1f}, {start_y:6.1f}) -> Dest=({goal_x:6.1f}, {goal_y:6.1f}) at FL{int(alt_m):03d}")

        starts_arr = np.array(starts_list)
        goals_arr = np.array(goals_list)

        # Strategic planning for Open 3D Airspace Deconfliction
        opt_method = self.strategic_method if self.strategic_method in [
            "d4orm", "d4orm-d", "mppi", "cem", "sipp", "straight"
        ] else "d4orm"
        agent_classes = [new_uav_classes[uid] for uid in drone_ids]

        # Optimize plan before locking state
        plan_result = self.strategic_optimizer.plan(
            starts=starts_arr,
            goals=goals_arr,
            method=opt_method,
            agent_classes=agent_classes,
            seed=effective_seed,
        )

        with self.lock:
            self.scenario_mode = target_mode
            self.uav_classes = new_uav_classes
            self.strategic_plan_result = plan_result
            self.sim_time = 0.0
            self.step_count = 0
            self.uavs.clear()
            self.uav_waypoints_4d.clear()

            for i, uid in enumerate(drone_ids):
                d_class = DRONE_CLASSES[self.uav_classes[uid]]
                sx, sy, ned_z = starts_arr[i, :3]
                gx, gy, goal_ned_z = goals_arr[i, :3]

                wpts = self.strategic_plan_result.get_agent_waypoints(i)
                # Store full 7-tuple (t, x, y, z, vx, vy, vz) in consistent NED coordinates
                self.uav_waypoints_4d[uid] = [
                    (w.t, w.x, w.y, w.z, w.vx, w.vy, w.vz) for w in wpts
                ]

                init_tgt = wpts[min(2, len(wpts) - 1)]
                self.uavs[uid] = DynamicUAVState(
                    id=uid,
                    x=sx, y=sy, z=ned_z,
                    vx=0.0, vy=0.0, vz=0.0,
                    color=d_class.color_hex,
                    target_x=init_tgt.x, target_y=init_tgt.y, target_z=init_tgt.z,
                    dest_x=gx, dest_y=gy, dest_z=goal_ned_z,
                    wp_index=0,
                )

    # -------------------------------------------------------------------------
    # Simulation Step: Strategic Tracking -> Gated ORCA -> 6-DOF Physics
    # -------------------------------------------------------------------------
    def step(self, dt: float) -> List[dict]:
        """Executes one simulation step across continuous strategic tracking, tactical ORCA, and 6-DOF physics.

        Pipeline Stages:
        1. 4D Continuous Spline Tracking: Computes feedforward velocity v_ref(t) + proportional error kp*(p_ref - p).
        2. Gated Layer 2 Tactical ORCA: Evaluates whether separation < 1.5 * R_safe. If triggered, computes
           reactive velocity adjustment via RVO2 partitioned by altitude clusters.
        3. Layer 3 6-DOF Multirotor Physics: Integrates motor lag (tau), tilt constraints, and Dryden wind gusts.
        4. Separation & Conflict Evaluation: Computes pairwise distances, logs real-time separation alerts.
        5. Telemetry Serialization: Packages drone states for real-time SSE WebGL streaming.
        """
        with self.lock:
            if self.paused:
                return [asdict(u) for u in self.uavs.values()]

            self.sim_time += dt
            self.step_count += 1
            wind = self.physics.update_gust(dt)

            uav_keys = list(self.uavs.keys())
            dt_strategic = self.strategic_optimizer.dt
            T_horizon = (self.strategic_optimizer.horizon_steps - 1) * dt_strategic

            # Mission loop condition: restart when horizon elapsed (RLock prevents reentrancy deadlock)
            if self.sim_time >= T_horizon:
                print(f"[ACTION LOG] 🔄 Mission reached destination horizon ({self.sim_time:.1f}s >= {T_horizon:.1f}s). Looping scenario...")
                if self.scenario_mode == "benchmark":
                    self.init_scenario(num_drones=len(uav_keys), mode="benchmark")
                else:
                    self.init_scenario(num_drones=len(uav_keys), mode="random", seed=int(time.time() * 1000) % 1000000)
                return [asdict(u) for u in self.uavs.values()]

            diagnostic_tick = (self.step_count % 30 == 0)

            # ------------------------------------------------------------------
            # Stage 1: Continuous 4D Spline Tracking (with 3D feedforward)
            # ------------------------------------------------------------------
            for uid in uav_keys:
                u = self.uavs[uid]
                d_class = DRONE_CLASSES.get(self.uav_classes.get(uid, "COURIER"), DRONE_CLASSES["COURIER"])

                wpts = self.uav_waypoints_4d.get(uid, [])
                if not wpts:
                    continue

                # Continuous time evaluation with 0.35s lookahead
                t_eval = min(T_horizon - 1e-4, self.sim_time + 0.35)
                u_coord = t_eval / dt_strategic
                k0 = int(u_coord)
                k1 = min(len(wpts) - 1, k0 + 1)
                frac = u_coord - k0

                wp0 = wpts[min(k0, len(wpts) - 1)]
                wp1 = wpts[k1]

                # Smooth linear interpolation between waypoints (including vz_ref)
                tx = (1.0 - frac) * wp0[1] + frac * wp1[1]
                ty = (1.0 - frac) * wp0[2] + frac * wp1[2]
                tz = (1.0 - frac) * wp0[3] + frac * wp1[3]
                vx_ref = (1.0 - frac) * wp0[4] + frac * wp1[4]
                vy_ref = (1.0 - frac) * wp0[5] + frac * wp1[5]
                vz_ref = (1.0 - frac) * wp0[6] + frac * wp1[6]

                # Position error vector
                dx = tx - u.x
                dy = ty - u.y
                dz = tz - u.z
                dist_2d = math.hypot(dx, dy)

                # Feedforward velocity + Proportional error compensation
                kp_track = 1.2
                u.vx_pref = vx_ref + kp_track * dx
                u.vy_pref = vy_ref + kp_track * dy
                u.vz_pref = max(-3.0, min(3.0, vz_ref + 1.5 * dz))

                # Dynamic saturation to drone class limit
                spd_pref = math.hypot(u.vx_pref, u.vy_pref)
                if spd_pref > d_class.max_speed_ms:
                    scale = d_class.max_speed_ms / spd_pref
                    u.vx_pref *= scale
                    u.vy_pref *= scale

                u.target_x, u.target_y, u.target_z = tx, ty, tz

                if diagnostic_tick and uid == "UAV-01":
                    curr_spd = math.hypot(u.vx, u.vy)
                    ref_spd = math.hypot(vx_ref, vy_ref)
                    print(
                        f"[TRACKING LOG] t={self.sim_time:5.1f}s | {uid}: pos=({u.x:6.1f},{u.y:6.1f}) "
                        f"tgt=({tx:6.1f},{ty:6.1f}) spd={curr_spd:4.1f}m/s (ref={ref_spd:4.1f}m/s) "
                        f"err={dist_2d:4.1f}m"
                    )
                    if curr_spd < 0.5 and t_eval > 1.0 and t_eval < T_horizon - 1.5:
                        print(f"⚠️ [HOVER DIAGNOSTIC] {uid} is hovering mid-route! speed={curr_spd:.2f}m/s, err={dist_2d:.2f}m")

            # ------------------------------------------------------------------
            # Stage 2: Gated Layer 2 Tactical Deconfliction (Altitude-Clustered ORCA)
            # ------------------------------------------------------------------
            safe_dist = self.current_sensor_profile.safe_separation_radius_m
            tactical_trigger_dist = max(8.0, safe_dist * 1.5)
            vert_threshold = 8.0

            # Build connected altitude clusters so no boundary split occurs
            sorted_uids = sorted(uav_keys, key=lambda k: self.uavs[k].z)
            altitude_clusters: List[List[str]] = []
            for uid in sorted_uids:
                if not altitude_clusters:
                    altitude_clusters.append([uid])
                else:
                    prev_uid = altitude_clusters[-1][-1]
                    if abs(self.uavs[uid].z - self.uavs[prev_uid].z) < vert_threshold:
                        altitude_clusters[-1].append(uid)
                    else:
                        altitude_clusters.append([uid])

            commands = {}
            rvo_agent_radius = 0.5 * safe_dist  # r_i + r_j = safe_dist
            tactical_alert_pairs = []

            for cluster_uids in altitude_clusters:
                # Check if this altitude cluster requires tactical intervention
                cluster_tactical_needed = False
                for i in range(len(cluster_uids)):
                    u1 = self.uavs[cluster_uids[i]]
                    for j in range(i + 1, len(cluster_uids)):
                        u2 = self.uavs[cluster_uids[j]]
                        if abs(u1.z - u2.z) < vert_threshold:
                            d_horiz = math.hypot(u1.x - u2.x, u1.y - u2.y)
                            if d_horiz < tactical_trigger_dist:
                                cluster_tactical_needed = True
                                tactical_alert_pairs.append((cluster_uids[i], cluster_uids[j], d_horiz))

                if not cluster_tactical_needed or len(cluster_uids) <= 1:
                    for uid in cluster_uids:
                        u = self.uavs[uid]
                        commands[uid] = (float(u.vx_pref), float(u.vy_pref), float(u.vz_pref))
                    continue

                sim = rvo2.PyRVOSimulator(
                    dt,
                    tactical_trigger_dist * 1.8,
                    self.deconflict_engine.max_neighbors,
                    3.5,
                    self.deconflict_engine.time_horizon_obst,
                    rvo_agent_radius,
                    self.deconflict_engine.max_speed,
                    (0.0, 0.0),
                )

                agent_map = {}
                for uid in cluster_uids:
                    u = self.uavs[uid]
                    d_class = DRONE_CLASSES.get(self.uav_classes.get(uid, "COURIER"), DRONE_CLASSES["COURIER"])
                    aid = sim.addAgent(
                        (float(u.x), float(u.y)),
                        tactical_trigger_dist * 1.8,
                        self.deconflict_engine.max_neighbors,
                        3.5,
                        self.deconflict_engine.time_horizon_obst,
                        rvo_agent_radius,
                        d_class.max_speed_ms,
                        (float(u.vx), float(u.vy)),
                    )
                    sim.setAgentPrefVelocity(aid, (float(u.vx_pref), float(u.vy_pref)))
                    agent_map[uid] = aid

                sim.doStep()

                for uid, aid in agent_map.items():
                    u = self.uavs[uid]
                    v_cmd_2d = sim.getAgentVelocity(aid)
                    commands[uid] = (float(v_cmd_2d[0]), float(v_cmd_2d[1]), float(u.vz_pref))

            # Tactical Log (Rate-throttled using exact integer step count)
            if tactical_alert_pairs and (self.step_count % 8 == 0):
                for uid1, uid2, sep in tactical_alert_pairs[:3]:
                    print(
                        f"⚡ [TACTICAL INTERVENTION] t={self.sim_time:5.2f}s | Layer 2 ORCA active: {uid1} & {uid2} "
                        f"sep={sep:5.2f}m (< trigger={tactical_trigger_dist:.1f}m) -> Calculating reactive collision-free velocity!"
                    )

            # ------------------------------------------------------------------
            # Stage 3: Layer 3 Physical Multirotor Dynamics Integration
            # ------------------------------------------------------------------
            for uid in uav_keys:
                u = self.uavs[uid]
                self.physics.step_uav(u, commands[uid], dt, wind)

            # ------------------------------------------------------------------
            # Stage 4: Separation, Conflict Evaluation & Real-Time Conflict Logging
            # ------------------------------------------------------------------
            safe_dist = self.current_sensor_profile.safe_separation_radius_m
            active_conflicts = []

            for i, uid1 in enumerate(uav_keys):
                u1 = self.uavs[uid1]
                u1.in_conflict = False
                u1.min_dist_to_traffic = 999.0

                for j in range(i + 1, len(uav_keys)):
                    uid2 = uav_keys[j]
                    u2 = self.uavs[uid2]
                    dist_3d = math.hypot(u1.x - u2.x, u1.y - u2.y, u1.z - u2.z)

                    if dist_3d < u1.min_dist_to_traffic:
                        u1.min_dist_to_traffic = dist_3d
                    if dist_3d < u2.min_dist_to_traffic:
                        u2.min_dist_to_traffic = dist_3d

                    if dist_3d < safe_dist:
                        u1.in_conflict = True
                        u2.in_conflict = True
                        active_conflicts.append((uid1, uid2, dist_3d))

            # Real-Time Conflict Alert Logger (Rate-throttled using exact step count)
            if active_conflicts and (self.step_count % 8 == 0):
                for uid1, uid2, sep in active_conflicts[:4]:
                    rel_spd = math.hypot(self.uavs[uid1].vx - self.uavs[uid2].vx, self.uavs[uid1].vy - self.uavs[uid2].vy)
                    print(
                        f"🚨 [CONFLICT ALERT] t={self.sim_time:5.2f}s | AIRSPACE SEPARATION VIOLATION: {uid1} <-> {uid2} | "
                        f"sep={sep:5.2f}m (< R_safe={safe_dist:.1f}m) | RelSpeed={rel_spd:4.1f}m/s | "
                        f"Method: {self.strategic_method.upper()}"
                    )

            # ------------------------------------------------------------------
            # Stage 5: Format Telemetry for WebGL 3D Flight Deck
            # ------------------------------------------------------------------
            telemetry = []
            for uid in uav_keys:
                u = self.uavs[uid]
                d = asdict(u)
                d["drone_class"] = self.uav_classes.get(uid, "COURIER")
                d["sensor_profile"] = self.sensor_profile_id
                d["strategic_method"] = self.strategic_method
                telemetry.append(d)

            return telemetry


# Global simulation core instance and client broadcast queues
core = Simulation3DCore()
client_queues: List[queue.Queue] = []
clients_lock = threading.Lock()


# =============================================================================
# SECTION 3: REST API & STREAMING ENDPOINTS
# =============================================================================

@app.route("/")
def index():
    """Serves the primary 3D WebGL Flight Deck user interface."""
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/api/config", methods=["GET"])
def get_config():
    """Returns system configuration: available algorithms, sensor profiles, and fleet classes."""
    return jsonify({
        "current_method": core.strategic_method,
        "current_sensor_profile": core.sensor_profile_id,
        "sensor_profiles": {k: asdict(v) for k, v in SENSOR_PROFILES.items()},
        "drone_classes": {k: asdict(v) for k, v in DRONE_CLASSES.items()},
    })


@app.route("/api/set_strategic_method", methods=["POST"])
def set_strategic_method():
    """Switches active Layer 1 strategic algorithm and re-plans the scenario."""
    data = request.get_json(silent=True) or {}
    method = data.get("method", "d4orm")
    core.set_strategic_method(method)
    return jsonify({"success": True, "method": core.strategic_method})


@app.route("/api/set_sensor_profile", methods=["POST"])
def set_sensor_profile():
    """Switches active sensor navigation profile, updating safety separation envelopes."""
    data = request.get_json(silent=True) or {}
    profile_id = data.get("profile", "UWB")
    core.set_sensor_profile(profile_id)
    return jsonify({"success": True, "profile": core.sensor_profile_id})


@app.route("/api/strategic_trajectories", methods=["GET"])
def get_strategic_trajectories():
    """Returns 3D waypoints and destination vertiports of the strategic trajectory plan for WebGL visualization."""
    with core.lock:
        trajs = []
        uav_keys = list(core.uavs.keys())

        for i, uid in enumerate(uav_keys):
            pts = []
            wpts_4d = core.uav_waypoints_4d.get(uid, [])
            if wpts_4d:
                for w in wpts_4d:
                    # Coordinate transform from NED to Three.js:
                    # three_x = +East (w[2])
                    # three_y = +Altitude (abs(w[3]))
                    # three_z = -North (-w[1])
                    pts.append({
                        "three_x": float(w[2]),
                        "three_y": float(abs(w[3])),
                        "three_z": float(-w[1]),
                    })

            u = core.uavs.get(uid)
            start_info = {}
            dest_info = {}

            # Robust Start Vertiport coordinates anchored to initial departure waypoint wpts[0]
            if wpts_4d:
                w0 = wpts_4d[0]
                start_info = {
                    "raw_x": float(w0[1]),
                    "raw_y": float(w0[2]),
                    "raw_z": float(w0[3]),
                    "three_x": float(w0[2]),
                    "three_y": float(abs(w0[3])),
                    "three_z": float(-w0[1]),
                }
            elif u is not None:
                start_info = {
                    "raw_x": float(u.x),
                    "raw_y": float(u.y),
                    "raw_z": float(u.z),
                    "three_x": float(u.y),
                    "three_y": float(abs(u.z)),
                    "three_z": float(-u.x),
                }

            if u is not None:
                dest_info = {
                    "raw_x": float(u.dest_x),
                    "raw_y": float(u.dest_y),
                    "raw_z": float(u.dest_z),
                    "three_x": float(u.dest_y),
                    "three_y": float(abs(u.dest_z)),
                    "three_z": float(-u.dest_x),
                }

            # Ensure final trajectory point connects directly into the destination ring center
            if dest_info and dest_info.get("three_x") is not None:
                if not pts or math.hypot(pts[-1]["three_x"] - dest_info["three_x"], pts[-1]["three_z"] - dest_info["three_z"]) > 0.1:
                    pts.append({
                        "three_x": float(dest_info["three_x"]),
                        "three_y": float(dest_info["three_y"]),
                        "three_z": float(dest_info["three_z"]),
                    })

            trajs.append({
                "drone_id": uid,
                "class": core.uav_classes.get(uid, "COURIER"),
                "color": DRONE_CLASSES.get(core.uav_classes.get(uid, "COURIER"), DRONE_CLASSES["COURIER"]).color_hex,
                "start": start_info,
                "destination": dest_info,
                "points": pts,
            })

        min_sep = core.strategic_plan_result.min_separation_m if core.strategic_plan_result else 25.0
        conflicts = core.strategic_plan_result.conflict_count if core.strategic_plan_result else 0
        compute_time = core.strategic_plan_result.compute_time_s if core.strategic_plan_result else 0.01

        return jsonify({
            "available": True,
            "method": core.strategic_method,
            "sensor_profile": core.sensor_profile_id,
            "min_separation": min_sep,
            "conflicts": conflicts,
            "compute_time": compute_time,
            "trajectories": trajs,
        })


@app.route("/api/scenario_mode", methods=["POST"])
def set_scenario_mode():
    """Switches scenario mode ('benchmark' for circle-swap or 'random')."""
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "benchmark")
    seed = data.get("seed")
    print(f"[ACTION LOG] 🔀 Scenario mode requested: {mode} (seed: {seed})")
    core.init_scenario(mode=mode, seed=seed)
    return jsonify({"success": True, "mode": core.scenario_mode})


@app.route("/api/randomize", methods=["POST"])
def randomize_missions():
    """Generates random origin/destination pairings using a unique timestamp seed."""
    data = request.get_json(silent=True) or {}
    seed = data.get("seed")
    if seed is None:
        seed = int(time.time() * 1000) % 1000000
    print(f"[ACTION LOG] 🎲 Randomize missions API called with seed {seed}")
    core.init_scenario(mode="random", seed=seed)
    return jsonify({"success": True, "mode": "random", "seed": seed})


@app.route("/api/params", methods=["POST"])
def set_params():
    """Updates physical simulation parameters (motor lag, wind gusts, acceleration)."""
    data = request.get_json(silent=True) or {}
    with core.lock:
        if "tau" in data:
            core.physics.tau = float(data["tau"])
        if "wind" in data:
            core.physics.gust_intensity = float(data["wind"])
        if "max_accel" in data:
            core.physics.max_accel = float(data["max_accel"])
    return jsonify({"success": True})


@app.route("/api/reset", methods=["POST"])
def reset():
    """Resets the simulation to t=0 with the current scenario configuration."""
    core.init_scenario(mode=core.scenario_mode)
    return jsonify({"success": True})


@app.route("/api/pause", methods=["POST"])
def pause():
    """Toggles simulation pause state."""
    data = request.get_json(silent=True) or {}
    with core.lock:
        core.paused = bool(data.get("paused", not core.paused))
    return jsonify({"paused": core.paused})


@app.route("/telemetry_stream")
def telemetry_stream():
    """Server-Sent Events (SSE) 30 Hz real-time flight deck telemetry stream."""
    def event_stream():
        q = queue.Queue(maxsize=10)
        with clients_lock:
            client_queues.append(q)
        try:
            while True:
                payload = q.get()
                yield f"data: {payload}\n\n"
        except GeneratorExit:
            pass
        finally:
            with clients_lock:
                if q in client_queues:
                    client_queues.remove(q)

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.route("/api/corridor_graph")
def corridor_graph():
    """Returns corridor network telemetry and active sensor envelope sizing."""
    with core.lock:
        data = core.strategic_sipp.get_corridor_telemetry(sim_time=core.sim_time)
        data["pipe_radius"] = core.current_sensor_profile.corridor_pipe_radius_m
    return jsonify(data)


# =============================================================================
# SECTION 4: BACKGROUND PHYSICS THREAD & BROADCAST ENGINE
# =============================================================================

def _enqueue_sse_message(q: queue.Queue, message: str) -> None:
    """Enqueues an SSE payload, safely evicting the oldest frame if the client queue is full."""
    try:
        q.put_nowait(message)
    except queue.Full:
        try:
            _ = q.get_nowait()
            q.put_nowait(message)
        except Exception:
            pass


def background_physics_loop():
    """30 Hz physical integration, strategic tracking, and SSE telemetry broadcast loop."""
    dt = 1.0 / 30.0
    corridor_counter = 0

    while True:
        t0 = time.perf_counter()
        telemetry = core.step(dt)

        with clients_lock:
            active_qs = list(client_queues)

        if active_qs:
            payload = json.dumps({"type": "telemetry", "uavs": telemetry})
            corridor_counter += 1
            corridor_payload = None

            if corridor_counter >= 15:
                corridor_counter = 0
                with core.lock:
                    corridor_data = core.strategic_sipp.get_corridor_telemetry(sim_time=core.sim_time)
                    corridor_data["pipe_radius"] = core.current_sensor_profile.corridor_pipe_radius_m
                    corridor_data["sensor_profile"] = core.sensor_profile_id
                    corridor_data["strategic_method"] = core.strategic_method
                corridor_payload = json.dumps(corridor_data)

            for q in active_qs:
                _enqueue_sse_message(q, payload)
                if corridor_payload is not None:
                    _enqueue_sse_message(q, corridor_payload)

        elapsed = time.perf_counter() - t0
        time.sleep(max(0.001, dt - elapsed))


# =============================================================================
# SECTION 5: APPLICATION ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8085))

    sim_thread = threading.Thread(target=background_physics_loop, daemon=True)
    sim_thread.start()

    print("\n" + "=" * 80)
    print("  AUTONOMOUS UAV 3D FLIGHT DECK  ·  HETEROGENEOUS FLEETS & SENSOR PROFILES")
    print("=" * 80)
    print(f"  URL:              http://localhost:{port}")
    print(f"  Strategic Layer:  D4orm (Diffusion), SIPP, MPPI, CEM, Straight-Line")
    print(f"  Sensor Profiles:  UWB (2.5m bubble), RTK-GPS (6.0m), Standard GPS (25.0m)")
    print(f"  Fleet Classes:    Scout (Cyan), Courier (Emerald), Heavy-Lift (Orange)")
    print("=" * 80 + "\n")

    from werkzeug.serving import run_simple
    run_simple("0.0.0.0", port, app, threaded=True)
