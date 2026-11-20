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
import threading
import time
from collections import deque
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
import airspace
import plan_tracker
from drone_models import DRONE_MODELS
from strategic_optimizer import (
    SENSOR_PROFILES,
    StrategicPlanResult,
    StrategicTrajectoryOptimizer,
)


# =============================================================================
# SECTION 1: CONFIGURATION & GLOBAL CONSTANTS
# =============================================================================

# The UI's "Max Acceleration" slider default; at this value drones fly with
# exactly their registered acceleration limits.
PHYSICS_REFERENCE_ACCEL = 5.0

# Fleet: one of each registered outdoor model (drone_models.py, D18), with
# classes interleaved around the circle. The MICRO models (Crazyflie, LiteWing)
# are indoor UWB platforms and are left out of this 320 m outdoor arena.
FLEET_MODELS = (
    "dji_mini_4_pro", "dji_matrice_350_rtk", "freefly_alta_x",
    "dji_mavic_3_enterprise", "dji_inspire_3", "dji_flycart_30",
    "skydio_x2e", "freefly_astro", "harris_aerial_carrier_h6",
    "autel_evo_ii_pro_v3", "yuneec_h520e", "gryphon_dynamics_gdx8",
)

# Drones always depart from fixed, evenly spaced vertiports on this circle;
# "New Destinations" assigns each one a different vertiport.
VERTIPORT_RADIUS_M = 160.0

# Sampling planners (D4ORM, MPPI, CEM) iterate until the plan is valid, with no
# wall-clock limit; this cap only stops a plan that will never become valid.
PLANNER_MAX_ITERATIONS = 200

# Flight ends this long after the last planned arrival, so the physical drones
# (which lag the reference slightly) settle on their pads before pausing.
ARRIVAL_GRACE_S = 5.0

# Corridor SIPP only supports the antipodal circle swap, so the deck omits it.
STRATEGIC_METHODS = ("d4orm", "d4orm-d", "mppi", "cem", "sipp", "sipp-3d", "fcfs", "straight")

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

        # Strategic Layer 1 Optimizer
        self.strategic_optimizer = self._make_optimizer()
        self.strategic_plan_result: Optional[StrategicPlanResult] = None

        # Background planning state: the planner runs in its own thread and
        # publishes every round so the deck can show the plan converging.
        self.planning = False
        self.plan_progress: Optional[dict] = None
        self.preview_trajectories: Optional[np.ndarray] = None
        self.starts = np.zeros((0, 6))
        self.goals = np.zeros((0, 6))

        # Shared strategic rules for the live view (DECISION_LOG D1-D4, D12)
        self.live_sep: Optional[airspace.SeparationMatrices] = None
        self.bands: List[Tuple[float, float]] = []
        self.uav_index: Dict[str, int] = {}
        self.uav_zone: Dict[str, dict] = {}       # approximate own ellipsoid for drawing
        self.uav_schedule: Dict[str, Tuple[float, float]] = {}  # (depart_t, arrive_t)
        self.uav_band: Dict[str, int] = {}
        self.failed_uavs: Set[str] = set()
        self.events: deque = deque(maxlen=60)    # layer-transition notifications
        self._event_id = 0
        self.plan_id = 0                         # bumps on every new strategic plan
        self._open_conflicts: Dict[Tuple[str, str], dict] = {}
        self.conflict_log: deque = deque(maxlen=200)  # finished conflicts this session

        # UAV State Store & 4D Waypoint Sequences (Stored in NED meters: t, x, y, z, vx, vy, vz)
        self.uavs: Dict[str, DynamicUAVState] = {}
        self.uav_models: Dict[str, str] = {}  # drone id -> registered model id
        self.uav_waypoints_4d: Dict[str, List[Tuple[float, float, float, float, float, float, float]]] = {}

        # Simulation Loop Control & Thread Synchronization (Reentrant Lock to prevent self-deadlock)
        self.paused = True   # drones only fly after the user presses Move
        self.auto_mode = False  # Auto: on arrival, draw new destinations, plan and fly again
        self.sim_time = 0.0
        self.step_count = 0
        self.lock = threading.RLock()

        # Drones wait on their departure pads; the first plan is started by main.
        self._new_fleet_layout()
        self._reset_fleet_to_starts()

    def _make_optimizer(self) -> StrategicTrajectoryOptimizer:
        return StrategicTrajectoryOptimizer(
            sensor_profile_id=self.sensor_profile_id,
            dt=0.50,
            horizon_steps=110,
            max_speed_ms=None,  # each drone keeps its registered limits
            max_accel_ms2=None,
            num_samples=64,
            num_diffuse_steps=20,
            max_iterations=PLANNER_MAX_ITERATIONS,
            time_budget_s=None,
        )

    # -------------------------------------------------------------------------
    # Configuration Setters (both re-plan the current missions)
    # -------------------------------------------------------------------------
    def set_sensor_profile(self, profile_id: str) -> bool:
        """Switches the sensor profile and re-plans. False while a plan is running."""
        with self.lock:
            if profile_id not in SENSOR_PROFILES or self.planning:
                return False
            self.sensor_profile_id = profile_id
            self.current_sensor_profile = SENSOR_PROFILES[profile_id]
            self.deconflict_engine.radius = self.current_sensor_profile.safe_separation_radius_m
            self.strategic_optimizer = self._make_optimizer()
            print(f"[UTM Config] Sensor profile: {self.current_sensor_profile.name} "
                  f"(safety radius {self.deconflict_engine.radius:.1f} m)")
            return self.start_planning(new_goals=False)

    def set_strategic_method(self, method: str) -> bool:
        """Switches the strategic algorithm and re-plans. False while a plan is running."""
        with self.lock:
            if method not in STRATEGIC_METHODS or self.planning:
                return False
            self.strategic_method = method
            print(f"[UTM Config] Strategic algorithm: {method.upper()}")
            return self.start_planning(new_goals=False)

    def set_paused(self, paused: bool) -> bool:
        """Pause / Move. Moving needs a finished plan; Move after arrival replays the mission."""
        with self.lock:
            if not paused:
                if self.planning or self.strategic_plan_result is None:
                    return self.paused
                if self.sim_time >= self._flight_end_time():
                    self._reset_fleet_to_starts()
            self.paused = paused
            return self.paused

    # -------------------------------------------------------------------------
    # Fleet Layout & Background Strategic Planning
    # -------------------------------------------------------------------------
    def _new_fleet_layout(self, seed: Optional[int] = None, from_current_goals: bool = False) -> None:
        """Each drone departs from a pad on the circle and gets a different random destination pad.

        By default drone i departs from its home pad i. With from_current_goals=True
        (Auto mode) each drone departs from the pad it just landed on, so missions chain.
        """
        n = len(FLEET_MODELS)
        rng = np.random.default_rng(seed)
        # Derangement: nobody is sent to its own pad. A zero-length mission never
        # counts as "reached", so such a plan could never become valid.
        perm = rng.permutation(n)
        while np.any(perm == np.arange(n)):
            perm = rng.permutation(n)
        start_pad = getattr(self, "goal_pad", None) if from_current_goals else None
        if start_pad is None:
            start_pad = np.arange(n)
        # start_pad is a permutation, so start_pad[perm[i]] != start_pad[i].
        self.start_pad, self.goal_pad = start_pad, start_pad[perm]
        angles = np.arange(n) * 2.0 * math.pi / n
        pads = VERTIPORT_RADIUS_M * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        alts = np.where(np.arange(n) % 2 == 0, 90.0, 105.0)  # alternate flight levels
        self.starts = np.zeros((n, 6))
        self.goals = np.zeros((n, 6))
        self.starts[:, :2], self.starts[:, 2] = pads[self.start_pad], -alts
        self.goals[:, :2], self.goals[:, 2] = pads[self.goal_pad], -alts
        self.uav_models = {f"UAV-{i + 1:02d}": model for i, model in enumerate(FLEET_MODELS)}

    def _reset_fleet_to_starts(self) -> None:
        """Puts every drone back on its departure pad, at rest, with sim time 0."""
        self.sim_time = 0.0
        self.step_count = 0
        self.events.clear()
        self._open_conflicts.clear()
        self.uav_band.clear()
        self.uavs = {}
        for i, uid in enumerate(self.uav_models):
            sx, sy, sz = self.starts[i, :3]
            gx, gy, gz = self.goals[i, :3]
            self.uavs[uid] = DynamicUAVState(
                id=uid, x=sx, y=sy, z=sz, vx=0.0, vy=0.0, vz=0.0,
                color=DRONE_MODELS[self.uav_models[uid]].color_hex,
                target_x=sx, target_y=sy, target_z=sz,
                dest_x=gx, dest_y=gy, dest_z=gz, wp_index=0,
            )

    def set_auto(self, enabled: bool) -> bool:
        """Auto mode: when the fleet arrives, draw new destinations, plan and fly again.

        Turning it on also gets things moving right away: a ready plan starts flying,
        and a completed mission immediately chains into new destinations.
        """
        with self.lock:
            self.auto_mode = enabled
            if enabled and not self.planning and self.strategic_plan_result is not None:
                if self.sim_time >= self._flight_end_time():
                    self.start_planning(new_goals=True, chain=True)
                else:
                    self.paused = False
            return self.auto_mode

    def start_planning(self, new_goals: bool, seed: Optional[int] = None, chain: bool = False) -> bool:
        """Pauses the fleet on its pads and plans in a background thread.

        new_goals=True draws new random destinations; False re-plans the current
        ones (used when the algorithm or sensor profile changes). Returns False
        if a plan is already running.
        """
        with self.lock:
            if self.planning:
                return False
            seed = seed if seed is not None else int(time.time() * 1000) % 1_000_000
            if new_goals:
                self._new_fleet_layout(seed, from_current_goals=chain)
            self.planning = True
            self.paused = True
            self._reset_fleet_to_starts()
            self.strategic_plan_result = None
            self.uav_waypoints_4d.clear()
            self.uav_schedule.clear()
            self.failed_uavs = set()
            self.preview_trajectories = None
            self.plan_progress = {
                "method": self.strategic_method, "round": 0, "iterations": 0,
                "max_iterations": PLANNER_MAX_ITERATIONS, "violations": None,
                "reached": None, "num_drones": len(self.uav_models), "elapsed_s": 0.0,
            }
            args = (self.strategic_method, self.strategic_optimizer, self.starts.copy(),
                    self.goals.copy(), list(self.uav_models.values()), seed)
        threading.Thread(target=self._plan_worker, args=args, daemon=True).start()
        return True

    def _plan_worker(self, method, optimizer, starts, goals, classes, seed) -> None:
        t0 = time.perf_counter()
        print(f"\n[PLAN] {method.upper()} planning {len(classes)} drones (seed {seed})")

        def on_round(iterations, trajectories, metrics):
            reached = sum(d.reached_goal for d in metrics.drones)
            with self.lock:
                self.preview_trajectories = trajectories.copy()
                self.plan_progress.update(
                    round=self.plan_progress["round"] + 1, iterations=iterations,
                    violations=metrics.separation_violations, reached=reached,
                    elapsed_s=round(time.perf_counter() - t0, 1),
                )
            print(f"[PLAN]   iteration {iterations:3d}: {metrics.separation_violations} violations, "
                  f"{reached}/{len(classes)} reach goal")

        try:
            result = optimizer.plan(starts=starts, goals=goals, method=method,
                                    agent_classes=classes, seed=seed, on_round=on_round)
        except Exception as exc:  # keep the deck usable if a planner crashes
            print(f"[PLAN] {method.upper()} failed: {exc!r}")
            with self.lock:
                self.plan_progress["error"] = f"{method.upper()} failed: {exc}"
                self.planning = False
            return

        with self.lock:
            self._apply_plan(result)
            self.planning = False
            self.plan_progress = None
            if self.auto_mode:
                self.paused = False  # Auto: fly the new plan straight away
        print(f"[PLAN] {method.upper()} done in {time.perf_counter() - t0:.1f} s | valid={result.valid} "
              f"({result.stop_reason}) | violations={result.conflict_count}")

    def _apply_plan(self, result: StrategicPlanResult) -> None:
        self.strategic_plan_result = result
        drone_ids = list(self.uav_models)
        self._reset_fleet_to_starts()
        self._prepare_strategic_state(drone_ids, list(self.uav_models.values()))
        for i, uid in enumerate(drone_ids):
            self.uav_waypoints_4d[uid] = [
                (w.t, w.x, w.y, w.z, w.vx, w.vy, w.vz) for w in result.get_agent_waypoints(i)
            ]

    def _flight_end_time(self) -> float:
        """Last planned arrival plus a settling grace, capped at the plan horizon."""
        horizon = (self.strategic_optimizer.horizon_steps - 1) * self.strategic_optimizer.dt
        arrivals = [self.uav_schedule[u][1] for u in self.uav_schedule if u not in self.failed_uavs]
        if not arrivals or not all(math.isfinite(a) for a in arrivals):
            return horizon
        return min(horizon, max(arrivals) + ARRIVAL_GRACE_S)

    def _prepare_strategic_state(self, drone_ids: List[str], agent_classes: List[str]) -> None:
        """Builds the live separation rule, bands, schedules and drawing zones from the plan."""
        plan = self.strategic_plan_result
        self.plan_id += 1
        radii = [DRONE_MODELS[c].physical_radius_m for c in agent_classes]
        sensor_r = self.current_sensor_profile.safe_separation_radius_m
        # Same rule as the metrics engine (no planning margin).
        self.live_sep = airspace.separation_matrices(agent_classes, radii, sensor_r)
        self.bands = list(plan.metrics.bands) if plan and plan.metrics else []
        self.uav_index = {uid: i for i, uid in enumerate(drone_ids)}
        self.failed_uavs = {drone_ids[i] for i in (plan.failed_agents if plan else [])}
        self.uav_schedule.clear()
        self.uav_zone.clear()
        self.uav_band.clear()
        self.events.clear()
        self._open_conflicts.clear()
        for i, uid in enumerate(drone_ids):
            wake = airspace.downwash_length(airspace.PHYSICAL_SPECS[agent_classes[i]])
            up = (self.live_sep.vertical_upper[i, i] - wake) / 2.0
            # Two same-class zones touch exactly at the pairwise separation.
            self.uav_zone[uid] = {
                "horizontal": float(self.live_sep.horizontal[i, i] / 2.0),
                "up": float(up),
                "down": float(up + wake),
            }
            if plan and plan.metrics:
                m = plan.metrics.drones[i]
                depart = m.ground_delay_s
                arrive = depart + m.flight_time_s if m.reached_goal else math.inf
            else:
                depart, arrive = 0.0, math.inf
            self.uav_schedule[uid] = (depart, arrive)

    def _status(self, uid: str) -> str:
        if uid in self.failed_uavs:
            return "no_plan"
        if uid not in self.uav_schedule:
            return "on_pad"
        depart, arrive = self.uav_schedule[uid]
        if self.sim_time <= depart:
            return "on_pad"
        if self.sim_time > arrive:
            return "landed"
        return "airborne"

    def _record_band_changes(self, uav_keys: List[str]) -> None:
        """Logs a notification whenever an airborne drone moves into another band (D3)."""
        for uid in uav_keys:
            if self._status(uid) != "airborne":
                continue
            alt = -self.uavs[uid].z
            band = airspace.band_index(alt, self.bands)
            prev = self.uav_band.get(uid)
            self.uav_band[uid] = band
            if prev is None or band == prev:
                continue
            self._event_id += 1
            def name(b):
                return "outside airspace" if b < 0 else f"band {b + 1} ({self.bands[b][0]:.0f}-{self.bands[b][1]:.0f} m)"
            event = {
                "id": self._event_id,
                "t": round(self.sim_time, 1),
                "drone": uid,
                "from_band": prev,
                "to_band": band,
                "altitude_m": round(alt, 1),
                "message": f"{uid} left {name(prev)} for {name(band)}",
            }
            self.events.append(event)
            print(f"📶 [LAYER] t={self.sim_time:5.1f}s | {event['message']} at {alt:.1f} m")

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
                return self._telemetry()

            # Mission complete: stop until the user presses Move or New Destinations.
            if self.sim_time >= self._flight_end_time():
                self.paused = True
                if self.auto_mode:
                    print(f"[ACTION LOG] ✅ Mission complete at t={self.sim_time:.1f}s. Auto: new destinations.")
                    self.start_planning(new_goals=True, chain=True)
                else:
                    print(f"[ACTION LOG] ✅ Mission complete at t={self.sim_time:.1f}s. Paused.")
                return self._telemetry()

            self.sim_time += dt
            self.step_count += 1
            wind = self.physics.update_gust(dt)

            uav_keys = list(self.uavs.keys())
            dt_strategic = self.strategic_optimizer.dt

            diagnostic_tick = (self.step_count % 30 == 0)

            # ------------------------------------------------------------------
            # Stage 1: Plan tracking (plan_tracker.py): feed-forward + position correction
            # ------------------------------------------------------------------
            for uid in uav_keys:
                u = self.uavs[uid]
                wpts = self.uav_waypoints_4d.get(uid)
                if not wpts:
                    continue
                spec = DRONE_MODELS[self.uav_models[uid]]
                target, setpoint = plan_tracker.track(
                    wpts, dt_strategic, self.sim_time, (u.x, u.y, u.z),
                    spec.max_speed_ms, spec.max_vertical_speed_ms, self.physics.tau,
                )
                (u.target_x, u.target_y, u.target_z) = target
                (u.vx_pref, u.vy_pref, u.vz_pref) = setpoint

                if diagnostic_tick and uid == "UAV-01":
                    print(
                        f"[TRACKING LOG] t={self.sim_time:5.1f}s | {uid}: pos=({u.x:6.1f},{u.y:6.1f}) "
                        f"tgt=({target[0]:6.1f},{target[1]:6.1f}) spd={math.hypot(u.vx, u.vy):4.1f}m/s "
                        f"err={math.hypot(target[0] - u.x, target[1] - u.y):4.1f}m"
                    )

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
                    d_class = DRONE_MODELS[self.uav_models[uid]]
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
                # Physical limits = the drone's registered model limits (same as the
                # planner). The UI slider scales acceleration for stress tests (5 m/s^2 = 1x).
                d_class = DRONE_MODELS[self.uav_models[uid]]
                accel_scale = self.physics.max_accel / PHYSICS_REFERENCE_ACCEL
                self.physics.step_uav(u, commands[uid], dt, wind,
                                      max_accel=d_class.max_accel_ms2 * accel_scale,
                                      max_climb=d_class.max_vertical_speed_ms,
                                      drag_k=d_class.drag_accel_coeff)

            # ------------------------------------------------------------------
            # Stage 4: Separation check with the shared ellipsoid rule (D1)
            # ------------------------------------------------------------------
            safe_dist = self.current_sensor_profile.safe_separation_radius_m
            active_conflicts = []
            status = {uid: self._status(uid) for uid in uav_keys}

            for uid in uav_keys:
                self.uavs[uid].in_conflict = False
                self.uavs[uid].min_dist_to_traffic = 999.0
                self.uavs[uid].min_sep_norm = 999.0

            for i, uid1 in enumerate(uav_keys):
                u1 = self.uavs[uid1]
                for j in range(i + 1, len(uav_keys)):
                    uid2 = uav_keys[j]
                    u2 = self.uavs[uid2]
                    dist_3d = math.hypot(u1.x - u2.x, u1.y - u2.y, u1.z - u2.z)
                    u1.min_dist_to_traffic = min(u1.min_dist_to_traffic, dist_3d)
                    u2.min_dist_to_traffic = min(u2.min_dist_to_traffic, dist_3d)
                    if status[uid1] != "airborne" or status[uid2] != "airborne" or self.live_sep is None:
                        continue
                    a, b = self.uav_index[uid1], self.uav_index[uid2]
                    vertical = self.live_sep.vertical(a, b, -u1.z, -u2.z)
                    rel = np.array([u1.x - u2.x, u1.y - u2.y, u1.z - u2.z])
                    norm = float(airspace.ellipsoid_norm(rel, self.live_sep.horizontal[a, b], vertical))
                    u1.min_sep_norm = min(u1.min_sep_norm, norm)
                    u2.min_sep_norm = min(u2.min_sep_norm, norm)
                    if norm < 1.0:
                        u1.in_conflict = True
                        u2.in_conflict = True
                        active_conflicts.append((uid1, uid2, dist_3d))

            self._record_band_changes(uav_keys)

            # Conflict log: one line when a pair ENTERS a conflict and one when it
            # CLEARS (with duration and closest distance), so no conflict is missed
            # however short it is.
            now_pairs = {(a, b): d for a, b, d in active_conflicts}
            for pair, dist_now in now_pairs.items():
                if pair not in self._open_conflicts:
                    a, b = pair
                    rel_spd = math.hypot(self.uavs[a].vx - self.uavs[b].vx, self.uavs[a].vy - self.uavs[b].vy)
                    self._open_conflicts[pair] = {"start": self.sim_time, "min_dist": dist_now}
                    print(
                        f"🚨 [CONFLICT START] t={self.sim_time:5.2f}s | {a} <-> {b} inside separation ellipsoid | "
                        f"dist={dist_now:5.2f}m | RelSpeed={rel_spd:4.1f}m/s | status {status[a]}/{status[b]} | "
                        f"Method: {self.strategic_method.upper()}"
                    )
                else:
                    self._open_conflicts[pair]["min_dist"] = min(self._open_conflicts[pair]["min_dist"], dist_now)
            for pair in [p for p in self._open_conflicts if p not in now_pairs]:
                info = self._open_conflicts.pop(pair)
                self.conflict_log.append({
                    "pair": list(pair), "start": round(info["start"], 2), "end": round(self.sim_time, 2),
                    "min_dist_m": round(info["min_dist"], 2), "method": self.strategic_method,
                })
                print(
                    f"✅ [CONFLICT END]   t={self.sim_time:5.2f}s | {pair[0]} <-> {pair[1]} | "
                    f"lasted {self.sim_time - info['start']:.2f}s | closest {info['min_dist']:.2f}m"
                )

            return self._telemetry(status)

    def _telemetry(self, status: Optional[Dict[str, str]] = None) -> List[dict]:
        """Drone states for the WebGL deck (same shape whether paused or flying)."""
        telemetry = []
        for uid, u in self.uavs.items():
            spec = DRONE_MODELS[self.uav_models[uid]]
            d = asdict(u)
            d["model"] = spec.name
            d["drone_class"] = spec.drone_class
            d["max_speed_ms"] = spec.max_speed_ms
            d["status"] = status[uid] if status else self._status(uid)
            d["band"] = self.uav_band.get(uid, airspace.band_index(-u.z, self.bands))
            d["zone"] = self.uav_zone.get(uid)
            d["min_sep_norm"] = getattr(u, "min_sep_norm", 999.0)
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
        "drone_models": {k: asdict(v) for k, v in DRONE_MODELS.items()},
        "fleet": dict(core.uav_models),
    })


def _busy():
    return jsonify({"success": False, "error": "a plan is already being computed"}), 409


@app.route("/api/set_strategic_method", methods=["POST"])
def set_strategic_method():
    """Switches the strategic algorithm and re-plans the current destinations."""
    data = request.get_json(silent=True) or {}
    if not core.set_strategic_method(data.get("method", "d4orm")):
        return _busy()
    return jsonify({"success": True, "method": core.strategic_method})


@app.route("/api/set_sensor_profile", methods=["POST"])
def set_sensor_profile():
    """Switches the sensor profile (separation size) and re-plans the current destinations."""
    data = request.get_json(silent=True) or {}
    if not core.set_sensor_profile(data.get("profile", "UWB")):
        return _busy()
    return jsonify({"success": True, "profile": core.sensor_profile_id})


@app.route("/api/new_destinations", methods=["POST"])
def new_destinations():
    """Sends the fleet back to its pads, draws random destinations and plans in the background."""
    data = request.get_json(silent=True) or {}
    if not core.start_planning(new_goals=True, seed=data.get("seed")):
        return _busy()
    return jsonify({"success": True})


@app.route("/api/auto", methods=["POST"])
def auto():
    """Toggles Auto mode (repeat New Destinations + Move every time the fleet arrives)."""
    data = request.get_json(silent=True) or {}
    return jsonify({"auto": core.set_auto(bool(data.get("auto", not core.auto_mode)))})


@app.route("/api/pause", methods=["POST"])
def pause():
    """Pause / Move. Move is refused (stays paused) until a plan is ready."""
    data = request.get_json(silent=True) or {}
    return jsonify({"paused": core.set_paused(bool(data.get("paused", not core.paused)))})


def _ned_to_three(x: float, y: float, z: float) -> dict:
    """NED (x North, y East, z Down) -> Three.js (X East, Y up, Z South)."""
    return {"three_x": float(y), "three_y": float(-z), "three_z": float(-x)}


@app.route("/api/strategic_trajectories", methods=["GET"])
def get_strategic_trajectories():
    """Planned 3D paths and plan metrics; while planning, the latest planner round."""
    with core.lock:
        plan = core.strategic_plan_result
        paths = plan.trajectories if plan is not None else core.preview_trajectories
        trajs = []
        for i, uid in enumerate(core.uav_models):
            trajs.append({
                "drone_id": uid,
                "start": _ned_to_three(*core.starts[i, :3]),
                "destination": _ned_to_three(*core.goals[i, :3]),
                "points": [] if paths is None else [_ned_to_three(*p[:3]) for p in paths[:, i]],
            })

        summary, per_drone = {}, []
        if plan and plan.metrics:
            summary = plan.metrics.summary()
            for key in ("min_separation_norm", "min_euclidean_separation_m"):
                if not math.isfinite(summary.get(key, 0.0)):
                    summary[key] = None
            for uid, m in zip(core.uav_models, plan.metrics.drones):
                per_drone.append({
                    "drone_id": uid,
                    "reached_goal": m.reached_goal,
                    "total_delay_s": m.total_delay_s,
                    "energy_wh": m.energy_wh,
                    "battery_wh": DRONE_MODELS[core.uav_models[uid]].battery_capacity_wh,
                    "battery_ok": m.battery_ok,
                })

        return jsonify({
            "planning": core.planning,
            "progress": core.plan_progress,
            "method": plan.method if plan else core.strategic_method,
            "sensor_profile": core.sensor_profile_id,
            "compute_time": plan.compute_time_s if plan else None,
            "iterations": plan.iterations if plan else None,
            "valid": plan.valid if plan else None,
            "stop_reason": plan.stop_reason if plan else None,
            "summary": summary,
            "per_drone": per_drone,
            "failed": sorted(core.failed_uavs),
            "bands": [{"index": k, "lo": lo, "hi": hi} for k, (lo, hi) in enumerate(core.bands)],
            "trajectories": trajs,
        })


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

    while True:
        t0 = time.perf_counter()
        telemetry = core.step(dt)

        with clients_lock:
            active_qs = list(client_queues)

        if active_qs:
            with core.lock:
                payload = json.dumps({
                    "uavs": telemetry,
                    "events": list(core.events)[-8:],
                    "plan_id": core.plan_id,
                    "paused": core.paused,
                    "auto": core.auto_mode,
                    "planning": core.planning,
                    "progress": core.plan_progress,
                    "sim_time": round(core.sim_time, 1),
                })
            for q in active_qs:
                _enqueue_sse_message(q, payload)

        elapsed = time.perf_counter() - t0
        time.sleep(max(0.001, dt - elapsed))


# =============================================================================
# SECTION 5: APPLICATION ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8085))

    sim_thread = threading.Thread(target=background_physics_loop, daemon=True)
    sim_thread.start()
    core.start_planning(new_goals=False)

    print("\n" + "=" * 80)
    print("  AUTONOMOUS UAV 3D FLIGHT DECK  ·  HETEROGENEOUS FLEETS & SENSOR PROFILES")
    print("=" * 80)
    print(f"  URL:              http://localhost:{port}")
    print(f"  Strategic Layer:  D4ORM, D4ORM-D, MPPI, CEM, SIPP, SIPP-3D, FCFS, Straight-Line")
    print(f"  Separation:       thrust-based ellipsoid (airspace.py), altitude bands, layer notifications")
    print(f"  Sensor Profiles:  UWB (2.5m buffer), RTK-GPS (6.0m), Standard GPS (25.0m)")
    print(f"  Fleet:            {len(FLEET_MODELS)} registered models (drone_specs_dataset.json)")
    print("=" * 80 + "\n")

    from werkzeug.serving import run_simple
    run_simple("0.0.0.0", port, app, threaded=True)
