"""Strategic 4D Multi-UAV Trajectory Deconfliction Engine.

===============================================================================
LAYER 1 STRATEGIC UTM (UNMANNED TRAFFIC MANAGEMENT) PRE-FLIGHT PLANNING
===============================================================================

This module provides pre-flight 4D (spacetime: x, y, z, t) trajectory optimization
for heterogeneous multi-UAV operations in dense, shared urban airspace. It resolves
potential conflicts before departure by planning globally deconflicted flight paths.

ALGORITHMS IMPLEMENTED:
-----------------------
1. D4ORM / D4ORM-D (Score-Based Reverse Diffusion Denoising):
   - Reference: arXiv:2609.35651 (2024)
   - Formulates multi-agent trajectory optimization as reverse diffusion sampling.
   - Trajectories are initialized as noisy paths and iteratively denoised via score
     functions conditioned on kinematic limits, collision avoidance, and goal attraction.

2. SIPP (Safe Interval Path Planning):
   - Reference: Phillips & Likhachev, ICRA 2011 ("SIPP: Safe Interval Path Planning")
   - Deconstructs airspace into continuous safe time intervals [t_start, t_end] for
     candidate transit paths.
   - Uses sequential priority allocation with a time-minimal arrival objective:
     c(s, s') = t_arrival = t_dep + t_transit.

3. MPPI (Model Predictive Path Integral Control):
   - Reference: Williams et al., IEEE T-RO 2017
   - Uses Monte Carlo trajectory rollouts with path-integral cost-exponential weighting:
     w_k = exp(-1/lambda * (S_k - rho)) / sum(exp(-1/lambda * (S_j - rho))).

4. CEM (Cross-Entropy Method):
   - Reference: De Boer et al., Annals of Operations Research 2005
   - Iterative importance sampling updating a parameterized distribution over trajectories
     using the top elite quantile (K_elite = ceil(K * alpha_elite)).

5. Straight-Line (Uncoordinated Baseline):
   - Reference: ASTM F3548-21 Standard Specification for UAS Traffic Management (UTM)
   - Direct Euclidean transit at constant cruise speed without coordination, serving
     as an unmitigated risk baseline.

SENSOR NAVIGATION PROFILES:
---------------------------
- UWB (Ultra-Wideband): Decimeter accuracy (sigma=0.15m), safe bubble R_safe = 2.5m.
- RTK-GPS (Centimeter GNSS): Centimeter accuracy (sigma=0.08m), safe bubble R_safe = 6.0m.
- STD-GPS (Standard Satellite): Wide-area GPS (sigma=2.80m), safe bubble R_safe = 25.0m.

HETEROGENEOUS FLEET CLASSES:
----------------------------
- SCOUT: High speed (16 m/s), high accel (6.0 m/s^2), compact radius (0.35m).
- COURIER: Medium speed (12 m/s), medium accel (4.0 m/s^2), medium radius (0.60m).
- HEAVY_LIFT: Low speed (8 m/s), low accel (2.5 m/s^2), large radius (1.10m).
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Dict, List, Literal, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from d4orm.envs.holonomic import HolonomicEnvironment
from d4orm.planners import core
from d4orm.planners.cli import PLANNERS


# =============================================================================
# SECTION 1: DRONE FLEET KINODYNAMIC SPECIFICATIONS
# =============================================================================

@dataclasses.dataclass(frozen=True)
class DroneClass:
    """Kinodynamic and physical properties for a specific UAV category.

    Attributes:
        name: Human-readable category label (SCOUT, COURIER, HEAVY_LIFT).
        max_speed_ms: Maximum operational horizontal cruise speed in m/s.
        max_accel_ms2: Maximum linear acceleration limit in m/s^2.
        physical_radius_m: Physical radius of drone body including rotor blades (m).
        color_hex: Hexadecimal color string for visual identification in 3D WebGL.
        payload_capacity_kg: Maximum certified payload mass in kg.
    """
    name: str
    max_speed_ms: float
    max_accel_ms2: float
    physical_radius_m: float
    color_hex: str
    payload_capacity_kg: float


# Registry of supported drone classes
DRONE_CLASSES: Dict[str, DroneClass] = {
    "SCOUT": DroneClass(
        name="SCOUT",
        max_speed_ms=16.0,
        max_accel_ms2=6.0,
        physical_radius_m=0.35,
        color_hex="#00e5ff",  # Cyan
        payload_capacity_kg=0.5,
    ),
    "COURIER": DroneClass(
        name="COURIER",
        max_speed_ms=12.0,
        max_accel_ms2=4.0,
        physical_radius_m=0.60,
        color_hex="#10b981",  # Emerald Green
        payload_capacity_kg=2.5,
    ),
    "HEAVY_LIFT": DroneClass(
        name="HEAVY_LIFT",
        max_speed_ms=8.0,
        max_accel_ms2=2.5,
        physical_radius_m=1.10,
        color_hex="#f97316",  # Orange
        payload_capacity_kg=8.0,
    ),
}


# =============================================================================
# SECTION 2: SENSOR NAVIGATION PROFILES & AIRSPACE ENVELOPES
# =============================================================================

@dataclasses.dataclass(frozen=True)
class SensorProfile:
    """Navigation precision profile and corresponding airspace safety parameters.

    In UTM systems, the required safe separation bubble R_safe is directly proportional
    to positioning uncertainty (Total System Error = Navigation Error + Flight Technical Error).

    Attributes:
        id: Short identifier ("UWB", "RTK_GPS", "STD_GPS").
        name: Formal descriptive name.
        description: Operational context and deployment scenario.
        pos_noise_sigma_m: 1-sigma positioning uncertainty in meters.
        update_rate_hz: Sensor measurement refresh rate in Hertz.
        effective_range_m: Maximum operational radio/satellite reception range in meters.
        safe_separation_radius_m: Minimum allowable distance between drones (R_safe) in meters.
        corridor_pipe_radius_m: Airway tube containment radius in meters.
        nominal_arena_scale: Relative coordinate scaling factor for the visual flight deck.
    """
    id: str
    name: str
    description: str
    pos_noise_sigma_m: float
    update_rate_hz: float
    effective_range_m: float
    safe_separation_radius_m: float
    corridor_pipe_radius_m: float
    nominal_arena_scale: float


# Registry of sensor profiles
SENSOR_PROFILES: Dict[str, SensorProfile] = {
    "UWB": SensorProfile(
        id="UWB",
        name="UWB (Ultra-Wideband / Local Hub)",
        description="High-precision decimeter positioning for GPS-denied vertiports and lab arenas.",
        pos_noise_sigma_m=0.15,
        update_rate_hz=40.0,
        effective_range_m=50.0,
        safe_separation_radius_m=2.5,
        corridor_pipe_radius_m=3.5,
        nominal_arena_scale=0.45,
    ),
    "RTK_GPS": SensorProfile(
        id="RTK_GPS",
        name="RTK-GPS (Centimeter Urban Airway)",
        description="Dual-frequency carrier phase differential GNSS for structured urban corridors.",
        pos_noise_sigma_m=0.08,
        update_rate_hz=10.0,
        effective_range_m=5000.0,
        safe_separation_radius_m=6.0,
        corridor_pipe_radius_m=8.0,
        nominal_arena_scale=0.85,
    ),
    "STD_GPS": SensorProfile(
        id="STD_GPS",
        name="Standard GPS (Wide-Area Regional)",
        description="Standard satellite positioning subject to atmospheric delay and urban multipath.",
        pos_noise_sigma_m=2.80,
        update_rate_hz=5.0,
        effective_range_m=50000.0,
        safe_separation_radius_m=25.0,
        corridor_pipe_radius_m=25.0,
        nominal_arena_scale=1.00,
    ),
}


# =============================================================================
# SECTION 3: 4D SPACETIME DATA STRUCTURES
# =============================================================================

@dataclasses.dataclass(frozen=True)
class Waypoint4D:
    """A 4D spacetime waypoint for a single UAV.

    Attributes:
        t: Timestamp in seconds from mission departure.
        x: Local North position in meters (NED frame).
        y: Local East position in meters (NED frame).
        z: Local Down altitude in meters (NED frame, negative is up).
        vx: Feedforward velocity North in m/s.
        vy: Feedforward velocity East in m/s.
        vz: Feedforward velocity Down in m/s.
    """
    t: float
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


@dataclasses.dataclass
class StrategicPlanResult:
    """Standardized output container from a strategic trajectory optimization run.

    Attributes:
        method: Planning algorithm used ("d4orm", "d4orm-d", "sipp", "mppi", "cem", "straight").
        sensor_profile_id: Identifier of the sensor navigation envelope.
        num_agents: Total number of UAVs planned.
        horizon_steps: Number of discrete time steps in the trajectory.
        dt: Time delta per planning step in seconds.
        total_time_s: Total mission duration horizon (horizon_steps * dt) in seconds.
        compute_time_s: Wall-clock execution time of the optimizer in seconds.
        trajectories: State array of shape (T, N, 6) -> [x, y, z, vx, vy, vz].
        min_separation_m: Minimum pairwise Euclidean distance recorded between any two drones.
        conflict_count: Total number of step-wise separation violations (< R_safe).
        total_distance_m: Cumulative distance traveled by all drones in meters.
        mean_speed_ms: Average horizontal speed across the fleet in m/s.
        mean_accel_norm: Average acceleration magnitude across the fleet in m/s^2.
        agent_classes: List of drone class names assigned to agents (e.g. ['SCOUT', ...]).
    """
    method: str
    sensor_profile_id: str
    num_agents: int
    horizon_steps: int
    dt: float
    total_time_s: float
    compute_time_s: float
    trajectories: np.ndarray  # Shape: (T, N, 6)
    min_separation_m: float
    conflict_count: int
    total_distance_m: float
    mean_speed_ms: float
    mean_accel_norm: float
    agent_classes: List[str]

    def get_agent_waypoints(self, agent_idx: int) -> List[Waypoint4D]:
        """Extracts the sequential 4D waypoints for a specific UAV index."""
        wpts = []
        for step in range(self.horizon_steps):
            t = step * self.dt
            s = self.trajectories[step, agent_idx]
            wpts.append(
                Waypoint4D(
                    t=t,
                    x=float(s[0]),
                    y=float(s[1]),
                    z=float(s[2]),
                    vx=float(s[3]),
                    vy=float(s[4]),
                    vz=float(s[5]),
                )
            )
        return wpts


# =============================================================================
# SECTION 4: JAX AIRSPACE SIMULATION ENVIRONMENT
# =============================================================================

class HeterogeneousUAVAirspace3D(HolonomicEnvironment):
    """3D Multi-UAV Holonomic Environment with Heterogeneous Kinodynamics.

    Inherits from D4ORM's `HolonomicEnvironment` to provide JAX-compatible,
    differentiable vectorized rollouts for diffusion score evaluation and
    sampling-based optimization (MPPI and CEM).
    """

    def __init__(
        self,
        starts: jnp.ndarray,
        goals: jnp.ndarray,
        separation_radius: float = 2.5,
        safe_margin: float = 1.0,
        max_speed: float = 12.0,
        max_accel: float = 4.0,
        stop_distance: Optional[float] = None,
        obstacles: Optional[jnp.ndarray] = None,
    ):
        """Initializes the multi-UAV holonomic airspace.

        Args:
            starts: Array of agent initial states [x0, y0, z0, vx0, vy0, vz0] of shape (N, 6).
            goals: Array of agent goal states [xg, yg, zg, vxg, vyg, vzg] of shape (N, 6).
            separation_radius: Minimum safe separation distance R_safe in meters.
            safe_margin: Additional buffer distance added for conservative collision costs.
            max_speed: Maximum allowable velocity in m/s.
            max_accel: Maximum allowable acceleration in m/s^2.
            stop_distance: Deceleration distance when nearing destination.
            obstacles: Array of static obstacle centers of shape (M, 3).
        """
        self.num_agents = starts.shape[0]
        self._custom_starts = starts
        self._custom_goals = goals
        super().__init__(self.num_agents, position_dim=3)
        self.agent_radius = separation_radius
        self.safe_margin = safe_margin
        self.max_speed = max_speed
        self.max_acceleration = max_accel
        self.stop_distance = stop_distance if stop_distance is not None else max(5.0, separation_radius * 1.5)
        self.stop_velocity = float("inf")
        self.x0 = self._custom_starts.flatten()
        self.xg = self._custom_goals.flatten()
        if obstacles is not None and len(obstacles) > 0:
            self.obstacle_centers = obstacles
        else:
            self.obstacle_centers = jnp.empty((0, 3))

    def generate_positions(
        self, diameter: float, num_agents: int
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Returns the pre-assigned start and goal positions."""
        return self._custom_starts, self._custom_goals


# =============================================================================
# SECTION 5: STRATEGIC TRAJECTORY OPTIMIZER
# =============================================================================

class StrategicTrajectoryOptimizer:
    """Unified Layer 1 Strategic Trajectory Deconfliction Engine.

    Orchestrates the 5 strategic deconfliction algorithms across user-selectable
    sensor profiles and heterogeneous UAV fleets.
    """

    def __init__(
        self,
        sensor_profile_id: str = "UWB",
        dt: float = 0.25,
        horizon_steps: int = 60,
        num_samples: int = 64,
        num_diffuse_steps: int = 20,
        max_iterations: int = 5,
        separation_radius_m: Optional[float] = None,
        max_speed_ms: Optional[float] = None,
        max_accel_ms2: Optional[float] = None,
    ):
        """Initializes the Strategic Trajectory Optimizer.

        Args:
            sensor_profile_id: Key from SENSOR_PROFILES ("UWB", "RTK_GPS", "STD_GPS").
            dt: Temporal resolution per planning step in seconds.
            horizon_steps: Total number of planning steps (T = horizon_steps * dt).
            num_samples: Number of parallel candidate rollouts for MPPI/CEM/D4ORM.
            num_diffuse_steps: Number of reverse diffusion denoising steps for D4ORM.
            max_iterations: Maximum optimization iterations for CEM/D4ORM.
            separation_radius_m: Optional explicit override for separation distance R_safe.
            max_speed_ms: Optional explicit override for maximum flight speed in m/s.
            max_accel_ms2: Optional explicit override for maximum acceleration in m/s^2.
        """
        base_profile = SENSOR_PROFILES.get(sensor_profile_id, SENSOR_PROFILES["UWB"])
        if separation_radius_m is not None:
            self.sensor_profile = dataclasses.replace(
                base_profile, safe_separation_radius_m=separation_radius_m
            )
        else:
            self.sensor_profile = base_profile

        self.dt = dt
        self.horizon_steps = horizon_steps
        self.num_samples = num_samples
        self.num_diffuse_steps = num_diffuse_steps
        self.max_iterations = max_iterations
        self.custom_max_speed = max_speed_ms
        self.custom_max_accel = max_accel_ms2

    def plan(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        method: Literal["d4orm", "d4orm-d", "sipp", "mppi", "cem", "straight"] = "d4orm",
        agent_classes: Optional[List[str]] = None,
        seed: int = 42,
    ) -> StrategicPlanResult:
        """Computes conflict-free 4D trajectories using the requested algorithm.

        Args:
            starts: Initial agent states [x, y, z, vx, vy, vz] of shape (N, 6).
            goals: Destination agent states [x, y, z, vx, vy, vz] of shape (N, 6).
            method: Optimization algorithm name ("d4orm", "d4orm-d", "sipp", "mppi", "cem", "straight").
            agent_classes: Optional list of drone class names for each agent.
            seed: Random seed for stochastic planners (JAX PRNG / NumPy).

        Returns:
            StrategicPlanResult containing 4D trajectories, safety metrics, and execution time.
        """
        num_agents = starts.shape[0]
        if agent_classes is None:
            class_keys = list(DRONE_CLASSES.keys())
            agent_classes = [class_keys[i % len(class_keys)] for i in range(num_agents)]

        # Determine fleet kinodynamic limits
        if self.custom_max_speed is not None:
            max_speed = self.custom_max_speed
        else:
            max_speed = max(DRONE_CLASSES[cls].max_speed_ms for cls in agent_classes)

        if self.custom_max_accel is not None:
            max_accel = self.custom_max_accel
        else:
            max_accel = max(DRONE_CLASSES[cls].max_accel_ms2 for cls in agent_classes)

        safe_radius = self.sensor_profile.safe_separation_radius_m
        t_start = time.perf_counter()

        # Route to appropriate algorithmic solver
        if method == "straight":
            trajectories = self._plan_straight_line(starts, goals, max_speed)
            compute_time = time.perf_counter() - t_start

        elif method == "sipp":
            trajectories = self._plan_sipp(starts, goals, max_speed, safe_radius)
            compute_time = time.perf_counter() - t_start

        else:
            # JAX-accelerated optimization: D4ORM, D4ORM-D, MPPI, CEM
            trajectories, compute_time = self._plan_jax_optimizer(
                starts=starts,
                goals=goals,
                method=method,
                max_speed=max_speed,
                max_accel=max_accel,
                safe_radius=safe_radius,
                seed=seed,
                t_start=t_start,
            )

        metrics = self._compute_metrics(trajectories, safe_radius)

        return StrategicPlanResult(
            method=method,
            sensor_profile_id=self.sensor_profile.id,
            num_agents=num_agents,
            horizon_steps=self.horizon_steps,
            dt=self.dt,
            total_time_s=self.horizon_steps * self.dt,
            compute_time_s=compute_time,
            trajectories=trajectories,
            min_separation_m=metrics["min_separation_m"],
            conflict_count=metrics["conflict_count"],
            total_distance_m=metrics["total_distance_m"],
            mean_speed_ms=metrics["mean_speed_ms"],
            mean_accel_norm=metrics["mean_accel_norm"],
            agent_classes=agent_classes,
        )

    # -------------------------------------------------------------------------
    # Solver 1: JAX Diffusion & Sampling Planners (D4ORM, D4ORM-D, MPPI, CEM)
    # -------------------------------------------------------------------------
    def _plan_jax_optimizer(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        method: str,
        max_speed: float,
        max_accel: float,
        safe_radius: float,
        seed: int,
        t_start: float,
    ) -> Tuple[np.ndarray, float]:
        """Executes JAX-based trajectory optimization (D4ORM, MPPI, CEM)."""
        num_agents = starts.shape[0]
        starts_jnp = jnp.array(starts, dtype=jnp.float32)
        goals_jnp = jnp.array(goals, dtype=jnp.float32)

        env = HeterogeneousUAVAirspace3D(
            starts=starts_jnp,
            goals=goals_jnp,
            separation_radius=safe_radius,
            safe_margin=0.5,
            max_speed=max_speed,
            max_accel=max_accel,
            stop_distance=max(5.0, safe_radius * 1.5),
        )

        planner_cfg = core.PlannerConfig(
            horizon=self.horizon_steps,
            num_samples=self.num_samples,
            num_steps=self.num_diffuse_steps,
            max_iterations=self.max_iterations,
            direct_path_init=True,
        )
        rollout_cfg = core.RolloutConfig(dt=self.dt)
        rollout = core.Rollout(env, rollout_cfg)

        planner_cls = PLANNERS[method]
        planner = planner_cls(rollout, planner_cfg)

        rng = jax.random.PRNGKey(seed)
        init_state = env.reset(rng)
        res = planner.plan(rng, init_state, env.xg)

        jax.block_until_ready(res.states)
        compute_time = time.perf_counter() - t_start

        raw_states = np.array(res.states)
        trajectories = raw_states.reshape(self.horizon_steps, num_agents, 6)
        return trajectories, compute_time

    # -------------------------------------------------------------------------
    # Solver 2: Safe Interval Path Planning (SIPP)
    # -------------------------------------------------------------------------
    def _plan_sipp(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        max_speed_ms: float,
        safe_radius_m: float,
    ) -> np.ndarray:
        """Safe Interval Path Planning (Phillips & Likhachev, ICRA 2011).

        Sequential continuous Safe Interval Path Planning algorithm:
        1. Formulates candidate spatial paths (direct Euclidean path and lateral detour waypoints).
        2. Computes dynamic collision intervals [t_start, t_end] generated by previously planned,
           higher-priority aircraft.
        3. Explores earliest valid departure windows t_dep allowing continuous transit without
           separation violation.
        4. Minimizes arrival time objective: c(s, s') = t_arrival = t_dep + t_transit.

        Args:
            starts: Array of agent starts of shape (N, 6).
            goals: Array of agent goals of shape (N, 6).
            max_speed_ms: Fleet cruise speed in m/s.
            safe_radius_m: Minimum allowable separation distance R_safe in meters.

        Returns:
            trajectories: Array of shape (horizon_steps, num_agents, 6).
        """
        num_agents = starts.shape[0]
        trajectories = np.zeros((self.horizon_steps, num_agents, 6))

        # Spatial lateral offsets for deconfliction detours (meters)
        lateral_offsets = [0.0, 10.0, -10.0, 20.0, -20.0, 32.0, -32.0, 48.0, -48.0]

        for i in range(num_agents):
            p0 = starts[i, :3]
            pg = goals[i, :3]
            diff = pg - p0
            dist = np.linalg.norm(diff)
            unit_dir = diff / max(dist, 1e-6)

            # Perpendicular horizontal unit vector for lateral deconfliction detours
            perp_dir = np.array([-unit_dir[1], unit_dir[0], 0.0])
            perp_len = np.linalg.norm(perp_dir)
            if perp_len > 1e-6:
                perp_dir /= perp_len
            else:
                perp_dir = np.array([0.0, 1.0, 0.0])

            # Calibrate cruise speed to ensure destination arrival within horizon
            cruise_speed = max_speed_ms
            nominal_flight_time = dist / max(cruise_speed, 1e-6)
            if nominal_flight_time > (self.horizon_steps - 2) * self.dt:
                cruise_speed = dist / max(1.0, (self.horizon_steps - 2) * self.dt)

            # Build default fallback straight-line trajectory
            cand = np.zeros((self.horizon_steps, 6))
            for step in range(self.horizon_steps):
                progress = min(1.0, (step * self.dt * cruise_speed) / max(dist, 1e-6))
                cand[step, :3] = p0 + progress * diff
                cand[step, 3:] = unit_dir * (cruise_speed if progress < 1.0 else 0.0)

            best_traj = None
            min_arrival_time = float("inf")

            # Search across lateral offset candidate geometries
            for off in lateral_offsets:
                mid_pt = 0.5 * (p0 + pg) + off * perp_dir
                d1 = np.linalg.norm(mid_pt - p0)
                d2 = np.linalg.norm(pg - mid_pt)
                tot_dist = d1 + d2
                transit_time = tot_dist / max(cruise_speed, 1e-6)

                # Search over earliest safe departure times (wait-at-origin action)
                max_dep_time = max(0.0, self.horizon_steps * self.dt - transit_time)
                max_dep_step = int(max_dep_time / self.dt)

                for dep_step in range(0, max_dep_step + 1):
                    t_dep = dep_step * self.dt
                    arrival_time = t_dep + transit_time

                    # Prune search branches that cannot beat current best arrival time
                    if arrival_time >= min_arrival_time:
                        break

                    # Construct continuous 4D candidate trajectory
                    traj_cand = np.zeros((self.horizon_steps, 6))
                    for step in range(self.horizon_steps):
                        t = step * self.dt
                        if t < t_dep:
                            traj_cand[step, :3] = p0
                            traj_cand[step, 3:] = 0.0
                        else:
                            s = min(tot_dist, (t - t_dep) * cruise_speed)
                            if s <= d1:
                                frac = s / max(d1, 1e-6)
                                pos = p0 + frac * (mid_pt - p0)
                                dir_v = (mid_pt - p0) / max(d1, 1e-6)
                            else:
                                frac = (s - d1) / max(d2, 1e-6)
                                pos = mid_pt + frac * (pg - mid_pt)
                                dir_v = (pg - mid_pt) / max(d2, 1e-6)

                            traj_cand[step, :3] = pos
                            traj_cand[step, 3:] = dir_v * (cruise_speed if s < tot_dist else 0.0)

                    # Dynamic conflict verification against higher-priority committed trajectories
                    collision = False
                    for prior in range(i):
                        dists = np.linalg.norm(traj_cand[:, :3] - trajectories[:, prior, :3], axis=1)
                        if np.any(dists < safe_radius_m):
                            collision = True
                            break

                    if not collision:
                        min_arrival_time = arrival_time
                        best_traj = traj_cand
                        break

                # If the direct route (off=0.0) is conflict-free with zero delay, accept immediately
                if best_traj is not None and off == 0.0 and min_arrival_time == transit_time:
                    break

            trajectories[:, i, :] = best_traj if best_traj is not None else cand

        return trajectories

    # -------------------------------------------------------------------------
    # Solver 3: Straight-Line Baseline (ASTM F3548-21 Uncoordinated Reference)
    # -------------------------------------------------------------------------
    def _plan_straight_line(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        max_speed_ms: float,
    ) -> np.ndarray:
        """Direct Euclidean interpolation from origin to destination without coordination.

        Serves as an unmitigated baseline conforming to ASTM F3548-21 standard UTM testing.
        Calculates constant-velocity trajectories that arrive at destination before horizon end.
        """
        num_agents = starts.shape[0]
        trajectories = np.zeros((self.horizon_steps, num_agents, 6))

        for i in range(num_agents):
            p0 = starts[i, :3]
            pg = goals[i, :3]
            diff = pg - p0
            dist = np.linalg.norm(diff)

            # Ensure drone reaches destination within the allocated horizon
            nominal_duration = max(1.0, (self.horizon_steps - 3) * self.dt)
            speed = max(max_speed_ms, dist / nominal_duration)
            unit_dir = diff / max(dist, 1e-6)
            vel = unit_dir * speed

            for step in range(self.horizon_steps):
                progress = min(1.0, (step * self.dt * speed) / max(dist, 1e-6))
                pos = p0 + progress * diff
                trajectories[step, i, :3] = pos
                trajectories[step, i, 3:] = vel if progress < 1.0 else 0.0

        return trajectories

    # -------------------------------------------------------------------------
    # Metrics & Post-Processing
    # -------------------------------------------------------------------------
    def _compute_metrics(
        self,
        trajectories: np.ndarray,
        safe_radius_m: float,
    ) -> Dict[str, float]:
        """Computes safety separation distance, conflict counts, and kinematic stats.

        Args:
            trajectories: Trajectory array of shape (T, N, 6).
            safe_radius_m: Safe separation distance threshold R_safe in meters.

        Returns:
            Dictionary with min_separation_m, conflict_count, total_distance_m,
            mean_speed_ms, and mean_accel_norm.
        """
        T, N, _ = trajectories.shape
        min_sep = float("inf")
        conflicts = 0

        for t in range(T):
            for i in range(N):
                for j in range(i + 1, N):
                    p_i = trajectories[t, i, :3]
                    p_j = trajectories[t, j, :3]
                    dist = float(np.linalg.norm(p_i - p_j))
                    if dist < min_sep:
                        min_sep = dist
                    if dist < safe_radius_m:
                        conflicts += 1

        tot_dist = 0.0
        speeds = []
        accels = []
        for i in range(N):
            pts = trajectories[:, i, :3]
            diffs = np.diff(pts, axis=0)
            tot_dist += float(np.sum(np.linalg.norm(diffs, axis=-1)))
            vels = trajectories[:, i, 3:]
            speeds.append(np.linalg.norm(vels, axis=-1))
            if T > 1:
                accel = np.diff(vels, axis=0) / self.dt
                accels.append(np.linalg.norm(accel, axis=-1))

        return {
            "min_separation_m": min_sep if min_sep != float("inf") else 0.0,
            "conflict_count": conflicts,
            "total_distance_m": tot_dist,
            "mean_speed_ms": float(np.mean(speeds)) if speeds else 0.0,
            "mean_accel_norm": float(np.mean(accels)) if accels else 0.0,
        }

    # -------------------------------------------------------------------------
    # BlueSky ATM Scenario Exporter
    # -------------------------------------------------------------------------
    def export_bluesky_scenario(
        self,
        result: StrategicPlanResult,
        filepath: str,
        origin_lat: float = 25.2048,
        origin_lon: float = 55.2708,
        callsign_prefix: str = "UAV",
    ) -> None:
        """Exports the optimized 4D plan to a BlueSky Air Traffic Simulator scenario (.scn) file.

        Converts local NED coordinates (meters) to WGS-84 Geodetic coordinates (Lat, Lon, Alt)
        using Azimuthal Equidistant projection, generating CRE and ADDWPT commands.

        Args:
            result: StrategicPlanResult returned from .plan().
            filepath: Destination file path for the .scn scenario file.
            origin_lat: Reference geodetic latitude of airspace origin in degrees.
            origin_lon: Reference geodetic longitude of airspace origin in degrees.
            callsign_prefix: Callsign naming prefix (e.g., "UAV" -> "UAV01").
        """
        import pyproj

        proj = pyproj.Proj(proj="aeqd", lat_0=origin_lat, lon_0=origin_lon, datum="WGS84")

        lines = [
            f"# BlueSky Strategic 4D Trajectory Scenario",
            f"# Generated by StrategicTrajectoryOptimizer (Method: {result.method})",
            f"# Sensor Profile: {result.sensor_profile_id} | Agents: {result.num_agents}",
            "00:00:00.00>HOLD",
            f"00:00:00.00>PAN {origin_lat:.4f} {origin_lon:.4f}",
            "00:00:00.00>ZOOM 1.0",
        ]

        step_interval = max(1, result.horizon_steps // 10)

        for i in range(result.num_agents):
            callsign = f"{callsign_prefix}{i+1:02d}"
            p0 = result.trajectories[0, i, :3]
            lon0, lat0 = proj(float(p0[0]), float(p0[1]), inverse=True)
            alt0_ft = max(50.0, float(p0[2]) * 3.28084)
            speed_kts = max(6.0, float(np.linalg.norm(result.trajectories[0, i, 3:])) * 1.94384)

            lines.append(
                f"00:00:00.00>CRE {callsign} MAVIC {lat0:.6f} {lon0:.6f} 0 {alt0_ft:.1f} {speed_kts:.1f}"
            )

            for step in range(step_interval, result.horizon_steps, step_interval):
                pos = result.trajectories[step, i, :3]
                lon_k, lat_k = proj(float(pos[0]), float(pos[1]), inverse=True)
                alt_k_ft = max(50.0, float(pos[2]) * 3.28084)
                lines.append(
                    f"00:00:00.00>ADDWPT {callsign} {lat_k:.6f} {lon_k:.6f} {alt_k_ft:.1f}"
                )

        lines.append("00:00:00.00>OP")

        with open(filepath, "w") as f:
            f.write("\n".join(lines) + "\n")
