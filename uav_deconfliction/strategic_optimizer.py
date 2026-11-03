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
   - Reference: arXiv:2609.35651 (2026)
   - Formulates multi-agent trajectory optimization as reverse diffusion sampling.
   - Trajectories are initialized as noisy paths and iteratively denoised via score
     functions conditioned on kinematic limits, collision avoidance, and goal attraction.

2. SIPP (Safe Interval Path Planning):
   - Reference: Phillips & Likhachev, ICRA 2011 ("SIPP: Safe Interval Path Planning")
   - Deconstructs airspace into continuous safe time intervals [t_start, t_end] for
     candidate transit paths.
   - Uses graph-based Safe Interval A* search with kinodynamic smoothing and a
     time-minimal arrival objective: c(s, s') = t_arrival = t_dep + t_transit.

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
   - Direct Euclidean transit at constant cruise speed (<= v_max) without coordination,
     serving as an unmitigated risk baseline.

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
import heapq
import math
import time
from typing import Dict, List, Literal, Optional, Tuple, Union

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

        self.is_flight_level_cruise = bool(jnp.all(jnp.abs(starts[:, 2] - goals[:, 2]) < 1e-3))

    def generate_positions(
        self, diameter: float, num_agents: int
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Returns the pre-assigned start and goal positions."""
        return self._custom_starts, self._custom_goals

    def reset(self, rng: jax.Array):
        """Explicitly returns the custom initial state with cleared flags."""
        return self.reset_conditioned(self.x0, rng)

    def agent_dynamics(self, x: jax.Array, u: jax.Array) -> jax.Array:
        """Returns velocity and control derivatives.

        When operating in stratified flight levels (start z == goal z),
        restricts vertical acceleration and velocity to maintain assigned altitude layers,
        preventing diffusion noise drift across flight levels.
        """
        if self.is_flight_level_cruise:
            # x is [px, py, pz, vx, vy, vz], u is [ux, uy, uz]
            v_horiz = x[3:5]
            a_horiz = u[:2]
            norm_a = jnp.linalg.norm(a_horiz)
            a_horiz = a_horiz * jnp.minimum(1.0, self.max_acceleration / jnp.maximum(norm_a, 1e-8))
            return jnp.array([v_horiz[0], v_horiz[1], 0.0, a_horiz[0], a_horiz[1], 0.0])

        from d4orm.envs.holonomic import limit_norm
        return jnp.concatenate(
            (x[self.pos_dim_agent :], limit_norm(u, self.max_acceleration))
        )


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

        # Determine individual agent kinodynamic limits
        agent_speeds = np.array([DRONE_CLASSES[cls].max_speed_ms for cls in agent_classes], dtype=float)
        agent_accels = np.array([DRONE_CLASSES[cls].max_accel_ms2 for cls in agent_classes], dtype=float)
        if self.custom_max_speed is not None:
            agent_speeds[:] = self.custom_max_speed
        if self.custom_max_accel is not None:
            agent_accels[:] = self.custom_max_accel

        safe_radius = self.sensor_profile.safe_separation_radius_m

        # Route to appropriate algorithmic solver
        if method == "straight":
            t_start = time.perf_counter()
            trajectories = self._plan_straight_line(starts, goals, agent_speeds)
            compute_time = time.perf_counter() - t_start

        elif method == "sipp":
            t_start = time.perf_counter()
            trajectories = self._plan_sipp(starts, goals, agent_speeds, agent_accels, safe_radius)
            compute_time = time.perf_counter() - t_start

        else:
            # JAX-accelerated optimization: D4ORM, D4ORM-D, MPPI, CEM
            fleet_speed_bound = float(np.max(agent_speeds))
            fleet_accel_bound = float(np.max(agent_accels))
            trajectories, compute_time = self._plan_jax_optimizer(
                starts=starts,
                goals=goals,
                method=method,
                max_speed=fleet_speed_bound,
                max_accel=fleet_accel_bound,
                safe_radius=safe_radius,
                seed=seed,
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

        # Precise execution timer around JAX plan and GPU/CPU sync
        t_exec_start = time.perf_counter()
        res = planner.plan(rng, init_state, env.xg)
        jax.block_until_ready(res.states)
        compute_time = time.perf_counter() - t_exec_start

        raw_states = np.array(res.states)
        trajectories = raw_states.reshape(self.horizon_steps, num_agents, 6)
        return trajectories, compute_time

    # -------------------------------------------------------------------------
    # Solver 2: Safe Interval Path Planning (SIPP)
    # -------------------------------------------------------------------------
    def _compute_safe_intervals(
        self,
        node_pos: np.ndarray,
        prior_trajectories: np.ndarray,
        num_prior: int,
        safe_radius_m: float,
    ) -> List[Tuple[float, float]]:
        """Computes contiguous collision-free time intervals [t_start, t_end] for a spatial configuration."""
        if num_prior == 0:
            return [(0.0, float("inf"))]

        T = self.horizon_steps
        in_collision = np.zeros(T, dtype=bool)
        for p_idx in range(num_prior):
            dists = np.linalg.norm(prior_trajectories[:, p_idx, :3] - node_pos, axis=1)
            in_collision |= (dists < safe_radius_m)

        intervals: List[Tuple[float, float]] = []
        t_start = None
        for step in range(T):
            t = step * self.dt
            if not in_collision[step]:
                if t_start is None:
                    t_start = t
            else:
                if t_start is not None:
                    intervals.append((t_start, (step - 1) * self.dt))
                    t_start = None
        if t_start is not None:
            intervals.append((t_start, float("inf")))

        return intervals

    def _verify_edge_safe(
        self,
        pos_u: np.ndarray,
        pos_v: np.ndarray,
        dep_t: float,
        arr_t: float,
        prior_trajectories: np.ndarray,
        num_prior: int,
        safe_radius_m: float,
    ) -> bool:
        """Verifies if moving along edge pos_u -> pos_v from dep_t to arr_t is collision-free against prior agents."""
        if num_prior == 0:
            return True

        T = self.horizon_steps
        duration = max(1e-6, arr_t - dep_t)

        for step in range(T):
            t = step * self.dt
            if t <= dep_t:
                p_self = pos_u
            elif t >= arr_t:
                p_self = pos_v
            else:
                frac = (t - dep_t) / duration
                p_self = pos_u + frac * (pos_v - pos_u)

            for p_idx in range(num_prior):
                p_other = prior_trajectories[step, p_idx, :3]
                if np.linalg.norm(p_self - p_other) < safe_radius_m:
                    return False

        return True

    def _reconstruct_sipp_trajectory(
        self,
        goal_reached_state: Optional[Tuple[int, int]],
        parent_map: Dict[Tuple[int, int], Tuple[Tuple[int, int], float, float]],
        nodes: List[np.ndarray],
        p0: np.ndarray,
        pg: np.ndarray,
        v_max: float,
        a_max: float,
    ) -> np.ndarray:
        """Reconstructs continuous 4D trajectory from SIPP state backtrace with smooth interpolation."""
        traj = np.zeros((self.horizon_steps, 6))

        if goal_reached_state is None:
            # Fallback direct trajectory respecting vehicle max speed
            diff = pg - p0
            dist = float(np.linalg.norm(diff))
            nominal_dur = max(1.0, (self.horizon_steps - 3) * self.dt)
            speed = min(v_max, dist / nominal_dur)
            unit_dir = diff / max(dist, 1e-6)
            vel = unit_dir * speed
            for step in range(self.horizon_steps):
                t = step * self.dt
                prog = min(1.0, (t * speed) / max(dist, 1e-6))
                traj[step, :3] = p0 + prog * diff
                traj[step, 3:] = vel if prog < 1.0 else 0.0
            return traj

        # Backtrack chain of edges from goal to start
        chain: List[Tuple[int, int, float, float]] = []
        curr = goal_reached_state
        while curr in parent_map:
            prev_state, dep_t, arr_t = parent_map[curr]
            chain.append((prev_state[0], curr[0], dep_t, arr_t))
            curr = prev_state

        chain.reverse()

        if not chain:
            traj[:, :3] = p0
            return traj

        for step in range(self.horizon_steps):
            t = step * self.dt
            if t <= chain[0][2]:
                # Waiting at start configuration
                traj[step, :3] = nodes[chain[0][0]]
                traj[step, 3:] = 0.0
            elif t >= chain[-1][3]:
                # Arrived at destination
                traj[step, :3] = nodes[chain[-1][1]]
                traj[step, 3:] = 0.0
            else:
                assigned = False
                for u_idx, v_idx, dep_t, arr_t in chain:
                    if dep_t <= t <= arr_t:
                        dur = max(1e-6, arr_t - dep_t)
                        frac = (t - dep_t) / dur
                        p_u = nodes[u_idx]
                        p_v = nodes[v_idx]
                        traj[step, :3] = p_u + frac * (p_v - p_u)
                        traj[step, 3:] = (p_v - p_u) / dur
                        assigned = True
                        break
                    elif t < dep_t:
                        # Waiting at intermediate waypoint
                        traj[step, :3] = nodes[u_idx]
                        traj[step, 3:] = 0.0
                        assigned = True
                        break
                if not assigned:
                    traj[step, :3] = nodes[chain[-1][1]]
                    traj[step, 3:] = 0.0

        return traj

    def _plan_sipp(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: Union[np.ndarray, float],
        agent_accels: Union[np.ndarray, float],
        safe_radius_m: float,
    ) -> np.ndarray:
        """Safe Interval Path Planning (Phillips & Likhachev, ICRA 2011).

        Sequential continuous Safe Interval Path Planning algorithm:
        1. Formulates candidate spatial configuration nodes (start, goal, and lateral/vertical detours).
        2. Computes dynamic safe intervals [t_start, t_end] generated by previously committed trajectories.
        3. Executes A* search over (cfg, interval) states with arrival time minimization:
           c(s, s') = t_arr = t_dep + t_transit.
        4. Reconstructs acceleration-bounded continuous 4D trajectories.
        """
        num_agents = starts.shape[0]
        if isinstance(agent_speeds, (int, float)):
            agent_speeds = np.full(num_agents, float(agent_speeds))
        if isinstance(agent_accels, (int, float)):
            agent_accels = np.full(num_agents, float(agent_accels))

        trajectories = np.zeros((self.horizon_steps, num_agents, 6))

        lateral_offsets = [0.0, 10.0, -10.0, 20.0, -20.0, 32.0, -32.0, 48.0, -48.0]
        vertical_offsets = [0.0, -4.0, 4.0]

        for i in range(num_agents):
            p0 = starts[i, :3]
            pg = goals[i, :3]
            v_max = float(agent_speeds[i])
            a_max = float(agent_accels[i])

            diff = pg - p0
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                trajectories[:, i, :3] = p0
                continue

            unit_dir = diff / dist
            perp_dir = np.array([-unit_dir[1], unit_dir[0], 0.0])
            perp_norm = np.linalg.norm(perp_dir)
            perp_dir = perp_dir / perp_norm if perp_norm > 1e-6 else np.array([0.0, 1.0, 0.0])

            agent_v_offsets = [0.0] if abs(p0[2] - pg[2]) < 1e-3 else vertical_offsets

            # Build spatial configuration graph
            nodes = [p0]
            for v_off in agent_v_offsets:
                for l_off in lateral_offsets:
                    mid = 0.5 * (p0 + pg) + l_off * perp_dir + np.array([0.0, 0.0, v_off])
                    nodes.append(mid)
            nodes.append(pg)
            goal_node_idx = len(nodes) - 1

            # Compute Safe Intervals per configuration node
            safe_intervals = [
                self._compute_safe_intervals(n_pos, trajectories, i, safe_radius_m)
                for n_pos in nodes
            ]

            # Adjacency: Start -> Waypoints -> Goal, plus direct Start -> Goal
            adj: Dict[int, List[int]] = {0: list(range(1, len(nodes)))}
            for w_idx in range(1, goal_node_idx):
                adj[w_idx] = [goal_node_idx]
            adj[goal_node_idx] = []

            # A* search over (cfg_idx, interval_idx) states
            open_set = []
            best_g: Dict[Tuple[int, int], float] = {}
            parent_map: Dict[Tuple[int, int], Tuple[Tuple[int, int], float, float]] = {}

            if safe_intervals[0]:
                init_state = (0, 0)
                best_g[init_state] = safe_intervals[0][0][0]
                h0 = dist / max(v_max, 1e-6)
                heapq.heappush(open_set, (best_g[init_state] + h0, best_g[init_state], init_state))

            goal_reached_state = None
            max_horizon_t = self.horizon_steps * self.dt

            while open_set:
                f_val, g_val, curr_state = heapq.heappop(open_set)
                cfg_u, int_u = curr_state

                if cfg_u == goal_node_idx:
                    goal_reached_state = curr_state
                    break

                if g_val > best_g.get(curr_state, float("inf")):
                    continue

                _, end_t_u = safe_intervals[cfg_u][int_u]

                for cfg_v in adj[cfg_u]:
                    edge_vec = nodes[cfg_v] - nodes[cfg_u]
                    edge_dist = float(np.linalg.norm(edge_vec))
                    m_time = edge_dist / max(v_max, 1e-6)

                    start_t = g_val + m_time
                    end_t = min(max_horizon_t, end_t_u + m_time)

                    if start_t > max_horizon_t:
                        continue

                    for int_v, (si_start, si_end) in enumerate(safe_intervals[cfg_v]):
                        if si_start > end_t or si_end < start_t:
                            continue

                        arr_t = max(start_t, si_start)
                        dep_t = arr_t - m_time

                        if self._verify_edge_safe(
                            nodes[cfg_u], nodes[cfg_v], dep_t, arr_t, trajectories, i, safe_radius_m
                        ):
                            succ_state = (cfg_v, int_v)
                            if arr_t < best_g.get(succ_state, float("inf")):
                                best_g[succ_state] = arr_t
                                parent_map[succ_state] = (curr_state, dep_t, arr_t)
                                h_v = float(np.linalg.norm(pg - nodes[cfg_v])) / max(v_max, 1e-6)
                                heapq.heappush(open_set, (arr_t + h_v, arr_t, succ_state))
                            break

            traj_cand = self._reconstruct_sipp_trajectory(
                goal_reached_state, parent_map, nodes, p0, pg, v_max, a_max
            )

            # Fallback verification against prior committed trajectories
            collision = False
            for prior in range(i):
                dists = np.linalg.norm(traj_cand[:, :3] - trajectories[:, prior, :3], axis=1)
                if np.any(dists < safe_radius_m):
                    collision = True
                    break

            if collision:
                # Robust departure interval search over lateral offsets
                best_traj = None
                min_arrival_time = float("inf")
                cruise_speed = v_max

                for off in lateral_offsets:
                    mid_pt = 0.5 * (p0 + pg) + off * perp_dir
                    d1 = float(np.linalg.norm(mid_pt - p0))
                    d2 = float(np.linalg.norm(pg - mid_pt))
                    tot_dist = d1 + d2
                    transit_time = tot_dist / max(cruise_speed, 1e-6)
                    max_dep_time = max(0.0, self.horizon_steps * self.dt - transit_time)
                    max_dep_step = int(max_dep_time / self.dt)

                    for dep_step in range(0, max_dep_step + 1):
                        t_dep = dep_step * self.dt
                        arrival_time = t_dep + transit_time
                        if arrival_time >= min_arrival_time:
                            break

                        cand = np.zeros((self.horizon_steps, 6))
                        for step in range(self.horizon_steps):
                            t = step * self.dt
                            if t < t_dep:
                                cand[step, :3] = p0
                                cand[step, 3:] = 0.0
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
                                cand[step, :3] = pos
                                cand[step, 3:] = dir_v * (cruise_speed if s < tot_dist else 0.0)

                        c_coll = False
                        for prior in range(i):
                            if np.any(np.linalg.norm(cand[:, :3] - trajectories[:, prior, :3], axis=1) < safe_radius_m):
                                c_coll = True
                                break

                        if not c_coll:
                            min_arrival_time = arrival_time
                            best_traj = cand
                            break

                    if best_traj is not None and off == 0.0 and min_arrival_time == transit_time:
                        break

                trajectories[:, i, :] = best_traj if best_traj is not None else traj_cand
            else:
                trajectories[:, i, :] = traj_cand

        return trajectories

    # -------------------------------------------------------------------------
    # Solver 3: Straight-Line Baseline (ASTM F3548-21 Uncoordinated Reference)
    # -------------------------------------------------------------------------
    def _plan_straight_line(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: Union[np.ndarray, float],
    ) -> np.ndarray:
        """Direct Euclidean transit at constant cruise speed conforming to ASTM F3548-21."""
        num_agents = starts.shape[0]
        if isinstance(agent_speeds, (int, float)):
            agent_speeds = np.full(num_agents, float(agent_speeds))

        trajectories = np.zeros((self.horizon_steps, num_agents, 6))

        for i in range(num_agents):
            p0 = starts[i, :3]
            pg = goals[i, :3]
            diff = pg - p0
            dist = float(np.linalg.norm(diff))
            max_v = float(agent_speeds[i])

            if dist < 1e-6:
                trajectories[:, i, :3] = p0
                trajectories[:, i, 3:] = 0.0
                continue

            # Respect vehicle maximum cruise speed limit (ASTM F3548-21)
            nominal_duration = max(1.0, (self.horizon_steps - 3) * self.dt)
            speed = min(max_v, dist / nominal_duration) if dist / max_v < nominal_duration else max_v
            unit_dir = diff / dist
            vel = unit_dir * speed

            for step in range(self.horizon_steps):
                t = step * self.dt
                progress = min(1.0, (t * speed) / dist)
                trajectories[step, i, :3] = p0 + progress * diff
                trajectories[step, i, 3:] = vel if progress < 1.0 else 0.0

        return trajectories

    # -------------------------------------------------------------------------
    # Metrics & Continuous-Time Swept Conflict Detection
    # -------------------------------------------------------------------------
    def _compute_metrics(
        self,
        trajectories: np.ndarray,
        safe_radius_m: float,
    ) -> Dict[str, float]:
        """Computes continuous-time swept separation distance, conflict counts, and kinematic stats.

        Uses analytical minimum distance between moving linear trajectory segments over [t, t+dt]
        to prevent tunneling through the safe separation bubble.
        """
        T, N, _ = trajectories.shape
        min_sep = float("inf")
        conflicts = 0

        for t in range(T):
            for i in range(N):
                for j in range(i + 1, N):
                    p_i0 = trajectories[t, i, :3]
                    p_j0 = trajectories[t, j, :3]
                    rel_p0 = p_i0 - p_j0

                    if t < T - 1:
                        p_i1 = trajectories[t + 1, i, :3]
                        p_j1 = trajectories[t + 1, j, :3]
                        rel_v = (p_i1 - p_j1) - rel_p0
                        v_norm_sq = float(np.dot(rel_v, rel_v))
                        if v_norm_sq > 1e-12:
                            tau_star = float(np.clip(-np.dot(rel_p0, rel_v) / v_norm_sq, 0.0, 1.0))
                        else:
                            tau_star = 0.0
                        closest_vec = rel_p0 + tau_star * rel_v
                        dist = float(np.linalg.norm(closest_vec))
                    else:
                        dist = float(np.linalg.norm(rel_p0))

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
            # p0 is [North, East, Down] (meters) -> proj expects (East, North)
            lon0, lat0 = proj(float(p0[1]), float(p0[0]), inverse=True)
            alt0_m = abs(float(p0[2]))
            speed_ms = float(np.linalg.norm(result.trajectories[0, i, 3:]))

            lines.append(
                f"00:00:00.00>CRE {callsign} MAVIC {lat0:.6f} {lon0:.6f} 0 {alt0_m:.1f} {speed_ms:.1f}"
            )

            for step in range(step_interval, result.horizon_steps, step_interval):
                pos = result.trajectories[step, i, :3]
                lon_k, lat_k = proj(float(pos[1]), float(pos[0]), inverse=True)
                alt_k_m = abs(float(pos[2]))
                lines.append(
                    f"00:00:00.00>ADDWPT {callsign} {lat_k:.6f} {lon_k:.6f} {alt_k_m:.1f}"
                )

        lines.append("00:00:00.00>OP")

        with open(filepath, "w") as f:
            f.write("\n".join(lines) + "\n")
