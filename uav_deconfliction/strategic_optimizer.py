"""Strategic 4D Multi-UAV Trajectory Deconfliction Engine.

===============================================================================
LAYER 1 STRATEGIC UTM (UNMANNED TRAFFIC MANAGEMENT) PRE-FLIGHT PLANNING
===============================================================================

This module provides pre-flight 4D (spacetime: x, y, z, t) trajectory optimization
for heterogeneous multi-UAV operations in dense, shared urban airspace. It resolves
potential conflicts before departure by planning globally deconflicted flight paths.

ALGORITHMS IMPLEMENTED:
-----------------------
1. D4ORM / D4ORM-D (learning-free diffusion denoising):
   - Reference: Zhang et al., IEEE T-RO 2026, arXiv:2609.35651
   - No neural network and no gradients: deformations of the joint control
     sequence are sampled, scored by rollout reward, and denoised step by step
     by Monte Carlo score ascent (Alg. 1-2). D4ORM-D re-plans only failed,
     collision-grouped drones (Alg. 3). Separation is a soft penalty.

2. SIPP (prioritised Safe Interval Path Planning):
   - Reference: Phillips & Likhachev, ICRA 2011
   - Drones planned one at a time; A* over (node, safe interval) on a small
     detour graph, rest-to-rest edges respecting speed/accel/climb limits.
     Reports drones without a safe plan instead of returning a colliding one.

3. MPPI-style offline sampling optimiser:
   - Reference: Williams et al., IEEE T-RO 2018
   - Reward-weighted average of noisy samples with a fixed spread; no
     importance-sampling term, smoothing or receding horizon (as the
     baselines in Zhang et al.).

4. CEM (Cross-Entropy Method):
   - Reference: De Boer et al., Annals of Operations Research 2005
   - Keeps the elite (top 5 %, at least 2) and refits mean and spread.

5. Straight-Line (uncoordinated reference):
   - Direct transit at constant cruise speed (<= v_max); shows the
     unmitigated conflict level. Not an ASTM F3548-21 method.

All methods share the separation rule, per-class limits and metrics in
airspace.py (DECISION_LOG.md D1, D7, D12).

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
import functools
import heapq
import math
import time
from typing import Dict, List, Literal, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

import airspace
from d4orm.envs.holonomic import HolonomicEnvironment, limit_norm
from d4orm.planners import core
from d4orm.planners.cli import PLANNERS

# Leaving the managed airspace costs 1 reward unit per this many metres.
AIRSPACE_PENALTY_SCALE_M = 10.0
# Vertical control authority relative to horizontal (set by experiment, see DECISION_LOG Step 2).
VERTICAL_CONTROL_SCALE = 0.3
# D12 round 2 reward weights for the JAX planners (set by experiment, see DECISION_LOG).
ENERGY_WEIGHT = 0.02
HOVER_WEIGHT = 0.05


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
    metrics: Optional[airspace.FleetMetrics] = None
    failed_agents: List[int] = dataclasses.field(default_factory=list)  # no safe plan found
    compile_time_s: Optional[float] = None  # JIT compile time, when measured separately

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
        agent_max_speeds: Optional[np.ndarray] = None,
        agent_max_accels: Optional[np.ndarray] = None,
        separation: Optional[airspace.SeparationMatrices] = None,
        agent_max_climbs: Optional[np.ndarray] = None,
        airspace_config: Optional[airspace.AirspaceConfig] = None,
        lock_altitude: bool = False,
        energy_model: Optional[dict] = None,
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
            agent_max_speeds: Per-drone speed limits (D7); default max_speed.
            agent_max_accels: Per-drone acceleration limits (D7); default max_accel.
            separation: Shared ellipsoid separation (D1); default is a sphere
                of radius separation_radius + safe_margin.
            agent_max_climbs: Per-drone vertical speed limits (D7); default unlimited.
            airspace_config: Managed airspace; leaving [floor, ceiling] is penalised.
            lock_altitude: Old behaviour: freeze altitude when every start and
                goal share it. Off by default so drones may change layer (D7).
            energy_model: D12 round 2. Dict with per-drone arrays
                ``hover_power_w``, ``mass_kg``, ``frontal_area_m2`` and scalar
                weights ``energy_weight``, ``hover_weight``. None keeps the
                original D4ORM reward (ablation).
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

        self.is_flight_level_cruise = lock_altitude and bool(
            jnp.all(jnp.abs(starts[:, 2] - goals[:, 2]) < 1e-3)
        )
        self.airspace_config = airspace_config or airspace.AirspaceConfig()
        self.vertical_control_scale = VERTICAL_CONTROL_SCALE

        n = self.num_agents
        self._vmax = jnp.asarray(
            agent_max_speeds if agent_max_speeds is not None else np.full(n, max_speed),
            dtype=jnp.float32,
        )
        self._amax = jnp.asarray(
            agent_max_accels if agent_max_accels is not None else np.full(n, max_accel),
            dtype=jnp.float32,
        )
        if separation is None:
            sphere = np.full((n, n), separation_radius + safe_margin)
            separation = airspace.SeparationMatrices(sphere, sphere)
        self._sep_h = jnp.asarray(separation.horizontal, dtype=jnp.float32)
        self._sep_v = jnp.asarray(separation.vertical_upper, dtype=jnp.float32)
        self._climb = jnp.asarray(
            agent_max_climbs if agent_max_climbs is not None else np.full(n, 1e6),
            dtype=jnp.float32,
        )
        self._energy = None
        if energy_model is not None:
            self._energy = {
                k: jnp.asarray(energy_model[k], dtype=jnp.float32)
                for k in ("hover_power_w", "mass_kg", "frontal_area_m2")
            }
            self._energy_weight = float(energy_model["energy_weight"])
            self._hover_weight = float(energy_model["hover_weight"])
        self._start_pos = jnp.asarray(starts, dtype=jnp.float32)[:, :3]

    @functools.partial(jax.jit, static_argnums=(0, 5))
    def get_reward(
        self,
        q: jax.Array,
        distances_to_goals: jax.Array,
        max_distances: jax.Array,
        penalty_weight: float = 1.0,
        include_robot_collisions: bool = True,
    ):
        """Base reward minus a soft penalty for leaving the managed airspace (D2, D4).

        Layers are soft rules: being below the floor or above the legal
        ceiling costs 1 per 10 m, comparable to one collision penalty.
        """
        rewards, collisions = super().get_reward(
            q, distances_to_goals, max_distances, penalty_weight, include_robot_collisions
        )
        states = q.reshape(self.num_agents, -1)
        alt = -states[:, 2]
        cfg = self.airspace_config
        outside = jnp.maximum(cfg.floor_m - alt, 0.0) + jnp.maximum(alt - cfg.ceiling_m, 0.0)
        rewards = rewards - outside / AIRSPACE_PENALTY_SCALE_M
        if self._energy is not None:
            rewards = rewards - self._energy_and_hover_penalty(states, distances_to_goals)
        return rewards, collisions

    def _energy_and_hover_penalty(self, states, distances_to_goals):
        """D12 round 2: extra power above hover, and mid-air hovering, per step.

        Extra power = parasitic drag + climbing (same model as the metrics
        engine), divided by the drone's hover power so all classes are on one
        scale. Drones still at their pad (ground waiting) or already at their
        goal pay nothing.
        """
        e = self._energy
        vel = states[:, 3:6]
        speed = jnp.linalg.norm(vel, axis=-1)
        drag = 0.5 * airspace.RHO_AIR * airspace.DRAG_COEFF * e["frontal_area_m2"] * speed**3
        climb = e["mass_kg"] * airspace.G * jnp.maximum(-vel[:, 2], 0.0)
        extra = (drag + climb) / airspace.POWER_EFFICIENCY / e["hover_power_w"]
        on_pad = jnp.linalg.norm(states[:, :3] - self._start_pos, axis=-1) < airspace.DEPARTURE_MOVE_M
        flying = (distances_to_goals > self.stop_distance) & ~on_pad
        hovering = flying & (speed < airspace.HOVER_SPEED_MS)
        return jnp.where(flying, self._energy_weight * extra, 0.0) + self._hover_weight * hovering

    def collision_matrix(self, robot_states: jax.Array) -> jax.Array:
        """Pairwise conflicts using the shared thrust-based ellipsoid (D1).

        Replaces the base class's sphere of 2 * agent_radius, so planners
        and the metrics engine use the same separation rule.
        """
        positions = robot_states[..., :3]
        diff = positions[..., :, None, :] - positions[..., None, :, :]
        dh2 = diff[..., 0] ** 2 + diff[..., 1] ** 2
        dz2 = diff[..., 2] ** 2
        alt = -positions[..., 2]  # NED: altitude is -z
        i_upper = alt[..., :, None] >= alt[..., None, :]
        vertical = jnp.where(i_upper, self._sep_v, self._sep_v.T)
        inside = dh2 / self._sep_h**2 + dz2 / vertical**2 <= 1.0
        return inside & ~jnp.eye(self.num_agents, dtype=bool)

    def integrate_states(self, states, controls, dt):
        """Integrates each drone with its own class limits (D7)."""
        return jax.vmap(self._rk4_agent, in_axes=(0, 0, None, 0, 0, 0))(
            states, controls, dt, self._vmax, self._amax, self._climb
        )

    @staticmethod
    def _saturate(v, a, vmax):
        """Removes the speed-increasing part of `a` once |v| reaches vmax.

        Without this, RK4 lets velocity exceed vmax inside a step and only
        clips it afterwards, so positions advance ~a*dt/2 faster than the
        speed limit allows.
        """
        speed = jnp.linalg.norm(v)
        v_hat = v / jnp.maximum(speed, 1e-8)
        along = jnp.dot(a, v_hat)
        at_limit = (speed >= vmax * 0.999) & (along > 0.0)
        return jnp.where(at_limit, a - along * v_hat, a)

    def _agent_dynamics_limited(self, x, u, amax, vmax, climb):
        if self.is_flight_level_cruise:
            a = self._saturate(x[3:5], limit_norm(u[:2], amax), vmax)
            return jnp.concatenate([x[3:5], jnp.zeros(1), a, jnp.zeros(1)])
        u = u.at[2].multiply(self.vertical_control_scale)
        a = self._saturate(x[3:], limit_norm(u, amax), vmax)
        vz = x[5]
        at_climb_limit = (jnp.abs(vz) >= climb * 0.999) & (a[2] * vz > 0.0)
        a = a.at[2].set(jnp.where(at_climb_limit, 0.0, a[2]))
        return jnp.concatenate([x[3:], a])

    def _rk4_agent(self, x, u, dt, vmax, amax, climb):
        k1 = self._agent_dynamics_limited(x, u, amax, vmax, climb)
        k2 = self._agent_dynamics_limited(x + dt / 2 * k1, u, amax, vmax, climb)
        k3 = self._agent_dynamics_limited(x + dt / 2 * k2, u, amax, vmax, climb)
        k4 = self._agent_dynamics_limited(x + dt * k3, u, amax, vmax, climb)
        nxt = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        v = limit_norm(nxt[3:], vmax)
        v = v.at[2].set(jnp.clip(v[2], -climb, climb))
        return nxt.at[3:].set(v)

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

# Extra distance planners keep on top of the shared separation rule, so small
# discretisation errors don't show up as violations in the metrics.
PLANNING_MARGIN_M = 0.5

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
        airspace_config: Optional[airspace.AirspaceConfig] = None,
        lock_altitude: bool = False,
        energy_weight: Optional[float] = None,
        hover_weight: Optional[float] = None,
        warm_timing: bool = False,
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
            airspace_config: Floor, ceiling and band layout (D2-D4).
            lock_altitude: Freeze altitude in the JAX planners (old behaviour,
                kept for ablation). Default False: drones may change layer (D7).
            energy_weight, hover_weight: D12 round 2 reward terms for the JAX
                planners; default ENERGY_WEIGHT / HOVER_WEIGHT. Set both to 0
                for the original D4ORM reward.
            warm_timing: For benchmarks: run each JAX planner twice and report
                the second (compiled) run as compute_time and the difference
                as compile_time_s. Doubles JAX run time.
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
        self.airspace_config = airspace_config or airspace.AirspaceConfig()
        self.lock_altitude = lock_altitude
        self.energy_weight = ENERGY_WEIGHT if energy_weight is None else energy_weight
        self.hover_weight = HOVER_WEIGHT if hover_weight is None else hover_weight
        self.warm_timing = warm_timing
        self.last_compile_time_s: Optional[float] = None

    def plan(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        method: Literal["d4orm", "d4orm-d", "sipp", "mppi", "cem", "straight"] = "d4orm",
        agent_classes: Optional[List[str]] = None,
        seed: int = 42,
        payloads_kg: Optional[List[float]] = None,
        battery_soc: Optional[List[float]] = None,
    ) -> StrategicPlanResult:
        """Computes conflict-free 4D trajectories using the requested algorithm.

        Args:
            starts: Initial agent states [x, y, z, vx, vy, vz] of shape (N, 6).
            goals: Destination agent states [x, y, z, vx, vy, vz] of shape (N, 6).
            method: Optimization algorithm name ("d4orm", "d4orm-d", "sipp", "mppi", "cem", "straight").
            agent_classes: Optional list of drone class names for each agent.
            seed: Random seed for stochastic planners (JAX PRNG / NumPy).
            payloads_kg: Payload per drone (from the flight request); default 0.
            battery_soc: Battery state of charge per drone in [0, 1]; default 1.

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
        radii = [DRONE_CLASSES[cls].physical_radius_m for cls in agent_classes]
        agent_climbs = np.array([airspace.PHYSICAL_SPECS[cls].max_climb_ms for cls in agent_classes], dtype=float)
        self._fleet_classes = list(agent_classes)
        self._fleet_payloads = list(payloads_kg) if payloads_kg is not None else [0.0] * num_agents

        # Shared separation rule (D1): planners get a small margin on top of
        # the rule the metrics engine checks.
        self._sep = airspace.separation_matrices(
            agent_classes, radii, safe_radius, payloads_kg=payloads_kg, margin_m=PLANNING_MARGIN_M
        )

        # Route to appropriate algorithmic solver
        if method == "straight":
            t_start = time.perf_counter()
            trajectories = self._plan_straight_line(starts, goals, agent_speeds)
            compute_time = time.perf_counter() - t_start

        elif method == "sipp":
            t_start = time.perf_counter()
            trajectories = self._plan_sipp(
                starts, goals, agent_speeds, agent_accels, safe_radius, agent_climbs=agent_climbs
            )
            compute_time = time.perf_counter() - t_start

        else:
            # JAX-accelerated optimization: D4ORM, D4ORM-D, MPPI, CEM.
            # Each drone keeps its own class limits (D7).
            trajectories, compute_time = self._plan_jax_optimizer(
                starts=starts,
                goals=goals,
                method=method,
                max_speed=float(np.max(agent_speeds)),
                max_accel=float(np.max(agent_accels)),
                safe_radius=safe_radius,
                seed=seed,
                agent_speeds=agent_speeds,
                agent_accels=agent_accels,
                agent_climbs=agent_climbs,
            )

        metrics = self._compute_metrics(trajectories, safe_radius)
        fleet = airspace.compute_fleet_metrics(
            trajectories,
            self.dt,
            agent_classes,
            agent_speeds,
            radii,
            safe_radius,
            goals=goals,
            payloads_kg=payloads_kg,
            battery_soc=battery_soc,
            arrival_tolerance_m=max(5.0, safe_radius * 1.5),
            max_accels=agent_accels,
            airspace=self.airspace_config,
        )
        min_sep = fleet.min_euclidean_separation_m
        metrics["min_separation_m"] = min_sep if math.isfinite(min_sep) else metrics["min_separation_m"]
        metrics["conflict_count"] = fleet.separation_violations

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
            metrics=fleet,
            failed_agents=list(getattr(self, "sipp_failed", [])) if method == "sipp" else [],
            compile_time_s=self.last_compile_time_s if method not in ("sipp", "straight") else None,
        )

    # -------------------------------------------------------------------------
    # Solver 1: JAX Diffusion & Sampling Planners (D4ORM, D4ORM-D, MPPI, CEM)
    # -------------------------------------------------------------------------
    def _energy_model(self) -> Optional[dict]:
        """Per-drone energy data for the round-2 reward, or None if disabled."""
        if self.energy_weight == 0 and self.hover_weight == 0:
            return None
        classes, payloads = self._fleet_classes, self._fleet_payloads
        specs = [airspace.PHYSICAL_SPECS[c] for c in classes]
        return {
            "hover_power_w": [airspace.hover_power_w(sp, p) for sp, p in zip(specs, payloads)],
            "mass_kg": [sp.empty_mass_kg + p for sp, p in zip(specs, payloads)],
            "frontal_area_m2": [
                airspace.FRONTAL_AREA_FACTOR * math.pi * DRONE_CLASSES[c].physical_radius_m**2 for c in classes
            ],
            "energy_weight": self.energy_weight,
            "hover_weight": self.hover_weight,
        }

    def _plan_jax_optimizer(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        method: str,
        max_speed: float,
        max_accel: float,
        safe_radius: float,
        seed: int,
        agent_speeds: Optional[np.ndarray] = None,
        agent_accels: Optional[np.ndarray] = None,
        agent_climbs: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Executes JAX-based trajectory optimization (D4ORM, MPPI, CEM)."""
        num_agents = starts.shape[0]
        starts_jnp = jnp.array(starts, dtype=jnp.float32)
        goals_jnp = jnp.array(goals, dtype=jnp.float32)

        env = HeterogeneousUAVAirspace3D(
            starts=starts_jnp,
            goals=goals_jnp,
            separation_radius=safe_radius,
            safe_margin=PLANNING_MARGIN_M,
            max_speed=max_speed,
            max_accel=max_accel,
            stop_distance=max(5.0, safe_radius * 1.5),
            agent_max_speeds=agent_speeds,
            agent_max_accels=agent_accels,
            agent_max_climbs=agent_climbs,
            separation=getattr(self, "_sep", None),
            airspace_config=self.airspace_config,
            lock_altitude=self.lock_altitude,
            energy_model=self._energy_model(),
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
        self.last_compile_time_s = None
        if self.warm_timing:
            # The first call includes JIT compilation. A real server compiles
            # once at start-up, so time a second, already-compiled call.
            t_warm = time.perf_counter()
            res = planner.plan(rng, init_state, env.xg)
            jax.block_until_ready(res.states)
            warm = time.perf_counter() - t_warm
            self.last_compile_time_s = max(0.0, compute_time - warm)
            compute_time = warm

        raw_states = np.array(res.states).reshape(self.horizon_steps, num_agents, 6)
        # The rollout returns the state *after* each control step (t = dt..H*dt).
        # Everything downstream reads row k as time k*dt, so prepend the
        # initial state and keep the horizon length.
        initial = np.asarray(starts, dtype=float).reshape(1, num_agents, 6)
        trajectories = np.concatenate([initial, raw_states], axis=0)[: self.horizon_steps]
        return trajectories, compute_time

    # -------------------------------------------------------------------------
    # Solver 2: Safe Interval Path Planning (SIPP)
    # -------------------------------------------------------------------------
    @staticmethod
    def _edge_profile(distance: float, v_max: float, a_max: float) -> float:
        """Duration of a rest-to-rest move with speed and acceleration limits."""
        if distance <= 1e-9:
            return 0.0
        if distance >= v_max**2 / a_max:
            return distance / v_max + v_max / a_max
        return 2.0 * math.sqrt(distance / a_max)

    @staticmethod
    def _edge_progress(tau: np.ndarray, distance: float, v_max: float, a_max: float):
        """Distance travelled and speed at times tau of a rest-to-rest move."""
        if distance >= v_max**2 / a_max:
            t_acc, v_peak = v_max / a_max, v_max
        else:
            t_acc = math.sqrt(distance / a_max)
            v_peak = a_max * t_acc
        total = 2 * t_acc + (distance - a_max * t_acc**2) / max(v_peak, 1e-9)
        tau = np.clip(tau, 0.0, total)
        s_acc = 0.5 * a_max * t_acc**2
        accel = tau < t_acc
        decel = tau > total - t_acc
        s = np.where(accel, 0.5 * a_max * tau**2, s_acc + v_peak * (tau - t_acc))
        rem = np.maximum(total - tau, 0.0)
        s = np.where(decel, distance - 0.5 * a_max * rem**2, s)
        v = np.where(accel, a_max * tau, np.where(decel, a_max * rem, v_peak))
        return np.clip(s, 0.0, distance), v

    def _edge_limits(self, pu, pv, v_max, a_max, climb_max):
        """Speed along an edge so that the vertical component respects climb_max."""
        d = float(np.linalg.norm(pv - pu))
        vertical_frac = abs(float(pv[2] - pu[2])) / max(d, 1e-9)
        v_edge = v_max if vertical_frac < 1e-6 else min(v_max, climb_max / vertical_frac)
        return d, v_edge, a_max, self._edge_profile(d, v_edge, a_max)

    def _hold_and_move(self, pu, pv, dep_t, limits, times):
        """Positions/velocities at `times`: hold at pu, move to pv from dep_t, then hold."""
        d, v_edge, a_max, dur = limits
        pos = np.repeat(pu[None, :], len(times), axis=0).astype(float)
        vel = np.zeros_like(pos)
        if d <= 1e-9:
            return pos, vel
        direction = (pv - pu) / d
        s, v = self._edge_progress(times - dep_t, d, v_edge, a_max)
        moving = times > dep_t
        pos[moving] = pu + direction * s[moving, None]
        vel[moving] = direction * v[moving, None]
        return pos, vel

    def _track_safe(self, track, i, window, committed, airborne, safe_radius_m) -> bool:
        """Swept-ellipsoid check of drone i's track against all committed drones (D1).

        Only steps inside `window` are checked, and committed drones only while
        airborne (waiting on the pad or landed drones are on the ground).
        """
        if i == 0:
            return True
        sep = self._sep
        priors = committed[:, :i, :3]  # (T, k, 3)
        rel = track[:, None, :] - priors
        alt_self = -track[:, None, 2]
        alt_other = -priors[:, :, 2]
        vertical = np.where(alt_self >= alt_other, sep.vertical_upper[i, :i], sep.vertical_upper[:i, i])
        norms = airspace.swept_ellipsoid_norm(rel[:-1], rel[1:], sep.horizontal[i, :i], vertical[:-1])
        active = window[:-1, None] & airborne[:-1, :i] & airborne[1:, :i]
        return not np.any((norms < 1.0) & active)

    def _node_safe_intervals(self, node, i, committed, airborne, safe_radius_m):
        """Safe intervals [t_start, t_end] for hovering at a node (Phillips & Likhachev)."""
        steps = self.horizon_steps
        if i == 0:
            return [(0.0, math.inf)]
        sep = self._sep
        rel = node[None, None, :] - committed[:, :i, :3]
        alt_other = -committed[:, :i, 2]
        vertical = np.where(-node[2] >= alt_other, sep.vertical_upper[i, :i], sep.vertical_upper[:i, i])
        norms = airspace.swept_ellipsoid_norm(rel[:-1], rel[1:], sep.horizontal[i, :i], vertical[:-1])
        blocked = np.zeros(steps, dtype=bool)
        hit = np.any((norms < 1.0) & airborne[:-1, :i] & airborne[1:, :i], axis=1)
        blocked[:-1] |= hit
        blocked[1:] |= hit
        intervals, start = [], None
        for k in range(steps):
            if not blocked[k] and start is None:
                start = k * self.dt
            elif blocked[k] and start is not None:
                intervals.append((start, (k - 1) * self.dt))
                start = None
        if start is not None:
            intervals.append((start, math.inf))
        return intervals

    def _chain_track(self, chain, nodes, limits_of, times):
        """Builds the full (T, 6) trajectory from a chain of (u, v, dep_t)."""
        traj = np.zeros((len(times), 6))
        traj[:, :3] = nodes[chain[0][0]]
        for u, v, dep in chain:
            limits = limits_of(u, v)
            pos, vel = self._hold_and_move(nodes[u], nodes[v], dep, limits, times)
            seg = times >= dep
            traj[seg, :3] = pos[seg]
            traj[seg, 3:] = vel[seg]
        return traj

    def _plan_sipp(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: Union[np.ndarray, float],
        agent_accels: Union[np.ndarray, float],
        safe_radius_m: float,
        agent_climbs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Prioritised Safe Interval Path Planning (Phillips & Likhachev, ICRA 2011).

        Drones are planned one after another; each treats earlier drones as
        moving obstacles. For each drone:
        1. Configuration nodes: start, goal and detour points beside and
           above/below the midpoint (vertical detours sized to the vertical
           separation, kept inside the managed airspace).
        2. Safe intervals per node from the committed drones (swept ellipsoid, D1).
        3. A* over (node, safe interval) states minimising arrival time. Each
           edge is a rest-to-rest move respecting speed, acceleration and climb
           limits (D7); waiting at the start is ground delay.
        4. Waiting in mid-air is moved to the ground when that stays safe (D12).
        If no safe plan exists within the horizon the drone stays on its pad and
        is reported in `self.sipp_failed` (no colliding fallback, D10).
        """
        n = starts.shape[0]
        speeds = np.broadcast_to(np.asarray(agent_speeds, dtype=float), (n,))
        accels = np.broadcast_to(np.asarray(agent_accels, dtype=float), (n,))
        climbs = np.broadcast_to(np.asarray(agent_climbs if agent_climbs is not None else 1e9, dtype=float), (n,))
        steps = self.horizon_steps
        times = np.arange(steps) * self.dt
        horizon_t = (steps - 1) * self.dt
        committed = np.zeros((steps, n, 6))
        airborne = np.zeros((steps, n), dtype=bool)
        self.sipp_failed: List[int] = []

        cfg = getattr(self, "airspace_config", airspace.AirspaceConfig())
        v_step = float(np.max(self._sep.vertical_upper)) if getattr(self, "_sep", None) is not None else 10.0
        lateral_offsets = [0.0, 10.0, -10.0, 20.0, -20.0, 32.0, -32.0, 48.0, -48.0]

        for i in range(n):
            p0, pg = starts[i, :3].astype(float), goals[i, :3].astype(float)
            v_max, a_max, climb = float(speeds[i]), float(accels[i]), float(climbs[i])
            committed[:, i, :3] = p0
            diff = pg - p0
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                continue
            unit = diff / dist
            perp = np.array([-unit[1], unit[0], 0.0])
            perp = perp / np.linalg.norm(perp) if np.linalg.norm(perp) > 1e-6 else np.array([0.0, 1.0, 0.0])

            mid_alt = -0.5 * (p0[2] + pg[2])
            v_offsets = [0.0] + [
                dz for dz in (v_step, -v_step)
                if cfg.floor_m <= mid_alt + dz <= cfg.ceiling_m
            ]
            nodes = [p0]
            for dz in v_offsets:
                for off in lateral_offsets:
                    nodes.append(0.5 * (p0 + pg) + off * perp + np.array([0.0, 0.0, -dz]))
            nodes.append(pg)
            goal_idx = len(nodes) - 1
            adj = {0: list(range(1, len(nodes)))}
            for w in range(1, goal_idx):
                adj[w] = [goal_idx]

            limits_cache: Dict[Tuple[int, int], tuple] = {}

            def limits_of(u, v):
                if (u, v) not in limits_cache:
                    limits_cache[(u, v)] = self._edge_limits(nodes[u], nodes[v], v_max, a_max, climb)
                return limits_cache[(u, v)]

            intervals = [self._node_safe_intervals(p, i, committed, airborne, safe_radius_m) for p in nodes]
            intervals[0] = [(0.0, math.inf)]  # start is the pad: waiting there is on the ground

            def edge_ok(u, v, g_u, dep):
                limits = limits_of(u, v)
                arr = dep + limits[3]
                pos, _ = self._hold_and_move(nodes[u], nodes[v], dep, limits, times)
                window = (times >= (dep if u == 0 else g_u)) & (times <= arr + self.dt)
                return self._track_safe(pos, i, window, committed, airborne, safe_radius_m)

            open_set = [(dist / v_max, 0.0, (0, 0))]
            best_g = {(0, 0): 0.0}
            parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], float]] = {}
            reached = None
            while open_set:
                _, g_u, state = heapq.heappop(open_set)
                u, iu = state
                if u == goal_idx:
                    reached = state
                    break
                if g_u > best_g.get(state, math.inf):
                    continue
                end_u = intervals[u][iu][1]
                for v in adj[u]:
                    dur = limits_of(u, v)[3]
                    for iv, (sv, ev) in enumerate(intervals[v]):
                        dep_lo = max(g_u, sv - dur)
                        dep_hi = min(end_u, ev - dur, horizon_t - dur)
                        if dep_lo > dep_hi:
                            continue
                        dep = dep_lo
                        while dep <= dep_hi + 1e-9:
                            if edge_ok(u, v, g_u, dep):
                                arr = dep + dur
                                if arr < best_g.get((v, iv), math.inf):
                                    best_g[(v, iv)] = arr
                                    parent[(v, iv)] = (state, dep)
                                    h = float(np.linalg.norm(pg - nodes[v])) / v_max
                                    heapq.heappush(open_set, (arr + h, arr, (v, iv)))
                                break
                            dep += self.dt

            if reached is None:
                self.sipp_failed.append(i)  # stays on its pad for the whole horizon
                continue

            chain = []
            state = reached
            while state in parent:
                prev, dep = parent[state]
                chain.append((prev[0], state[0], dep))
                state = prev
            chain.reverse()

            # Prefer ground waiting (D12): fly the same route back-to-back,
            # departing later by the total mid-air wait, if that stays safe.
            hover = 0.0
            for k in range(1, len(chain)):
                prev_arr = chain[k - 1][2] + limits_of(chain[k - 1][0], chain[k - 1][1])[3]
                hover += chain[k][2] - prev_arr
            if hover > 1e-6:
                t = chain[0][2] + hover
                shifted = []
                for u, v, _ in chain:
                    shifted.append((u, v, t))
                    t += limits_of(u, v)[3]
                track = self._chain_track(shifted, nodes, limits_of, times)
                window = times >= shifted[0][2]
                if t <= horizon_t and self._track_safe(track[:, :3], i, window, committed, airborne, safe_radius_m):
                    chain = shifted

            committed[:, i, :] = self._chain_track(chain, nodes, limits_of, times)
            arrive = chain[-1][2] + limits_of(chain[-1][0], chain[-1][1])[3]
            airborne[:, i] = (times >= chain[0][2]) & (times <= arrive + self.dt)

        return committed

    # -------------------------------------------------------------------------
    # Solver 3: Straight-Line Reference (uncoordinated, not an ASTM method)
    # -------------------------------------------------------------------------
    def _plan_straight_line(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: Union[np.ndarray, float],
    ) -> np.ndarray:
        """Direct Euclidean transit at constant cruise speed (uncoordinated reference)."""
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

            # Respect vehicle maximum cruise speed limit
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
