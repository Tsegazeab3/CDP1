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

DRONES:
-------
Each drone is a registered model from pre-flight_registration/drone_specs_dataset.json
(see drone_models.py, D18): its own speed, acceleration, climb/descent, radius,
mass, rotors and battery. Class names (SCOUT, COURIER, HEAVY_LIFT, MICRO) resolve
to the dataset's reference model of that class.
"""

from __future__ import annotations

import dataclasses
import functools
import heapq
import math
import time
from typing import Callable, Dict, List, Literal, NamedTuple, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

import airspace
from drone_models import DRONE_CLASSES, drag_accel_coeff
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
# SECTION 1: SENSOR NAVIGATION PROFILES & AIRSPACE ENVELOPES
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
# SECTION 2: 4D SPACETIME DATA STRUCTURES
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
    iterations: Optional[int] = None  # iterations used (JAX planners)
    valid: Optional[bool] = None  # JAX planners: plan met the shared rules before stopping
    stop_reason: Optional[str] = None  # "valid plan found", "iteration budget" or "time budget"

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
# SECTION 3: JAX AIRSPACE SIMULATION ENVIRONMENT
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
        agent_drag_coeffs: Optional[np.ndarray] = None,
        vertical_control_scale: Optional[float] = None,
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
                ``hover_power_w``, ``mass_kg``, ``drag_force_coeff`` and scalar
                weights ``energy_weight``, ``hover_weight``. None keeps the
                original D4ORM reward (ablation).
            agent_drag_coeffs: Per-drone quadratic drag k (1/m), drag
                deceleration = k |v| v (D19); default no drag.
            vertical_control_scale: Vertical control authority relative to
                horizontal; default VERTICAL_CONTROL_SCALE (ablation knob).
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
        self.vertical_control_scale = (
            VERTICAL_CONTROL_SCALE if vertical_control_scale is None else vertical_control_scale
        )

        n = self.num_agents
        self._vmax = jnp.asarray(
            agent_max_speeds if agent_max_speeds is not None else np.full(n, max_speed),
            dtype=jnp.float32,
        )
        self._amax = jnp.asarray(
            agent_max_accels if agent_max_accels is not None else np.full(n, max_accel),
            dtype=jnp.float32,
        )
        self._drag = jnp.asarray(
            agent_drag_coeffs if agent_drag_coeffs is not None else np.zeros(n), dtype=jnp.float32
        )
        self._goal_pos = jnp.asarray(goals, dtype=jnp.float32)[:, :3]
        # The arrival autopilot keeps every approach on the braking curve, so a
        # drone reaches its arrival zone no faster than it can stop inside it;
        # it is frozen there only then (D19).
        self.stop_velocity = jnp.sqrt(2.0 * self._amax * self.stop_distance)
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
                for k in ("hover_power_w", "mass_kg", "drag_force_coeff")
            }
            self._energy_weight = float(energy_model["energy_weight"])
            self._hover_weight = float(energy_model["hover_weight"])
        self._start_pos = jnp.asarray(starts, dtype=jnp.float32)[:, :3]
        self.swept_dt = 0.0  # set to the planning dt to check between samples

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
        drag = e["drag_force_coeff"] * speed**3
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
        alt = -positions[..., 2]  # NED: altitude is -z
        i_upper = alt[..., :, None] >= alt[..., None, :]
        vertical = jnp.where(i_upper, self._sep_v, self._sep_v.T)
        horizontal = jnp.broadcast_to(self._sep_h, vertical.shape)
        scale = jnp.stack([horizontal, horizontal, vertical], axis=-1)
        rel = diff / scale
        if self.swept_dt > 0 and robot_states.shape[-1] >= 6:
            # Swept check over the step that just ended: closest approach of
            # the two drones during [t - dt, t], assuming constant velocity,
            # so fast drones cannot pass through each other between samples
            # (same rule as the metrics engine).
            vel = robot_states[..., 3:6]
            wrel = (vel[..., :, None, :] - vel[..., None, :, :]) / scale
            ww = jnp.sum(wrel * wrel, axis=-1)
            tau = -jnp.sum(rel * wrel, axis=-1) / jnp.maximum(ww, 1e-9)
            tau = jnp.clip(tau, -self.swept_dt, 0.0)
            rel = rel + wrel * tau[..., None]
        inside = jnp.sum(rel * rel, axis=-1) <= 1.0
        return inside & ~jnp.eye(self.num_agents, dtype=bool)

    def integrate_states(self, states, controls, dt):
        """Integrates each drone with its own limits, drag and arrival autopilot (D7, D19)."""
        return jax.vmap(self._rk4_agent, in_axes=(0, 0, None, 0, 0, 0, 0, 0))(
            states, controls, dt, self._vmax, self._amax, self._climb, self._drag, self._goal_pos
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

    @staticmethod
    def _arrival_autopilot(p, v, goal, thrust, drag_acc, amax, vmax, dt):
        """Brakes onto the goal once the drone is on its braking curve (D19).

        A drone at distance d can still stop in time while |v| <= sqrt(2 a_max d).
        From that point the sampled control is replaced by the command that
        flies the braking curve to the goal, as a real autopilot does when it
        reaches a waypoint, so samplers never have to discover braking.
        """
        rel = goal - p
        d = jnp.linalg.norm(rel)
        brake_speed = jnp.sqrt(2.0 * amax * d)
        v_des = jnp.minimum(brake_speed, vmax) * rel / jnp.maximum(d, 1e-6)
        cmd = limit_norm((v_des - v) / dt + drag_acc, amax)
        return jnp.where(jnp.linalg.norm(v) >= brake_speed, cmd, thrust)

    def _agent_dynamics_limited(self, x, u, dt, amax, vmax, climb, drag, goal):
        if self.is_flight_level_cruise:
            a = self._saturate(x[3:5], limit_norm(u[:2], amax), vmax)
            return jnp.concatenate([x[3:5], jnp.zeros(1), a, jnp.zeros(1)])
        u = u.at[2].multiply(self.vertical_control_scale)
        v = x[3:]
        # Thrust is limited to the registered acceleration; drag takes its share,
        # so the acceleration left at each speed is computed, not assumed (D19).
        drag_acc = drag * jnp.linalg.norm(v) * v
        thrust = self._arrival_autopilot(x[:3], v, goal, limit_norm(u, amax), drag_acc, amax, vmax, dt)
        a = self._saturate(v, thrust - drag_acc, vmax)
        vz = x[5]
        at_climb_limit = (jnp.abs(vz) >= climb * 0.999) & (a[2] * vz > 0.0)
        a = a.at[2].set(jnp.where(at_climb_limit, 0.0, a[2]))
        return jnp.concatenate([x[3:], a])

    def _rk4_agent(self, x, u, dt, vmax, amax, climb, drag, goal):
        f = lambda s: self._agent_dynamics_limited(s, u, dt, amax, vmax, climb, drag, goal)
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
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
# SECTION 4: STRATEGIC TRAJECTORY OPTIMIZER
# =============================================================================

# JAX planners iterate in warm-started rounds of this many iterations until valid.
ROUND_ITERATIONS = 5

# Extra distance planners keep on top of the shared separation rule, so small
# discretisation errors don't show up as violations in the metrics.
PLANNING_MARGIN_M = 0.5

# FCFS on 4D operational intents (D8). PLACEHOLDER values to tune.
FCFS_VOLUME_S = 2.0          # length of each intent volume
FCFS_TIME_BUFFER_S = 1.0     # time padding on each volume
FCFS_DELAY_STEP_S = 0.5      # ground-delay search step
FCFS_LATERAL_OFFSETS_M = (20.0, -20.0, 40.0, -40.0, 60.0, -60.0)

# Any-angle 3D SIPP lattice (D6). PLACEHOLDER values to tune.
SIPP3D_GRID_M = 40.0          # horizontal lattice spacing
SIPP3D_CONNECT_M = 120.0      # max straight-segment length to a lattice node
SIPP3D_MARGIN_M = 60.0        # lattice extends this far beyond starts/goals
SIPP3D_MAX_EXPANSIONS = 400   # per-drone search budget

class EdgeLimits(NamedTuple):
    """Rest-to-rest move along one edge (search planners)."""

    distance: float
    v_peak: float   # cruise speed, or the peak on edges too short to reach it
    a_up: float     # planned acceleration: what drag leaves at v_peak
    a_down: float   # planned braking
    duration: float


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
        max_iterations: int = 50,
        separation_radius_m: Optional[float] = None,
        max_speed_ms: Optional[float] = None,
        max_accel_ms2: Optional[float] = None,
        airspace_config: Optional[airspace.AirspaceConfig] = None,
        lock_altitude: bool = False,
        energy_weight: Optional[float] = None,
        hover_weight: Optional[float] = None,
        warm_timing: bool = False,
        until_valid: bool = True,
        time_budget_s: Optional[float] = None,
        vertical_control_scale: Optional[float] = None,
    ):
        """Initializes the Strategic Trajectory Optimizer.

        Args:
            sensor_profile_id: Key from SENSOR_PROFILES ("UWB", "RTK_GPS", "STD_GPS").
            dt: Temporal resolution per planning step in seconds.
            horizon_steps: Total number of planning steps (T = horizon_steps * dt).
            num_samples: Number of parallel candidate rollouts for MPPI/CEM/D4ORM.
            num_diffuse_steps: Number of reverse diffusion denoising steps for D4ORM.
            max_iterations: Maximum optimization iterations for the JAX planners
                (they stop earlier as soon as the plan is valid).
            separation_radius_m: Optional explicit override for separation distance R_safe.
            max_speed_ms: Optional explicit override for maximum flight speed in m/s.
            max_accel_ms2: Optional explicit override for maximum acceleration in m/s^2.
            airspace_config: Floor, ceiling and band layout (D2-D4).
            lock_altitude: Freeze altitude in the JAX planners (old behaviour,
                kept for ablation). Default False: drones may change layer (D7).
            energy_weight, hover_weight: D12 round 2 reward terms for the JAX
                planners; default ENERGY_WEIGHT / HOVER_WEIGHT. Set both to 0
                for the original D4ORM reward.
            warm_timing: For benchmarks: compile the JAX planner first and report
                compile_time_s separately from compute_time.
            until_valid: JAX planners keep iterating (in rounds, warm-started)
                until the plan is valid by the shared rules, up to
                max_iterations or time_budget_s (D17). False = one round only.
            time_budget_s: Wall-clock limit for the JAX planners; None = no limit.
            vertical_control_scale: Vertical control authority of the JAX
                planners; default VERTICAL_CONTROL_SCALE (ablation knob).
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
        self.until_valid = until_valid
        self.time_budget_s = time_budget_s
        self.vertical_control_scale = vertical_control_scale
        self.last_valid: Optional[bool] = None
        self.last_iterations: Optional[int] = None
        self.last_stop_reason: Optional[str] = None
        self.last_compile_time_s: Optional[float] = None

    def plan(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        method: Literal["d4orm", "d4orm-d", "sipp", "sipp-3d", "fcfs", "corridor", "mppi", "cem", "straight"] = "d4orm",
        agent_classes: Optional[List[str]] = None,
        seed: int = 42,
        payloads_kg: Optional[List[float]] = None,
        battery_soc: Optional[List[float]] = None,
        on_round: Optional[Callable[[int, np.ndarray, "airspace.FleetMetrics"], None]] = None,
    ) -> StrategicPlanResult:
        """Computes conflict-free 4D trajectories using the requested algorithm.

        Args:
            starts: Initial agent states [x, y, z, vx, vy, vz] of shape (N, 6).
            goals: Destination agent states [x, y, z, vx, vy, vz] of shape (N, 6).
            method: Optimization algorithm name ("d4orm", "d4orm-d", "sipp", "mppi", "cem", "straight").
            agent_classes: Drone model id (or class name) per agent; see drone_models.py.
            seed: Random seed for stochastic planners (JAX PRNG / NumPy).
            payloads_kg: Payload per drone (from the flight request); default 0.
            battery_soc: Battery state of charge per drone in [0, 1]; default 1.
            on_round: Called after every warm-started round of the JAX planners
                with (iterations so far, trajectories, fleet metrics).

        Returns:
            StrategicPlanResult containing 4D trajectories, safety metrics, and execution time.
        """
        num_agents = starts.shape[0]
        if agent_classes is None:
            class_keys = ["SCOUT", "COURIER", "HEAVY_LIFT"]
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
        # Drag from each drone's own limits (also when the limits are overridden).
        agent_drags = drag_accel_coeff(agent_speeds, agent_accels)
        self._fleet_drag = agent_drags
        agent_climbs = np.array([DRONE_CLASSES[cls].max_vertical_speed_ms for cls in agent_classes], dtype=float)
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

        elif method == "fcfs":
            t_start = time.perf_counter()
            trajectories = self._plan_fcfs(
                starts, goals, agent_speeds, agent_accels, agent_climbs,
                list(agent_classes), self._fleet_payloads,
            )
            compute_time = time.perf_counter() - t_start

        elif method == "sipp-3d":
            t_start = time.perf_counter()
            trajectories = self._plan_sipp_3d(starts, goals, agent_speeds, agent_accels, agent_climbs)
            compute_time = time.perf_counter() - t_start

        elif method == "corridor":
            t_start = time.perf_counter()
            trajectories = self._plan_corridor(starts, goals, agent_speeds, agent_climbs)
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
                agent_drags=agent_drags,
                on_round=on_round,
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
            failed_agents=(
                list(getattr(self, "sipp_failed", [])) if method == "sipp"
                else list(getattr(self, "fcfs_failed", [])) if method == "fcfs"
                else list(getattr(self, "corridor_failed", [])) if method == "corridor"
                else list(getattr(self, "sipp3d_failed", [])) if method == "sipp-3d" else []
            ),
            compile_time_s=self.last_compile_time_s if method in ("d4orm", "d4orm-d", "mppi", "cem") else None,
            iterations=self.last_iterations if method in ("d4orm", "d4orm-d", "mppi", "cem") else None,
            valid=self.last_valid if method in ("d4orm", "d4orm-d", "mppi", "cem") else None,
            stop_reason=self.last_stop_reason if method in ("d4orm", "d4orm-d", "mppi", "cem") else None,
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
            "drag_force_coeff": [DRONE_CLASSES[c].drag_force_coeff for c in classes],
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
        agent_drags: Optional[np.ndarray] = None,
        on_round: Optional[Callable] = None,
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
            agent_drag_coeffs=agent_drags,
            vertical_control_scale=self.vertical_control_scale,
        )

        planner_cfg = core.PlannerConfig(
            horizon=self.horizon_steps,
            num_samples=self.num_samples,
            num_steps=self.num_diffuse_steps,
            max_iterations=min(ROUND_ITERATIONS, self.max_iterations),
            direct_path_init=True,
        )
        rollout_cfg = core.RolloutConfig(dt=self.dt)
        rollout = core.Rollout(env, rollout_cfg)

        planner_cls = PLANNERS[method]
        planner = planner_cls(rollout, planner_cfg)
        env.swept_dt = self.dt

        rng = jax.random.PRNGKey(seed)
        init_state = env.reset(rng)

        self.last_compile_time_s = None
        if self.warm_timing:
            # Compile every planning phase first (a real server does this once
            # at start-up), so compute_time measures planning only.
            t_c = time.perf_counter()
            planner.warm_up(jax.random.PRNGKey(seed + 10_000), init_state, env.xg)
            self.last_compile_time_s = time.perf_counter() - t_c

        # Run in rounds of ROUND_ITERATIONS until the plan is valid by the
        # shared rules (no separation violation, every drone at its goal), or
        # the iteration / time budget runs out. Each round continues from the
        # previous plan (warm start), so no work is thrown away.
        t_exec_start = time.perf_counter()
        controls, key = None, rng
        iterations = 0
        self.last_valid = False
        self.last_stop_reason = "iteration budget"
        while True:
            res = planner.plan(key, init_state, env.xg, initial_controls=controls)
            jax.block_until_ready(res.states)
            iterations += max(1, res.iterations)
            controls, key = res.controls, res.random_key
            trajectories = self._jax_states_to_trajectories(res.states, starts, num_agents)
            round_metrics = self._round_metrics(trajectories, goals, agent_speeds, agent_accels, safe_radius)
            if on_round is not None:
                on_round(iterations, trajectories, round_metrics)
            if self._metrics_valid(round_metrics):
                self.last_valid, self.last_stop_reason = True, "valid plan found"
                break
            if not self.until_valid or iterations >= self.max_iterations:
                break
            if self.time_budget_s is not None and time.perf_counter() - t_exec_start >= self.time_budget_s:
                self.last_stop_reason = "time budget"
                break
        compute_time = time.perf_counter() - t_exec_start
        self.last_iterations = iterations
        return trajectories, compute_time

    def _round_metrics(self, trajectories, goals, agent_speeds, agent_accels, safe_radius):
        """Fleet metrics of an intermediate plan, by the shared rules."""
        classes = self._fleet_classes
        radii = [DRONE_CLASSES[c].physical_radius_m for c in classes]
        return airspace.compute_fleet_metrics(
            trajectories, self.dt, classes, agent_speeds, radii, safe_radius,
            goals=goals, payloads_kg=self._fleet_payloads,
            arrival_tolerance_m=max(5.0, safe_radius * 1.5), max_accels=agent_accels,
            airspace=self.airspace_config,
        )

    @staticmethod
    def _metrics_valid(m) -> bool:
        """True if the plan has no separation violation and every drone reaches its goal."""
        return m.separation_violations == 0 and all(d.reached_goal for d in m.drones)

    def _plan_is_valid(self, trajectories, goals, agent_speeds, agent_accels, safe_radius) -> bool:
        return self._metrics_valid(self._round_metrics(trajectories, goals, agent_speeds, agent_accels, safe_radius))

    def _jax_states_to_trajectories(self, states, starts, num_agents) -> np.ndarray:
        """Planner states (after each step) -> (T, N, 6) trajectory starting at t = 0."""
        raw_states = np.array(states).reshape(self.horizon_steps, num_agents, 6)
        # The rollout returns the state *after* each control step (t = dt..H*dt).
        # Everything downstream reads row k as time k*dt, so prepend the
        # initial state and keep the horizon length.
        initial = np.asarray(starts, dtype=float).reshape(1, num_agents, 6)
        trajectories = np.concatenate([initial, raw_states], axis=0)[: self.horizon_steps]
        # Once a drone reaches its goal the rollout freezes its state, including
        # the last velocity. A frozen position with a non-zero velocity makes the
        # flight deck's tracker push the drone past its goal, so zero it.
        still = np.zeros(trajectories.shape[:2], dtype=bool)
        still[1:] = np.linalg.norm(np.diff(trajectories[:, :, :3], axis=0), axis=-1) < 1e-6
        trajectories[still, 3:] = 0.0
        return trajectories

    # -------------------------------------------------------------------------
    # Solver 2: Safe Interval Path Planning (SIPP)
    # -------------------------------------------------------------------------
    @staticmethod
    def _edge_profile(distance: float, v_cap: float, a_max: float, drag_k: float) -> "EdgeLimits":
        """Fastest rest-to-rest move with drag (D19).

        Accelerating, a drone only has what drag leaves at its peak speed,
        a_max - drag_k * v^2 (drag grows with speed); braking, it plans with
        a_max (drag only helps). Each candidate peak speed up to v_cap gives a
        duration; the fastest one is chosen. With no drag this is the plain
        trapezoid at v_cap.
        """
        if distance <= 1e-9:
            return EdgeLimits(0.0, 0.0, a_max, a_max, 0.0)
        v = np.linspace(v_cap / 40.0, v_cap, 40)
        a_up = a_max - drag_k * v**2
        v, a_up = v[a_up > 1e-6], a_up[a_up > 1e-6]
        ramp = v**2 / (2 * a_up) + v**2 / (2 * a_max)
        # Too short to reach v: peak where the two ramps meet.
        v = np.where(ramp > distance, np.sqrt(2 * distance * a_up * a_max / (a_up + a_max)), v)
        ramp = np.minimum(ramp, distance)
        duration = v / a_up + v / a_max + (distance - ramp) / v
        k = int(np.argmin(duration))
        return EdgeLimits(distance, float(v[k]), float(a_up[k]), a_max, float(duration[k]))

    @staticmethod
    def _edge_progress(tau: np.ndarray, e: "EdgeLimits"):
        """Distance travelled and speed at times tau of a rest-to-rest move."""
        v_peak, a_up, a_down, d = e.v_peak, e.a_up, e.a_down, e.distance
        t_up, t_down = v_peak / a_up, v_peak / a_down
        s_up = v_peak**2 / (2 * a_up)
        tau = np.clip(tau, 0.0, e.duration)
        accel = tau < t_up
        decel = tau > e.duration - t_down
        s = np.where(accel, 0.5 * a_up * tau**2, s_up + v_peak * (tau - t_up))
        rem = np.maximum(e.duration - tau, 0.0)
        s = np.where(decel, d - 0.5 * a_down * rem**2, s)
        v = np.where(accel, a_up * tau, np.where(decel, a_down * rem, v_peak))
        return np.clip(s, 0.0, d), v

    def _edge_limits(self, pu, pv, v_max, a_max, climb_max, drag_k) -> "EdgeLimits":
        """Profile of one edge; its speed keeps the vertical component within climb_max."""
        d = float(np.linalg.norm(pv - pu))
        vertical_frac = abs(float(pv[2] - pu[2])) / max(d, 1e-9)
        v_cap = v_max if vertical_frac < 1e-6 else min(v_max, climb_max / vertical_frac)
        return self._edge_profile(d, v_cap, a_max, drag_k)

    def _hold_and_move(self, pu, pv, dep_t, limits: "EdgeLimits", times):
        """Positions/velocities at `times`: hold at pu, move to pv from dep_t, then hold."""
        pos = np.repeat(pu[None, :], len(times), axis=0).astype(float)
        vel = np.zeros_like(pos)
        if limits.distance <= 1e-9:
            return pos, vel
        direction = (pv - pu) / limits.distance
        s, v = self._edge_progress(times - dep_t, limits)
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
            drag = float(self._fleet_drag[i])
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
                    limits_cache[(u, v)] = self._edge_limits(nodes[u], nodes[v], v_max, a_max, climb, drag)
                return limits_cache[(u, v)]

            intervals = [self._node_safe_intervals(p, i, committed, airborne, safe_radius_m) for p in nodes]
            intervals[0] = [(0.0, math.inf)]  # start is the pad: waiting there is on the ground

            def edge_ok(u, v, g_u, dep):
                limits = limits_of(u, v)
                arr = dep + limits.duration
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
                    dur = limits_of(u, v).duration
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
                prev_arr = chain[k - 1][2] + limits_of(chain[k - 1][0], chain[k - 1][1]).duration
                hover += chain[k][2] - prev_arr
            if hover > 1e-6:
                t = chain[0][2] + hover
                shifted = []
                for u, v, _ in chain:
                    shifted.append((u, v, t))
                    t += limits_of(u, v).duration
                track = self._chain_track(shifted, nodes, limits_of, times)
                window = times >= shifted[0][2]
                if t <= horizon_t and self._track_safe(track[:, :3], i, window, committed, airborne, safe_radius_m):
                    chain = shifted

            committed[:, i, :] = self._chain_track(chain, nodes, limits_of, times)
            arrive = chain[-1][2] + limits_of(chain[-1][0], chain[-1][1]).duration
            airborne[:, i] = (times >= chain[0][2]) & (times <= arrive + self.dt)

        return committed

    # -------------------------------------------------------------------------
    # Solver 2d: Any-angle 3D SIPP on a waypoint lattice (D6)
    # -------------------------------------------------------------------------
    def _plan_sipp_3d(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: np.ndarray,
        agent_accels: np.ndarray,
        agent_climbs: np.ndarray,
    ) -> np.ndarray:
        """Prioritised any-angle SIPP in free 3D airspace (after Yakovlev & Andreychuk 2017).

        Waypoints form a lattice (SIPP3D_GRID_M apart horizontally, one level
        per altitude band centre) over the area spanned by all starts and
        goals. From any node a drone may fly a straight segment, at any angle,
        to every lattice node within SIPP3D_CONNECT_M or directly to its goal,
        so routes are not tied to roads or a fixed detour set. Edges are
        rest-to-rest moves respecting speed, acceleration and climb limits;
        A* over (node, safe interval) minimises arrival time; mid-air waits
        are moved to the ground when safe; drones with no safe plan stay on
        their pad (`self.sipp3d_failed`).
        """
        n = starts.shape[0]
        steps = self.horizon_steps
        times = np.arange(steps) * self.dt
        horizon_t = (steps - 1) * self.dt
        committed = np.zeros((steps, n, 6))
        airborne = np.zeros((steps, n), dtype=bool)
        self.sipp3d_failed: List[int] = []

        bands = airspace.make_bands(self.airspace_config, self._sep)
        levels = [-(lo + hi) / 2.0 for lo, hi in bands]  # NED z of band centres
        pts = np.concatenate([starts[:, :2], goals[:, :2]])
        lo_xy = pts.min(axis=0) - SIPP3D_MARGIN_M
        hi_xy = pts.max(axis=0) + SIPP3D_MARGIN_M
        xs = np.arange(lo_xy[0], hi_xy[0] + 1e-6, SIPP3D_GRID_M)
        ys = np.arange(lo_xy[1], hi_xy[1] + 1e-6, SIPP3D_GRID_M)
        lattice = np.array([[x, y, z] for x in xs for y in ys for z in levels])

        for i in range(n):
            p0, pg = starts[i, :3].astype(float), goals[i, :3].astype(float)
            v_max, a_max, climb = float(agent_speeds[i]), float(agent_accels[i]), float(agent_climbs[i])
            drag = float(self._fleet_drag[i])
            committed[:, i, :3] = p0
            dist = float(np.linalg.norm(pg - p0))
            if dist < 1e-6:
                continue
            nodes = [p0, pg] + list(lattice)
            node_arr = np.array(nodes)
            goal_idx = 1
            limits_cache: Dict[Tuple[int, int], tuple] = {}
            interval_cache: Dict[int, list] = {0: [(0.0, math.inf)]}  # start = pad (ground)

            def limits_of(u, v):
                if (u, v) not in limits_cache:
                    limits_cache[(u, v)] = self._edge_limits(nodes[u], nodes[v], v_max, a_max, climb, drag)
                return limits_cache[(u, v)]

            def intervals_of(u):
                if u not in interval_cache:
                    interval_cache[u] = self._node_safe_intervals(nodes[u], i, committed, airborne, 0.0)
                return interval_cache[u]

            def neighbours(u):
                d = np.linalg.norm(node_arr[2:] - node_arr[u], axis=1)
                near = np.nonzero((d > 1e-6) & (d <= SIPP3D_CONNECT_M))[0] + 2
                return [goal_idx] + [int(k) for k in near if k != u]

            def edge_ok(u, v, g_u, dep):
                limits = limits_of(u, v)
                arr = dep + limits.duration
                pos, _ = self._hold_and_move(nodes[u], nodes[v], dep, limits, times)
                window = (times >= (dep if u == 0 else g_u)) & (times <= arr + self.dt)
                return self._track_safe(pos, i, window, committed, airborne, 0.0)

            h = lambda k: float(np.linalg.norm(pg - nodes[k])) / v_max  # admissible: straight line at v_max
            open_set = [(h(0), 0.0, (0, 0))]
            best_g = {(0, 0): 0.0}
            parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], float]] = {}
            reached, expansions = None, 0
            while open_set and expansions < SIPP3D_MAX_EXPANSIONS:
                _, g_u, state = heapq.heappop(open_set)
                u, iu = state
                if u == goal_idx:
                    reached = state
                    break
                if g_u > best_g.get(state, math.inf):
                    continue
                expansions += 1
                end_u = intervals_of(u)[iu][1]
                for v in neighbours(u):
                    dur = limits_of(u, v).duration
                    for iv, (sv, ev) in enumerate(intervals_of(v)):
                        dep_lo = max(g_u, sv - dur)
                        dep_hi = min(end_u, ev - dur, horizon_t - dur)
                        if dep_lo > dep_hi:
                            continue
                        arr_lo = dep_lo + dur
                        if arr_lo + h(v) >= best_g.get((goal_idx, 0), math.inf) or arr_lo >= best_g.get((v, iv), math.inf):
                            continue
                        dep = dep_lo
                        while dep <= dep_hi + 1e-9:
                            if edge_ok(u, v, g_u, dep):
                                arr = dep + dur
                                if arr < best_g.get((v, iv), math.inf):
                                    best_g[(v, iv)] = arr
                                    parent[(v, iv)] = (state, dep)
                                    heapq.heappush(open_set, (arr + h(v), arr, (v, iv)))
                                break
                            dep += self.dt

            if reached is None:
                self.sipp3d_failed.append(i)
                continue
            chain, state = [], reached
            while state in parent:
                prev, dep = parent[state]
                chain.append((prev[0], state[0], dep))
                state = prev
            chain.reverse()

            hover = sum(
                chain[k][2] - (chain[k - 1][2] + limits_of(chain[k - 1][0], chain[k - 1][1]).duration)
                for k in range(1, len(chain))
            )
            if hover > 1e-6:  # prefer ground waiting (D12)
                t = chain[0][2] + hover
                shifted = []
                for u, v, _ in chain:
                    shifted.append((u, v, t))
                    t += limits_of(u, v).duration
                track = self._chain_track(shifted, nodes, limits_of, times)
                if t <= horizon_t and self._track_safe(track[:, :3], i, times >= shifted[0][2], committed, airborne, 0.0):
                    chain = shifted

            committed[:, i, :] = self._chain_track(chain, nodes, limits_of, times)
            arrive = chain[-1][2] + limits_of(chain[-1][0], chain[-1][1]).duration
            airborne[:, i] = (times >= chain[0][2]) & (times <= arrive + self.dt)

        return committed

    # -------------------------------------------------------------------------
    # Solver 2b: First-Come-First-Served on 4D operational intents (D8)
    # -------------------------------------------------------------------------
    def _own_zones(self, classes, payloads) -> np.ndarray:
        """Per-drone half-sizes (horizontal, up, down) of the separation zone.

        Chosen so that two zones touch exactly at the pairwise ellipsoid's
        semi-axes (D1): h_i + h_j = H_ij and down_i + up_j = V_ij (i above j).
        """
        sep = self._sep
        zones = []
        for i, (c, p) in enumerate(zip(classes, payloads)):
            wake = airspace.downwash_length(airspace.PHYSICAL_SPECS[c], p)
            up = (sep.vertical_upper[i, i] - wake) / 2.0
            zones.append((sep.horizontal[i, i] / 2.0, up, up + wake))
        return np.array(zones)

    def _intent_volumes(self, track, depart, arrive, zone, times) -> np.ndarray:
        """Operational intent as 4D boxes: [t0, t1, x0, x1, y0, y1, alt0, alt1] (ASTM F3548-21 style).

        The airborne part of the track is cut into FCFS_VOLUME_S-long pieces;
        each piece's bounding box is padded by the drone's own separation zone
        and its time window by FCFS_TIME_BUFFER_S.
        """
        h, up, down = zone
        idx = np.nonzero((times >= depart - 1e-9) & (times <= arrive + 1e-9))[0]
        if idx.size == 0:
            return np.zeros((0, 8))
        per = max(1, int(round(FCFS_VOLUME_S / self.dt)))
        boxes = []
        for k in range(0, idx.size, per):
            seg = idx[k : min(idx.size, k + per + 1)]
            p = track[seg]
            alt = -p[:, 2]
            boxes.append([
                times[seg[0]] - FCFS_TIME_BUFFER_S, times[seg[-1]] + FCFS_TIME_BUFFER_S,
                p[:, 0].min() - h, p[:, 0].max() + h,
                p[:, 1].min() - h, p[:, 1].max() + h,
                alt.min() - down, alt.max() + up,
            ])
        return np.array(boxes)

    @staticmethod
    def _volumes_intersect(a: np.ndarray, b: np.ndarray) -> bool:
        """True if any box in a overlaps any box in b in time and all three axes."""
        if a.size == 0 or b.size == 0:
            return False
        lo_a, hi_a = a[:, None, 0::2], a[:, None, 1::2]
        lo_b, hi_b = b[None, :, 0::2], b[None, :, 1::2]
        return bool(np.any(np.all((lo_a < hi_b) & (lo_b < hi_a), axis=-1)))

    def _plan_fcfs(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: np.ndarray,
        agent_accels: np.ndarray,
        agent_climbs: np.ndarray,
        classes: List[str],
        payloads: List[float],
    ) -> np.ndarray:
        """First-come-first-served strategic deconfliction on 4D operational intents.

        Requests are approved in arrival order (drone index). An approved plan
        is never changed. Each new request tries, in order, the direct route,
        sideways reroutes and a layer change through the midpoint, each with an
        increasing ground delay, and is approved with the earliest arrival whose
        intent volumes overlap no approved volume. Waiting happens only on the
        ground. If nothing fits in the horizon the drone stays on its pad and is
        listed in `self.fcfs_failed`.
        """
        n = starts.shape[0]
        steps = self.horizon_steps
        times = np.arange(steps) * self.dt
        horizon_t = (steps - 1) * self.dt
        trajectories = np.zeros((steps, n, 6))
        zones = self._own_zones(classes, payloads)
        approved: List[np.ndarray] = []
        self.fcfs_failed: List[int] = []
        cfg = self.airspace_config
        v_step = float(np.max(self._sep.vertical_upper))
        delay_step = max(self.dt, FCFS_DELAY_STEP_S)

        for i in range(n):
            p0, pg = starts[i, :3].astype(float), goals[i, :3].astype(float)
            trajectories[:, i, :3] = p0
            diff = pg - p0
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                continue
            unit = diff / dist
            perp = np.array([-unit[1], unit[0], 0.0])
            perp = perp / np.linalg.norm(perp) if np.linalg.norm(perp) > 1e-6 else np.array([0.0, 1.0, 0.0])
            mid = 0.5 * (p0 + pg)
            mid_alt = -mid[2]
            routes = [[p0, pg]]
            routes += [[p0, mid + off * perp, pg] for off in FCFS_LATERAL_OFFSETS_M]
            routes += [
                [p0, mid + np.array([0.0, 0.0, -dz]), pg]
                for dz in (v_step, -v_step)
                if cfg.floor_m <= mid_alt + dz <= cfg.ceiling_m
            ]
            all_approved = np.concatenate(approved) if approved else np.zeros((0, 8))

            best = None  # (arrival, track, depart)
            for route in routes:
                legs = [self._edge_limits(route[k], route[k + 1], float(agent_speeds[i]),
                                          float(agent_accels[i]), float(agent_climbs[i]),
                                          float(self._fleet_drag[i]))
                        for k in range(len(route) - 1)]
                duration = sum(l.duration for l in legs)
                dep = 0.0
                while dep + duration <= horizon_t + 1e-9:
                    if best is not None and dep + duration >= best[0]:
                        break
                    chain, t = [], dep
                    for k in range(len(route) - 1):
                        chain.append((k, k + 1, t))
                        t += legs[k].duration
                    track = self._chain_track(chain, route, lambda u, v: legs[u], times)
                    volumes = self._intent_volumes(track[:, :3], dep, dep + duration, zones[i], times)
                    if not self._volumes_intersect(volumes, all_approved):
                        best = (dep + duration, track, dep, volumes)
                        break
                    dep += delay_step

            if best is None:
                self.fcfs_failed.append(i)
                continue
            trajectories[:, i, :] = best[1]
            approved.append(best[3])

        return trajectories

    # -------------------------------------------------------------------------
    # Solver 2c: Corridor SIPP adapter (structured-airspace concept, D5)
    # -------------------------------------------------------------------------
    def _plan_corridor(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: np.ndarray,
        agent_climbs: np.ndarray,
    ) -> np.ndarray:
        """Runs the corridor SIPP planner (strategic_planner.py) unchanged and
        converts its mission plans into trajectories for the shared metrics.

        The corridor network (perimeter stations, hub gates, one-way corridors,
        layers 90/105/120 m) is built from the scenario. Separation is the
        planner's own rule: time-buffered reservations of corridor segments
        and climb/descent columns. Speed is constant on each leg, as in the
        planner. The final descent/climb to the destination altitude is not
        part of the corridor plan and is not reserved.

        Supported geometry: the antipodal-swap circle used by the flight deck
        (even number of drones, starts evenly spaced on one circle).
        """
        from strategic_planner import (  # local import: optional module
            CorridorGraph, FlightAuthorisationRequest, ReservationTable, SIPPPlanner,
        )

        n = starts.shape[0]
        radius = float(np.mean(np.linalg.norm(starts[:, :2], axis=1)))
        expected = np.array([[radius * math.cos(2 * math.pi * i / n), radius * math.sin(2 * math.pi * i / n)] for i in range(n)])
        if n % 2 or not np.allclose(starts[:, :2], expected, atol=1.0) or not np.allclose(goals[:, :2], -expected, atol=1.0):
            raise ValueError("corridor planner supports only the antipodal circle scenario with an even number of drones")

        graph, _ = CorridorGraph.build_circular_scenario(
            num_drones=n, perim_radius=radius, hub_radius=radius * 110.0 / 260.0, wind_vector=(0.0, 0.0, 0.0)
        )
        table = ReservationTable(conflict_map=graph.build_conflict_map())
        planner = SIPPPlanner(graph, table, wind_vector=(0.0, 0.0, 0.0))

        steps = self.horizon_steps
        times = np.arange(steps) * self.dt
        trajectories = np.zeros((steps, n, 6))
        self.corridor_failed: List[int] = []

        for i in range(n):
            p0, pg = starts[i, :3].astype(float), goals[i, :3].astype(float)
            trajectories[:, i, :3] = p0
            req = FlightAuthorisationRequest(
                drone_id=f"UAV-{i + 1:02d}",
                origin_node=f"PERIM_{i}",
                destination_node=f"PERIM_{(i + n // 2) % n}",
                desired_departure_time=0.0,
                cruise_speed=float(agent_speeds[i]),
                climb_rate=float(agent_climbs[i]),
                descent_rate=float(agent_climbs[i]),
                route_edges=[f"E_{i}_A", f"E_{i}_B", f"E_{i}_C"],
            )
            plan = planner.plan_preflight_mission(req)
            if plan is None:
                self.corridor_failed.append(i)
                continue
            planner.commit(plan)

            # Piecewise-linear 4D path: (time, position) knots from the legs.
            knots = [(0.0, p0.copy())]
            pos = p0.copy()
            for leg in plan.legs:
                fx, fy, _ = leg.from_pos
                tx, ty, _ = leg.to_pos
                if leg.is_vertical_transition and leg.vertical_transition_duration > 0:
                    knots.append((leg.vertical_transition_start, np.array([fx, fy, pos[2]])))
                    knots.append((leg.vertical_transition_end, np.array([fx, fy, -leg.alt_m])))
                knots.append((leg.depart_time, np.array([fx, fy, -leg.alt_m])))
                knots.append((leg.arrive_time, np.array([tx, ty, -leg.alt_m])))
                pos = knots[-1][1]
            # Unreserved final altitude change to the destination pad.
            if abs(pos[2] - pg[2]) > 1e-6:
                t_end = knots[-1][0]
                knots.append((t_end + abs(pos[2] - pg[2]) / max(float(agent_climbs[i]), 0.1), np.array([pg[0], pg[1], pg[2]])))

            kt = np.array([k[0] for k in knots])
            kp = np.array([k[1] for k in knots])
            order = np.argsort(kt, kind="stable")
            kt, kp = kt[order], kp[order]
            for axis in range(3):
                trajectories[:, i, axis] = np.interp(times, kt, kp[:, axis])
            vel = np.gradient(trajectories[:, i, :3], self.dt, axis=0)
            vel[np.linalg.norm(vel, axis=1) < 1e-3] = 0.0
            trajectories[:, i, 3:] = vel

        return trajectories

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
