"""Shared acceleration-controlled holonomic robot dynamics.

===============================================================================
D4ORM ENVIRONMENT: VECTORIZED DOUBLE-INTEGRATOR HOLONOMIC DYNAMICS
===============================================================================

This module defines the fundamental kinodynamic simulation environment for
holonomic multi-robot and multi-UAV systems.

KEY CONCEPTS:
-------------
1. Holonomic Double-Integrator Dynamics:
   - A robot is "holonomic" if its controllable degrees of freedom equal its
     total degrees of freedom (it can accelerate instantaneously in any direction,
     unlike non-holonomic systems such as cars or fixed-wing aircraft).
   - Dynamic model:
         ṗ = v             (velocity is the derivative of position)
         v̇ = a = clip(u)   (acceleration is the bounded control input)
   - State representation per agent:
         x_i = [p_i, v_i]  where p_i ∈ ℝ^d and v_i ∈ ℝ^d (d = 2 or 3)
   - Control representation per agent:
         u_i = [a_i]       where a_i ∈ ℝ^d (bounded by max_acceleration)

2. JAX Vectorization & Differentiability:
   - All state transitions and operations are implemented using JAX functional
     primitives (pure functions, immutable updates, jnp arrays).
   - Designed for high-throughput parallel rollouts used in sampling-based
     optimizers (MPPI, CEM) and diffusion denoising (D4ORM).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from d4orm.envs import multibase


# =============================================================================
# SECTION 1: KINODYNAMIC BOUNDING & UTILITY FUNCTIONS
# =============================================================================

def limit_norm(vectors: jax.Array, maximum_norm: float) -> jax.Array:
    """Scales vectors along the last axis so their Euclidean norm does not exceed a maximum.

    Applies the projection:
        v' = v * min(1.0, maximum_norm / ||v||)

    To guarantee numerical stability and prevent NaN gradients during JAX backward
    passes, a small epsilon (1e-8) is clamped to the denominator.

    Args:
        vectors: JAX array of arbitrary shape (..., D), where D is vector dimension.
        maximum_norm: Maximum allowable Euclidean magnitude (scalar float).

    Returns:
        JAX array of identical shape (..., D) with vectors bounded by maximum_norm.
    """
    # Compute Euclidean norm along the last dimension (keepdims preserves rank for broadcasting)
    norms = jnp.linalg.norm(vectors, axis=-1, keepdims=True)

    # Compute scaling factor: 1.0 if within limit, or (maximum_norm / norm) if exceeded.
    # jnp.maximum(norms, 1e-8) prevents zero-division singularity at rest (||v|| = 0).
    scale = jnp.minimum(1.0, maximum_norm / jnp.maximum(norms, 1e-8))

    return vectors * scale


# =============================================================================
# SECTION 2: MULTI-AGENT HOLONOMIC SIMULATION ENVIRONMENT
# =============================================================================

class HolonomicEnvironment(multibase.MultiBase):
    """Common double-integrator dynamics for multi-agent systems in 2D or 3D.

    Inherits from `MultiBase`, which orchestrates simulation rollouts, collision
    evaluation, barrier reward accumulation, and rendering hooks.

    Attributes:
        control_dim_agent: Dimension of per-agent control action (d).
        obsv_dim_agent: Dimension of per-agent state vector (2 * d = position + velocity).
        pos_dim_agent: Dimension of spatial coordinates (d = 2 or 3).
        diameter: Nominal spatial arena diameter in meters for default scenarios.
        agent_radius: Physical bounding radius of each robot in meters.
        safe_margin: Additional safety clearance buffer in meters.
        stop_distance: Proximity threshold to goal where arrival braking begins.
        stop_velocity: Velocity threshold below which an agent is considered stopped.
        max_speed: Global maximum allowable speed magnitude in m/s.
        max_acceleration: Global maximum allowable acceleration magnitude in m/s^2.
        x0: Flattened joint initial state vector across all agents.
        xg: Flattened joint goal state vector across all agents.
        lim: Spatial boundary limits for visualization and clipping.
        max_distance: Maximum travel distance normalization scale.
    """

    def __init__(self, num_agents: int, position_dim: int):
        """Initializes the multi-agent holonomic environment.

        Args:
            num_agents: Total number of agents (N) operating simultaneously.
            position_dim: Spatial dimensionality (d = 2 for 2D plane, d = 3 for 3D space).
        """
        super().__init__(num_agents)

        # Dimensionality specifications
        self.control_dim_agent = position_dim       # Control input: acceleration [ax, ay, (az)]
        self.obsv_dim_agent = 2 * position_dim      # State: [px, py, (pz), vx, vy, (vz)]
        self.pos_dim_agent = position_dim          # Position components: [px, py, (pz)]

        # Geometric & kinematic defaults
        self.diameter = 5.0                        # Nominal arena circle diameter (m)
        self.agent_radius = 0.15                   # Robot body collision radius (m)
        self.safe_margin = 0.05                    # Conservative safety buffer (m)
        self.stop_distance = self.agent_radius / 2 # Deceleration zone radius near goal
        self.stop_velocity = float("inf")          # Relaxed stopping velocity constraint
        self.max_speed = 1.0                       # Default maximum velocity limit (m/s)
        self.max_acceleration = 1.0                # Default maximum control effort (m/s^2)

        # Generate default scenario: antipodal circular layout (starts opposite goals)
        initial_states, goals = self.generate_positions(
            self.diameter, num_agents
        )

        # Flattened state representations for JAX vectorized matrix operations
        self.x0 = initial_states.flatten()         # Shape: (N * obsv_dim_agent,)
        self.xg = goals.flatten()                  # Shape: (N * obsv_dim_agent,)
        self.lim = self.diameter / 2 + 1           # Arena bounding box limit
        self.max_distance = self.diameter          # Normalization scale for goal distance

    def direct_path_controls(
        self, initial_state: multibase.State, goals: jax.Array, horizon: int
    ) -> jax.Array:
        """Constructs an initial heuristic control trajectory directed straight toward goals.

        Used to seed/warm-start trajectory optimizers (such as D4ORM or MPPI) with a
        direct line-of-sight path before collision avoidance and deconfliction are applied.
        Applies maximum acceleration vector pointing toward each agent's goal position.

        Args:
            initial_state: Current environment state containing joint agent states.
            goals: Flattened target state array for all agents.
            horizon: Number of discrete time steps (H) to generate controls for.

        Returns:
            JAX array of control inputs shaped (horizon, total_control_size), where
            total_control_size = num_agents * control_dim_agent.
        """
        # Reshape flat joint state into per-agent coordinate matrices: (N, state_dim)
        positions = initial_state.pipeline_state.reshape(self.num_agents, -1)
        goal_states = goals.reshape(self.num_agents, -1)

        # Compute line-of-sight displacement vectors from current positions to goals
        directions = (
            goal_states[:, : self.pos_dim_agent]
            - positions[:, : self.pos_dim_agent]
        )

        # Compute Euclidean distance to target for each agent
        distances = jnp.linalg.norm(directions, axis=-1, keepdims=True)

        # Direct constant maximum acceleration along the displacement unit vector
        # (1e-8 epsilon avoids divide-by-zero if agent already starts at the goal)
        accelerations = self.max_acceleration * directions / (distances + 1e-8)

        # Replicate the constant feedforward acceleration across all horizon steps
        return jnp.tile(accelerations.flatten(), (horizon, 1))

    @functools.partial(jax.jit, static_argnums=(0,))
    def agent_dynamics(self, x: jax.Array, u: jax.Array) -> jax.Array:
        """Evaluates the continuous-time state derivative ẋ = f(x, u) for a single agent.

        State vector structure:
            x = [p, v] -> position p ∈ ℝ^d, velocity v ∈ ℝ^d
        Control vector structure:
            u = [a]    -> commanded acceleration a ∈ ℝ^d

        Double-integrator ODE:
            ṗ = v
            v̇ = clip_norm(u, max_acceleration)

        Args:
            x: Single agent state vector of length `obsv_dim_agent`.
            u: Commanded control vector of length `control_dim_agent`.

        Returns:
            State derivative vector ẋ = [v, a_bounded] of length `obsv_dim_agent`.
        """
        # Extract velocity components from state vector (indices pos_dim_agent to end)
        velocity = x[self.pos_dim_agent :]

        # Enforce physical actuation limits on control input acceleration
        bounded_accel = limit_norm(u, self.max_acceleration)

        # Concatenate derivatives: [dp/dt, dv/dt]
        return jnp.concatenate((velocity, bounded_accel))

    @functools.partial(jax.jit, static_argnums=(0,))
    def clip_controls(self, traj: jax.Array, factor: float = 1) -> jax.Array:
        """Clips joint control trajectories to allowable acceleration limits.

        Ensures candidate control sequences generated during sampling or diffusion
        denoising respect the maximum vehicle acceleration limits.

        Args:
            traj: Joint control trajectory of shape (T, num_agents * control_dim_agent).
            factor: Multiplicative scaling factor for acceleration limits (default: 1.0).

        Returns:
            Clipped joint control trajectory of identical shape.
        """
        # Unflatten to isolate each agent's individual control vector: (T, N, d)
        controls = traj.reshape(-1, self.num_agents, self.control_dim_agent)

        # Apply Euclidean norm bounding per agent and reflatten to joint control vector
        bounded_controls = limit_norm(controls, self.max_acceleration * factor)
        return bounded_controls.reshape(-1, self.control_size)

    def clip_velocity(self, x: jax.Array) -> jax.Array:
        """Clips the velocity portion of an agent state to the maximum operational speed.

        Uses JAX immutable `.at[...].set(...)` syntax to update velocity components
        without in-place mutation, preserving compatibility with JIT compilation.

        Args:
            x: Agent state vector of shape (obsv_dim_agent,) -> [p, v].

        Returns:
            Updated agent state vector with ||v|| <= max_speed.
        """
        current_vel = x[self.pos_dim_agent :]
        bounded_vel = limit_norm(current_vel, self.max_speed)
        return x.at[self.pos_dim_agent :].set(bounded_vel)

    def get_current_velocity(self, q: jax.Array) -> jax.Array:
        """Calculates scalar speed magnitudes for all agents from a state matrix.

        Args:
            q: State matrix of shape (N, obsv_dim_agent), where row i is agent i's state.

        Returns:
            1D JAX array of shape (N,) containing the Euclidean speed of each agent in m/s.
        """
        return jnp.linalg.norm(q[:, self.pos_dim_agent :], axis=-1)

    @property
    def control_size(self) -> int:
        """Returns the total number of components in the joint control vector across all agents.

        Formula:
            control_size = N * d_control
        For example: 10 drones in 3D space -> 10 * 3 = 30 control dimensions.
        """
        return self.control_dim_agent * self.num_agents
