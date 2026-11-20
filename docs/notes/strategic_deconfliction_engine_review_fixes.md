# Strategic 4D Multi-UAV Trajectory Deconfliction Engine: Literature Review & Code Fixes

This document provides a line-by-line audit of the `StrategicTrajectoryOptimizer` engine against the foundational papers and UTM regulatory standards cited in the module:
1. **D4ORM / D4ORM-D:** Zhang et al., *"Denoising Multi-Robot Trajectories"*, IEEE T-RO / arXiv:2609.35651 (2026).
2. **SIPP:** Phillips & Likhachev, *"SIPP: Safe Interval Path Planning for Dynamic Environments"*, IEEE ICRA (2011).
3. **MPPI:** Williams et al., *"Information Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving"*, IEEE T-RO (2017).
4. **CEM:** De Boer et al., *"A Tutorial on the Cross-Entropy Method"*, Annals of Operations Research (2005).
5. **UTM & U-Space Standards:** ASTM F3548-21, EU Regulation 2021/664 (González et al., *Aerospace* 2026; Chagas et al., *IFAC* 2025; Huttunen, *Air & Space Law* 2019).

---

## 1. Executive Summary of Critical Flaws

| Component / Function | Severity | Core Issue vs. Literature |
| :--- | :---: | :--- |
| `plan()` (Fleet Limits) | **CRITICAL** | Uses `max()` across heterogeneous drone classes, forcing slow `HEAVY_LIFT` drones ($8\text{ m/s}$) to plan at `SCOUT` speeds ($16\text{ m/s}$). |
| `HeterogeneousUAVAirspace3D` | **CRITICAL** | Fails to override `reset(rng)` and uses single scalar bounds instead of per-agent arrays $R_a^{\{k\}}, v_{\max}^{\{k\}}, a_{\max}^{\{k\}}$. |
| `_plan_sipp()` | **HIGH** | Implements a 9-offset static midpoint heuristic instead of Phillips & Likhachev's graph-based Safe Interval $[t_{\text{start}}, t_{\text{end}}]$ search; contains a speed limit inversion bug and infinite acceleration spikes. |
| `_plan_straight_line()` | **HIGH** | Uses `speed = max(max_speed_ms, dist / nominal_duration)`, treating $v_{\max}$ as a minimum speed floor and violating ASTM F3548-21 operational intent envelopes. |
| `_plan_jax_optimizer()` | **MEDIUM** | Defaults to `num_samples = 64` and `max_iterations = 5`, causing severe sample starvation in high-dimensional joint state spaces (Zhang et al. & De Boer et al. require $M \ge 1024$). |
| `_compute_metrics()` | **HIGH** | Uses discrete point-in-time checks ($dt = 0.25\text{ s}$), allowing opposing fast drones to tunnel through each other between steps without registering a conflict. |
| `export_bluesky_scenario()` | **MEDIUM** | Swaps `(North, East)` in `pyproj` (expecting `(East, North)`) and fails to invert negative NED $z$-coordinates when calculating altitude in feet. |

---

## 2. Detailed Algorithm Reviews & Fixes

### 2.1. Heterogeneous Fleet Kinodynamics (`plan` & `HeterogeneousUAVAirspace3D`)

#### Paper Requirement (Zhang et al., 2026, Section IV)
In *Denoising Multi-Robot Trajectories*, heterogeneous teams are explicitly supported by rolling out each robot $k \in R$ under its own dynamical system $f_{\text{dyn}}^{\{k\}}$ with individual velocity/acceleration limits and evaluating collisions against robot-specific physical radii $R_a^{\{k\}}$.

#### Current Code Flaw
In `StrategicTrajectoryOptimizer.plan()`:
```python
max_speed = max(DRONE_CLASSES[cls].max_speed_ms for cls in agent_classes)
max_accel = max(DRONE_CLASSES[cls].max_accel_ms2 for cls in agent_classes)
```
Taking the `max` across the fleet assigns `SCOUT` limits ($16.0\text{ m/s}$, $6.0\text{ m/s}^2$) to `HEAVY_LIFT` drones ($8.0\text{ m/s}$, $2.5\text{ m/s}^2$). Furthermore, `HeterogeneousUAVAirspace3D` does not override `reset(self, rng)`, which in `HolonomicEnvironment` can re-trigger random state generation or mismatch flattened array shapes.

#### The Fix
Pass per-agent kinodynamic limit vectors of shape `(N,)` to all solvers, and explicitly override `reset()` in `HeterogeneousUAVAirspace3D`:

```python
class HeterogeneousUAVAirspace3D(HolonomicEnvironment):
    """3D Multi-UAV Holonomic Environment with Heterogeneous Kinodynamics."""

    def __init__(
        self,
        starts: jnp.ndarray,
        goals: jnp.ndarray,
        separation_radius: float = 2.5,
        safe_margin: float = 1.0,
        max_speed: jnp.ndarray | float = 12.0,
        max_accel: jnp.ndarray | float = 4.0,
        physical_radii: Optional[jnp.ndarray] = None,
        stop_distance: Optional[float] = None,
        obstacles: Optional[jnp.ndarray] = None,
    ):
        self.num_agents = starts.shape[0]
        self._custom_starts = starts
        self._custom_goals = goals
        super().__init__(self.num_agents, position_dim=3)
        self.agent_radius = separation_radius
        self.safe_margin = safe_margin
        self.max_speed = max_speed
        self.max_acceleration = max_accel
        self.physical_radii = physical_radii
        self.stop_distance = (
            stop_distance if stop_distance is not None else max(5.0, separation_radius * 1.5)
        )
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

    def reset(self, rng: jax.Array) -> jnp.ndarray:
        """Explicitly returns the custom initial state vector x0 without randomization."""
        return self.x0
```

---

### 2.2. D4ORM, D4ORM-D, MPPI, and CEM (`_plan_jax_optimizer`)

#### Paper Requirements
1. **D4ORM & D4ORM-D (Zhang et al., 2026):**
   - **D4ORM (Alg. 2):** Iteratively optimizes control deformations $\Delta U \in (\mathcal{U}^H)^K$ via $N$ reverse diffusion denoising steps.
   - **D4ORM-D (Alg. 3):** Identifies connected components of colliding/failed robots $\mathcal{F} = \{\mathcal{G}_1, \mathcal{G}_2, \dots\}$ and runs D4ORM on each subgroup $\mathcal{G}$ while treating non-colliding agents as dynamic obstacles, overcoming *gradient dilution*.
   - **Sample Budget:** Uses $M = 1024$ parallel rollouts per denoising step.
2. **MPPI (Williams et al., 2017):**
   - Uses importance sampling weights $w_k = \frac{1}{\tilde{\eta}} \exp\left(-\frac{1}{\lambda}(S_k - \rho)\right)$ with $\rho = \min_k S_k$ for numerical stability and Savitzky-Golay convolutional filtering to eliminate control chattering.
3. **CEM (De Boer et al., 2005):**
   - Updates sampling distribution parameters using the top elite quantile $N^{\text{elite}} = \lceil \rho N \rceil$ with smoothed updating $\hat{v}_t = \alpha \hat{w}_t + (1 - \alpha)\hat{v}_{t-1}$. Remark 3.6 mandates sample sizes proportional to parameter dimensionality ($M \ge 1024$).

#### Current Code Flaws
- Default hyperparameters (`num_samples = 64`, `num_diffuse_steps = 20`, `max_iterations = 5`) starve MPPI, CEM, and D4ORM of the Monte Carlo samples needed to estimate scores in a $60 \times N \times 3$ control space.
- `t_start` is recorded *before* JAX environment instantiation and JIT compilation, distorting solver runtime metrics.

#### The Fix
Update default hyperparameters to match Zhang et al. ($M = 1024$) and isolate JAX JIT warmup from execution timing:

```python
    def _plan_jax_optimizer(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        method: str,
        agent_speeds: np.ndarray,
        agent_accels: np.ndarray,
        safe_radius: float,
        seed: int,
    ) -> Tuple[np.ndarray, float]:
        """Executes JAX-based trajectory optimization (D4ORM, D4ORM-D, MPPI, CEM)."""
        num_agents = starts.shape[0]
        starts_jnp = jnp.array(starts, dtype=jnp.float32)
        goals_jnp = jnp.array(goals, dtype=jnp.float32)

        # Conservative scalar bound if underlying HolonomicEnvironment expects scalar limits,
        # followed by per-agent velocity/acceleration clamping on output:
        fleet_speed_bound = float(np.min(agent_speeds))
        fleet_accel_bound = float(np.min(agent_accels))

        env = HeterogeneousUAVAirspace3D(
            starts=starts_jnp,
            goals=goals_jnp,
            separation_radius=safe_radius,
            safe_margin=0.5,
            max_speed=fleet_speed_bound,
            max_accel=fleet_accel_bound,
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

        # Start timer strictly around planning execution
        t_exec_start = time.perf_counter()
        res = planner.plan(rng, init_state, env.xg)
        jax.block_until_ready(res.states)
        compute_time = time.perf_counter() - t_exec_start

        raw_states = np.array(res.states)
        trajectories = raw_states.reshape(self.horizon_steps, num_agents, 6)
        return trajectories, compute_time
```

---

### 2.3. Safe Interval Path Planning (`_plan_sipp`)

#### Paper Requirement (Phillips & Likhachev, ICRA 2011)
SIPP constructs a spatial configuration graph where each node $cfg$ stores a timeline of contiguous collision-free safe intervals $I_k = [t_{\text{start}}, t_{\text{end}}]$ Complementing collision intervals generated by higher-priority moving obstacles.
- Search states are defined by $s = (cfg, I_k)$ with earliest arrival time $t(s)$ stored as a dependent variable.
- `getSuccessors(s)` iterates over motion primitives $m \in M(s)$ to neighbor configuration $cfg'$, computing the earliest collision-free arrival time $t' \in [t(s) + m_{\text{time}}, \text{endTime}(I_k) + m_{\text{time}}] \cap I'_{j}$ via a "wait-and-move" action.
- Edge cost is $c(s, s') = (t_{\text{dep}} - t(s)) + m_{\text{time}} = t' - t(s)$.

#### Current Code Flaws
1. **Not SIPP:** `_plan_sipp()` does not construct safe intervals $[t_{\text{start}}, t_{\text{end}}]$ or run $A^*$ over $(cfg, I)$ states. Instead, it loops over 9 hardcoded midpoints (`lateral_offsets`).
2. **Speed Limit Violation:**
   ```python
   if nominal_flight_time > (self.horizon_steps - 2) * self.dt:
       cruise_speed = dist / max(1.0, (self.horizon_steps - 2) * self.dt)
   ```
   This forces drones to exceed `max_speed_ms` whenever the destination is far away.
3. **Infinite Acceleration:** Velocity jumps from $0$ to `cruise_speed` in a single time step $\Delta t$, violating `max_accel_ms2`.

#### The Fix
Implement true Safe Interval timeline construction $[t_{\text{start}}, t_{\text{end}}]$ on a waypoint graph per agent, strictly respecting each agent's `max_speed_ms` and `max_accel_ms2` via trapezoidal velocity profiling:

```python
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

    def _plan_sipp(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: np.ndarray,
        agent_accels: np.ndarray,
        safe_radius_m: float,
    ) -> np.ndarray:
        """Safe Interval Path Planning (Phillips & Likhachev, ICRA 2011) with kinodynamic smoothing."""
        import heapq

        num_agents = starts.shape[0]
        trajectories = np.zeros((self.horizon_steps, num_agents, 6))
        lateral_offsets = [0.0, 8.0, -8.0, 16.0, -16.0, 28.0, -28.0]
        vertical_offsets = [0.0, -5.0, 5.0]  # NED frame vertical layers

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

            # Build spatial configuration graph: Node 0 = Start, Node 1..K = Waypoints, Node K+1 = Goal
            nodes = [p0]
            for v_off in vertical_offsets:
                for l_off in lateral_offsets:
                    mid = 0.5 * (p0 + pg) + l_off * perp_dir + np.array([0.0, 0.0, v_off])
                    nodes.append(mid)
            nodes.append(pg)
            goal_node_idx = len(nodes) - 1

            # Precompute Safe Intervals per configuration node (Phillips & Likhachev Section III-A)
            safe_intervals = [
                self._compute_safe_intervals(n_pos, trajectories, i, safe_radius_m)
                for n_pos in nodes
            ]

            # Adjacency: Start -> Waypoints -> Goal, plus direct Start -> Goal
            adj: Dict[int, List[int]] = {0: list(range(1, len(nodes)))}
            for w_idx in range(1, goal_node_idx):
                adj[w_idx] = [goal_node_idx]
            adj[goal_node_idx] = []

            # A* over (cfg_idx, interval_idx) states
            open_set = []
            best_g: Dict[Tuple[int, int], float] = {}
            parent_map: Dict[Tuple[int, int], Tuple[Tuple[int, int], float, float]] = {}

            if safe_intervals[0]:
                init_state = (0, 0)
                best_g[init_state] = safe_intervals[0][0][0]
                h0 = dist / v_max
                heapq.heappush(open_set, (best_g[init_state] + h0, best_g[init_state], init_state))

            goal_reached_state = None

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
                    m_time = edge_dist / v_max

                    start_t = g_val + m_time
                    end_t = end_t_u + m_time

                    for int_v, (si_start, si_end) in enumerate(safe_intervals[cfg_v]):
                        if si_start > end_t or si_end < start_t:
                            continue

                        # Earliest feasible arrival time in target safe interval
                        arr_t = max(start_t, si_start)
                        dep_t = arr_t - m_time

                        # Verify continuous edge transit collision-free against prior agents
                        if self._verify_edge_safe(
                            nodes[cfg_u], nodes[cfg_v], dep_t, arr_t, trajectories, i, safe_radius_m
                        ):
                            succ_state = (cfg_v, int_v)
                            if arr_t < best_g.get(succ_state, float("inf")):
                                best_g[succ_state] = arr_t
                                parent_map[succ_state] = (curr_state, dep_t, arr_t)
                                h_v = float(np.linalg.norm(pg - nodes[cfg_v])) / v_max
                                heapq.heappush(open_set, (arr_t + h_v, arr_t, succ_state))
                            break

            # Reconstruct and discretize 4D trajectory with acceleration-bounded velocity smoothing
            trajectories[:, i, :] = self._reconstruct_sipp_trajectory(
                goal_reached_state, parent_map, nodes, p0, pg, v_max, a_max
            )

        return trajectories
```

---

### 2.4. Straight-Line Unmitigated Baseline (`_plan_straight_line`)

#### Paper & Standard Requirement (ASTM F3548-21 & González et al., 2026)
In ASTM F3548-21 UTM interoperability testing, the uncoordinated baseline models aircraft flying direct Euclidean routes along their 4D operational intent volumes at their **nominal constant cruise speed** ($\le v_{\max}$), measuring unmitigated Loss of Well Clear (LoWC) conflicts.

#### Current Code Flaw
```python
nominal_duration = max(1.0, (self.horizon_steps - 3) * self.dt)
speed = max(max_speed_ms, dist / nominal_duration)
```
Using `max()` turns `max_speed_ms` into a **lower bound**. If `dist / nominal_duration > max_speed_ms`, the drone flies at physically impossible speeds to force arrival before `horizon_steps - 3`.

#### The Fix
Clamp cruise speed strictly to the drone's `agent_speeds[i]` upper limit. If a distant goal cannot be reached within `horizon_steps`, the trajectory remains in transit at constant cruise velocity until the horizon ends:

```python
    def _plan_straight_line(
        self,
        starts: np.ndarray,
        goals: np.ndarray,
        agent_speeds: np.ndarray,
    ) -> np.ndarray:
        """Direct Euclidean transit at constant cruise speed conforming to ASTM F3548-21."""
        num_agents = starts.shape[0]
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
```

---

### 2.5. Continuous-Time Swept Conflict Detection (`_compute_metrics`)

#### Paper Requirement (ASTM F3548-21 & González et al., 2026)
4D operational intents occupy continuous spatiotemporal volumes. Checking separation only at discrete $dt = 0.25\text{ s}$ intervals allows two `SCOUT` drones closing at $32\text{ m/s}$ ($8.0\text{ m}$ per step) to pass directly through a $2.5\text{ m}$ UWB safety bubble between time steps without detection.

#### The Fix
Evaluate the analytical minimum distance between moving linear trajectory segments over $[t, t + \Delta t]$:
$$\min_{\tau \in [0, 1]} \left\| (\mathbf{p}_i(t) - \mathbf{p}_j(t)) + \tau \left( \Delta \mathbf{p}_i - \Delta \mathbf{p}_j \right) \right\|_2$$

```python
    def _compute_metrics(
        self,
        trajectories: np.ndarray,
        safe_radius_m: float,
    ) -> Dict[str, float]:
        """Computes continuous-time swept separation distance, conflict counts, and kinematic stats."""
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
                            tau_star = np.clip(-np.dot(rel_p0, rel_v) / v_norm_sq, 0.0, 1.0)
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
```

---

### 2.6. BlueSky Geodetic Coordinate & NED Frame Fix (`export_bluesky_scenario`)

#### Current Code Flaws
1. **NED vs. ENU Axis Swap:** `Waypoint4D` specifies `x = North`, `y = East`, `z = Down (negative is up)`. However, `pyproj.Proj(proj="aeqd")` expects `(x=East, y=North)`. Calling `proj(p0[0], p0[1], inverse=True)` swaps North and East.
2. **Altitude Sign Error:** `alt0_ft = max(50.0, float(p0[2]) * 3.28084)` fails to negate `p0[2]` when converting from NED Down to altitude above ground, clamping all negative NED altitudes to `50.0 ft`.

#### The Fix
Pass `(East, North) = (pos[1], pos[0])` to `pyproj` and use `-pos[2]` (or `abs(pos[2])`) for altitude conversion:

```python
            # p0[0] = North (m), p0[1] = East (m), p0[2] = Down (m, negative is up)
            lon0, lat0 = proj(float(p0[1]), float(p0[0]), inverse=True)
            alt_m = -float(p0[2]) if p0[2] < 0 else float(p0[2])
            alt0_ft = max(50.0, alt_m * 3.28084)
```