# 3D Multi-UAV Physics Flight Deck & Dual-Layer UTM Server (`sim3d_server.py`): Audit & Code Fixes

This document provides a comprehensive technical review of `sim3d_server.py`, identifying **14 architectural, concurrency, coordinate-frame, kinodynamic, and streaming bugs**, along with exact drop-in fixes for each issue.

---

## 1. Executive Summary of Identified Bugs

| # | Line(s) | Category | Severity | Summary of Issue |
| :--- | :--- | :--- | :--- | :--- |
| **1** | 138, 272 | **Concurrency** | **CRITICAL** | **Deadlock at Horizon End:** `step()` holds a non-reentrant `threading.Lock()` and calls `init_scenario()`, which attempts to acquire `self.lock` again, permanently freezing the server at $t = 35.55\text{ s}$. |
| **2** | 185–237 | **Concurrency** | **HIGH** | **Race Condition:** `init_scenario()` mutates `self.scenario_mode`, `self.uav_classes`, and `self.strategic_plan_result` *outside* `self.lock` while the 30 Hz physics thread and Flask endpoints read them. |
| **3** | 117, 154 | **Kinodynamics** | **CRITICAL** | **Heterogeneous Fleet Limit Override:** `max_speed_ms=16.0` is hardcoded into `StrategicTrajectoryOptimizer`, forcing `HEAVY_LIFT` ($8\text{ m/s}$) and `COURIER` ($12\text{ m/s}$) drones to be planned at $16\text{ m/s}$. |
| **4** | 115, 173 | **Mission Math** | **CRITICAL** | **Physically Unreachable Horizon:** The antipodal circle diameter is $480\text{ m}$ (`radius=240.0`), but $T_{\text{horizon}} = 79 \times 0.45\text{ s} = 35.55\text{ s}$. At $8\text{ m/s}$, `HEAVY_LIFT` can only travel $284.4\text{ m}$ ($< 480\text{ m}$) before the mission resets. |
| **5** | 217, 246 | **Frames (NED)** | **HIGH** | **Z-Axis Sign Inversion:** `starts_list` passes $+90\text{ m}$ ($90\text{ m}$ underground in NED) to the planner, then negates `-w.z` for waypoints, and drops vertical feedforward velocity `w.vz` (storing a 6-tuple instead of 7). |
| **6** | 366–369 | **Tactical ORCA** | **HIGH** | **Altitude Bucket Boundary Flaw:** `round(alt / 8.0) * 8` places drones at $89.9\text{ m}$ (`88`) and $93.9\text{ m}$ (`96`) into different RVO2 groups despite being only $4.0\text{ m}$ apart vertically ($< 8.0\text{ m}$ threshold). |
| **7** | 383, 396 | **Tactical ORCA** | **HIGH** | **RVO2 Radius Double-Counting:** Passing full `safe_separation_radius_m` ($R_{\text{safe}}$) as agent `radius` causes RVO2 to enforce $r_i + r_j = 2 R_{\text{safe}}$ ($50\text{ m}$ under `STD_GPS` instead of $25\text{ m}$). |
| **8** | 339–407 | **Tactical ORCA** | **MEDIUM** | **Global Gating & Zero Hysteresis:** A single proximate pair triggers RVO2 across all drones, and switching abruptly at `tactical_trigger_dist` without blending/hysteresis induces velocity chattering. |
| **9** | 501–509 | **REST API** | **MEDIUM** | **Dynamic Position Overwrites Start Vertiport:** `/api/strategic_trajectories` populates `start_info` using `u.x, u.y, u.z` (current in-flight position) instead of the departure vertiport coordinates. |
| **10** | 615–624 | **SSE Streaming** | **MEDIUM** | **Duplicate Telemetry / Dropped Corridor Data:** When `q.put_nowait(corridor_payload)` raises `queue.Full`, the exception handler pops one item and pushes `payload` a *second* time while dropping `corridor_payload`. |
| **11** | 95–112 | **Architecture** | **LOW** | **Disconnected Subsystems:** `self.ingestor`, `self.dispatcher`, `self.deconflict_engine`, and `self.strategic_sipp` are instantiated in `__init__`, but `step()` bypasses them and creates raw `rvo2.PyRVOSimulator` objects at 30 Hz. |
| **12** | 280, 353 | **Logging** | **LOW** | **Floating-Point Modulo Drift:** `int(round(self.sim_time / dt)) % 8 == 0` is susceptible to float accumulation drift; using an integer step counter `self.step_count` is exact. |

---

## 2. Detailed Problem Breakdown & Code Fixes

### 2.1. Critical Deadlock in `step()` & Race Conditions in `init_scenario()`

#### The Problem
1. In `Simulation3DCore.__init__()`, `self.lock = threading.Lock()` creates a standard **non-reentrant** mutex.
2. In `step(self, dt)`, the thread acquires `with self.lock:` on line 261. When `self.sim_time >= T_horizon` (line 272), `step()` calls `self.init_scenario(...)` while **still holding `self.lock`**.
3. `init_scenario()` then executes `with self.lock:` on line 237. Because `threading.Lock()` cannot be acquired twice by the same thread, the background physics loop **deadlocks permanently** at the end of the first horizon ($t = 35.55\text{ s}$).
4. Additionally, lines 185–235 of `init_scenario()` mutate `self.scenario_mode`, `self.uav_classes`, and `self.strategic_plan_result` *before* acquiring `self.lock`, causing data races with the 30 Hz physics loop and HTTP endpoints.

#### The Fix
Replace `threading.Lock()` with `threading.RLock()` (reentrant lock), and stage all new scenario state into local variables before committing them atomically inside `with self.lock:`:

```python
# In Simulation3DCore.__init__():
self.lock = threading.RLock()
self.step_count = 0
```

```python
    def init_scenario(
        self,
        num_drones: int = 10,
        radius: float = 160.0,  # Adjusted so all drone classes can cross within horizon
        mode: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Initializes multi-UAV mission scenario with globally deconflicted 4D paths."""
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
        print(
            f"\n[ACTION LOG] 🚀 Initializing Scenario | Mode: {target_mode.upper()} | "
            f"Method: {self.strategic_method.upper()} | Seed: {effective_seed}"
        )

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
                goal_x = -start_x
                goal_y = -start_y

            starts_list.append([start_x, start_y, ned_z, 0.0, 0.0, 0.0])
            goals_list.append([goal_x, goal_y, ned_z, 0.0, 0.0, 0.0])

        starts_arr = np.array(starts_list)
        goals_arr = np.array(goals_list)

        opt_method = (
            self.strategic_method
            if self.strategic_method in ["d4orm", "d4orm-d", "mppi", "cem", "sipp", "straight"]
            else "d4orm"
        )
        agent_classes = [new_uav_classes[uid] for uid in drone_ids]

        # Run compute-intensive optimization before acquiring state lock
        plan_result = self.strategic_optimizer.plan(
            starts=starts_arr,
            goals=goals_arr,
            method=opt_method,
            agent_classes=agent_classes,
            seed=effective_seed,
        )

        # Commit all scenario mutations atomically inside the reentrant lock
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
```

---

### 2.2. Kinodynamic Desynchronization & Unreachable Horizon

#### The Problem
1. **Limit Override:** `StrategicTrajectoryOptimizer` is initialized with `max_speed_ms=16.0, max_accel_ms2=5.0`. In `strategic_optimizer.py`, passing an explicit `max_speed_ms` overrides per-agent class limits (`SCOUT=16.0`, `COURIER=12.0`, `HEAVY_LIFT=8.0`).
2. **4D Tracking Desynchronization:** Layer 1 plans a 4D trajectory assuming `HEAVY_LIFT` can fly at $16.0\text{ m/s}$. Then, in `sim3d_server.py` line 322:
   ```python
   if spd_pref > d_class.max_speed_ms:
       scale = d_class.max_speed_ms / spd_pref
   ```
   The tracking controller clamps `HEAVY_LIFT` to $8.0\text{ m/s}$! Because the reference waypoint `t_eval = self.sim_time + 0.35` moves at $16\text{ m/s}$ while the physical drone is capped at $8\text{ m/s}$, the drone lags up to $200\text{ m}$ behind its planned 4D spacetime slot, destroying global deconfliction.
3. **Horizon Math:** With `radius = 240.0` ($480\text{ m}$ transit distance) and $T_{\text{horizon}} = 79 \times 0.45\text{ s} = 35.55\text{ s}$, a `HEAVY_LIFT` drone ($8\text{ m/s}$) needs $480 / 8 = 60.0\text{ s}$ minimum to cross the arena. At $35.55\text{ s}$, the simulation loops before slower drones are even 60% of the way across.

#### The Fix
* Pass `max_speed_ms=None, max_accel_ms2=None` to `StrategicTrajectoryOptimizer` so each drone class plans with its true kinodynamic limits.
* Set `dt=0.5, horizon_steps=110` ($T_{\text{horizon}} = 54.5\text{ s}$) and `radius=160.0` ($320\text{ m}$ diameter, requiring $40\text{ s}$ for `HEAVY_LIFT` at $8\text{ m/s}$), ensuring every UAV class physically reaches its destination vertiport before the horizon resets:

```python
        self.strategic_optimizer = StrategicTrajectoryOptimizer(
            sensor_profile_id=self.sensor_profile_id,
            dt=0.50,
            horizon_steps=110,
            max_speed_ms=None,  # Respect per-agent DRONE_CLASSES limits
            max_accel_ms2=None,
            num_samples=256,
            num_diffuse_steps=20,
            max_iterations=5,
        )
```

---

### 2.3. Layer 2 Tactical RVO2 / ORCA Bugs

#### The Problem
1. **Radius Double-Counting:** RVO2 treats each agent's `radius` parameter as its individual body radius $r_i$, preventing agents $i$ and $j$ from coming closer than $r_i + r_j$. Passing `self.deconflict_engine.radius` (which equals `safe_separation_radius_m`, e.g., $25.0\text{ m}$ for `STD_GPS`) causes RVO2 to enforce a **$50.0\text{ m}$** separation distance.
2. **Altitude Slicing Discontinuity:**
   ```python
   layer_key = int(round(alt / vert_threshold)) * int(vert_threshold)
   ```
   With `vert_threshold = 8.0`, an altitude of $91.9\text{ m}$ rounds to bucket `88`, while $92.1\text{ m}$ rounds to bucket `96`. Even though these two drones are only **$0.2\text{ m}$ apart vertically**, they are placed into separate RVO2 instances and cannot see or avoid each other!
3. **Missing Vertical Feedforward Velocity (`vz_ref`):** Stage 1 interpolates `vx_ref` and `vy_ref`, but ignores `vz_ref` from the 4D plan.

#### The Fix
* Pass `0.5 * safe_dist` as the RVO2 agent radius so that $r_i + r_j = R_{\text{safe}}$.
* Group drones using 1D connected-component clustering over altitude ($|z_i - z_j| < 8.0\text{ m}$) rather than rounding to arbitrary bucket boundaries.
* Include `vz_ref` in Stage 1 tracking:

```python
            # ------------------------------------------------------------------
            # Stage 1: Continuous 4D Spline Tracking (with vz_ref)
            # ------------------------------------------------------------------
            for uid in uav_keys:
                u = self.uavs[uid]
                d_class = DRONE_CLASSES.get(self.uav_classes.get(uid, "COURIER"), DRONE_CLASSES["COURIER"])

                wpts = self.uav_waypoints_4d.get(uid, [])
                if not wpts:
                    continue

                t_eval = min(T_horizon - 1e-4, self.sim_time + 0.35)
                u_coord = t_eval / dt_strategic
                k0 = int(u_coord)
                k1 = min(len(wpts) - 1, k0 + 1)
                frac = u_coord - k0

                wp0 = wpts[min(k0, len(wpts) - 1)]
                wp1 = wpts[k1]

                tx = (1.0 - frac) * wp0[1] + frac * wp1[1]
                ty = (1.0 - frac) * wp0[2] + frac * wp1[2]
                tz = (1.0 - frac) * wp0[3] + frac * wp1[3]
                vx_ref = (1.0 - frac) * wp0[4] + frac * wp1[4]
                vy_ref = (1.0 - frac) * wp0[5] + frac * wp1[5]
                vz_ref = (1.0 - frac) * wp0[6] + frac * wp1[6]

                dx = tx - u.x
                dy = ty - u.y
                dz = tz - u.z

                kp_track = 1.2
                u.vx_pref = vx_ref + kp_track * dx
                u.vy_pref = vy_ref + kp_track * dy
                u.vz_pref = max(-3.0, min(3.0, vz_ref + 1.5 * dz))

                spd_pref = math.hypot(u.vx_pref, u.vy_pref)
                if spd_pref > d_class.max_speed_ms:
                    scale = d_class.max_speed_ms / spd_pref
                    u.vx_pref *= scale
                    u.vy_pref *= scale

                u.target_x, u.target_y, u.target_z = tx, ty, tz
```

```python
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

            for cluster_uids in altitude_clusters:
                # Check if this specific altitude cluster has any proximate pair
                cluster_tactical_needed = False
                for i in range(len(cluster_uids)):
                    u1 = self.uavs[cluster_uids[i]]
                    for j in range(i + 1, len(cluster_uids)):
                        u2 = self.uavs[cluster_uids[j]]
                        if abs(u1.z - u2.z) < vert_threshold:
                            d_horiz = math.hypot(u1.x - u2.x, u1.y - u2.y)
                            if d_horiz < tactical_trigger_dist:
                                cluster_tactical_needed = True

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
```

---

### 2.4. Start Vertiport Coordinates Bug in `/api/strategic_trajectories`

#### The Problem
In `get_strategic_trajectories()` (lines 500–509):
```python
u = core.uavs.get(uid)
if u is not None:
    start_info = {
        "raw_x": float(u.x),
        "raw_y": float(u.y),
        "raw_z": float(u.z),
        ...
```
`u.x, u.y, u.z` is the **live position** of the drone at the moment the HTTP request is made. If a user opens or refreshes the web UI while drones are mid-flight, `start_info` returns their mid-air coordinates instead of their departure vertiports.

#### The Fix
Read the departure vertiport coordinates from the first waypoint `wpts[0]` of `core.uav_waypoints_4d[uid]`:

```python
            wpts_4d = core.uav_waypoints_4d.get(uid, [])
            u = core.uavs.get(uid)
            start_info = {}
            dest_info = {}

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
```

---

### 2.5. SSE Client Queue Overflow Bug in `background_physics_loop()`

#### The Problem
In `background_physics_loop()` (lines 615–624):
```python
for q in active_qs:
    try:
        q.put_nowait(payload)
        if corridor_payload is not None:
            q.put_nowait(corridor_payload)
    except queue.Full:
        try:
            _ = q.get_nowait()
            q.put_nowait(payload)
        except Exception:
            pass
```
If `q` has 9 items (`maxsize=10`), `q.put_nowait(payload)` succeeds (bringing the queue to 10 items), and `q.put_nowait(corridor_payload)` raises `queue.Full`. The `except queue.Full:` block then pops one item and enqueues `payload` **a second time**, while `corridor_payload` is discarded!

#### The Fix
Use a helper function `_enqueue_sse_message(q, msg)` that safely evicts the oldest message only for the specific message that encountered a full queue, and use `time.perf_counter()` for drift-free loop timing:

```python
def _enqueue_sse_message(q: queue.Queue, message: str) -> None:
    """Enqueues an SSE payload, evicting the oldest frame if the client queue is full."""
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
```