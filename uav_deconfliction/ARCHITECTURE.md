# Multi-UAV 3D Airspace Deconfliction & UTM Flight Deck
## Complete Architectural Guide & Developer Manual

This document provides a comprehensive walkthrough of the multi-UAV Unmanned Traffic Management (UTM) platform, covering the mathematical formulations of the 5 strategic algorithms, the multi-layered deconfliction hierarchy, coordinate transformations, and data flow pipelines.

---

## 1. High-Level Architecture Overview

The system implements a **three-tier safety architecture** designed to ensure safe, scalable autonomous drone operations in dense urban airspace:

```mermaid
flowchart TD
    subgraph Layer1["Layer 1: Strategic Deconfliction (Pre-Flight Global 4D Optimization)"]
        D4ORM["D4ORM / D4ORM-D (learning-free diffusion denoising)"]
        SIPP["SIPP (Safe Interval Path Planning)"]
        MPPI["MPPI (Model Predictive Path Integral)"]
        CEM["CEM (Cross-Entropy Method)"]
        Straight["Straight-Line (uncoordinated reference)"]
    end

    subgraph Layer2["Layer 2: Tactical Deconfliction (In-Flight Reactive Avoidance)"]
        Trigger{"Separation < 1.5 * R_safe?"}
        Bypass["Preserve Strategic Velocity (v_pref)"]
        ORCA["3D Altitude-Aware RVO2 / ORCA Optimization"]
    end

    subgraph Layer3["Layer 3: Physical Aerodynamics (6-DOF Simulation)"]
        Physics["Quadcopter Dynamic State (tau=0.35s, tilt<=35°, climb<=3m/s)"]
        Wind["Dryden Wind Gusts + Steady Wind Vector"]
    end

    subgraph Output["Real-Time Streaming & Visual Flight Deck"]
        SSE["30 Hz Server-Sent Events (SSE) Stream"]
        ThreeJS["WebGL Three.js 3D Flight Deck (localhost:8085)"]
        BlueSky["BlueSky ATM Scenario Export (.scn)"]
    end

    Layer1 -->|"4D Waypoints [x, y, z, vx, vy, vz]"| Layer2
    Trigger -->|"No (Normal Flight)"| Bypass
    Trigger -->|"Yes (Imminent Hazard)"| ORCA
    Bypass --> Physics
    ORCA --> Physics
    Wind --> Physics
    Physics --> Output
```

---

## 2. The 5 Strategic Algorithms

All strategic algorithms are unified under the `StrategicTrajectoryOptimizer` in [`strategic_optimizer.py`](file:///home/t/Downloads/courses/CDP1/uav_deconfliction/strategic_optimizer.py).

| Algorithm | Type | Theoretical Basis & Reference | Best Use Case | Typical Compute Time |
| :--- | :--- | :--- | :--- | :--- |
| **D4ORM / D4ORM-D** | Learning-free diffusion denoising (Monte Carlo score ascent) | Zhang et al., IEEE T-RO 2026, arXiv:2609.35651 | Joint coordination of the whole fleet | $\approx 2\text{–}4\,\text{s}$ (JAX, 64 samples, CPU) |
| **SIPP** | Prioritised safe-interval search | Phillips & Likhachev, ICRA 2011 | Fast drone-by-drone deconfliction against committed plans | $\approx 0.2\text{–}2.5\,\text{s}$ |
| **MPPI** | MPPI-style offline sampling optimiser | Williams et al., IEEE T-RO 2018 | Sampling baseline (as in Zhang et al.) | $\approx 2\text{–}4\,\text{s}$ (JAX) |
| **CEM** | Elite-quantile sampling | De Boer et al., Annals of OR 2005 | Sampling baseline (as in Zhang et al.) | $\approx 1.5\text{–}3.5\,\text{s}$ (JAX) |
| **Straight-Line** | Direct interpolation, no coordination | — (reference only) | Shows the unmitigated conflict level | $< 0.01\,\text{s}$ |

All five share one separation rule (thrust-based ellipsoid, `airspace.py`), per-class speed / acceleration / climb limits, and one metrics engine (`airspace.compute_fleet_metrics`). See `DECISION_LOG.md` D1, D7, D12.

### 2.1 D4ORM (learning-free diffusion denoising)
D4ORM uses **no neural network and no gradients**. It optimises a *deformation* $\Delta U$ of the joint control sequence $U$ of all drones by Monte Carlo score ascent (Zhang et al., Alg. 1–2):
1. Sample $M$ noisy deformations at the current noise level and roll each out through the drone dynamics.
2. Score each rollout with the team reward $r(\tau) = \frac{1}{KH}\sum_{t,k} \big(r_{\text{goal}} + r_{\text{safe}}\big)$ (Eq. 12–14): progress towards the goal minus a penalty for every separation conflict.
3. Estimate the score from the reward-weighted average $\bar{U}$ (Eq. 8–9):
   $$\nabla \log p_i(U_i) \approx -\frac{U_i}{1-\bar{\alpha}_i} + \frac{\sqrt{\bar{\alpha}_i}}{1-\bar{\alpha}_i}\,\bar{U}$$
4. Take one denoising step (Eq. 11): $U_{i-1} = \frac{1}{\sqrt{\alpha_i}}\big(U_i + (1-\bar{\alpha}_i)\nabla \log p_i(U_i)\big)$.
5. After a full pass, apply the deformation and restart from the improved plan (iterative deformation).

**D4ORM-D** (Alg. 3) re-plans only drones that failed, grouped by who collides with whom; successful drones stay fixed as moving obstacles.

Separation is a **soft penalty**, so D4ORM gives no formal separation guarantee; plans must be checked by the metrics engine.

### 2.2 SIPP (prioritised Safe Interval Path Planning)
1. Drones are planned one after another; earlier drones are moving obstacles for later ones.
2. Configuration nodes: start, goal, and detour points beside and above/below the midpoint (vertical detours sized to the vertical separation, inside the managed airspace).
3. Safe intervals $[t_{\text{start}}, t_{\text{end}}]$ per node from the committed drones, using the shared swept-ellipsoid check.
4. $A^*$ over $(\text{node}, \text{interval})$ states minimising arrival time $c(s, s') = t_{\text{dep}} + t_{\text{transit}}$. Each edge is a rest-to-rest move that respects speed, acceleration and climb limits.
5. Waiting in mid-air is moved to the ground (later departure) when that stays safe.
6. If no safe plan exists within the horizon the drone stays on its pad and is reported in `failed_agents` (no colliding fallback).

Guarantees hold only relative to this small detour graph and the priority order; SIPP's optimality/completeness (Phillips & Likhachev) applies to the graph, not to free 3D space.

### 2.3 MPPI (offline sampling optimiser)
Samples $K = 64$ noisy control sequences and replaces the plan with their reward-weighted average (softmax of standardised rewards, fixed sampling spread). Unlike Williams et al., there is no importance-sampling term, control smoothing or receding horizon: it is run once over the full horizon, as in the Zhang et al. baselines.

### 2.4 CEM (Cross-Entropy Method)
Iteratively samples $K = 64$ trajectories from a Gaussian distribution, keeps the top 5 % (at least 2, the elite) and refits the mean $\boldsymbol{\mu}$ and per-control spread $\boldsymbol{\sigma}$.

### 2.5 Straight-Line Reference
Uncoordinated direct flight at constant cruise speed ($v_{\text{cruise}} \le v_{\max}$). It is **not** an ASTM F3548-21 method: F3548-21 defines strategic coordination by checking 4D operational-intent overlap with first-come-first-served priority. A first-come-first-served planner on 4D intents is planned to replace this reference (DECISION_LOG D8).

### 2.6 Continuous-Time Swept Volume Conflict Detection
To eliminate discrete-sampling blind spots ("tunneling" of fast drones through small safety bubbles between $\Delta t$ steps), the metrics engine evaluates the analytical minimum distance between linear trajectory segments over $[t, t + \Delta t]$:
$$\tau^* = \text{clip}\left(-\frac{\mathbf{p}_0 \cdot \mathbf{v}}{\|\mathbf{v}\|^2}, 0, 1\right), \quad d_{\min} = \|\mathbf{p}_0 + \tau^* \mathbf{v}\|$$

---

## 3. Sensor Profiles & Airspace Sizing

The required safe separation radius $R_{\text{safe}}$ is governed by navigation sensor uncertainty (Total System Error):

| Profile | Sensor Technology | Positioning Noise ($\sigma$) | Refresh Rate | Safety Bubble ($R_{\text{safe}}$) | Urban Application |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UWB** | Ultra-Wideband RF Hubs | $0.15\,\text{m}$ (Decimeter) | $40\,\text{Hz}$ | **$2.5\,\text{m}$** | GPS-denied vertiports, micro-arenas |
| **RTK-GPS** | Carrier-Phase Differential GNSS | $0.08\,\text{m}$ (Centimeter) | $10\,\text{Hz}$ | **$6.0\,\text{m}$** | High-density urban corridors |
| **STD-GPS** | Standard L1/L5 GNSS | $2.80\,\text{m}$ (Multipath) | $5\,\text{Hz}$ | **$25.0\,\text{m}$** | Wide-area regional operations |

---

## 4. Heterogeneous Fleet Specifications

| Class | Visual Color | Max Speed | Max Acceleration | Physical Radius | Payload | Primary Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SCOUT** | Cyan (`#00e5ff`) | $16.0\,\text{m/s}$ | $6.0\,\text{m/s}^2$ | $0.35\,\text{m}$ | $0.5\,\text{kg}$ | Fast surveillance, priority patrol |
| **COURIER** | Emerald (`#10b981`) | $12.0\,\text{m/s}$ | $4.0\,\text{m/s}^2$ | $0.60\,\text{m}$ | $2.5\,\text{kg}$ | Standard parcel delivery |
| **HEAVY_LIFT** | Orange (`#f97316`) | $8.0\,\text{m/s}$ | $2.5\,\text{m/s}^2$ | $1.10\,\text{m}$ | $8.0\,\text{kg}$ | Heavy cargo transit |

---

## 5. Coordinate Frames & Transformations

The system bridges three distinct reference frames:

```
[Local NED Frame (Physics & Optimizer)]
+X: North (m)
+Y: East (m)
+Z: Down (m) (Altitude = -Z)
       │
       ├─────────────────────────────────┐
       ▼                                 ▼
[Three.js WebGL Frame]             [Geodetic WGS-84 (BlueSky)]
three_x = +East (+Y)               Latitude  = f_proj_inv(East=Y, North=X)
three_y = Altitude (-Z)            Longitude = f_proj_inv(East=Y, North=X)
three_z = South (-X)               Altitude  = abs(Z) (meters)
```

---

## 6. Directory Structure & Key Files

```
uav_deconfliction/
├── strategic_optimizer.py       # Core Layer 1 Optimizer (D4ORM, SIPP, MPPI, CEM, Straight)
├── sim3d_server.py              # Main Flask + SSE Server (Layer 2 ORCA & Layer 3 Physics)
├── quadcopter_dynamics.py       # 6-DOF multirotor dynamics with motor lag & wind
├── traffic_bridge.py            # RVO2 tactical engine, Geodetic projections, MAVLink
├── test_strategic_optimizer.py  # Unit tests & ablation benchmark
├── ARCHITECTURE.md              # This architecture manual
└── web3d/
    └── index.html               # WebGL 3D Flight Deck UI (Three.js)
```

---

## 7. How to Run & Verify

1. **Run Unit Tests & Benchmark Study:**
   ```bash
   PYTHONPATH=uav_deconfliction venv/bin/python uav_deconfliction/test_strategic_optimizer.py
   ```

2. **Launch the 3D Flight Deck Server:**
   ```bash
   PYTHONPATH=uav_deconfliction venv/bin/python uav_deconfliction/sim3d_server.py
   ```
   Open your browser to: **`http://localhost:8085`**
