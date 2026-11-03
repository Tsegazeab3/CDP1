# Multi-UAV 3D Airspace Deconfliction & UTM Flight Deck
## Complete Architectural Guide & Developer Manual

This document provides a comprehensive walkthrough of the multi-UAV Unmanned Traffic Management (UTM) platform, covering the mathematical formulations of the 5 strategic algorithms, the multi-layered deconfliction hierarchy, coordinate transformations, and data flow pipelines.

---

## 1. High-Level Architecture Overview

The system implements a **three-tier safety architecture** designed to ensure safe, scalable autonomous drone operations in dense urban airspace:

```mermaid
flowchart TD
    subgraph Layer1["Layer 1: Strategic Deconfliction (Pre-Flight Global 4D Optimization)"]
        D4ORM["D4ORM / D4ORM-D (Reverse Diffusion Denoising)"]
        SIPP["SIPP (Safe Interval Path Planning)"]
        MPPI["MPPI (Model Predictive Path Integral)"]
        CEM["CEM (Cross-Entropy Method)"]
        Straight["Straight-Line (ASTM F3548-21 Baseline)"]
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
| **D4ORM / D4ORM-D** | Score-Based Diffusion | Ho et al. 2020, Song et al. 2020, arXiv:2609.35651 | Global swarm coordination in highly congested airspace | $2.0 - 3.5\,\text{s}$ (JAX vectorized) |
| **SIPP** | Safe Interval Planning | Phillips & Likhachev, ICRA 2011 | Fast sequential deconfliction with provable safety guarantees | $\approx 0.01 - 0.03\,\text{s}$ |
| **MPPI** | Path Integral Sampling | Williams et al., IEEE T-RO 2017 | Non-convex dynamic obstacle avoidance | $2.0 - 2.5\,\text{s}$ (JAX vectorized) |
| **CEM** | Elite Quantile Sampling | De Boer et al., Annals of OR 2005 | Stochastic trajectory optimization | $2.0 - 3.0\,\text{s}$ (JAX vectorized) |
| **Straight-Line** | Direct Interpolation | ASTM F3548-21 UTM Baseline Standard | Unmitigated collision risk benchmark | $< 0.001\,\text{s}$ |

### 2.1 D4ORM (Model-Based Diffusion Denoising)
Formulates trajectory generation as reverse stochastic differential equation (SDE) sampling:
$$\mathbf{x}_{k-1} = \frac{1}{\sqrt{\alpha_k}} \left( \mathbf{x}_k - \frac{1 - \alpha_k}{\sqrt{1 - \bar{\alpha}_k}} \boldsymbol{\epsilon}_\theta(\mathbf{x}_k, k) \right) + \sigma_k \mathbf{z}$$
Conditioned on guidance gradients for goal attraction, inter-UAV separation ($d_{ij} \ge R_{\text{safe}}$), and acceleration limits.

### 2.2 SIPP (Safe Interval Path Planning)
1. Deconstructs transit into candidate geometries with lateral and vertical spatial detour waypoints.
2. Computes contiguous collision-free safe intervals $[t_{\text{start}}, t_{\text{end}}]$ per spatial node using dynamic obstacle projections from higher-priority committed trajectories.
3. Executes $A^*$ search over $(cfg, interval)$ states with dynamic edge verification, minimizing total mission arrival time:
   $$c(s, s') = t_{\text{arrival}} = t_{\text{dep}} + t_{\text{transit}}$$
4. Smooths trajectory waypoints respecting individual drone maximum speeds ($v \le v_{\max}$) and acceleration limits.

### 2.3 MPPI (Model Predictive Path Integral)
Rolls out $K = 64$ trajectory samples and weights them by exponential path cost:
$$w_k = \frac{\exp\left(-\frac{1}{\lambda} (S_k - \rho)\right)}{\sum_{j=1}^K \exp\left(-\frac{1}{\lambda} (S_j - \rho)\right)}$$

### 2.4 CEM (Cross-Entropy Method)
Iteratively samples $K = 64$ trajectories from a Gaussian distribution, sorts by cost, selects the top elite fraction ($K_{\text{elite}} = \lceil K \cdot \alpha \rceil$), and updates mean $\boldsymbol{\mu}$ and variance $\boldsymbol{\Sigma}$.

### 2.5 Straight-Line Baseline
Uncoordinated direct flight at constant cruise speed bounded strictly by the drone's physical limit ($v_{\text{cruise}} \le v_{\max}$). Serves to verify collision detection systems in ASTM F3548-21 UTM verification suites.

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
