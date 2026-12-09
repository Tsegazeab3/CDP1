# CDP1 Decision Log — Strategic Deconfliction Framework

Running record of design decisions for the U-space strategic deconfliction framework,
with the evidence that convinced us. Citation keys like **[Zhang26]** refer to the
reference list at the bottom of this file.

**Status:** `ACCEPTED` = agreed, `ACCEPTED – pending implementation` = agreed but not coded yet,
`ACCEPTED by team – pending supervisor approval` = agreed in the team, still to confirm with the supervisor,
`OPEN` = still to decide.

---

## Project identity

**D-SkyMind — The project is SkyMind, an AI-powered autonomous drone traffic management and coordination platform for urban air mobility.** `ACCEPTED` (Week 9)
- Six layers: traffic management, AI decision, swarm coordination, communication, digital twin simulation, physical demonstration. Strategic deconfliction is part of the traffic management and AI decision layers, not the whole project.
- CDP II core: traffic management (incl. request→receipt pipeline), communication, onboard tactical coordination (ORCA), digital twin, indoor demonstration with 2–3 LiteWing drones. Stretch goals: congestion/weather prediction (AI decision layer), task allocation and formation (swarm layer) — chosen to avoid over-committing.
- Report: `docs/report/SkyMind_CDP1_Report_Draft_v4.docx` uses this framing; new swarm references verified: Gerkey & Matarić 2004 (IJRR 23(9):939–954), Choi, Brunet & How 2009 (T-RO 25(4):912–926), Oh, Park & Ahn 2015 (Automatica 53:424–440).
- **Scope per D24 (Week 11):** CDP I = complete software system in simulation: strategic layer (done), tactical-method ablation (method selection under way), communication study in simulation (planned). All own hardware, including the indoor LiteWing demonstration above, is the CDP II plan.

**D24 — Scope: CDP I is the complete software system in simulation (strategic, tactical and communication layers); all own hardware is the CDP II plan.** `ACCEPTED` (Week 11, by the team; scope detailed and approved by the supervisor in Week 12)
- **Status (Week 12):** strategic layer and planner ablation done; tactical-method ablation in progress (method selection under way, no method chosen, no results); communication study in simulation planned, starts after the tactical study. CDP I = the complete software system, all in simulation, up to and including the communication study. All own hardware is CDP II.
- Product aim (unchanged): software plus an add-on module attached to a customer's drone, so the system can fly the drone for its owner — plan a conflict-free route before take-off (strategic) and keep it separated from other drones in flight (tactical).
- Reason the hardware belongs in CDP II: every board reviewed so far still needs building, debugging and firmware work before a single flight: BMI088 driver port (D21), DW1000 driver and TDoA tag code (D22), anchor firmware rebuilt without the pressure-sensor self-test and DWM1000 stock at 0 on LCSC (D23), plus indoor positioning and failsafes. The software results, by contrast, are measurable now (D20).
- CDP I work packages (WP numbers as in the logbooks), all in simulation:
  1. **WP1 Strategic layer — done:** planners, shared separation and metrics, planner ablation study (D1–D20).
  2. **WP2 Tactical-method ablation study — in progress (method selection under way):** compare in-flight avoidance methods on identical scenarios and seeds. Candidates only, none chosen yet: VO [Fiorini98], RVO and ORCA [vdBerg08], [vdBerg11], ORCA with delay compensation and radius inflation, decentralised MPC. Same procedure as the strategic study: literature → decision-log entries with evidence → shared scenarios, seeds and metrics → Kaggle ablation. Candidate metrics: loss-of-separation events, minimum separation, time-to-clear, path extension, computation time. Reuses the ORCA layer, the shared ellipsoid (D1) and the Kaggle workflow (D20).
  3. **WP3 Communication-protocol study in simulation — planned, after the tactical study:** model candidate drone-to-drone links (e.g. ESP-NOW, Wi-Fi UDP, BLE, Crazyradio) by latency, jitter, packet loss and update rate, taken from published figures (how they change with drone count, broadcast rate and packet size where sources give it); inject each link's delay and loss into the tactical scenarios and compare the tactical metrics. Starting point: the telemetry design in the report (≤ 32-byte packet; 1 Hz / 50 Hz modes; targets < 10 ms, ≥ 95 % delivery at 20–50 Hz, R11). Physical radio measurements on boards are CDP II.
  4. **WP4 Simulation platform** (Tier 2 = own flight-deck physics model rather than ROS2/Gazebo/PyBullet); **WP5 CDP II hardware plan** (documents only); **WP6 documentation**.
- CDP I milestones: M1 Week 10 strategic layer and planner comparison (done); M2 Week 12 tactical methods chosen, scenarios/seeds/metrics fixed; M3 Week 13 tactical comparison run; M4 Week 14 (end of CDP I) communication study done, report submitted (weeks after 12 to be confirmed).
- CDP II hardware plan (Firaol; H3 with Elias): H1 fleet build (now on LiteWing v2.7, D21), H2 flight stabilisation, H3 ESP-NOW on physical nodes (checks the WP3 model), H4 absolute positioning with UWB (D22–D23), H5 indoor demonstration with 2–3 drones first. The BOQ (677.90 AED) was prepared in CDP I so ordering can start early; nothing is purchased in CDP I; it will be revised for BMI088, UWB tag/anchors and fewer drones.
- Still open: request→receipt pipeline (Step 4) — in or out of the revised core (see Open questions).
- To do:
  - [x] Agree the scope refinements with the supervisor (approved Week 12).
  - [ ] Decide the tactical method list and record each choice with evidence (new decision entries); fix tactical scenarios, seeds and metrics.
  - [ ] Build and run the tactical ablation on Kaggle; analyse.
  - [ ] Communication study: collect published link figures, build link models, inject into the tactical scenarios, run on Kaggle.

## Guiding principle

**D0 — The project is a generic U-space framework, not a Crazyflie-specific system.** `ACCEPTED` (Week 9)
- Decisions (separation sizes, layers, altitudes) must be parameterised by drone class and sensor,
  not hard-coded to one airframe. Crazyflie-scale numbers (e.g. [Preiss17]) are used only to validate
  the LiteWing hardware demo.
- Evidence: U-space is a regulatory service framework for all UAS operations [Huttunen19];
  ASTM F3548-21 defines strategic coordination generically through 4D operational intents [ASTM-F3548].

---

## Separation

**D1 — Use an ellipsoidal separation volume, sized from each drone's thrust, for every algorithm.** `ACCEPTED – pending implementation` (Week 9)
- Replace the current spherical safety bubble (`d4orm/envs/multibase.py:288`) with an axis-aligned
  ellipsoid: horizontal radius < vertical radius.
- Asymmetric: the zone **below** a drone is larger than above it, because rotor downwash travels down.
- For a pair, the **upper** drone's downwash sets the required vertical gap.
- Total size = sensor position error (Total System Error) + physical radius + downwash term.
- Downwash term scales with thrust and rotor disk area (momentum theory: induced velocity ≈ √(T / 2ρA), T ≈ m·g in hover).
- **One shared function** is used by every planner *and* by the metrics engine, so comparisons stay fair.
- Evidence:
  - Ellipsoid separation for multirotors (r_xy = 0.12 m, r_z = 0.3 m for Crazyflie, from experiments) [Preiss17], reused in [Hoenig18].
  - Fixed ellipsoids are "predefined arbitrary separation ... without factoring in flight physics"; a reduced-order
    downwash model needs only mass, propeller size and drone size, and the wake behaves like a turbulent jet
    beyond ~2.5 drone diameters [Kiran25].
  - Momentum-theory-based Gaussian downwash velocity model for proximity flight of multirotors [Jain19].
  - GNSS vertical error is typically worse than horizontal — another reason the ellipsoid should be taller (general knowledge; to cite a GNSS source in the report).

---

## Airspace structure

**D2 — Layers are altitude *bands*, not single flight levels.** `ACCEPTED – pending implementation` (Week 9)
- Drones may cruise anywhere inside a band (no "90 m or 105 m only").
- Band thickness is derived from the vertical separation in D1.
- Optional: each band carries a heading range (Metropolis-style).
- Layers are **soft rules** (a cost for violating them), not hard walls, so a planner can break the rule when it is the only way to resolve a conflict.
- Evidence:
  - A layered concept (vertical segmentation by heading) gave the highest capacity and safety of the four
    Metropolis concepts (Full Mix, Layers, Zones, Tubes), by reducing relative velocities at the same altitude [Sunil15].
  - Study of how layered design parameters affect capacity and safety [Sunil-Layers].

**D3 — Changing layer triggers a notification and requires a reserved transition slot.** `ACCEPTED – pending implementation` (Week 9)
- Entry/exit events are logged, streamed in telemetry and shown in the web UI.
- Transitions are reserved (the corridor SIPP's "vertical transition columns" already do this).
- Evidence:
  - Climbing/descending aircraft lose the separation benefit of layers; interactions between transitioning
    and cruising traffic cause a large increase in conflicts and intrusions [TUD-RL-Layer], [Sunil15].
  - Follow-up work reserves transition layers and uses RL for layer-change decisions [TUD-RL-Layer], [TUD-RL-Struct].

**D4 — Altitude is free between a minimum floor and the legal ceiling.** `ACCEPTED` (Week 9)
- Ceiling: 400 ft (~120 m) AGL in the UAE, consistent with EU/US rules.
  ⚠️ Taken from secondary sources (news, law-firm summary); **verify against the GCAA primary text / UAE Drone app before citing in the report** [GCAA-News], [Mondaq-GCAA].
- Floor: `OPEN` — needed for buildings/obstacles; value to be decided.

**D5 — Free routing is the primary concept; corridors are optional.** `ACCEPTED` (Week 9)
- Drones may move sideways and vertically through free space without following roads.
- The corridor-graph SIPP is kept as a **second, "structured airspace" concept** for comparison
  (free-route vs. corridor-structured, mirroring Metropolis Full Mix vs. Tubes).
- Evidence:
  - U-space / ASTM F3548-21 uses free routing with 4D operational-intent volumes; corridors are not mandated [ASTM-F3548].
  - Metropolis: more structure than layers did not improve results; follow-up materials say a "lanes" concept
    "will not provide the greatest safety, efficiency, and capacity benefits" [Sunil15], [CORDIS-M2].
  - Counter-evidence (kept for the discussion section): corridors are safer and computationally cheaper in
    dense or constrained airspace [CityU-Routes], [Drones24], [USN-Corridor]; benefits depend on density and geography.
    Our open 320 m scenario with no buildings favours free routing.

---

## Algorithms

**D6 — SIPP does not need a road network; switch to any-angle 3D SIPP.** `ACCEPTED – pending implementation` (Week 9)
- SIPP only needs a graph of configurations + safe time intervals; roads are one possible graph, not a requirement.
- Plan: any-angle 3D SIPP (AA-SIPP style, prioritised for multiple drones), possibly on an octree.
- Evidence:
  - Original SIPP: states = (configuration, safe interval) on any graph/grid [Phillips11].
  - AA-SIPP(m): any-angle moves, continuous time, prioritised multi-agent, up to 250 agents, >97 % success,
    up to 20 % cheaper solutions than baselines [Yakovlev17]. Time-optimal extension [Yakovlev21].
  - Sampling-based SIPP variants (SI-RRT; SIPP + PRM; SIPP + RRT*) show SIPP also works in continuous space [Kerimov25].
  - Octree discretisation of U-space airspace [Gonzalez26].

**D7 — Every algorithm gets the same 4D freedom and the same drone limits.** `ACCEPTED – pending implementation` (Week 9)
- Remove the flight-level lock in the JAX planners (`strategic_optimizer.py:347`); replace it with the soft layer cost (D2).
- Always offer vertical motion in SIPP (`strategic_optimizer.py:737`).
- Use each drone class's own speed/acceleration in the JAX planners (currently the fleet maximum is used, `strategic_optimizer.py:465`).
- Evidence: D4ORM, MPPI and CEM are evaluated on a 3D holonomic double-integrator and flown on 10 real
  multirotors [Zhang26]; all three methods are dimension-agnostic.

**D8 — Final algorithm set.** `ACCEPTED` (Week 9)

| Role | Algorithm | Evidence |
|---|---|---|
| Main method | D4ORM-D | [Zhang26] |
| Ablation of main method | D4ORM | [Zhang26] |
| Sampling-based baselines | MPPI, CEM | [Williams18], [DeBoer05]; same baselines as [Zhang26] |
| Classical search-based | Any-angle 3D SIPP | [Phillips11], [Yakovlev17] |
| Structured-airspace concept | Corridor SIPP | [Phillips11], [Sacharny-Lanes] |
| Industry baseline | First-come-first-served on 4D operational intents (replaces "straight-line") | [ASTM-F3548] |
| Optional (if time allows) | ECBS + trajectory smoothing | [Hoenig18], [Moldagalieva24] |

**D9 — D4ORM vs. SIPP is our own comparison.** `ACCEPTED` (Week 9)
- [Zhang26] compares D4ORM with MPPI, CEM, MMD (learned diffusion) and IPOPT — **not** with SIPP.
- Present the SIPP comparison as a project contribution, under identical scenarios, separation (D1),
  horizon, per-class limits (D7) and metrics.
- Report that SIPP is single-agent in [Phillips11] and used here with prioritised planning.

**D11 — Add a priority-weighted FCFS planner and test it against D4ORM-D and MPPI in simulation.** `ACCEPTED – to be tested in simulation` (Week 9)
- Hypothesis: much cheaper to compute than D4ORM-D / MPPI, fairer than plain FCFS, possibly somewhat less efficient in routes and delays.
- Design:
  - Emergencies first, with pre-emption and notifications to affected drones.
  - Other requests collected over a short batch window, then ordered by
    score = w₁·battery risk + w₂·low manoeuvrability (mass/size) + w₃·mission type + w₄·waiting time (aging prevents starvation).
  - Weights configurable, not hard-coded.
  - Every plan checked against the drone's energy reserve.
  - Resolution uses full 4D freedom (delay, reroute, layer change), not only ground delay.
- Metrics: max delay, delay spread (Jain's fairness index), total delay, extra distance, separation violations, compute time.
- Risks to watch: gaming of self-reported inputs (use telemetry), pre-emption cascades, priority order making some scenarios unsolvable.
- Evidence:
  - Priority status for emergencies, public safety and special missions [NASA-UTM-Priority]; priority/preemption under revision in ASTM WK85414 [ASTM-F3548].
  - Fairness objectives give large fairness gains at little efficiency cost; strict FCFS favours first movers and can delay some flights indefinitely [Chin21].
  - FCFS encourages operators to reserve early; UTM should be efficient, fair, simple, non-manipulable, scalable [Seuken22].
  - Right-of-way to the less manoeuvrable aircraft in manned aviation (ICAO Annex 2) supports a manoeuvrability term.
  - Battery-based priority: no prior study found, so this is a possible project contribution.

**D12 — Shared cost and metrics: time split + energy, introduced in rounds.** `ACCEPTED – pending implementation` (Week 9)
- All drones weighted equally (no policy weights yet).
- Separation is a hard requirement, never a cost.
- Every trajectory is measured with the same metrics engine:
  - ground delay = takeoff time − request time
  - hover time = airborne, speed < 0.5 m/s, not at pad or goal
  - detour time = actual flight time − straight-line time at cruise speed
  - energy (Wh) from a momentum-theory hover model + speed/acceleration terms, per drone class
  - battery check: plan energy ≤ battery − reserve (hard rule)
- Rounds:
  1. Measure only. SIPP and FCFS prefer ground waiting over hovering. D4ORM/MPPI/CEM rewards unchanged.
  2. Add hover + energy penalties to the sampling rewards (original reward kept as ablation); energy as tie-breaker in search planners (MO-SIPP later if needed).
  3. Fairness/priority weights (D11).
- Energy is used to compare algorithms with each other, not as an absolute claim, because published models disagree by 3–5× [EnergyBench21].
- Evidence: ground holding cheaper than airborne holding [UPC-ATFM]; staged ground delay → hover [Cranfield-UTM]; MO-SIPP [Ren-MOSIPP]; hover energy model [Dorling16]; energy not used as a planner cost in prior pre-departure work [ATRDS26], [TUD-Departure24] → possible contribution.

**D13 — Overall framework: request → strategic plan → receipt → tactical execution.** `ACCEPTED` (Week 9)
- The person only chooses **start and destination** (plus the drone ID). The system designs the whole 4D route.
- Requests are **not rejected for conflicts**: the strategic algorithm always returns a conflict-free plan, with delay, reroute or layer change as needed.
- Static drone data (class, mass, rotor size/count, battery capacity, max speed/accel, sensor profile) comes from a **one-time drone registration**, looked up by ID. The person does not re-enter it.
- Per-flight data the registry can't know (battery charge, payload mass) is sent **automatically by the drone**, not typed by the person.
- Priority/emergency fields are left out for now (see D11, deferred).
- The server returns a **receipt** (authorisation): ID, approved 4D trajectory, deviation thresholds, validity window.
- Open: activation step before takeoff, and re-filing when the tactical layer pushes a drone outside its deviation thresholds.
- Evidence: mirrors the U-space flight authorisation process (request before each flight, authorisation, activation, new request on deviation) [EU-2021/664]; per-flight check also motivated by [Gonzalez26].

**D14 — Message spec: registration, flight request, receipt.** `ACCEPTED – draft, fields may be trimmed` (Week 9)

*1. Drone registration (one time, stored on the server, looked up by drone ID)*

| Field | Unit | Used for |
|---|---|---|
| `drone_id` | — | Key for everything else |
| `operator_id` | — | Ownership / accountability [EU-2021/664] |
| `drone_class` | SCOUT / COURIER / HEAVY_LIFT | Kinodynamic limits |
| `empty_mass_kg` | kg | Energy model, downwash ellipsoid (D1) |
| `rotor_count`, `rotor_diameter_m` | —, m | Rotor disk area → hover power, downwash (D1) |
| `battery_capacity_wh` | Wh | Range / battery check |
| `max_speed_ms`, `max_accel_ms2`, `max_climb_ms` | m/s, m/s², m/s | Planner limits (D7) |
| `physical_radius_m` | m | Separation volume (D1) |
| `sensor_profile` | UWB / RTK_GPS / STD_GPS | Position error → separation (D1) |

*2. Flight request (each flight)*

| Field | Source | Notes |
|---|---|---|
| `drone_id` | Person | Links to registration |
| `start`, `destination` | Person | Only choices the person makes |
| `request_time` | Drone (automatic) | Departure is as soon as possible |
| `battery_soc` | Drone (automatic) | State of charge, changes every flight |
| `payload_mass_kg` | Drone (automatic) | Changes every flight |

*3. Receipt / authorisation (server → drone)*

| Field | Notes |
|---|---|
| `authorisation_id`, `signature` | Tamper-evident receipt |
| `trajectory_4d` | Waypoints with times, altitude bands, reserved layer transitions (D2, D3) |
| `departure_time` | Includes any ground delay |
| `validity_window` | When the plan may be activated |
| `deviation_thresholds` | Max position/time drift before re-filing (D13) |
| `expected_energy_wh`, `reserve_margin_wh` | From the server's energy model |
| `algorithm`, `plan_version` | Which strategic planner produced it (for experiments) |

*4. Plan states*
Requested → Planned (receipt issued) → Activated → In flight (conforming / non-conforming) → Ended, or Re-filed after a deviation. A request that exceeds the battery range even on the best route returns `infeasible_range` (the only non-plan outcome).

- Excluded for now: mission type, priority, emergency (D11 deferred).
- Evidence: Annex IV of [EU-2021/664] lists drone serial / Remote ID, operator and aircraft registration among request contents; activation and deviation re-request steps from the same regulation.

---

## Phase 1 plan — Strategic framework in simulation

Goal: a drone sends a request → the server plans with any strategic algorithm → issues a receipt → the simulation flies the receipt. Tactical avoidance and hardware come later.

### Step 1 — Shared foundations (all algorithms use these)
- [x] Ellipsoid separation function, thrust-based, larger below (D1) — `airspace.separation_matrices`, used by the JAX planners' collision check, SIPP and the metrics
- [~] Altitude bands between floor and legal ceiling, layer-transition events (D2–D4) — bands + events done; transition *reservations* come with the planners in Step 2/3
- [x] Per-class drone limits used by every planner (D7) — JAX planners now integrate each drone with its own speed/accel
- [x] Shared metrics engine: ground delay, hover, extra flight time, energy, battery check, separation violations, acceleration-limit check (D12 round 1) — `airspace.compute_fleet_metrics`, attached to every `StrategicPlanResult.metrics`

**Step 1 results (Week 9)** — 48 tests pass (`test_airspace.py` + existing). Benchmark: 10-drone antipodal swap, one seed, so stochastic planners need multiple seeds before conclusions (Step 5).
- Downwash model reproduces the Crazyflie value from [Preiss17] (0.61 m vs 0.6 m). Vertical separation is ~2–4× horizontal; a HEAVY_LIFT above another drone needs ~17 m (UWB).
- Number of altitude bands that fit 30–120 m: UWB 5, RTK-GPS 3, STD-GPS 1 → sensor accuracy directly sets airspace capacity.
- Bugs found and fixed:
  - JAX planners planned with 2× the separation radius the metrics checked (base class used `2 * agent_radius`).
  - JAX trajectories were shifted one time step (rollout returns post-step states).
  - RK4 + post-step clipping let drones exceed their speed limit by ~a·dt/2 (≈5 % for SCOUT); acceleration is now saturated at the speed limit.
  - Ideal transit time now respects acceleration, so delays are never negative for plans that respect the limits.
- Issues found, to fix in Step 2:
  - Free-space SIPP ignores acceleration limits (instant speed changes → negative delays, flagged by `accel_limit_exceeded_s`).
  - Free-space SIPP's fallback returns colliding paths at large separation (STD-GPS: 42 violations), confirming D10.
  - MPPI left 3/10 drones short of their goals at UWB in this run.
  - Altitude is still locked, so no layer transitions occur yet (D7).

### Step 2 — Fix existing planners
- [x] Unlock altitude in D4ORM / D4ORM-D / MPPI / CEM (D7). Lock kept as `lock_altitude=True` for ablation. Soft airspace rule: leaving [floor, ceiling] costs 1 reward unit per 10 m. Per-class climb-rate limits added.
- [x] Free-space SIPP rewritten (D7, D10): vertical detours always offered (sized to the vertical separation, inside the airspace); rest-to-rest edges respecting speed, acceleration and climb limits; same swept-ellipsoid check as the metrics; committed drones only count while airborne; mid-air waits moved to the ground when safe (D12); drones without a safe plan stay on the pad and are listed in `StrategicPlanResult.failed_agents` (no colliding fallback).
- [x] Corrected ARCHITECTURE.md and the module docstring (D10): D4ORM learning-free, SIPP guarantee scope, MPPI-style optimiser, straight-line not an ASTM method.

**Step 2 results (Week 9)** — 48 tests pass (test scenario moved to NED altitude 50 m and given a feasible horizon).
- SIPP is now the most reliable planner in the 10-drone swap: 0 violations and 10/10 goals for UWB, RTK-GPS and STD-GPS, no acceleration-limit breaches.
- Unlocking altitude made MPPI and D4ORM less reliable at UWB (3 seeds, goals reached out of 30):

  | Setting | MPPI | CEM | D4ORM | D4ORM-D |
  |---|---|---|---|---|
  | Altitude locked | 25 | 30 | 30 | 30 |
  | Free, full vertical control | 10 | 30 | 22 | 29 |
  | Free, vertical ×0.3 (chosen) | 16 | 30 | 26 | 30 |
  | Free, vertical ×0.1 | 22 | 30 | 29 | 30 |

  Cause: climbing costs nothing in the current reward, so sampling noise drifts drones between layers; more iterations did not help. Interim choice: vertical control authority ×0.3 (`VERTICAL_CONTROL_SCALE`), allowing layer changes while limiting drift. Principled fix: the D12 round-2 climb/energy cost — **recommend doing round 2 before the Step 5 experiments**.
- SIPP chose no vertical detours in these runs (horizontal detours were cheaper); layer-change reservations still to come with FCFS / any-angle SIPP (Step 3).

**D12 round 2 + scaling test (Week 9)**
- Added to the JAX planners' reward (per step, per drone): `ENERGY_WEIGHT` × (drag + climb power) / hover power, and `HOVER_WEIGHT` for mid-air hovering; none while on the pad or at the goal. Same physics as the metrics engine. `energy_weight=0, hover_weight=0` gives the original D4ORM reward (ablation).
- Finding: the energy cost did **not** stop the altitude drift (UWB, full vertical control, 2 seeds: MPPI 6–7/20 goals, D4ORM 10–16/20 at every weight tried). More samples did help: 64 → 256 samples raised MPPI 6 → 14/20 and D4ORM 14 → 17/20, at ~3–4× compute. The drift is mainly a **sampling-budget** problem in the larger 3D search ([Zhang26] used 1024 samples on a GPU; we use 64 on a CPU).
- Defaults kept: 64 samples, `VERTICAL_CONTROL_SCALE = 0.3`, `ENERGY_WEIGHT = 0.02`, `HOVER_WEIGHT = 0.05`.
- Scaling test (hypothesis: SIPP only looks better because the fleet is small). Antipodal swap on a 320 m circle, RTK-GPS, 2 seeds, 55 s horizon:

  | Drones | SIPP | MPPI | CEM | D4ORM | D4ORM-D |
  |---|---|---|---|---|---|
  | 10 | 0 viol · 20/20 · 2 s | 5 · 20/20 · 8 s | 3 · 20/20 · 5 s | 1 · 20/20 · 6 s | 0 · 20/20 · 6 s |
  | 20 | 0 · 40/40 · 9 s | 62 · 32/40 · 10 s | 52 · 40/40 · 10 s | 32 · 37/40 · 9 s | 0 · 39/40 · 10 s |
  | 30 | 0 · 60/60 · 18 s | 147 · 41/60 · 22 s | 121 · 57/60 · 21 s | 52 · 47/60 · 21 s | 1 · 57/60 · 22 s |
  | 40 | 0 · 80/80 · 43 s | 324 · 45/80 · 31 s | 792 · 77/80 · 30 s | 199 · 55/80 · 29 s | 27 · 62/80 · 33 s |

  (separation violations · goals reached · compute time per plan)
- Result: at this compute budget the hypothesis is **not supported for plan quality** — SIPP stays at 0 violations and 100 % goals up to 40 drones (delay 1.8 → 3.0 s per drone) and starts using altitude layers on its own as density grows (0 → 40 layer changes). It **is supported for compute**: SIPP's time grows ~20× from 10 → 40 drones, the JAX planners' ~5×; they cross over at ~35 drones.
- **Timing correction (Week 9):** the compute times above include 1.5–4 s of JAX compilation per plan (a new planner is compiled for every call); SIPP has none. With `warm_timing=True` (compile measured separately), planning time per plan:

  | Drones | SIPP | MPPI | CEM | D4ORM | D4ORM-D |
  |---|---|---|---|---|---|
  | 10 | 1.8 s | 4.2 s | 2.9 s | 2.5 s | 1.8 s |
  | 20 | 8.3 s | 7.1 s | 6.1 s | 6.1 s | 5.8 s |
  | 30 | 17.5 s | 17.4 s | 16.5 s | 9.4 s | 9.9 s |
  | 40 | 17.0 s | 13.6 s | 14.5 s | 25.2 s | 26.8 s |

  Plan quality was identical (same seeds). Timings on this laptop are noisy (SIPP at 40 drones took 43 s in the first run and 17 s here; background load ~4), so differences under ~2× are not meaningful. Corrected conclusion: on this CPU, SIPP and the sampling planners need the **same order of planning time** (2–27 s) for 10–40 drones; the earlier "crossover at ~35 drones" claim is withdrawn. A real server would compile once at start-up, so planning time is the fair figure. Reliable timing needs repeated runs on an otherwise idle machine or a GPU.
- Caveats before concluding: 64 samples on CPU vs 1024 on GPU in [Zhang26]; 55 s horizon may be tight for D4ORM-D at 40 drones (missed goals, not collisions); one scenario type; 2 seeds. Next: GPU or ≥256 samples, longer horizon, random-vertiport scenario, more seeds (Step 5).

### Flight deck update (Week 9)
- `sim3d_server.py`: live conflict check uses the shared ellipsoid (same rule as the metrics, no planning margin); drones have a status (on pad / airborne / landed / no plan) from their plan; a notification is logged and streamed whenever an airborne drone changes altitude band (D3); `/api/strategic_trajectories` returns the full plan metrics, failed drones and bands; telemetry carries a `plan_id` so the page refreshes when a new plan is made.
- `web3d/index.html`: bands drawn from the server (floor → 120 m ceiling) instead of fixed FL090/FL105; downwash-shaped separation ellipsoids instead of spheres; Strategic Plan panel (violations, goals, delay breakdown, energy, battery, bands, layer changes, planning time); Layer Notifications feed; D4ORM-D in the menu; algorithm labels and references corrected (D10).
- Known: planning time shown in the deck includes JAX compilation (the server builds a new planner per plan); the server uses dt = 0.5 s, coarser than the benchmarks (0.25 s), so plan quality differs from the benchmark tables.

### Flight deck "chaos" investigation (Week 9)
Symptoms: drones drifting far from their plans, overshooting goals, hovering stuck near goals, a visible conflict not in the log. Causes found and fixed:
1. **Drag not compensated** (`quadcopter_dynamics.py`): the simulated autopilot settled at v_cmd / (1 + drag·τ) ≈ 15.5 m/s for a 16 m/s plan, so drones fell up to 21 m behind schedule. The velocity loop now cancels measured drag, as real flight controllers do.
2. **Frozen D4ORM-family states kept their velocity**: after arrival the rollout freezes position but not velocity (16 m/s at a fixed point). The tracker's feed-forward then pushed drones past the goal and held them where 16 m/s = 1.2 × distance (≈13 m away). Velocities of frozen samples are now zero.
3. **Physics used one acceleration limit (5 m/s²) for all drones** while plans used class limits (SCOUT 6 m/s²) → ~10 m overshoot when braking. Physics now uses each drone's class limits; the UI slider scales them (5 m/s² = 1×) for stress tests.
4. **Conflict log was sampled every 8th step**, so a 0.2 s conflict could be shown in red but never printed. Logging is now event-based: `CONFLICT START` / `CONFLICT END` (duration, closest distance), and finished conflicts are kept in `core.conflict_log`.

Result (10-drone swap, UWB, deck settings): worst distance from the planned position SIPP 11.3 → 7.0 m, FCFS 13.8 → 8.4 m; mean 1.3–1.6 m; no drone stuck; SIPP/FCFS end exactly on their goals. D4ORM stays ~16 m worst because its low-budget paths are wavy. The one remaining live conflict (D4ORM-D, 0.2 s) matches the violation already in its plan.
Notes: no B-splines are used anywhere. Plans are time-sampled waypoints (search planners: straight segments with accelerate–cruise–decelerate profiles; sampling planners: simulated double-integrator states); the deck tracks them by linear interpolation + velocity feed-forward and only *draws* them as Catmull-Rom curves (display only, can bulge at sharp corners).

**D17 — Sampling planners run until the plan is valid.** `ACCEPTED – implemented` (Week 9)
- D4ORM, D4ORM-D, MPPI and CEM iterate in warm-started rounds of `ROUND_ITERATIONS = 5` and stop as soon as the plan is **valid by the shared rules** (0 separation violations incl. between samples, every drone at its goal), or at `max_iterations` (default 50) or `time_budget_s`. `StrategicPlanResult` reports `valid`, `iterations`, `stop_reason`.
- The planners' own collision check is now **swept** (closest approach during each step, from the drones' velocities), so "valid" means the same to planner and metrics.
- Flight deck: up to 50 iterations or 20 s per plan (`STRATEGIC_TIME_BUDGET_S`); panel shows iterations and why it stopped. GPU benchmark: `--iters` is a maximum, new `--time-budget`; CSV columns `valid`, `iterations`, `stop_reason`.
- Laptop CPU, 64 samples × 20 steps, 10-drone swap, 60 s budget, 2 seeds: 12/16 runs end valid. D4ORM-D valid in 2–3 iterations (6–8 s) for UWB and RTK-GPS; CEM in 1 (2.5–3 s); D4ORM in 1–4 except one UWB seed (budget hit, 6/10 at goal); MPPI valid for RTK-GPS in 3, not for UWB within 60 s. When valid, D4ORM's paths are near-direct (0.3–0.4 s delay/drone).
- Evidence: D4ORM is an anytime algorithm that stops at the first successful solution or keeps refining until a budget [Zhang26, Sec. III-D, Alg. 2]; the paper runs up to ~40–50 iterations of ~100 steps with 1024 samples (Fig. 3, 5, 15).

**D18 — Drones are registered real models, loaded from the registration dataset.** `ACCEPTED – implemented` (Week 9)
- `uav_deconfliction/drone_models.py` loads `pre-flight_registration/drone_specs_dataset.json` (14 models from manufacturer datasheets) and replaces the placeholder SCOUT/COURIER/HEAVY_LIFT tables in `strategic_optimizer.py` and `airspace.py`. A drone is looked up by model id. Class names still work and resolve to the reference model the dataset names: MICRO → Crazyflie 2.1, SCOUT → DJI Mavic 3 Enterprise, COURIER → DJI Matrice 350 RTK, HEAVY_LIFT → Freefly Alta X.
- Planners needed no algorithm change: all of them already turn the lookups into per-drone arrays. Check (12 outdoor models, RTK-GPS, 55 s horizon): all 8 planners plan 12/12 drones to their goal within each model's speed and climb limits; 0 violations except Straight-Line (7).
- Used per drone: max speed, max acceleration, radius (separation, frontal area), empty mass and rotors (downwash, hover power), battery (battery check), climb/descent. Planners have one vertical limit for both directions, so they get min(climb, descent). Not used yet: MTOW, wind resistance, rated endurance, per-drone sensor profile (the sensor stays fleet-wide), payload (supported through `payloads_kg`, not set by the deck).
- Flight deck: fleet = one of each of the 12 outdoor models; MICRO models are left out of the 320 m outdoor arena. Physics and tracker now use each model's vertical limit instead of a global 3 m/s.
- Hover power is now calibrated to the datasheets: battery Wh / rated hover endurance at empty mass, scaled with payload by momentum theory (thrust^1.5). Momentum theory alone (`POWER_EFFICIENCY` 0.70) had predicted 1.4–6.3× (median 2.2×) longer hover than rated, so energy was underestimated and the battery check never failed.
- The plan tracker is its own module (`plan_tracker.py`); its look-ahead is the autopilot lag τ (Motor Lag slider), not a fixed 0.35 s.
- Finding that led to D19 — plans were not flyable: they used each drone's full acceleration while the simulated autopilot spent part of it on drag (linear 0.08 /s, same for every drone), and the JAX rollouts froze a drone at its goal at any speed (`stop_velocity = inf`). Deviation from plan (12 models, UWB, 2–3 layouts): SIPP worst 30–41 m, D4ORM 42–45 m; drones still up to 25–62 m from their pad when the flight ended. Live conflicts 0. Tried and rejected because they are tuned constants: planning with 70 % of acceleration (SIPP worst → 8–12 m); arrival only when v ≤ √(2·a_max·d) (D4ORM worst → 8–10 m, but at 64 samples only 8–9/12 drones reached their goal in 200 iterations).

**D19 — Planners compute what the airframe can fly: shared drag model and an arrival autopilot.** `ACCEPTED – implemented` (Week 9)
- One drag model for planners, simulator and energy: quadratic, per model, drag deceleration = k·|v|·v with k = a_max / v_max² (`drone_models.drag_accel_coeff`). The registered top speed is taken as drag-limited (there drag uses the whole registered acceleration); for a software-capped top speed real drag is lower, so this errs on the safe side. Example: DJI Mavic 3E, 5.5 N at 21 m/s, close to a tilt-based estimate (~5 N at 30°). The energy model's placeholder drag (Cd = 1, frontal area 0.3·π·r²) was dropped: at top speed it gave 3–13× each drone's whole acceleration, so no drone could reach its registered speed.
- JAX planners (D4ORM, D4ORM-D, MPPI, CEM): the rollout drone has thrust ≤ a_max minus drag, so the acceleration left at each speed is computed. An arrival autopilot replaces the sampled control once |v| ≥ √(2·a_max·d) and flies the braking curve to the goal, as a real autopilot does at a waypoint; a drone is frozen at its goal only below √(2·a_max·stop_distance). The samplers no longer have to discover braking.
- Search planners (SIPP, SIPP-3D, FCFS): each rest-to-rest edge accelerates with what drag leaves at its peak speed and brakes with a_max; the peak speed that minimises the edge time is chosen (no drag → the old trapezoid).
- Metrics use the same model: ideal transit time is the closed-form full-thrust time with drag (still a lower bound, so delays stay ≥ 0); the acceleration check is on thrust = net acceleration + drag. Departure = last sample still exactly on the pad (a slow start no longer counts as ground delay).
- Simulator: each drone gets its own quadratic drag (`step_uav(drag_k=…)`); the tracker's look-ahead is the autopilot lag τ.
- Results (12 models, UWB, layouts 7 and 11): SIPP worst deviation from plan 30–41 → 7.3–7.5 m, mean 2.4–2.5 m, drones end on their pads, 0 live conflicts. D4ORM: valid plan in 1 iteration (2–3 s) instead of 146–200 (2–2.5 min); worst deviation 42–45 → 19–25 m. All 8 planners: 0 violations (Straight-Line 4), 12/12 at goal, 0 s acceleration-limit breaches. Test scenario window lengthened 24 → 32 s: with drag the fastest 200 m trip at 15 m/s, 4 m/s² takes 22.3 s (17.1 s without), plus detours.
- Open: D4ORM/MPPI/CEM plans cruise at ~98 % of top speed, where drag leaves almost no acceleration; the simulator's wind and gusts (unknown to the planner) then hold the drone ~1 m/s slower, it falls ~12 m behind, and the tracker's catch-up overshoots the pad by ~22 m. SIPP's speed choice keeps headroom and does not show this. Candidate fix: give the planners the wind forecast so drag is computed on airspeed (wind-aware planning).
- Evidence: manufacturer datasheets compiled in `drone_specs_dataset.py`; D7 (per-drone limits), D14 (registration fields).

**D20 — Ablation study design: situation map with Pareto fronts, run on Kaggle.** `ACCEPTED – implemented, run completed` (Week 10)
- Purpose: find which planner suits which situation, with no single overall winner. Code is in `kaggle_ablation/` and runs on a Kaggle GPU (private kernel and dataset), not on the laptop.
- Factors: traffic pattern (antipodal `swap`, `circle_random`, new `urban`) × sensor (UWB / RTK-GPS / STD-GPS) × fleet size (10/20/30/40 on a 160 m radius) × sample budget.
- New `urban` scenario: start and goal points spread over a 320 m × 320 m area with a minimum spacing of 2·R_safe + 5 m. Each drone's start and goal altitudes differ (45–105 m), so every drone must change band (D2/D3).
- `circle_random` fixed: goals are a random derangement of the circle points. The old `gpu_benchmark.py --scenario random` could give two drones the same goal (0 m apart), which forces violations no planner can avoid.
- Planners: straight, SIPP, SIPP-3D, FCFS, D4ORM, D4ORM-D, MPPI, CEM. Corridor is excluded because it only supports the swap scenario with an even drone count (D5 comparison deferred).
- Two-stage grid. **A** situation map at 256 samples, 5 seeds (search planners run once on `swap`, since that scenario is the same for every seed). **B** 64/256/1024 samples on swap and urban × N = 20, 40, RTK-GPS, 3 seeds. **C** D4ORM component ablation on D4ORM and D4ORM-D (N = 20, RTK-GPS, 5 seeds): energy/hover reward off, no iterative deformation (1 iteration, `until_valid=False`), vertical control scale 1.0 vs 0.3, 100 denoising steps vs 20. **D** equal wall-clock budget of 2/5/10 s for the JAX planners (N = 30, 3 seeds).
- Winner rule: a Pareto front for each situation over violations ↓, goals reached ↑, delay per arrived drone ↓ and warm plan time ↓. Compile time is reported separately (D12 timing correction).
- Code change: `StrategicTrajectoryOptimizer(vertical_control_scale=…)` makes `VERTICAL_CONTROL_SCALE` settable for stage C. The default is unchanged.
- Budget: 10.5 h safety cutoff on Kaggle (hard limit 12 h; expected ~3–5 h); a re-push resumes from fetched results. JAX planners run on the GPU while the search planners run in parallel on the CPU. Rows are written after each run, so a stopped run keeps partial results.
- **Results** (`kaggle_ablation/output/report/SUMMARY.md`; 1,564 successful runs, 0 timed out or errored):
  - A: in `circle_random`, RTK-GPS, 10–20 drones, CEM, D4ORM and MPPI are all safe (0 violations, 100 % goals, ~1 s delay/drone); straight-line has 25–41 violations.
  - B (swap, RTK-GPS): at 20 drones MPPI and CEM need 1,024 samples to reach 0 violations; D4ORM-D is safe at every budget. At 40 drones and 256 samples, D4ORM-D has 0 violations and 100 % goals but 17.0 s delay/drone, D4ORM 2.6 s delay but 64.3 violations — safety vs efficiency trade-off.
  - C: iterative deformation is the essential D4ORM component (removing it: D4ORM swap violations 0 → 38; D4ORM-D reaches 0 % of goals). Urban, 20 drones: D4ORM-D 100 % goals, D4ORM 63 %.
  - D (N = 30): D4ORM-D safe at a 2 s budget; MPPI and CEM still have violations at 10 s in swap.
  - Conclusion: no single best planner; D4ORM-D is the safest sampling planner but pays in delay; results depend strongly on compute budget.

### GPU sanity run (Week 9, `colab_gpu_results.csv`)
Colab GPU (`cuda:0`), RTK-GPS, 10-drone swap, laptop budget (64 samples × 20 steps × 5 iterations). Plan quality matches the CPU runs (D4ORM 0 violations, 10/10, 0.4 s delay/drone; D4ORM-D 0 violations, 10/10, 9–10 s; SIPP 0, 10/10, 1.8 s). Planning time: D4ORM / D4ORM-D 0.18–0.24 s on GPU vs ~2–2.5 s on the laptop CPU (≈10–14× faster), now faster than SIPP (1.76 s, CPU-bound). JIT compile ≈ 4 s, paid once at server start-up. Next: paper-like budget (1024 × 100) at 10/20/40 drones and the random-destination scenario.

### Step 3 — New planners
- [x] FCFS on 4D intents (`method="fcfs"`, D8, D12): approved flights become 4D boxes (2 s pieces, padded by each drone's own separation zone and ±1 s); requests approved in arrival order and never changed; options tried: direct, sideways reroutes (±20/40/60 m), layer change through the midpoint, each with increasing ground delay; earliest conflict-free arrival wins; no mid-air waiting; drones that don't fit stay on the pad (`failed_agents`).
- [x] Any-angle 3D SIPP (`method="sipp-3d"`, D6): waypoint lattice 40 m apart at every band centre; straight segments at any angle to lattice nodes within 120 m or directly to the goal; same safe-interval A*, limits, swept-ellipsoid check, ground-wait preference and failure reporting as SIPP.
- [x] Corridor SIPP connected to the shared metrics (`method="corridor"`, D5): adapter builds the corridor network from the scenario, runs `strategic_planner.SIPPPlanner` unchanged (own time-buffer rule), converts its mission plans into trajectories. Supports the antipodal-circle scenario only; the flight deck falls back to SIPP in random-mission mode and shows the method actually used.
- All three selectable in the flight deck. 52 tests pass.

**Step 3 results (Week 9)** — antipodal swap, one run each (search planners are deterministic), 55 s horizon:

| Sensor, drones | SIPP | SIPP-3D | FCFS | Corridor SIPP |
|---|---|---|---|---|
| UWB, 10 | 0 viol · 10/10 · 1.2 s delay/drone | 0 · 10/10 · 1.3 s | 0 · 10/10 · 3.7 s | 2 · 9/10 · 9.7 s |
| UWB, 20 | 0 · 20/20 · 2.2 s | 0 · 20/20 · 2.2 s | 0 · 17/20 · 5.9 s | 24 · 9/20 |
| RTK-GPS, 10 | 0 · 10/10 · 1.8 s | 0 · 10/10 · 1.9 s | 0 · 10/10 · 5.3 s | 7 · 9/10 |
| RTK-GPS, 20 | 0 · 20/20 · 2.3 s | 0 · 20/20 · 2.5 s | 0 · 15/20 · 6.9 s | 35 · 9/20 |
| STD-GPS, 10 | 0 · 10/10 · 4.2 s | — | 0 · 6/10 · 6.3 s | 148 · 9/10 |
| STD-GPS, 20 | 0 · 17/20 · 5.7 s | — | 0 · 7/20 · 5.1 s | 569 · 12/20 |

(violations · goals reached · mean delay per arrived drone)
- **FCFS**: always safe and 2–4× faster to compute than SIPP, but 2–4× more delay, and with large bubbles or dense traffic many requests don't fit in the horizon — the coarse intent boxes are conservative, as reported for 4D-volume pre-departure deconfliction (NASA, [ATRDS26]).
- **SIPP-3D**: as safe as SIPP; about the same delay, uses altitude more (up to 14 layer changes vs 2), ~2× compute. In the all-cross-the-centre scenario the small detour graph already contains good routes and every extra waypoint costs a stop (rest-to-rest edges); free routing should matter more in the random-vertiport scenario (Step 5).
- **Corridor SIPP violates the shared separation rule** — real weaknesses, not adapter errors (checked pair by pair):
  1. Its rule treats ≥ 12 m vertical gap as separated and layers are 15 m apart, but the thrust-based rule needs ~14–22 m below heavier drones (D1): crossings at the hub on 105/120 m come too close.
  2. Landing pads are not reserved: in the swap a drone lands on another's pad while that drone is still climbing out.
  3. 5 s time buffers push departures so late that some drones miss the horizon; constant speed per leg breaks acceleration limits.
  This supports D5 (free routing primary, corridors as a comparison concept) and shows corridor layer spacing must follow the vertical separation (D2).
- Metrics fixes found on the way: delays are now summed over arrived drones only (`not_reached` reported separately); departure time no longer shows one sample of fake ground delay for immediate take-offs.

### Step 4 — Request / receipt pipeline (D13, D14)
- [ ] Drone registry: one-time registration records, looked up by drone_id
- [ ] Flight request API: drone_id + start + destination from the person; request_time, battery_soc, payload_mass from the drone
- [ ] Server: look up registration → run the selected strategic planner → battery/range check
- [ ] Issue receipt: authorisation_id, signature, trajectory_4d, departure_time, validity_window, deviation_thresholds, expected energy, algorithm
- [ ] Plan states: Requested → Planned → Activated → In flight → Ended / Re-filed; `infeasible_range` as the only no-plan outcome
- [ ] Simulation flies drones from their receipts (not directly from the planner)

### Step 5 — Experiments
- [x] Scenarios: antipodal swap, random vertiports, varying fleet size and sensor profile — `swap`, `circle_random`, `urban`, 10–40 drones, 3 sensors (D20)
- [x] Run every planner on identical scenarios and seeds; collect D12 metrics — Kaggle run, 1,564 runs (D20)
- [x] Compare: FCFS vs SIPP vs MPPI/CEM vs D4ORM vs D4ORM-D (D8, D9) — Pareto fronts per situation (D20); corridor SIPP still excluded

Not in Phase 1: tactical avoidance, hardware (LiteWing + Crazyflie high-level commander), priority/fairness (D11), activation check and re-filing on deviation.

---

## Demo hardware (LiteWing, CDP II)

> **CDP II plan (D24, Week 11):** D21–D23 are documented designs (not built) for the CDP II hardware phase. The board designs come from existing open designs (LiteWing by Circuit Digest; Bitcraze Loco deck and Loco node); our work was the review, the choice and the modifications listed below.

**D21 — LiteWing v2.7: replace the MPU-6050 with a BMI088.** `ACCEPTED – board designed, not built` (Week 10)
- Reason: the MPU-6050 is end-of-life and was quoted at about $21 per chip by JLCPCB (7 boards, Week 10); the BMI088 is the Crazyflie 2.1's IMU and the firmware's `sensors.c` already has a slot for it.
- Wiring follows the I²C connection diagram in [BMI088-DS] §7.3 (PS and CSB1 to VDDIO, CSB2 unconnected, SDO1/SDO2 to GND → addresses 0x18/0x68, 100 nF on VDD and VDDIO). Gyro interrupt INT3 → IO12, accelerometer interrupt INT1 → IO14. No copper on the top layer under the sensor ([BMI088-DS] §8.2, [Bosch-HSMI]).
- Files: `LiteWing/hardware/LiteWingV2.7/`. KiCad DRC shows the same 15 violations as v2.6.C and 0 unconnected items.
- Open: BMI088 driver must be ported into the ESP-Drone firmware; axis mapping and filter settings to be set on the first prototype.

**D22 — UWB positioning: DWM1000 tag as a separate add-on board on headers J3/J4.** `ACCEPTED – board designed, not built` (Week 10)
- Reason: the stock LiteWing has only optical flow + ToF (relative position, drifts); the strategic plan needs absolute position. A separate board keeps the main board unchanged and puts the antenna in free air.
- Circuit follows the Loco deck Rev D [Bitcraze-Deck] with its own 3.3 V regulator from VBUS. The module has its own SPI bus: CLK IO15, MISO IO16, MOSI IO17, CS IO18, IRQ IO19, RST IO13. Land pattern, antenna keep-out, open-drain reset and IRQ pull-down checked against [DWM3000-DS], which states pin and pitch compatibility with the DWM1000 (the DWM1000 sheet itself could not be downloaded).
- Files: `LiteWing/hardware/LiteWing_UWB_Tag/` (22.1 × 43.5 mm, order at 0.8 mm thickness; about 4 g estimated with module and sockets). ERC, DRC and schematic parity: 0 issues.
- Open: DW1000 driver and TDoA tag code must be ported into the firmware; mechanical fit over the main board to be checked.

**D23 — UWB anchors: build our own, compatible with the Bitcraze Loco node firmware.** `ACCEPTED – board designed, not built` (Week 10)
- Reason: 8 anchors bought from Bitcraze cost about $1,440 ($180 each, store price in Week 10); parts for a self-built anchor are estimated at $35–45 each.
- Redrawn from the Loco node Rev E schematic [Bitcraze-Node] (CC-BY-NC-SA 4.0: non-commercial, share alike). Same STM32F072 and same pin assignment, so `lps-node-firmware` can be used. Differences: USB-C power only, SPX3819 regulator, no barrel jack, no EXT/UART headers, no LPS25H pressure sensor.
- Consequence of leaving out the pressure sensor: the stock firmware fails its self-test and blocks start-up (`src/main.c`, "One or more self-tests failed, blocking startup!"), so the firmware has to be built with that check removed.
- Files: `LiteWing/hardware/LiteWing_UWB_Anchor/` (24 × 54.3 mm board, antenna overhangs the top edge). ERC, DRC and schematic parity: 0 issues.
- Open: DWM1000 stock (LCSC C95238 showed 0); choose EEPROM (24LC64, SOT-23-5, address 0x50) and yellow LED parts at order time; order 2–3 prototypes before the full set; TDoA mode needed for 6 drones.

---

## Documentation corrections (found while checking code against papers)

**D10 — Fix `uav_deconfliction/ARCHITECTURE.md`.** `ACCEPTED – pending implementation` (Week 9)
1. D4ORM is **learning-free**: it uses Monte Carlo score ascent from rollouts, no neural network ε_θ and no
   gradients. Replace the DDPM formula with Eq. 8–11 of [Zhang26].
2. Remove "provable safety guarantees" for the free-space SIPP until its colliding fallback (`strategic_optimizer.py:886`) is fixed.
3. Straight-line is not an "ASTM F3548-21 baseline"; F3548-21 defines operational-intent intersection and FCFS priority [ASTM-F3548].
4. Call MPPI an "MPPI-style offline sampling optimiser" (no importance-sampling term, smoothing or receding horizon, cf. [Williams18]).

---

## Open questions

- [ ] Downwash model constants (which formula from [Kiran25]/[Jain19] to adopt).
- [ ] Band thickness and number of bands per sensor profile.
- [ ] Heading ranges per band: yes / no.
- [ ] Minimum altitude floor.
- [ ] Verify the UAE altitude limit in the primary GCAA text.
- [ ] Add ECBS (optional).
- [x] Supervisor approval of the revised scope (D24) — approved Week 12.
- [ ] Final list of tactical methods for the tactical ablation (D24).
- [ ] Which communication links to compare besides ESP-NOW (D24). Resolved with D24: links are simulated from published figures in CDP I (candidates ESP-NOW, Wi-Fi UDP, BLE, Crazyradio; written up Week 12); board measurements are CDP II.
- [ ] Request→receipt pipeline (Step 4): keep in the revised core or move to future work (D24).
- [ ] Communication in a decentralised fleet (WP3, raised Week 12; agenda only, nothing decided): (1) fastest drone-to-drone link; (2) latency of specific protocols compared in an ablation; (3) spoofing between drones/robots and how to prevent it (Tsegazeab; literature started: [Gil15], [MallmannTrenn20], [Veara25], [Keizer24], [Hassija21]); (4) whether blockchain helps (surveyed in [Hassija21]); (5) how drone-to-drone and drone-to-centre (ground/UTM) links work together — open.

---

## References

### Papers in `research_papers_for_cdp1/` (read and checked against the code)
- **[Zhang26]** Y. Zhang, K. Okumura, A. Shankar, A. Prorok, "Denoising Multi-Robot Trajectories," *IEEE Transactions on Robotics* (accepted Sept. 2026), arXiv:2609.35651.
- **[Phillips11]** M. Phillips, M. Likhachev, "SIPP: Safe Interval Path Planning for Dynamic Environments," *Proc. IEEE ICRA*, 2011.
- **[Williams18]** G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou, "Information Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving," *IEEE Transactions on Robotics*, 2018 (preprint 2017; file `mppi_williams2017.pdf`).
- **[DeBoer05]** P.-T. de Boer, D. P. Kroese, S. Mannor, R. Y. Rubinstein, "A Tutorial on the Cross-Entropy Method," *Annals of Operations Research*, vol. 134, 2005.
- **[Gonzalez26]** M. González, S. Amarillo, A. Sanchis, J. V. Balbastre, "Application of DRL-Based Algorithm for the Resolution of Strategic Conflicts in U-Space Airspaces," *Aerospace*, vol. 13, 521, 2026. doi:10.3390/aerospace13060521
- **[Chagas25]** F. S. Chagas, N. Ruseno, E. Koyuncu, A. A. A. Bechina, "Integrating AI for Autonomous UAV Traffic Management in Drone Logistic Operations: Challenges, Approaches, and Future Directions," *IFAC-PapersOnLine*, vol. 59, no. 10, pp. 1191–1196, 2025. doi:10.1016/j.ifacol.2025.09.201
- **[Huttunen19]** M. Huttunen, "The U-space Concept," *Air & Space Law*, vol. 44, no. 1, pp. 69–90, 2019.

### Found and verified online (abstracts / summaries; full text not all read)
- **[Preiss17]** J. A. Preiss, W. Hönig, N. Ayanian, G. S. Sukhatme, "Downwash-Aware Trajectory Planning for Large Quadrotor Teams," *Proc. IEEE/RSJ IROS*, 2017. arXiv:1704.04852 — https://arxiv.org/abs/1704.04852
- **[Hoenig18]** W. Hönig, J. A. Preiss, T. K. S. Kumar, G. S. Sukhatme, N. Ayanian, "Trajectory Planning for Quadrotor Swarms," *IEEE Transactions on Robotics*, vol. 34, no. 4, pp. 856–869, 2018. https://act.usc.edu/publications/Hoenig_TRO2018.pdf
- **[Kiran25]** Kiran, N. Ayanian, K. Breuer, "Influence of Static and Dynamic Downwash Interactions on Multi-Quadrotor Systems," arXiv:2507.09463, 2025. https://arxiv.org/abs/2507.09463
- **[Jain19]** K. P. Jain et al. (UC Berkeley HiPeRLab), "Modeling of Aerodynamic Disturbances for Proximity Flight of Multirotors," 2019 (author list to verify). https://hiperlab.berkeley.edu/wp-content/uploads/2019/05/Modeling_of_aerodynamic_disturbances_for_proximity_flight_of_multirotors.pdf
- **[Shankar23]** A. Shankar, H. Woo, A. Prorok, "Docking Multirotors in Close Proximity using Learnt Downwash Models," arXiv:2311.13988. https://arxiv.org/abs/2311.13988
- **[Moldagalieva24]** A. Moldagalieva, J. Ortiz-Haro, M. Toussaint, W. Hönig, "db-CBS: Discontinuity-Bounded Conflict-Based Search for Multi-Robot Kinodynamic Motion Planning," *Proc. IEEE ICRA*, 2024. arXiv:2309.16445
- **[Yakovlev17]** K. Yakovlev, A. Andreychuk, "Any-Angle Pathfinding for Multiple Agents Based on SIPP Algorithm," *Proc. ICAPS*, 2017. https://ojs.aaai.org/index.php/ICAPS/article/view/13856
- **[Yakovlev21]** K. Yakovlev, A. Andreychuk, "Towards Time-Optimal Any-Angle Path Planning With Dynamic Obstacles," arXiv:2104.06681, 2021.
- **[Kerimov25]** Kerimov, Onegin, K. Yakovlev, "Safe Interval Randomized Path Planning for Manipulators" (SI-RRT), *Proc. ICAPS*, 2025. arXiv:2412.19567
- **[Sunil15]** E. Sunil, J. Hoekstra, J. Ellerbroek, et al., "Metropolis: Relating Airspace Structure and Capacity for Extreme Traffic Densities," *ATM Seminar*, 2015. https://core.ac.uk/download/50530617.pdf
- **[Sunil-Layers]** "How Do Layered Airspace Design Parameters Affect Airspace Capacity and Safety?" TU Delft. https://repository.tudelft.nl/record/uuid:37969f88-44be-4435-aaa4-20185d548827
- **[Badea23]** C. Badea et al., Metropolis II tactical conflict resolution study, *Aerospace*, 2023. https://research.tudelft.nl/files/151584589/aerospace_10_00423_v2.pdf
- **[CORDIS-M2]** Metropolis II project reporting (EU CORDIS 892928). https://cordis.europa.eu/project/id/892928/reporting
- **[TUD-RL-Layer]** "Using Reinforcement Learning in a Layered Airspace to Improve Layer Change Decision," TU Delft. https://repository.tudelft.nl/record/uuid:96dd123f-e8d0-415a-a216-a96d393acf8a
- **[TUD-RL-Struct]** "Using Reinforcement Learning to Improve Airspace Structuring in an Urban Environment," TU Delft. https://repository.tudelft.nl/record/uuid:3dc8292d-d5a9-4667-88e7-cd3c891e8188
- **[Sacharny-Lanes]** D. Sacharny, T. C. Henderson, et al., *Lane-Based Unmanned Aircraft Systems Traffic Management*, Springer, 2022; tech report UUCS-20-010a. https://users.cs.utah.edu/docs/techreports/2020/abstracts/UUCS-20-010a.pdf
- **[CityU-Routes]** "Pre-planned Air Routes or Dynamic 4D Trajectories? A Comparative Study," City University of Hong Kong. https://scholars.cityu.edu.hk/en/publications/pre-planned-air-routes-or-dynamic-4d-trajectories-a-comparative-s/
- **[Drones24]** Free-flight vs. structured routes under airspace constraints, *Drones*, Oct. 2024. https://doaj.org/article/90c08d7aa87c44bba5fbee2b7e390928
- **[USN-Corridor]** "Analysis of Corridor Type Routing in Unmanned Air Traffic Management (UTM)," USN thesis. https://openarchive.usn.no/usn-xmlui/handle/11250/2823973
- **[ASTM-F3548]** ASTM F3548-21, *Standard Specification for UAS Traffic Management (UTM) UAS Service Supplier (USS) Interoperability*, ASTM International, 2021. (Not read in full — cite the specific clause after checking.)
- **[Chin21]** C. Chin, K. Gopalakrishnan, M. Egorov, A. Evans, H. Balakrishnan, "Efficiency and Fairness in Unmanned Air Traffic Flow Management," *IEEE Transactions on Intelligent Transportation Systems*, 2021. https://dspace.mit.edu/handle/1721.1/145272
- **[Evans20]** A. Evans, M. Egorov, S. Munn, "Fairness in Decentralized Strategic Deconfliction in UTM," AIAA, 2020 (cited via [Seuken22]; not read).
- **[Seuken22]** S. Seuken, P. Friedrich, L. Dierks, "Market Design for Drone Traffic Management," *Proc. AAAI*, 2022. arXiv:2110.13784
- **[NASA-UTM-Priority]** NASA UTM priority operations report, NTRS 20205006337. https://ntrs.nasa.gov/citations/20205006337
- **[UPC-ATFM]** ATFM linear holding: ground vs airborne holding fuel cost, UPC. https://upcommons.upc.edu/bitstreams/ed710379-4f22-4f9d-9491-e4a2fca2712e/download
- **[Cranfield-UTM]** "Rule-Based Conflict Management for Unmanned Traffic Management Scenarios," Cranfield University. https://dspace.lib.cranfield.ac.uk/handle/1826/16864
- **[Ren-MOSIPP]** Z. Ren, S. Rathinam, M. Likhachev, H. Choset, "Multi-Objective Safe-Interval Path Planning with Dynamic Obstacles." https://par.nsf.gov/biblio/10354020 ; MO-CBS with SIPP: arXiv:2108.00745
- **[Dorling16]** K. Dorling et al., "Vehicle Routing Problems for Drone Delivery," arXiv:1608.02305, 2016 (validated hover energy model).
- **[EnergyBench21]** Benchmark of drone energy consumption models on 209 delivery flights, arXiv:2103.13313.
- **[ATRDS26]** Pre-tactical conflict management as a multi-agent contextual bandit (ground delay / speed / altitude rerouting), ATRDS 2026. https://bpb-us-w2.wpmucdn.com/web.seas.gwu.edu/dist/9/15/files/2026/06/ATRDS_2026_paper_128-final.pdf
- **[TUD-Departure24]** "Comparison of Strategic Conflict Prevention Methods for Departure Planning in Drone Delivery," TU Delft / NLR, DASC 2024. https://repository.tudelft.nl/record/uuid:96a1b283-d714-43b9-8490-e7f0b7e698b7
- **[EU-2021/664]** Commission Implementing Regulation (EU) 2021/664 on a regulatory framework for the U-space, Art. 6 and Annex IV. https://eur-lex.europa.eu/eli/reg_impl/2021/664/oj/eng
- **[GCAA-News]** "Drone use in UAE restricted to residents with valid permits," *The National*, Jan. 2025. https://www.thenationalnews.com/news/uae/2025/01/09/drone-restrictions-permits-gcaa/
- **[Mondaq-GCAA]** "UAE GCAA Issues New Regulation on Unmanned Aircraft Systems" (CAR Part IV summary). https://www.mondaq.com/uk/aviation/534062/uae-gcaa-issues-new-regulation-on-unmanned-aircraft-systems

### Tactical avoidance (for D24; taken from our literature review document, not yet re-checked against the papers)
- **[Fiorini98]** P. Fiorini, Z. Shiller, "Motion Planning in Dynamic Environments Using Velocity Obstacles," *International Journal of Robotics Research*, vol. 17, no. 7, pp. 760–772, 1998.
- **[vdBerg08]** J. van den Berg, M. Lin, D. Manocha, "Reciprocal Velocity Obstacles for Real-Time Multi-Agent Navigation," *Proc. IEEE ICRA*, pp. 1928–1935, 2008.
- **[vdBerg11]** J. van den Berg, S. J. Guy, M. Lin, D. Manocha, "Reciprocal n-Body Collision Avoidance" (ORCA), *Robotics Research: The 14th International Symposium ISRR*, Springer, pp. 3–19, 2011.

### Communication security (Week 12; abstracts and first pages read, PDFs in `research_papers_for_cdp1/communication_security/`)
- **[Gil15]** S. Gil, S. Kumar, M. Mazumder, D. Katabi, D. Rus, "Guaranteeing Spoof-Resilient Multi-Robot Networks," *Proc. Robotics: Science and Systems (RSS)*, 2015; extended in *Autonomous Robots*, vol. 41, pp. 1383–1400, 2017. doi:10.1007/s10514-017-9621-5
- **[MallmannTrenn20]** F. Mallmann-Trenn, M. Cavorsi, S. Gil, "Crowd Vetting: Rejecting Adversaries via Collaboration with Application to Multi-Robot Flocking," arXiv:2012.06291, 2020.
- **[Veara25]** J. Veara, M. Jain, K. Moy, A. Ranganathan, "TBRD: TESLA Authenticated Broadcast Remote ID," arXiv:2510.11343, 2025.
- **[Keizer24]** M. Keizer, S. Sciancalepore, G. Oligeri, "GhostBuster: Detecting Misbehaving Remote ID-enabled Drones," *Proc. IEEE CCNC*, 2024.
- **[Hassija21]** V. Hassija, V. Chamola, A. Agrawal, A. Goyal, N. C. Luong, D. Niyato, F. R. Yu, M. Guizani, "Fast, Reliable, and Secure Drone Communication: A Comprehensive Survey," *IEEE Communications Surveys & Tutorials*, vol. 23, no. 4, 2021; arXiv:2105.01347.

### Demo hardware datasheets and reference designs
- **[BMI088-DS]** Bosch Sensortec, "BMI088 Data sheet," BST-BMI088-DS001, rev. 1.9, Jan. 2024. https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi088-ds001.pdf
- **[Bosch-HSMI]** Bosch Sensortec, "Inertial Measurement Units: Handling, Soldering and Mounting Instructions," BST-MIS-HS001, rev. 1.7 (written for the BMI2xy/3xy/4xy families; used as general guidance). https://www.bosch-sensortec.com/media/boschsensortec/downloads/handling_soldering_mounting_instructions/bst-mis-hs000.pdf
- **[DWM3000-DS]** Qorvo, "DWM3000 Data Sheet," Rev. B, May 2021 (pin and pitch compatible with the DWM1000). https://farnell.com/datasheets/4509027.pdf
- **[Bitcraze-Deck]** Bitcraze AB, "Crazyflie 2.0 DWM1000 deck" schematic, Rev. D, 2016, CC-BY 4.0. https://www.bitcraze.io/documentation/hardware/loco_deck/loco_deck_revd.pdf
- **[Bitcraze-Node]** Bitcraze AB, "DWM1000 Node" schematic, Rev. E, 2018, CC-BY-NC-SA 4.0. https://www.bitcraze.io/documentation/hardware/loco_node/loco_node_reve.pdf ; firmware: https://github.com/bitcraze/lps-node-firmware
