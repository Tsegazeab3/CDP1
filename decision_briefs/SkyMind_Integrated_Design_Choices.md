# SkyMind: integrated design choices (working file)

Started 9 Dec 2026. One place for the current best choice on each design question, combining:

| Tag | Document |
|---|---|
| **R** | CDP I report draft v4 (`docs/report/SkyMind_CDP1_Report_Draft_v4.docx`): objectives O1–O6, requirements R1–R13, decisions D0–D18 |
| **B1** | Decision Brief 1, tactical avoidance (Tinsae, 8 Dec) |
| **B3** | Decision Brief 3, connection protocol (Elias, 9 Dec, incl. Part 3 "decisions made on 9 December") |
| **CL** | Communication Layer Report, tactical avoidance over the link (Tinsae, 9 Dec) |
| **POS** | Drone positioning method choice (9 Dec) |
| **SIM** | Our PX4/Gazebo SITL runs (`run_sim.sh`, scenarios ring10 / hct10) |

How to read the status column:
- **AGREED**: the documents say the same thing.
- **CHOSEN**: the documents conflict; the choice here is a recommendation (reason given) until the team confirms.
- **OPEN**: needs a measurement, a source, or a team/supervisor decision.
- **ABLATE**: decide from the ablation study; the sweep values are listed in §9.

Anything marked *(my calc)* or *(recommendation)* is reasoning added here, not taken from a document.

---

## 1. Architecture

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 1.1 | Split of work | Centre plans strategic 4D trajectories and issues signed receipts; each drone flies its receipt and avoids on board; the centre is **not** in the avoidance loop | AGREED | R 3.1, CL "Role of the communication layer", B1 Q25–32 |
| 1.2 | Links | Two channels: drone-to-drone broadcast (ESP-NOW) for tactical state; drone-to-centre (cellular LTE/5G) for receipts, deviation reports, re-plans, position reports | AGREED | B3 findings, CL "Two channels" |
| 1.3 | Other brands | Receive their Remote ID (≈1 Hz, unauthenticated) and treat them as non-cooperative | AGREED | B3 3.6, CL, B1 Q15–18 |
| 1.4 | Flight controller link | MAVLink 2 between the SkyMind add-on and PX4/ArduPilot, signing on | AGREED | B3 findings |
| 1.5 | Add-on pod | ESP32-S3 (ESP-NOW, Remote ID, HMAC) + multi-constellation GNSS receiver. A Pi-class companion is added **only if** the ablation selects DMPC or CBF (B1 Q40) | CHOSEN *(recommendation)* | POS, B3 hardware table, B1 Q40 |

## 2. Tactical avoidance

**Conflict.** R (O3, R12) commits to delay-compensated **ORCA** at ≥ 20 Hz on the ESP32-S3. B1 and CL name **DMPC** as the front-runner, with a 5-method ablation (ORCA, DMPC, CBF filter, RMADER, DAIDALUS). DMPC and CBF need a Pi-class computer (B1 Q40); the LiteWing demo has only an ESP32-S3.

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 2.1 | Deployed baseline | ORCA + delay compensation + radius inflation + unequal effort (reciprocity share). It runs on the ESP32-S3 and is already in the code | AGREED (R) | R O3/R12, B1 rank 5 |
| 2.2 | Final method | Selected by the ablation. Expected stack (B1): predictive planner → CBF safety filter → DAIDALUS for non-cooperative traffic | ABLATE | B1 "Findings" |
| 2.3 | Rule for replacing ORCA *(recommendation)* | Replace ORCA by DMPC (or ORCA+CBF) only if it has fewer loss-of-separation events at the **chosen** link values (§4) **and** its p95 solve time is under one cycle on the target computer | CHOSEN | B1 "what it must prove", CL pass criteria |
| 2.4 | RMADER | Keep in the simulation ablation only. Its committed-trajectory message (~200 B) does not fit the 48 B link limit (§3.3); on hardware it would need a different radio | CHOSEN *(recommendation)* | CL link table, B3 3.1 |
| 2.5 | DMPC neighbour prediction | Constant-velocity prediction from the state message (no shared paths): CL allows this fallback, and shared paths (310 B) exceed both the 48 B limit and ESP-NOW's 250 B | CHOSEN *(recommendation)* | CL link table, B3 3.1 |
| 2.6 | Infeasible solver | Brake, then climb within the band | AGREED | B1 risks, CL E7 |
| 2.7 | Right of way | Manned aircraft → non-cooperative → priority missions → less agile drone; the more agile drone does most of the avoiding | AGREED (B1) | B1 Q15–18 |
| 2.8 | Strategic vs tactical margin | Strategic separation must exceed the tactical trigger by at least position error + closing speed × latency, so the tactical layer stays a backup | AGREED (B1) + **evidence (SIM)** | B1 Q25–32. SIM: a SIPP plan with 4.0 m minimum separation and a 4.5 m tactical trigger caused avoidance cascades and an abort (0.93 m); plans with ≥ 5 m kept the tactical layer idle |

## 3. Drone-to-drone message

**Conflict.** B3 decided a 39 B message (max 48 B). CL wants ~100 B including UTC time and position uncertainty, plus path messages. B3's timestamp is a free-running millisecond counter.

| # | Field | Bytes | Choice | Status |
|---|---|---|---|---|
| 3.1 | Drone ID | 4 | as B3 | AGREED |
| 3.2 | Position | 12 | **int32 latitude, int32 longitude (1e-7°, ≈1 cm) + int32 altitude (mm)** instead of three unspecified floats: same size, no local-frame ambiguity, same encoding as MAVLink GLOBAL_POSITION_INT | CHOSEN *(recommendation)*; B3 does not define the frame |
| 3.3 | Velocity | 6 | int16 ×3 in cm/s | AGREED (B3) |
| 3.4 | Timestamp | 4 | **GNSS time of week in ms** (fits 32 bits, common to all drones) instead of a per-drone counter: receivers can compute data age (CL formula 2) | CHOSEN *(recommendation)* |
| 3.5 | Sequence number | 2 | as B3 | AGREED |
| 3.6 | Status flags | 1 | as B3 | AGREED |
| 3.7 | Reciprocity share | 1 | as B3 (R 3.1.4) | AGREED |
| 3.8 | **Position uncertainty** | 1 | **new**: horizontal σ in 0.1 m steps (0–25.5 m). CL needs it for the error budget and the 3σ spoofing test; POS makes it large and variable | CHOSEN *(recommendation)*, uses 1 of B3's 9 spare bytes |
| 3.9 | Key number | 1 | as B3 | AGREED |
| 3.10 | Security tag | 8 | HMAC-SHA256 truncated to 8 B | AGREED (B3) |
| | **Total** | **40** | ≤ 48 B maximum (8 spare) | |

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 3.11 | Maximum size | 48 B data (radio header ≈43 B extra) | AGREED (B3); team must accept the change from 32 B | B3 3.1 |
| 3.12 | Intent message *(recommendation)* | Next 2 waypoints with times at 1–2 Hz: 4 ID + 2 seq + 2×(12 pos + 2 time) + 1 key + 8 tag = **43 B** (fits 48 B). B3's 3-waypoint version (58 B) does not | CHOSEN *(my calc)* | B3 Q16 |
| 3.13 | Message priority | State before intent before reports | AGREED (CL) | CL "Priority on the channel" |

## 4. Rates, latency and link-loss rules

**Conflict.** Update rate: B3 20–50 Hz near others, CL ≥ 5 Hz, POS GNSS 1–10 Hz, B1 tests 1/5/10 Hz. Latency: R11 / B3 10 ms one-way, CL 200 ms p95 end-to-end. The two latency numbers measure different things.

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 4.1 | State broadcast rate | **20 Hz** when a neighbour is within alert range, **1 Hz** beacon otherwise. The broadcast is the flight controller's fused EKF state (GNSS + IMU + barometer), so it is not limited by the GNSS rate | CHOSEN *(recommendation)* | B3 findings, R R11/R12 (ORCA ≥ 20 Hz) |
| 4.2 | GNSS receiver rate | ≥ 5 Hz (feeds the EKF) | CHOSEN *(recommendation)* | POS 1–10 Hz, CL ≥ 5 Hz |
| 4.3 | Link latency (radio, one way) | p95 ≤ 10 ms, packet delivery ≥ 95 % | AGREED (R11, B3) | R R11 |
| 4.4 | End-to-end data age (sensor → neighbour's use) | p95 ≤ **100 ms** | CHOSEN *(recommendation)*: 20 Hz interval 50 ms + link 10 ms + processing; well under CL's 200 ms | CL formula 2 |
| 4.5 | Neighbour silent | Extrapolate at constant velocity; silent **> 0.5 s** → non-cooperative (larger buffer, DAIDALUS) | CHOSEN: define by **time**, not cycles. B1's "2 cycles" is 0.1 s at 20 Hz (too short); CL's "3 cycles" is 0.6 s at 5 Hz; R uses 300–500 ms | B1, CL, R 3.1.4 |
| 4.6 | Own link lost: micro-drone demo | Land within 2 s | AGREED (R10, netted indoor area) | R R10 |
| 4.7 | Own link lost: outdoor operation | Drone-to-drone lost > 1 s: keep flying the receipt with enlarged buffers if sensors show no traffic, otherwise hover or climb to a free band. Centre link lost: continue the authorised receipt and land at the destination | CHOSEN (CL) — R10 is a demo safety rule, and B3 3.6 warns that land-on-loss lets a jammer ground drones | CL, B3 3.6 |
| 4.8 | Channel capacity | ≈59 drones at 20 Hz per channel, ideal; ≈30 realistic. 100-drone scenarios (R O5) need adaptive rates, range-limited neighbour sets and/or several channels | OPEN: measure | B3 3.3, R O5 |
| 4.9 | Range | Reliable ESP-NOW ≈55 m outdoors (B3); DMPC looks 20–60 m ahead, DAIDALUS hundreds of metres | OPEN: measure on our nodes | B3, open_issues #5 |

## 5. Positioning

**Conflict.** POS chose standard multi-constellation GNSS (≤ 8 m horizontal / ≤ 13 m vertical, 95 %, GPS service benchmark). CL and B1 assume σ = 1 m (placeholder 1 m typical / 5 m worst). R and the planner code already carry three profiles: UWB 2.5 m, RTK 6 m, standard GPS 25 m separation radius.

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 5.1 | Primary outdoor | Multi-constellation GNSS, **dual-frequency receiver**, fused with IMU and barometer in the flight controller's EKF; Galileo OSNMA where supported | AGREED (POS) + dual-frequency *(recommendation)* | POS ranking |
| 5.2 | Accuracy numbers to use | Planning: the **standard GPS profile (25 m radius)** for standard GNSS drones, RTK profile (6 m) for RTK-equipped ones. Tactical: σ = 3.3 m (≈ 8 m at 95 %) as the design value, **until** a typical/worst figure for the chosen receiver is sourced | CHOSEN *(recommendation)*; POS still needs to commit typical and worst numbers, as B1 asks | POS, R profiles, B1 interfaces |
| 5.3 | Altitude | Barometric altitude (EKF) for bands, not raw GNSS vertical (≤ 13 m at 95 %) | CHOSEN *(recommendation)* | POS, R D1 (larger vertical buffer) |
| 5.4 | Upgrade option | RTK / Network RTK for operators who need tight separation (cm-level, needs NTRIP) | AGREED (POS rank 3) | POS |
| 5.5 | Verification | Centre: cross-drone and ground-receiver consistency checks (≤ 500 ms freshness). On board: CL's speed-jump test (no sensor needed). The 3σ sensed-position test only where a sensor exists | AGREED (POS, CL) | POS, CL formula 7 |
| 5.6 | Indoor demo | UWB (Crazyflie LPS) or motion capture | AGREED (R) | R 3.3 |
| 5.7 | Relative error between nearby drones | Not covered. Errors of nearby GNSS receivers are partly shared, which may make the drone-to-drone error much smaller than 2 × the absolute error | OPEN: find a source or measure | — |
| 5.8 | Position report to centre | ≈628 B at 1 Hz over **cellular** (too big for one ESP-NOW frame) | AGREED (POS + B3 link roles) | POS workflow |

## 6. Security

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 6.1 | Drone-to-drone | HMAC-SHA256, 8 B tag, shared fleet key with key number, key in ESP32-S3 eFuse, replay check on timestamp + sequence | AGREED (B3 Part 3; supersedes CL's "tens of bytes") | B3 3.1–3.2 |
| 6.2 | ESP-NOW version | ≥ 2.5.2 (CVE-2024-42483 replay bug) | AGREED (B3) | B3 3.6 |
| 6.3 | Centre ↔ drone | Signed receipts and commands (R6); per-drone signatures are fine at this low rate | AGREED (R, B3) | R R6, B3 findings |
| 6.4 | Rejected | Ed25519 on every 20 Hz message (24 ms verify), ESP-NOW encryption (no broadcast), blockchain in flight | AGREED (B3) | B3 3.7 |
| 6.5 | Spoofed neighbours | On board: plausibility tests (CL formula 7). Centre: cross-checks (POS) | AGREED | CL, POS, B1 risks |
| 6.6 | Firmware tampering | Secure boot, flash encryption, debug ports disabled, signed updates | OPEN: not in any document | open_issues #18 |

## 7. Non-cooperative traffic and sensing

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 7.1 | Policy | No valid messages → non-cooperative: constant-velocity prediction, larger buffer, SkyMind drone does 100 % of the avoiding | AGREED (B1, CL) | B1 Q15–18 |
| 7.2 | Data sources | Remote ID (1 Hz), ground injection (R scope), ToF only as a last-resort trigger (~4 m ≈ 0.2 s at 20 m/s) | AGREED (R, CL) | R 1.3, CL |
| 7.3 | Detecting birds / non-broadcasting drones | No sensor chosen; CL assumes radar/camera for its 3σ test | OPEN | open_issues #8 |
| 7.4 | Manned aircraft | Always right of way; needs ADS-B In (B3 lists it as optional) | OPEN | B1, open_issues #7 |

## 8. Airspace and regulation

| # | Topic | Choice | Status | Basis |
|---|---|---|---|---|
| 8.1 | Ceiling | 120 m (UAE 400 ft) | AGREED (R) | R D2–D4 |
| 8.2 | Floor | 30 m (value TBD) | OPEN (R) | R 1.3. **SIM note:** scenario hct10 currently cruises at 20/25 m; raise to ≥ 30 m once the floor is fixed |
| 8.3 | 2.4 GHz power | Until TDRA answers, limit the ESP32-S3 to **10 mW e.i.r.p. (10 dBm)**, the stricter of the two readings | CHOSEN *(recommendation)*; question stays OPEN | B3 open risks |
| 8.4 | Which Remote ID / U-space rules apply | — | OPEN (B3) | B3 |

## 9. Ablation study parameters

Error model and formulas from CL; scenarios, metrics and seeds from B1. Sweep one factor at a time, others at the **nominal** value.

| Factor | Nominal (this file) | Sweep | Basis |
|---|---|---|---|
| Method | — | ORCA, DMPC (CV prediction), ORCA+CBF, DMPC+CBF, RMADER (sim only), DAIDALUS for non-cooperative | B1, CL; CBF on both ORCA and DMPC (B1 fairness) |
| Position error σ (horizontal) | 3.3 m (standard GNSS) | 0, 0.05 (RTK), 1, 3.3, 5 m | B1 0/1/3/5 + POS |
| Update rate | 20 Hz | 1, 5, 10, 20, 50 Hz | B1 + B3 + R11 |
| End-to-end latency | 100 ms | 0–1000 ms (exponential random part, CL E1) | CL, B1 |
| Packet loss | 5 % bursty (Gilbert–Elliott, CL E2) | 0–50 % + full outage | CL, B1 |
| Clock offset | 10 ms | 0–100 ms | CL |
| Spoofing | off | shift d_s sweep | CL E6 |
| Neighbours | — | up to the D3 density limit and 2× it; cap at nearest 10 converging | B1 Q25 |
| Scenarios | — | head-on, 90°/45° crossing, overtaking, dense cluster, non-cooperative intruder, fast vs slow, manned intrusion; plus real-map runs (SIM hct10) | B1 |
| Seeds | 30 per cell | 100 for the final two | B1, CL |
| Simulator step | 0.01 s + closest-approach check between steps | — | CL E7 |

**Pass criteria** (CL, to agree with the supervisor): 0 loss-of-separation events at nominal; ≤ 1 % of runs at stress, none below half the D1 ellipsoid; p95 compute < one cycle; solver failure < 1 % of cycles at nominal.

**Statistics** (B1, CL): 30 clean runs still allow up to an 11 % failure rate (95 % Wilson); a claim below 1 in 10,000 needs ≈ 30,000 clean encounters.

### What the chosen values imply *(my calc, CL error budget)*

Δr = 2 × 2.45σ + v_rel (τ + 1/f + δ) + ½ a_max (τ + 1/f)², with v_rel = 20 m/s, a_max = 5 m/s², δ = 10 ms:

| Case | σ | τ | f | Position | Data age | Manoeuvre | **Δr** |
|---|---|---|---|---|---|---|---|
| CL nominal | 1 m | 200 ms | 5 Hz | 4.9 | 8.2 | 0.4 | **13.5 m** |
| This file, standard GNSS | 3.3 m | 100 ms | 20 Hz | 16.2 | 3.2 | 0.06 | **19.4 m** |
| This file, RTK | 0.05 m | 100 ms | 20 Hz | 0.25 | 3.2 | 0.06 | **3.5 m** |
| R11 link only (no processing) | 1 m | 10 ms | 20 Hz | 4.9 | 1.4 | 0.01 | **6.3 m** |

With a fast link, **positioning dominates the tactical margin**. Standard GNSS needs ≈ 19 m, consistent with the planner's 25 m standard-GPS separation radius. RTK brings it down to a few metres. The relative-error question (5.7) could change the GNSS row a lot.

## 10. Open questions for the team

1. Accept the 48 B maximum (B3) and the 40 B layout with position uncertainty (3.8) and GNSS time (3.4)?
2. Does POS commit typical and worst accuracy for a named receiver (B1 asks for both)?
3. Outdoor link-loss behaviour (4.7) versus R10 (demo only)?
4. Is a Pi-class companion in budget if DMPC/CBF win (R budget is ≈ 680 AED for the demo)?
5. Floor height (8.2) and 2.4 GHz power limit (8.3).
6. Sensor for non-broadcasting obstacles (7.3) and ADS-B In (7.4).
7. Firmware security (6.6).
8. When does the R12 50 ms timer stop: detection or manoeuvre start? (B3)

## Change log

| Date | Change | By |
|---|---|---|
| 2026-12-09 | First version from R v4, B1, B3 (Part 3), CL, POS and SIM | Claude |
