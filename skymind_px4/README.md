# SkyMind on PX4: simulation stream (Ferhan Ibrahim Jemal)

This folder adds the **SkyMind simulation stream** to the group repository. In it, the real PX4 autopilot flies simulated x500 drones in Gazebo, and my SkyMind controller commands them through ROS 2. It reuses the group's work where it fits (planners as receipts, ORCA, quadcopter physics) and does not change any group file.

**Everything here runs in simulation** (PX4 v1.18 SITL, Gazebo Harmonic, ROS 2 Jazzy). No real drones were flown. The evidence for every result (flight logs, Gazebo ground truth, QGroundControl and Gazebo videos) is in my 10 log books (log books 4–10).

## What is in it

| Part | Files | What it does |
|---|---|---|
| SkyMind controller | `skymind_controller.py`, `cpa_math.py`, `tactical_n.py`, `skymind_logger.py`, `mixed_traffic.py` | Flies 2–6 PX4 drones in Offboard mode through safety gates. Operator authorisation (typed `FLY`), pre-flight and frame checks, and a critical-separation abort that lands every drone. |
| Tactical layer | `cpa_math.py`, `tactical_n.py` | Predicts conflicts with the closest point of approach (CPA). Resolves them sideways at the same altitude, independently of the route, using a right-hand rule for N drones. |
| Plan following | `skymind_controller.py --plan`, `tools/group_plan_export.py` | Exports the group's planners (straight, FCFS, SIPP, D4ORM) as 4-D receipts and flies them on PX4 in time. |
| Platform | `platform/skymind_fas.py` | Flight authorisation. A request (drone, start, destination) gets a signed receipt (group SIPP), which is then flown on PX4. |
| SkyMind Order | `order/` | Customer website, central management (assignment, pad reservation, HMAC-signed receipts) and dispatcher page. Runs a 16-drone city fleet (group physics + group ORCA + SkyMind priority) or the PX4 drones. Includes chaos tests (GPS spoofing with an integrity check, land-all, central failure with hold/V2V fallback), a real Ras Al Khaimah district (OpenStreetMap buildings) and the ambulance-mode experiment. |
| Fleet studies | `scoreboard/` | Fleet scoreboard (2–20 drones), chaos city, and a PX4-like simulator from Gazebo's x500 model. |
| Test bench | `scripts/sitl_launch.sh` and the other `scripts/` | Starts the XRCE-DDS agent, Gazebo, N PX4 instances and QGroundControl, plus the flight campaigns. |
| Measurement | `tools/` | Gazebo ground-truth monitor, independent monitor, run analysis, flight media capture, demo video builders. |
| SkyMind UTM | `utm/` | Airspace management for Ras Al Khaimah with three roles (authority, operator, customer). Flight requests become Ed25519-signed receipts, there is a hash-chained audit log, and live amendments (zones, holds) are pushed to six PX4 drones in Gazebo by the fleet service, which includes the tactical layer. |
| Tests | `tests/`, `order/tests/` | 231 controller tests (unit, software-in-the-loop, 2/4/6-drone) and 14 order-platform tests. |

## Key results (Gazebo ground truth, closest pair of drones)

| Case | Without SkyMind | With SkyMind |
|---|---|---|
| 2 drones, designed collision course | 0.42 m | 3.88 m (repeats 3.47 / 3.65 / 3.55 m) |
| 4 PX4 drones (x4, right-hand rule) | 0.19 m | 4.46 / 4.49 / 4.45 m |
| 6 PX4 drones (hexagon) | 0.26 m (collision) | 3.73 / 3.87 m |
| Website order → 2 PX4 drones, crossing routes | – | 3.94 m, both delivered |
| 16-drone city with chaos (GPS spoofing, central failure) | 0.10–0.21 m | 2.5–3.5 m |

**Known limits** (recorded in log book 10):
- **12-drone mixed fleet:** the pairwise sidestep saturates (0.32 m, aborted).
- **Frozen GPS on PX4:** this is invisible to SkyMind, which only sees PX4's estimate.
- **First PX4 launch after a run:** it often fails.

## Running

- **Environment:** ROS 2 Jazzy, PX4-Autopilot v1.18 SITL, the Micro XRCE-DDS agent, `px4_msgs` and Gazebo Harmonic. The city and order tools use the group's environment (`uav_deconfliction`, Python-RVO2).
- **Paths:** the scripts expect the group repository at `~/cdp1_group` and write their results under `~/skymind_recovery`. Adjust these paths at the top of each script.
- **Commands:**

```bash
# controller tests (ROS 2 sourced)
python3 -m pytest skymind_px4/tests -q
# order website + dispatcher (city fleet)
env -u PYTHONPATH ~/cdp1_group/.venv/bin/python skymind_px4/order/skymind_order.py --port 8095
```

No flight arms without the operator typing `FLY` at the prompt.

## SkyMind UTM (`utm/`)

Runs on the same environment, on Ubuntu 24.04. Setup is one time: it copies the Gazebo world `skymind_rak.sdf` into PX4, installs the Python libraries into `utm/vendor` and runs the 43 tests.

```bash
cd skymind_px4/utm && ./setup.sh            # PX4_DIR / SKYMIND_ROS_WS if not ~/PX4-Autopilot, ~/skymind_ws
sim/sim.sh start --gui                      # Gazebo + six PX4 x500 on their home pads (--qgc: QGroundControl)
sim/services.sh start --demo-ctl /tmp/ctl.json   # UTM server + fleet service, on the simulation clock
# open http://127.0.0.1:8800 ; accounts in utm/data/initial_credentials.txt (made on the first start)
python3 sim/scenario.py --ctl /tmp/ctl.json  # demo: order, rogue, late, zone, hold, close (or --step <name>)
sim/services.sh stop && sim/sim.sh stop
```

The fleet service arms and flies drones only for flights the UTM has approved (signed receipt). The database, keys and passwords are created on each PC and are not included here.

## Authorship and AI use

The code in this folder is my part of the SkyMind project. I used an AI assistant (Claude) as a tool to help write code, run the simulations and analyse results. I directed the work, made the design decisions (for example, two layers and horizontal-only avoidance), authorised every flight and checked the results. The group's components that I reuse are credited above and stay in their own folders.
