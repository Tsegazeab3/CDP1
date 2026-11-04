# Pre-Flight Drone Registration System & Airframe Dataset

This module provides the **Pre-Flight Drone Registration Framework** for the CDP1 Strategic 4D UTM Airspace Management System, implementing the specifications established in **Decision D13 & D14** (referencing **EU 2021/664 Art. 6**, **UAE GCAA CAR Part IV**, and **ASTM F3548-21**).

---

## 1. What Pre-Flight Registration Looks Like

In standard U-space architecture, drone registration is divided into two distinct scopes:

```mermaid
flowchart TD
    subgraph Registry ["One-Time Static Registration (Server-side)"]
        A["Drone ID & Operator ID"]
        B["Airframe Specs: Mass, Rotors, Battery, Kinodynamics"]
        C["Sensor Profile: UWB / RTK-GPS / STD-GPS"]
    end

    subgraph PerFlight ["Per-Flight Dynamic Request (Automated)"]
        D["User selects: Start, Destination, Drone ID"]
        E["Drone automatically transmits: Battery SoC, Payload Mass, Time"]
    end

    subgraph ServerPlanning ["Strategic Deconfliction Engine"]
        F["Look up static specs from Registry"]
        G["Check battery feasibility (Energy model)"]
        H["Plan conflict-free 4D trajectory (D4ORM/SIPP/MPPI)"]
        I["Issue Tamper-Evident Flight Receipt"]
    end

    Registry --> ServerPlanning
    PerFlight --> ServerPlanning
```

1. **One-Time Registration:**
   The operator registers the drone once into the UTM system. This stores static physical properties (mass, rotor dimensions, battery capacity, sensor accuracy, kinodynamic limits).
2. **Pulling Specifications:**
   Operators do not need to manually calculate rotor disk areas or find obscure motor limits. By selecting their commercial model from the **Specifications Dataset**, all physics and flight envelope parameters are automatically populated.
3. **Automated Per-Flight Dispatch:**
   When scheduling a flight, the operator only specifies **start and destination**. The UTM server pulls the drone's registered specifications, receives dynamic telemetry (current battery charge, payload weight), runs strategic 4D deconfliction, and issues a flight authorization receipt.

---

## 2. Directory Structure

| File | Description |
|---|---|
| [`drone_specs_dataset.py`](file:///home/t/Downloads/courses/CDP1/pre-flight_registration/drone_specs_dataset.py) | Python specification dataset (`DRONE_SPECIFICATIONS_DATASET`) and lookup dictionary API |
| [`drone_specs_dataset.json`](file:///home/t/Downloads/courses/CDP1/pre-flight_registration/drone_specs_dataset.json) | Exported JSON dataset for web frontends, REST APIs, or external simulators |
| [`registration_form_template.json`](file:///home/t/Downloads/courses/CDP1/pre-flight_registration/registration_form_template.json) | Standard JSON Schema defining all registration fields, validation rules, and units |
| [`registration_form_template.yaml`](file:///home/t/Downloads/courses/CDP1/pre-flight_registration/registration_form_template.yaml) | Human-readable YAML template ready to fill or customize |
| [`registration_form.html`](file:///home/t/Downloads/courses/CDP1/pre-flight_registration/registration_form.html) | Interactive web form that dynamically auto-populates fields upon selecting a model |
| [`test_registration.py`](file:///home/t/Downloads/courses/CDP1/pre-flight_registration/test_registration.py) | Unit test suite verifying physical plausibility and registration generation |

---

## 3. Real-World Drone Specifications Dataset

The dataset incorporates 14 real-world production and academic multirotors:

| Drone Model | Manufacturer | Class | Empty Mass (kg) | Rotors & Propeller | Battery (Wh) | Max Speed (m/s) | Default Sensor |
|---|---|---|---|---|---|---|---|
| **Bitcraze Crazyflie 2.1+** | Bitcraze | `MICRO` | 0.033 | 4 × 46 mm | 0.925 Wh | 8.0 m/s | `UWB` |
| **LiteWing ESP32-S3** | Open-Hardware | `MICRO` | 0.038 | 4 × 46 mm | 1.30 Wh | 7.0 m/s | `UWB` |
| **DJI Mini 4 Pro** | DJI | `SCOUT` | 0.249 | 4 × 120 mm | 18.96 Wh | 16.0 m/s | `STD_GPS` |
| **DJI Mavic 3 Enterprise** | DJI | `SCOUT` | 0.915 | 4 × 239 mm | 77.0 Wh | 21.0 m/s | `RTK_GPS` |
| **Skydio X2E** | Skydio | `SCOUT` | 1.325 | 4 × 254 mm | 93.0 Wh | 16.0 m/s | `RTK_GPS` |
| **Autel EVO II Pro V3** | Autel | `SCOUT` | 1.191 | 4 × 230 mm | 82.0 Wh | 20.0 m/s | `RTK_GPS` |
| **DJI Matrice 350 RTK** | DJI | `COURIER` | 6.470 | 4 × 533 mm | 526.4 Wh | 23.0 m/s | `RTK_GPS` |
| **DJI Inspire 3** | DJI | `COURIER` | 3.995 | 4 × 432 mm | 197.6 Wh | 26.0 m/s | `RTK_GPS` |
| **Freefly Astro** | Freefly | `COURIER` | 3.130 | 4 × 533 mm | 340.0 Wh | 18.0 m/s | `RTK_GPS` |
| **Yuneec H520E** | Yuneec | `COURIER` | 1.860 | 6 × 254 mm | 97.0 Wh | 15.0 m/s | `RTK_GPS` |
| **Freefly Alta X** | Freefly | `HEAVY_LIFT` | 10.800 | 4 × 838 mm | 1800.0 Wh | 27.0 m/s | `RTK_GPS` |
| **DJI FlyCart 30** | DJI | `HEAVY_LIFT` | 65.000 | 8 × 1375 mm | 3968.8 Wh | 20.0 m/s | `RTK_GPS` |
| **Harris Carrier H6** | Harris Aerial | `HEAVY_LIFT` | 14.500 | 6 × 711 mm | 2200.0 Wh | 16.0 m/s | `RTK_GPS` |
| **Gryphon Dynamics GD-X8** | Gryphon | `HEAVY_LIFT` | 15.000 | 8 × 762 mm | 2500.0 Wh | 18.0 m/s | `RTK_GPS` |

---

## 4. How to Pull Specifications in Python

You can easily query and pull specs into any planner, script, or test:

```python
from pre_flight_registration.drone_specs_dataset import (
    get_drone_spec,
    pull_spec_dictionary,
    create_preflight_registration,
    list_available_models,
)

# 1. List available models
print(list_available_models(drone_class="COURIER"))
# Output: ['dji_matrice_350_rtk', 'dji_inspire_3', 'freefly_astro', 'yuneec_h520e']

# 2. Pull specifications for a model
spec = get_drone_spec("dji_matrice_350_rtk")
print(f"Empty Mass: {spec.empty_mass_kg} kg")
print(f"Total Rotor Disk Area: {spec.disk_area_m2:.3f} m²")
print(f"Battery Energy: {spec.battery_capacity_wh} Wh")
print(f"Max Speed: {spec.max_speed_ms} m/s")

# 3. Pull as raw dictionary
m350_dict = pull_spec_dictionary("dji_matrice_350_rtk")

# 4. Generate a registered drone record for U-space
registration_record = create_preflight_registration(
    drone_id="ARE-DXB-UAV-001",
    operator_id="ARE-GCAA-OP-7749",
    model_key="dji_matrice_350_rtk",
    sensor_profile="RTK_GPS",
)
```

---

## 5. Using the Interactive Registration Web Form

Open [`registration_form.html`](file:///home/t/Downloads/courses/CDP1/pre-flight_registration/registration_form.html) in any browser.

* Select any drone model from the dropdown.
* The form instantly populates all technical specifications (mass, rotor dimensions, battery energy, kinodynamics, default sensor).
* Review or modify values, then click **Generate Registration Record** to view, copy, or download the validated JSON payload.
