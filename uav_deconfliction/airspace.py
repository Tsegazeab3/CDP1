"""Shared airspace foundations used by every strategic planner (Phase 1, Step 1).

One place for the rules all algorithms must share, so comparisons are fair
(see DECISION_LOG.md):

- D1  Thrust-based ellipsoidal separation, larger below a drone (downwash).
- D2-D4  Altitude bands between a floor and the legal ceiling, with
  layer-transition events.
- D7  Per-drone physical and kinodynamic limits (registered models, D18).
- D12  One metrics engine: ground delay, hover, extra flight time, energy,
  battery check and separation violations.

Coordinates follow the rest of the code base: NED, so altitude = -z.

Model constants marked PLACEHOLDER are rough engineering values chosen so the
framework runs end to end; they should be replaced with values from the
literature or measurements before quantitative claims are made.
"""

from __future__ import annotations

import dataclasses
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from drone_models import DRONE_CLASSES, DRONE_MODELS, DroneClass, PhysicalSpec, drag_accel_coeff

G = 9.81  # m/s^2
RHO_AIR = 1.225  # kg/m^3, sea level

# -----------------------------------------------------------------------------
# Downwash model (D1)
# -----------------------------------------------------------------------------
# Induced velocity at the rotor disk from momentum theory:
#     v_h = sqrt(T / (2 * rho * A)),  T = m * g in hover.
# Far below the drone the combined rotor flow behaves like a turbulent round
# jet [Kiran25]; its centreline velocity decays roughly as
#     u(z) ~= JET_DECAY_K * v_h * D_eff / z,
# with D_eff the diameter of a single disk of the same total area.
# The wake is "dangerous" until u(z) drops below DOWNWASH_V_THRESHOLD, so
#     wake_length = JET_DECAY_K * D_eff * v_h / DOWNWASH_V_THRESHOLD,
# but never shorter than the near-field region (JET_NEAR_FIELD_D * D_eff).
JET_DECAY_K = 6.0  # PLACEHOLDER: textbook round-jet decay constant (~5-6).
JET_NEAR_FIELD_D = 2.5  # jet-like beyond ~2.5 drone diameters [Kiran25].
# PLACEHOLDER: calibrated so a Crazyflie (33 g, 4 x 46 mm props) gets
# ~0.6 m of vertical separation, matching [Preiss17] (r_z = 0.3 m).
DOWNWASH_V_THRESHOLD = 4.0  # m/s

# -----------------------------------------------------------------------------
# Energy model (D12)
# -----------------------------------------------------------------------------
# Published multirotor energy models disagree by 3-5x [EnergyBench21], so hover
# power comes from each model's datasheet (battery / rated hover endurance, D18);
# momentum theory only scales it with payload. Drag (the same per-model drag the
# planners and the simulator use, D19), acceleration and climb are added on top
# with the efficiency below.
POWER_EFFICIENCY = 0.70  # PLACEHOLDER: figure of merit x motor/ESC efficiency.
BATTERY_RESERVE_FRACTION = 0.20  # keep 20 % of capacity in reserve.

# -----------------------------------------------------------------------------
# Metrics thresholds
# -----------------------------------------------------------------------------
HOVER_SPEED_MS = 0.5  # airborne and slower than this = hovering
DEPARTURE_MOVE_M = 0.5  # moved this far from the pad = departed


# =============================================================================
# Physical specs and separation
# =============================================================================

# Drone data comes from the registration dataset (drone_models.py, D18).
# PHYSICAL_SPECS is keyed by model id or class name (class = its reference model).
PHYSICAL_SPECS = DRONE_CLASSES

# Reference airframe used to check the downwash calibration against [Preiss17].
CRAZYFLIE_SPEC = DRONE_MODELS["bitcraze_crazyflie_2_1"]


def induced_velocity(spec: PhysicalSpec, payload_kg: float = 0.0) -> float:
    """Hover induced velocity v_h from momentum theory, in m/s."""
    thrust = (spec.empty_mass_kg + payload_kg) * G
    return math.sqrt(thrust / (2 * RHO_AIR * spec.disk_area_m2))


def downwash_length(spec: PhysicalSpec, payload_kg: float = 0.0) -> float:
    """Length of the hazardous wake below a hovering drone, in metres."""
    d_eff = spec.equivalent_diameter_m
    jet = JET_DECAY_K * d_eff * induced_velocity(spec, payload_kg) / DOWNWASH_V_THRESHOLD
    return max(JET_NEAR_FIELD_D * d_eff, jet)


@dataclasses.dataclass(frozen=True)
class SeparationMatrices:
    """Pairwise separation requirements for a fleet (D1).

    The separation volume between drones i and j is an axis-aligned
    ellipsoid: horizontal semi-axis ``horizontal[i, j]`` and vertical
    semi-axis ``vertical_upper[u, l]`` where u is the higher drone and l the
    lower one. ``vertical_upper`` is not symmetric: the upper drone's wake sets
    the gap. Two drones are in conflict when
        (d_h / horizontal)^2 + (d_z / vertical)^2 < 1.
    """

    horizontal: np.ndarray  # (N, N), symmetric
    vertical_upper: np.ndarray  # (N, N), [upper, lower]

    def vertical(self, i: int, j: int, alt_i: float, alt_j: float) -> float:
        """Vertical semi-axis for the pair given their altitudes."""
        return self.vertical_upper[i, j] if alt_i >= alt_j else self.vertical_upper[j, i]


def separation_matrices(
    classes: Sequence[str],
    physical_radii: Sequence[float],
    sensor_radius_m: float,
    sensor_vertical_factor: float = 1.5,
    payloads_kg: Optional[Sequence[float]] = None,
    margin_m: float = 0.0,
) -> SeparationMatrices:
    """Builds the pairwise ellipsoid semi-axes for a fleet.

    horizontal(i, j)  = sensor buffer + r_i + r_j
    vertical(u above l) = sensor buffer * vertical factor + r_u + r_l
                          + downwash length of u

    Args:
        classes: Drone class name per drone (keys of PHYSICAL_SPECS).
        physical_radii: Body radius per drone, including rotors.
        sensor_radius_m: Horizontal buffer from navigation error (R_safe).
        sensor_vertical_factor: Vertical error is larger than horizontal for
            GNSS; PLACEHOLDER 1.5x.
        payloads_kg: Payload per drone (adds thrust, so longer wake).
        margin_m: Extra planning margin added to both semi-axes.
    """
    n = len(classes)
    payloads = list(payloads_kg) if payloads_kg is not None else [0.0] * n
    r = np.asarray(physical_radii, dtype=float)
    wake = np.array(
        [downwash_length(PHYSICAL_SPECS[c], p) for c, p in zip(classes, payloads)]
    )
    pair_r = r[:, None] + r[None, :]
    horizontal = sensor_radius_m + pair_r + margin_m
    vertical_upper = sensor_radius_m * sensor_vertical_factor + pair_r + wake[:, None] + margin_m
    return SeparationMatrices(horizontal=horizontal, vertical_upper=vertical_upper)


def ellipsoid_norm(
    rel: np.ndarray, horizontal: np.ndarray, vertical: np.ndarray
) -> np.ndarray:
    """Normalised separation: < 1 means inside the separation volume.

    Args:
        rel: Relative positions (..., 3) in NED.
        horizontal, vertical: Semi-axes broadcastable to rel[..., 0].
    """
    dh2 = rel[..., 0] ** 2 + rel[..., 1] ** 2
    dz2 = rel[..., 2] ** 2
    return np.sqrt(dh2 / horizontal**2 + dz2 / vertical**2)


def swept_ellipsoid_norm(
    rel0: np.ndarray, rel1: np.ndarray, horizontal: np.ndarray, vertical: np.ndarray
) -> np.ndarray:
    """Minimum normalised separation while moving linearly from rel0 to rel1.

    Scaling each axis by its semi-axis turns the ellipsoid into a unit sphere,
    so the closest approach of a straight segment has a closed form. This
    avoids fast drones "tunnelling" through each other between samples.
    """
    s0 = np.stack(
        [rel0[..., 0] / horizontal, rel0[..., 1] / horizontal, rel0[..., 2] / vertical], -1
    )
    s1 = np.stack(
        [rel1[..., 0] / horizontal, rel1[..., 1] / horizontal, rel1[..., 2] / vertical], -1
    )
    v = s1 - s0
    vv = np.sum(v * v, axis=-1)
    tau = np.where(vv > 1e-12, -np.sum(s0 * v, axis=-1) / np.maximum(vv, 1e-12), 0.0)
    tau = np.clip(tau, 0.0, 1.0)
    closest = s0 + tau[..., None] * v
    return np.linalg.norm(closest, axis=-1)


# =============================================================================
# Altitude bands (D2-D4)
# =============================================================================

@dataclasses.dataclass(frozen=True)
class AirspaceConfig:
    """Vertical structure of the airspace.

    Attributes:
        floor_m: Lowest cruise altitude (PLACEHOLDER; open decision in D4).
        ceiling_m: Legal ceiling, ~120 m AGL (400 ft) in the UAE (to verify).
        band_thickness_m: Thickness of each band; None derives it from the
            fleet's largest vertical separation.
    """

    floor_m: float = 30.0
    ceiling_m: float = 120.0
    band_thickness_m: Optional[float] = None


def make_bands(config: AirspaceConfig, sep: Optional[SeparationMatrices] = None) -> List[Tuple[float, float]]:
    """Splits [floor, ceiling] into bands; the top band absorbs the remainder."""
    thickness = config.band_thickness_m
    if thickness is None:
        if sep is None:
            raise ValueError("band_thickness_m or separation matrices required")
        thickness = float(np.max(sep.vertical_upper))
    span = config.ceiling_m - config.floor_m
    count = max(1, int(span // thickness))
    edges = [config.floor_m + k * thickness for k in range(count)] + [config.ceiling_m]
    return [(edges[k], edges[k + 1]) for k in range(count)]


def band_index(altitude_m: float, bands: Sequence[Tuple[float, float]]) -> int:
    """Band containing the altitude, or -1 if outside the managed airspace."""
    for k, (lo, hi) in enumerate(bands):
        if lo <= altitude_m < hi or (k == len(bands) - 1 and altitude_m == hi):
            return k
    return -1


# =============================================================================
# Energy (D12)
# =============================================================================

def hover_power_w(spec: PhysicalSpec, payload_kg: float = 0.0) -> float:
    """Electrical hover power in watts.

    The datasheet sets it at empty mass (battery / rated hover endurance);
    momentum theory (hover power ~ thrust^1.5) scales it with payload.
    """
    rated = spec.battery_capacity_wh / (spec.nominal_hover_endurance_min / 60.0)
    return rated * ((spec.empty_mass_kg + payload_kg) / spec.empty_mass_kg) ** 1.5


def flight_power_w(
    spec: DroneClass,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    payload_kg: float = 0.0,
) -> np.ndarray:
    """Electrical power along a trajectory, in watts (NED vectors, shape (T, 3)).

    hover power + parasitic drag + kinetic energy gain + climbing.
    """
    mass = spec.empty_mass_kg + payload_kg
    speed = np.linalg.norm(velocity, axis=-1)
    drag = spec.drag_force_coeff * speed**3
    kinetic = np.maximum(0.0, mass * np.sum(acceleration * velocity, axis=-1))
    climb = np.maximum(0.0, mass * G * (-velocity[:, 2]))  # NED: up is -z
    return hover_power_w(spec, payload_kg) + (drag + kinetic + climb) / POWER_EFFICIENCY


# =============================================================================
# Metrics engine (D12, round 1: measure only)
# =============================================================================

@dataclasses.dataclass
class DroneMetrics:
    """Per-drone outcome. Times in seconds, energy in Wh.

    total_delay = ground_delay + hover_time + extra_flight_time
                = arrival time - straight-line time at max speed.
    """

    drone: int
    drone_class: str
    reached_goal: bool
    ground_delay_s: float
    hover_time_s: float
    extra_flight_time_s: float
    total_delay_s: float
    flight_time_s: float
    distance_m: float
    energy_wh: float
    battery_available_wh: float
    battery_ok: bool
    layer_transitions: List[dict]
    accel_limit_exceeded_s: float = 0.0  # time flying above the class accel limit


def min_transit_time(distance_m: float, v_max: float, a_max: float, drag_k: float = 0.0) -> float:
    """Lower bound on the time to reach the arrival-tolerance boundary.

    Starts from rest at full thrust and may cross the boundary at full speed,
    so it never overestimates the ideal time (delays are then never negative
    for a plan that respects the limits). With quadratic drag k (D19) the
    speed approaches the terminal speed v_t = sqrt(a_max / k) as
    v_t * tanh(a_max t / v_t), so d = (v_t^2 / a_max) * ln cosh(a_max t / v_t).
    """
    if distance_m <= 0:
        return 0.0
    if a_max <= 0 or not math.isfinite(a_max):
        return distance_m / v_max
    if drag_k > 0:
        v_t = math.sqrt(a_max / drag_k)
        if v_t <= v_max * (1 + 1e-9):  # drag-limited: never reaches v_max
            x = distance_m * a_max / v_t**2  # arccosh(e^x), stable for large x
            return v_t / a_max * (x + math.log1p(math.sqrt(-math.expm1(-2 * x))))
        t_cap = v_t / a_max * math.atanh(v_max / v_t)
        s_cap = v_t**2 / a_max * math.log(math.cosh(a_max * t_cap / v_t))
        if distance_m >= s_cap:
            return t_cap + (distance_m - s_cap) / v_max
        x = distance_m * a_max / v_t**2
        return v_t / a_max * (x + math.log1p(math.sqrt(-math.expm1(-2 * x))))
    if distance_m >= v_max**2 / (2 * a_max):  # reaches cruise speed
        return distance_m / v_max + v_max / (2 * a_max)
    return math.sqrt(2 * distance_m / a_max)


@dataclasses.dataclass
class FleetMetrics:
    """Fleet-level outcome of one plan."""

    drones: List[DroneMetrics]
    separation_violations: int  # pair-segments inside the ellipsoid
    min_separation_norm: float  # < 1 means a violation
    min_euclidean_separation_m: float
    bands: List[Tuple[float, float]]

    def summary(self) -> dict:
        """Aggregates for tables and the web UI.

        Delay and energy totals cover only drones that reached their goal; a
        drone that never arrives has no meaningful delay and is counted in
        ``not_reached`` instead.
        """
        all_drones = self.drones
        d = [m for m in all_drones if m.reached_goal]
        delays = [m.total_delay_s for m in d]
        return {
            "separation_violations": self.separation_violations,
            "min_separation_norm": round(self.min_separation_norm, 3),
            "min_euclidean_separation_m": round(self.min_euclidean_separation_m, 2),
            "reached_goal": len(d),
            "not_reached": len(all_drones) - len(d),
            "num_drones": len(all_drones),
            "total_delay_s": round(sum(delays), 2),
            "max_delay_s": round(max(delays), 2) if delays else 0.0,
            "ground_delay_s": round(sum(m.ground_delay_s for m in d), 2),
            "hover_time_s": round(sum(m.hover_time_s for m in d), 2),
            "extra_flight_time_s": round(sum(m.extra_flight_time_s for m in d), 2),
            "energy_wh": round(sum(m.energy_wh for m in d), 2),
            "battery_failures": sum(not m.battery_ok for m in all_drones),
            "layer_transitions": sum(len(m.layer_transitions) for m in all_drones),
            "accel_limit_exceeded_s": round(sum(m.accel_limit_exceeded_s for m in all_drones), 2),
            "num_bands": len(self.bands),
        }


def compute_fleet_metrics(
    trajectories: np.ndarray,
    dt: float,
    classes: Sequence[str],
    max_speeds: Sequence[float],
    physical_radii: Sequence[float],
    sensor_radius_m: float,
    goals: Optional[np.ndarray] = None,
    payloads_kg: Optional[Sequence[float]] = None,
    battery_soc: Optional[Sequence[float]] = None,
    arrival_tolerance_m: float = 5.0,
    airspace: Optional[AirspaceConfig] = None,
    sensor_vertical_factor: float = 1.5,
    max_accels: Optional[Sequence[float]] = None,
) -> FleetMetrics:
    """Measures a plan with the rules shared by all algorithms.

    Waiting at the start position before departure counts as ground delay
    (the drone is on its pad, motors off). After arrival the drone has
    landed. Only airborne drones are checked for separation.

    Args:
        trajectories: (T, N, 6) states [x, y, z, vx, vy, vz] in NED.
        dt: Time step in seconds.
        classes, max_speeds, physical_radii: Per-drone class data.
        sensor_radius_m: Horizontal navigation buffer (R_safe).
        goals: (N, >=3) goal positions; defaults to the final states.
        payloads_kg: Payload per drone; default 0.
        battery_soc: State of charge per drone in [0, 1]; default 1.
        arrival_tolerance_m: Distance to goal that counts as arrived.
        airspace: Band configuration; default AirspaceConfig().
        max_accels: Per-drone acceleration limits. Used for the ideal
            transit time and to flag plans that exceed the limit.
    """
    traj = np.asarray(trajectories, dtype=float)
    steps, n, _ = traj.shape
    pos, vel = traj[:, :, :3], traj[:, :, 3:6]
    goal_pos = np.asarray(goals, dtype=float)[:, :3] if goals is not None else pos[-1]
    payloads = list(payloads_kg) if payloads_kg is not None else [0.0] * n
    socs = list(battery_soc) if battery_soc is not None else [1.0] * n

    sep = separation_matrices(classes, physical_radii, sensor_radius_m, sensor_vertical_factor, payloads)
    bands = make_bands(airspace or AirspaceConfig(), sep)

    airborne = np.zeros((steps, n), dtype=bool)
    drones: List[DroneMetrics] = []
    for i in range(n):
        p, v = pos[:, i], vel[:, i]
        speed = np.linalg.norm(v, axis=-1)
        moved = (np.linalg.norm(p - p[0], axis=-1) > DEPARTURE_MOVE_M) | (speed > HOVER_SPEED_MS)
        # Departure time: the last sample at which the drone was still exactly
        # on its pad, before it clearly moved. A slow start can take several
        # samples to pass the thresholds, but it began when it left the pad.
        if moved.any():
            first = int(np.argmax(moved))
            on_pad = np.linalg.norm(p[: first + 1] - p[0], axis=-1) < 1e-6
            dep = int(np.nonzero(on_pad)[0].max())
        else:
            dep = steps
        already_at_goal = (not moved.any()) and (float(np.linalg.norm(p[0] - goal_pos[i])) <= arrival_tolerance_m)
        if already_at_goal:
            reached = True
            arr = 0
        else:
            at_goal = np.linalg.norm(p - goal_pos[i], axis=-1) <= arrival_tolerance_m
            at_goal[:dep] = False
            reached = bool(at_goal.any())
            arr = int(np.argmax(at_goal)) if reached else steps - 1
            if dep < steps:
                airborne[dep : arr + 1, i] = True

        fly = slice(dep, arr + 1) if dep < steps else slice(0, 0)
        hover = float(np.sum(speed[fly][1:-1] < HOVER_SPEED_MS) * dt) if dep < steps else 0.0
        ground = 0.0 if already_at_goal else (dep * dt if dep < steps else steps * dt)
        flight = (arr - dep) * dt if dep < steps else 0.0
        a_max = float(max_accels[i]) if max_accels is not None else math.inf
        v_max = max(float(max_speeds[i]), 1e-6)
        drag_k = drag_accel_coeff(v_max, a_max) if math.isfinite(a_max) else 0.0
        to_tolerance = max(0.0, float(np.linalg.norm(goal_pos[i] - p[0])) - arrival_tolerance_m)
        direct = min_transit_time(to_tolerance, v_max, a_max, drag_k)
        extra = flight - hover - direct
        total = ground + hover + extra
        dist = float(np.sum(np.linalg.norm(np.diff(p[fly], axis=0), axis=-1))) if dep < steps else 0.0

        spec = PHYSICAL_SPECS[classes[i]]
        over_accel = 0.0
        if dep < steps and arr > dep:
            acc = np.gradient(v[fly], dt, axis=0)
            power = flight_power_w(spec, v[fly], acc, payloads[i])
            energy = float(np.sum(power[:-1]) * dt / 3600.0)
            if math.isfinite(a_max):
                # The limit is on thrust: net acceleration plus the drag it
                # overcomes (D19). Finite differences; 10 % slack for sampling noise.
                v_mid = 0.5 * (v[fly][1:] + v[fly][:-1])
                thrust = np.diff(v[fly], axis=0) / dt + drag_k * np.linalg.norm(v_mid, axis=-1, keepdims=True) * v_mid
                over_accel = float(np.sum(np.linalg.norm(thrust, axis=-1) > 1.1 * a_max) * dt)
        else:
            energy = 0.0
        available = spec.battery_capacity_wh * socs[i] - BATTERY_RESERVE_FRACTION * spec.battery_capacity_wh

        transitions = []
        if dep < steps:
            prev = band_index(-p[dep, 2], bands)
            for k in range(dep + 1, arr + 1):
                b = band_index(-p[k, 2], bands)
                if b != prev:
                    transitions.append({"t": round(k * dt, 2), "from_band": prev, "to_band": b})
                    prev = b

        drones.append(
            DroneMetrics(
                drone=i, drone_class=classes[i], reached_goal=reached,
                ground_delay_s=round(ground, 3), hover_time_s=round(hover, 3),
                extra_flight_time_s=round(extra, 3), total_delay_s=round(total, 3),
                flight_time_s=round(flight, 3), distance_m=round(dist, 2),
                energy_wh=round(energy, 3), battery_available_wh=round(available, 2),
                battery_ok=energy <= available, layer_transitions=transitions,
                accel_limit_exceeded_s=round(over_accel, 3),
            )
        )

    # Pairwise swept-ellipsoid check over airborne segments.
    violations, min_norm, min_euc = 0, math.inf, math.inf
    for i in range(n):
        for j in range(i + 1, n):
            both = airborne[:-1, i] & airborne[:-1, j] & airborne[1:, i] & airborne[1:, j]
            if not both.any():
                continue
            rel = pos[:, i] - pos[:, j]
            alt_i, alt_j = -pos[:, i, 2], -pos[:, j, 2]
            vert = np.where(alt_i >= alt_j, sep.vertical_upper[i, j], sep.vertical_upper[j, i])[:-1]
            norms = swept_ellipsoid_norm(rel[:-1], rel[1:], sep.horizontal[i, j], vert)[both]
            violations += int(np.sum(norms < 1.0))
            min_norm = min(min_norm, float(norms.min()))
            min_euc = min(min_euc, float(np.linalg.norm(rel[:-1][both], axis=-1).min()))

    return FleetMetrics(
        drones=drones,
        separation_violations=violations,
        min_separation_norm=min_norm if min_norm != math.inf else float("inf"),
        min_euclidean_separation_m=min_euc if min_euc != math.inf else float("inf"),
        bands=bands,
    )
