"""Registered drone models used by every planner and the flight deck (D7, D14, D18).

All values come from the pre-flight registration dataset
(`pre-flight_registration/drone_specs_dataset.json`, manufacturer datasheets).
Nothing here is a placeholder: change a drone by editing the JSON.

A drone is looked up by its model id (e.g. "dji_matrice_350_rtk"). The class
names SCOUT / COURIER / HEAVY_LIFT / MICRO also work as keys and resolve to the
reference model the dataset names for that class, so older code and tests that
plan "a COURIER" keep working with real data.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Dict

DATASET_PATH = Path(__file__).resolve().parent.parent / "pre-flight_registration" / "drone_specs_dataset.json"

# Reference model per class, as named in the dataset's own notes
# ("gold standard micro-UAV benchmark", "baseline SCOUT reference",
# "benchmark COURIER multirotor", "heavy quadcopter reference").
CLASS_REFERENCE_MODELS: Dict[str, str] = {
    "MICRO": "bitcraze_crazyflie_2_1",
    "SCOUT": "dji_mavic_3_enterprise",
    "COURIER": "dji_matrice_350_rtk",
    "HEAVY_LIFT": "freefly_alta_x",
}

# Display colour per class (flight deck badges only).
CLASS_COLORS: Dict[str, str] = {
    "MICRO": "#a855f7",
    "SCOUT": "#00e5ff",
    "COURIER": "#10b981",
    "HEAVY_LIFT": "#f97316",
}


def drag_accel_coeff(max_speed_ms, max_accel_ms2):
    """Quadratic drag per unit mass k (1/m): drag deceleration = k * |v| * v (D19).

    The registered top speed is taken as drag-limited: there drag uses the
    whole registered acceleration, so k = a_max / v_max^2. If a top speed is a
    software cap, real drag is lower, so this errs on the safe side. Works on
    scalars and numpy arrays.
    """
    return max_accel_ms2 / max_speed_ms**2


@dataclasses.dataclass(frozen=True)
class PhysicalSpec:
    """Physical data the airspace model needs (downwash, hover power, battery).

    Attributes:
        empty_mass_kg: Take-off mass without payload.
        rotor_count: Number of rotors.
        rotor_diameter_m: Diameter of one rotor.
        battery_capacity_wh: Usable battery capacity at 100 % charge.
        max_climb_ms: Maximum climb rate.
        nominal_hover_endurance_min: Manufacturer-rated hover endurance, no payload.
    """

    empty_mass_kg: float
    rotor_count: int
    rotor_diameter_m: float
    battery_capacity_wh: float
    max_climb_ms: float
    nominal_hover_endurance_min: float

    @property
    def disk_area_m2(self) -> float:
        """Total rotor disk area."""
        return self.rotor_count * math.pi * (self.rotor_diameter_m / 2) ** 2

    @property
    def equivalent_diameter_m(self) -> float:
        """Diameter of one disk with the same total area."""
        return math.sqrt(4 * self.disk_area_m2 / math.pi)


@dataclasses.dataclass(frozen=True)
class DroneClass(PhysicalSpec):
    """One registered drone model: physical data plus kinodynamic limits."""

    model_id: str
    name: str
    manufacturer: str
    drone_class: str
    max_speed_ms: float
    max_accel_ms2: float
    max_descent_ms: float
    physical_radius_m: float
    payload_capacity_kg: float
    mtow_kg: float
    default_sensor_profile: str
    color_hex: str

    @property
    def max_vertical_speed_ms(self) -> float:
        """Vertical speed limit for planners, which use one limit for both directions."""
        return min(self.max_climb_ms, self.max_descent_ms)

    @property
    def drag_accel_coeff(self) -> float:
        """Quadratic drag per unit mass k (1/m); see drag_accel_coeff()."""
        return drag_accel_coeff(self.max_speed_ms, self.max_accel_ms2)

    @property
    def drag_force_coeff(self) -> float:
        """Drag force coefficient (N s^2/m^2): drag force = coeff * v^2."""
        return self.empty_mass_kg * self.drag_accel_coeff


def _load(path: Path) -> Dict[str, DroneClass]:
    with open(path, encoding="utf8") as f:
        raw = json.load(f)
    return {
        model_id: DroneClass(
            empty_mass_kg=r["empty_mass_kg"],
            rotor_count=r["rotor_count"],
            rotor_diameter_m=r["rotor_diameter_m"],
            battery_capacity_wh=r["battery_capacity_wh"],
            max_climb_ms=r["max_climb_ms"],
            nominal_hover_endurance_min=r["nominal_hover_endurance_min"],
            model_id=model_id,
            name=r["model_name"],
            manufacturer=r["manufacturer"],
            drone_class=r["drone_class"],
            max_speed_ms=r["max_speed_ms"],
            max_accel_ms2=r["max_accel_ms2"],
            max_descent_ms=r["max_descent_ms"],
            physical_radius_m=r["physical_radius_m"],
            payload_capacity_kg=r["payload_capacity_kg"],
            mtow_kg=r["mtow_kg"],
            default_sensor_profile=r["default_sensor_profile"],
            color_hex=CLASS_COLORS[r["drone_class"]],
        )
        for model_id, r in raw.items()
    }


# The 14 registered models, keyed by model id.
DRONE_MODELS: Dict[str, DroneClass] = _load(DATASET_PATH)

# What planners look up: every model id, plus each class name -> its reference model.
DRONE_CLASSES: Dict[str, DroneClass] = {
    **DRONE_MODELS,
    **{cls: DRONE_MODELS[model_id] for cls, model_id in CLASS_REFERENCE_MODELS.items()},
}
