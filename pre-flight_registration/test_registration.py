#!/usr/bin/env python3
"""Test suite and demonstration script for the Pre-Flight Drone Registration dataset."""

import sys
import os
import unittest

# Ensure workspace root and pre-flight_registration are on python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from drone_specs_dataset import (
    DRONE_SPECIFICATIONS_DATASET,
    get_drone_spec,
    list_available_models,
    pull_spec_dictionary,
    create_preflight_registration,
)


class TestDroneSpecsDataset(unittest.TestCase):
    """Validate physical plausibility and API behavior of the drone dataset."""

    def test_dataset_non_empty(self):
        """Verify dataset contains multirotor entries."""
        models = list_available_models()
        self.assertGreaterEqual(len(models), 10, "Should contain at least 10 drone models.")

    def test_all_models_physically_consistent(self):
        """Ensure all drone specs obey aerodynamic and physical sanity checks."""
        for key, spec in DRONE_SPECIFICATIONS_DATASET.items():
            with self.subTest(model=key):
                # Mass and payload
                self.assertGreater(spec.empty_mass_kg, 0.0, f"{key}: empty mass must be > 0")
                self.assertGreaterEqual(spec.mtow_kg, spec.empty_mass_kg, f"{key}: MTOW >= empty mass")
                self.assertGreaterEqual(spec.payload_capacity_kg, 0.0, f"{key}: payload >= 0")

                # Propulsion
                self.assertIn(spec.rotor_count, [4, 6, 8], f"{key}: typical multirotor count")
                self.assertGreater(spec.rotor_diameter_m, 0.02, f"{key}: prop diameter > 2cm")
                self.assertGreater(spec.disk_area_m2, 0.0, f"{key}: disk area must be > 0")
                self.assertGreater(spec.equivalent_diameter_m, 0.0, f"{key}: equiv diameter > 0")

                # Battery & Electrical
                self.assertGreater(spec.battery_capacity_wh, 0.5, f"{key}: battery energy > 0.5 Wh")
                self.assertGreater(spec.battery_voltage_v, 3.0, f"{key}: voltage > 3V")

                # Kinodynamics
                self.assertGreater(spec.max_speed_ms, 2.0, f"{key}: max speed > 2 m/s")
                self.assertGreater(spec.max_climb_ms, 0.5, f"{key}: max climb > 0.5 m/s")
                self.assertGreater(spec.physical_radius_m, 0.03, f"{key}: radius > 3cm")

                # Classes & Sensors
                self.assertIn(spec.drone_class, ["MICRO", "SCOUT", "COURIER", "HEAVY_LIFT"])
                self.assertIn(spec.default_sensor_profile, ["UWB", "RTK_GPS", "STD_GPS"])

    def test_pull_spec_by_model(self):
        """Test pulling specifications for benchmark models."""
        m350 = get_drone_spec("dji_matrice_350_rtk")
        self.assertEqual(m350.drone_class, "COURIER")
        self.assertAlmostEqual(m350.empty_mass_kg, 6.47, places=2)
        self.assertAlmostEqual(m350.rotor_diameter_m, 0.533, places=3)

        alta = get_drone_spec("freefly_alta_x")
        self.assertEqual(alta.drone_class, "HEAVY_LIFT")
        self.assertAlmostEqual(alta.payload_capacity_kg, 15.9, places=1)

        litewing = get_drone_spec("litewing_esp32s3")
        self.assertEqual(litewing.drone_class, "MICRO")
        self.assertAlmostEqual(litewing.empty_mass_kg, 0.038, places=3)

    def test_create_registration_record(self):
        """Test creating a U-space registration record conforming to D14."""
        record = create_preflight_registration(
            drone_id="ARE-DXB-M350-01",
            operator_id="ARE-GCAA-OP-7749",
            model_key="dji_matrice_350_rtk",
            sensor_profile="RTK_GPS",
        )
        self.assertEqual(record["drone_id"], "ARE-DXB-M350-01")
        self.assertEqual(record["operator_id"], "ARE-GCAA-OP-7749")
        self.assertEqual(record["drone_class"], "COURIER")
        self.assertEqual(record["sensor_profile"], "RTK_GPS")
        self.assertEqual(record["status"], "REGISTERED")
        self.assertAlmostEqual(record["empty_mass_kg"], 6.47, places=2)


if __name__ == "__main__":
    unittest.main()
