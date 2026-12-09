"""Tests for the shared airspace foundations (Phase 1, Step 1)."""

import math
import unittest

import numpy as np

import airspace as a

CLASSES = ["SCOUT", "COURIER", "HEAVY_LIFT"]
RADII = [0.35, 0.60, 1.10]
SPEEDS = [16.0, 12.0, 8.0]


def straight_track(p0, p1, speed, dt, steps, depart_step=0, hover_steps=0, hover_at=0.5):
    """Builds a (steps, 6) track: wait on pad, fly, optionally hover midway."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    dist = np.linalg.norm(p1 - p0)
    direction = (p1 - p0) / dist
    out = np.zeros((steps, 6))
    s, hovered, hover_start = 0.0, 0, None
    for k in range(steps):
        if k < depart_step:
            out[k, :3] = p0
            continue
        if hover_steps and hovered < hover_steps and s >= hover_at * dist:
            hovered += 1
            out[k, :3] = p0 + direction * s
            continue
        s = min(dist, s + speed * dt) if k > depart_step else 0.0
        out[k, :3] = p0 + direction * s
        out[k, 3:] = direction * speed if s < dist else 0.0
    return out


class TestDownwash(unittest.TestCase):
    def test_crazyflie_calibration_matches_preiss(self):
        # [Preiss17] measured ~0.6 m vertical separation for Crazyflies.
        self.assertAlmostEqual(a.downwash_length(a.CRAZYFLIE_SPEC), 0.6, delta=0.1)

    def test_more_thrust_longer_wake(self):
        spec = a.PHYSICAL_SPECS["COURIER"]
        self.assertGreater(a.downwash_length(spec, payload_kg=2.5), a.downwash_length(spec))
        wakes = [a.downwash_length(a.PHYSICAL_SPECS[c]) for c in CLASSES]
        self.assertEqual(wakes, sorted(wakes))


class TestSeparation(unittest.TestCase):
    def setUp(self):
        self.sep = a.separation_matrices(CLASSES, RADII, sensor_radius_m=2.5)

    def test_vertical_larger_than_horizontal(self):
        self.assertTrue(np.all(self.sep.vertical_upper > self.sep.horizontal))

    def test_upper_drone_sets_the_gap(self):
        heavy_above_scout = self.sep.vertical_upper[2, 0]
        scout_above_heavy = self.sep.vertical_upper[0, 2]
        self.assertGreater(heavy_above_scout, scout_above_heavy)
        self.assertEqual(self.sep.vertical(2, 0, alt_i=100, alt_j=90), heavy_above_scout)
        self.assertEqual(self.sep.vertical(2, 0, alt_i=90, alt_j=100), scout_above_heavy)

    def test_swept_check_catches_tunnelling(self):
        # Head-on pass between two samples: endpoints far apart, midpoint at 0.
        rel0 = np.array([[20.0, 0.0, 0.0]])
        rel1 = np.array([[-20.0, 0.0, 0.0]])
        h = np.array(self.sep.horizontal[0, 1])
        v = np.array(self.sep.vertical_upper[0, 1])
        self.assertGreater(a.ellipsoid_norm(rel0, h, v)[0], 1.0)
        self.assertGreater(a.ellipsoid_norm(rel1, h, v)[0], 1.0)
        self.assertLess(a.swept_ellipsoid_norm(rel0, rel1, h, v)[0], 1.0)


class TestBands(unittest.TestCase):
    def test_fixed_thickness(self):
        bands = a.make_bands(a.AirspaceConfig(floor_m=30, ceiling_m=120, band_thickness_m=20))
        self.assertEqual(len(bands), 4)
        self.assertEqual(bands[0], (30, 50))
        self.assertEqual(bands[-1][1], 120)  # top band absorbs the remainder
        self.assertEqual(a.band_index(95.0, bands), 3)
        self.assertEqual(a.band_index(10.0, bands), -1)

    def test_derived_thickness_follows_separation(self):
        tight = a.separation_matrices(["SCOUT"] * 2, [0.35] * 2, sensor_radius_m=2.5)
        loose = a.separation_matrices(["HEAVY_LIFT"] * 2, [1.1] * 2, sensor_radius_m=25.0)
        cfg = a.AirspaceConfig()
        self.assertGreater(len(a.make_bands(cfg, tight)), len(a.make_bands(cfg, loose)))


class TestEnergy(unittest.TestCase):
    def test_hover_power_grows_with_mass(self):
        spec = a.PHYSICAL_SPECS["COURIER"]
        self.assertGreater(a.hover_power_w(spec, 2.0), a.hover_power_w(spec, 0.0))

    def test_hover_endurance_is_plausible(self):
        for c in CLASSES:
            spec = a.PHYSICAL_SPECS[c]
            minutes = spec.battery_capacity_wh / a.hover_power_w(spec) * 60
            self.assertTrue(20 <= minutes <= 45, (c, minutes))


class TestFleetMetrics(unittest.TestCase):
    dt = 0.5

    def test_delay_breakdown_adds_up(self):
        # COURIER: waits 4 s on the pad, hovers 3 s midway, 120 m at 12 m/s.
        track = straight_track([0, 0, -90], [120, 0, -90], 12.0, self.dt, 60, depart_step=8, hover_steps=6)
        m = a.compute_fleet_metrics(
            track[:, None, :], self.dt, ["COURIER"], [12.0], [0.6], 2.5,
            goals=np.array([[120, 0, -90]]), arrival_tolerance_m=1.0,
        )
        d = m.drones[0]
        self.assertTrue(d.reached_goal)
        self.assertAlmostEqual(d.ground_delay_s, 4.0, places=3)
        self.assertAlmostEqual(d.hover_time_s, 3.0, places=3)
        self.assertAlmostEqual(d.total_delay_s, d.ground_delay_s + d.hover_time_s + d.extra_flight_time_s, places=3)
        self.assertGreater(d.energy_wh, 0.0)
        self.assertTrue(d.battery_ok)

    def test_min_transit_time(self):
        self.assertAlmostEqual(a.min_transit_time(120.0, 12.0, 4.0), 120 / 12 + 12 / 8)
        self.assertAlmostEqual(a.min_transit_time(8.0, 12.0, 4.0), 2.0)  # never reaches cruise
        self.assertAlmostEqual(a.min_transit_time(120.0, 12.0, math.inf), 10.0)

    def test_instant_velocity_change_is_flagged(self):
        # straight_track jumps from 0 to 12 m/s in one step: 24 m/s^2 > 4 m/s^2.
        track = straight_track([0, 0, -90], [120, 0, -90], 12.0, self.dt, 60)
        m = a.compute_fleet_metrics(
            track[:, None, :], self.dt, ["COURIER"], [12.0], [0.6], 2.5,
            goals=np.array([[120, 0, -90]]), arrival_tolerance_m=1.0, max_accels=[4.0],
        )
        self.assertGreater(m.drones[0].accel_limit_exceeded_s, 0.0)

    def test_ground_wait_costs_no_energy(self):
        fast = straight_track([0, 0, -90], [120, 0, -90], 12.0, self.dt, 60)
        late = straight_track([0, 0, -90], [120, 0, -90], 12.0, self.dt, 60, depart_step=10)
        e = [
            a.compute_fleet_metrics(t[:, None, :], self.dt, ["COURIER"], [12.0], [0.6], 2.5,
                                    goals=np.array([[120, 0, -90]]), arrival_tolerance_m=1.0).drones[0].energy_wh
            for t in (fast, late)
        ]
        self.assertAlmostEqual(e[0], e[1], places=3)

    def test_low_battery_fails_check(self):
        track = straight_track([0, 0, -90], [120, 0, -90], 12.0, self.dt, 60)
        m = a.compute_fleet_metrics(
            track[:, None, :], self.dt, ["COURIER"], [12.0], [0.6], 2.5,
            goals=np.array([[120, 0, -90]]), battery_soc=[0.2], arrival_tolerance_m=1.0,
        )
        self.assertFalse(m.drones[0].battery_ok)

    def test_crossing_is_a_violation_but_layer_gap_is_not(self):
        a_track = straight_track([-100, 0, -90], [100, 0, -90], 10.0, self.dt, 50)
        b_same = straight_track([0, -100, -90], [0, 100, -90], 10.0, self.dt, 50)
        b_high = straight_track([0, -100, -130], [0, 100, -130], 10.0, self.dt, 50)
        goals_same = np.array([[100, 0, -90], [0, 100, -90]])
        goals_high = np.array([[100, 0, -90], [0, 100, -130]])
        same = a.compute_fleet_metrics(np.stack([a_track, b_same], 1), self.dt, ["SCOUT"] * 2, [16.0] * 2,
                                       [0.35] * 2, 2.5, goals=goals_same, arrival_tolerance_m=1.0)
        high = a.compute_fleet_metrics(np.stack([a_track, b_high], 1), self.dt, ["SCOUT"] * 2, [16.0] * 2,
                                       [0.35] * 2, 2.5, goals=goals_high, arrival_tolerance_m=1.0)
        self.assertGreater(same.separation_violations, 0)
        self.assertEqual(high.separation_violations, 0)
        self.assertTrue(math.isfinite(high.min_separation_norm))

    def test_layer_transition_events(self):
        climb = straight_track([0, 0, -40], [200, 0, -110], 10.0, self.dt, 60)
        m = a.compute_fleet_metrics(
            climb[:, None, :], self.dt, ["SCOUT"], [16.0], [0.35], 2.5,
            goals=np.array([[200, 0, -110]]), arrival_tolerance_m=1.0,
            airspace=a.AirspaceConfig(band_thickness_m=20.0),
        )
        events = m.drones[0].layer_transitions
        self.assertEqual([e["to_band"] for e in events], [1, 2, 3])

    def test_drone_starting_inside_goal_tolerance_without_moving_counts_arrived(self):
        track = np.repeat([[0.0, 0.0, -90.0, 0.0, 0.0, 0.0]], 20, axis=0)
        m = a.compute_fleet_metrics(
            track[:, None, :], self.dt, ["COURIER"], [12.0], [0.6], 25.0,
            goals=np.array([[20.0, 0.0, -90.0]]), arrival_tolerance_m=37.5,
        )
        d = m.drones[0]
        self.assertTrue(d.reached_goal)
        self.assertEqual(d.ground_delay_s, 0.0)
        self.assertEqual(d.flight_time_s, 0.0)
        self.assertEqual(d.total_delay_s, 0.0)
        self.assertEqual(d.energy_wh, 0.0)


if __name__ == "__main__":
    unittest.main()
