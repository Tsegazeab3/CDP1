"""Test and Ablation Benchmark for Strategic Deconfliction Algorithms.

Evaluates D4orm (diffusion-denoising), MPPI, CEM, and Straight-Line baselines on
a multi-UAV intersection scenario and exports BlueSky scenario files.
"""

import math
import os
import unittest
import numpy as np

from strategic_optimizer import StrategicTrajectoryOptimizer


class TestStrategicOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.optimizer = StrategicTrajectoryOptimizer(
            separation_radius_m=20.0,
            max_speed_ms=15.0,
            max_accel_ms2=4.0,
            dt=0.2,
            horizon_steps=160,
            num_samples=64,
            num_diffuse_steps=15,
            max_iterations=4,
        )

        # 32 s window: with drag (D19) the fastest 200 m trip at 15 m/s, 4 m/s^2 takes 22.3 s, plus detours.
        # 4-UAV crossing scenario at identical altitude (50 m, NED z = -50) to force conflict resolution
        cls.starts = np.array([
            [-100.0,    0.0, -50.0, 0.0, 0.0, 0.0],  # West -> East
            [ 100.0,    0.0, -50.0, 0.0, 0.0, 0.0],  # East -> West
            [   0.0, -100.0, -50.0, 0.0, 0.0, 0.0],  # South -> North
            [   0.0,  100.0, -50.0, 0.0, 0.0, 0.0],  # North -> South
        ])
        cls.goals = np.array([
            [ 100.0,    0.0, -50.0, 0.0, 0.0, 0.0],
            [-100.0,    0.0, -50.0, 0.0, 0.0, 0.0],
            [   0.0,  100.0, -50.0, 0.0, 0.0, 0.0],
            [   0.0, -100.0, -50.0, 0.0, 0.0, 0.0],
        ])

    def test_sipp_planner(self):
        """Tests Safe Interval Path Planning (Phillips & Likhachev ICRA '11)."""
        res = self.optimizer.plan(self.starts, self.goals, method="sipp")
        self.assertEqual(res.trajectories.shape, (160, 4, 6))
        self.assertGreater(res.min_separation_m, 2.0)
        self.assertEqual(res.failed_agents, [])
        self.assertEqual(res.metrics.separation_violations, 0)
        self.assertEqual(res.metrics.summary()["accel_limit_exceeded_s"], 0.0)
        self.assertEqual(res.metrics.summary()["reached_goal"], 4)
        print(f"[SIPP Test]  Min separation: {res.min_separation_m:.2f} m | Compute: {res.compute_time_s:.2f} s")

    def test_until_valid_stops_when_plan_is_valid(self):
        """JAX planners iterate until the shared rules are met, then stop (D17)."""
        opt = StrategicTrajectoryOptimizer(
            separation_radius_m=20.0, max_speed_ms=15.0, max_accel_ms2=4.0, dt=0.2,
            horizon_steps=160, num_samples=64, num_diffuse_steps=15, max_iterations=30,
            time_budget_s=120.0,
        )
        res = opt.plan(self.starts, self.goals, method="cem", seed=1)
        if res.valid:
            self.assertEqual(res.stop_reason, "valid plan found")
            self.assertEqual(res.metrics.separation_violations, 0)
            self.assertEqual(res.metrics.summary()["not_reached"], 0)
        else:
            self.assertIn(res.stop_reason, ("iteration budget", "time budget"))
        self.assertLessEqual(res.iterations, 30)
        one_round = StrategicTrajectoryOptimizer(
            separation_radius_m=20.0, max_speed_ms=15.0, max_accel_ms2=4.0, dt=0.2,
            horizon_steps=160, num_samples=64, num_diffuse_steps=15, max_iterations=30,
            until_valid=False,
        ).plan(self.starts, self.goals, method="cem", seed=1)
        self.assertLessEqual(one_round.iterations, 5)

    def test_sipp_3d_planner(self):
        """Any-angle 3D SIPP on a lattice: safe, all goals, within limits."""
        res = self.optimizer.plan(self.starts, self.goals, method="sipp-3d")
        self.assertEqual(res.trajectories.shape, (160, 4, 6))
        self.assertEqual(res.failed_agents, [])
        self.assertEqual(res.metrics.separation_violations, 0)
        self.assertEqual(res.metrics.summary()["reached_goal"], 4)
        self.assertEqual(res.metrics.summary()["accel_limit_exceeded_s"], 0.0)
        print(f"[SIPP-3D]    Min separation: {res.min_separation_m:.2f} m | Compute: {res.compute_time_s:.2f} s")

    def test_fcfs_planner(self):
        """FCFS on 4D operational intents: safe, all approved, only ground waiting."""
        res = self.optimizer.plan(self.starts, self.goals, method="fcfs")
        self.assertEqual(res.trajectories.shape, (160, 4, 6))
        self.assertEqual(res.metrics.separation_violations, 0)
        self.assertEqual(res.metrics.summary()["accel_limit_exceeded_s"], 0.0)
        # Every request is either approved (and arrives) or reported as failed;
        # with this short 24 s horizon the coarse intent boxes may not fit all.
        summary = res.metrics.summary()
        self.assertEqual(summary["reached_goal"] + len(res.failed_agents), 4)
        self.assertGreaterEqual(summary["reached_goal"], 2)
        # First request flies at once; the head-on second request must yield.
        self.assertEqual(res.metrics.drones[0].ground_delay_s, 0.0)
        self.assertGreater(res.metrics.drones[1].total_delay_s, 0.0)
        for i in res.failed_agents:  # failed drones never leave the pad
            self.assertTrue(np.allclose(res.trajectories[:, i, :3], self.starts[i, :3]))
        print(f"[FCFS Test]  Min separation: {res.min_separation_m:.2f} m | Compute: {res.compute_time_s:.2f} s")

    def test_corridor_planner_runs_on_circle_only(self):
        """Corridor SIPP adapter: antipodal circle works; other geometry is refused."""
        n, r = 6, 120.0
        ang = [2 * math.pi * i / n for i in range(n)]
        starts = np.array([[r * math.cos(a), r * math.sin(a), -90.0 if i % 2 == 0 else -105.0, 0, 0, 0] for i, a in enumerate(ang)])
        goals = starts.copy()
        goals[:, :2] *= -1
        opt = StrategicTrajectoryOptimizer(dt=0.25, horizon_steps=240)
        res = opt.plan(starts, goals, method="corridor")
        self.assertEqual(res.trajectories.shape, (240, n, 6))
        self.assertIsNotNone(res.metrics)
        self.assertGreater(res.metrics.summary()["reached_goal"], 0)
        with self.assertRaises(ValueError):
            opt.plan(self.starts[:3], self.goals[:3], method="corridor")

    def test_intent_volume_overlap(self):
        boxes = np.array([[0, 2, 0, 10, 0, 10, 80, 100]])
        same_space_later = np.array([[5, 7, 0, 10, 0, 10, 80, 100]])
        same_time_higher = np.array([[0, 2, 0, 10, 0, 10, 101, 120]])
        overlapping = np.array([[1, 3, 5, 15, 5, 15, 90, 110]])
        f = StrategicTrajectoryOptimizer._volumes_intersect
        self.assertFalse(f(boxes, same_space_later))
        self.assertFalse(f(boxes, same_time_higher))
        self.assertTrue(f(boxes, overlapping))

    def test_d4orm_planner(self):
        result = self.optimizer.plan(self.starts, self.goals, method="d4orm", seed=42)
        self.assertEqual(result.method, "d4orm")
        self.assertEqual(result.trajectories.shape, (160, 4, 6))
        self.assertGreater(result.min_separation_m, 0.0)
        print(f"\n[D4orm Test] Min separation: {result.min_separation_m:.2f} m | Compute: {result.compute_time_s:.2f} s")

    def test_mppi_planner(self):
        result = self.optimizer.plan(self.starts, self.goals, method="mppi", seed=42)
        self.assertEqual(result.method, "mppi")
        self.assertEqual(result.trajectories.shape, (160, 4, 6))
        print(f"[MPPI Test]  Min separation: {result.min_separation_m:.2f} m | Compute: {result.compute_time_s:.2f} s")

    def test_cem_planner(self):
        result = self.optimizer.plan(self.starts, self.goals, method="cem", seed=42)
        self.assertEqual(result.method, "cem")
        self.assertEqual(result.trajectories.shape, (160, 4, 6))
        print(f"[CEM Test]   Min separation: {result.min_separation_m:.2f} m | Compute: {result.compute_time_s:.2f} s")

    def test_straight_line_baseline(self):
        result = self.optimizer.plan(self.starts, self.goals, method="straight")
        self.assertEqual(result.method, "straight")
        # In an uncoordinated crossing, straight line causes near-zero separation (collision)
        self.assertLess(result.min_separation_m, 20.0)
        print(f"[Straight]   Min separation: {result.min_separation_m:.2f} m | Conflicts: {result.conflict_count}")

    def test_export_bluesky_scenario(self):
        result = self.optimizer.plan(self.starts, self.goals, method="d4orm", seed=42)
        out_scn = "/tmp/test_d4orm_scenario.scn"
        self.optimizer.export_bluesky_scenario(result, out_scn)
        self.assertTrue(os.path.exists(out_scn))
        with open(out_scn) as f:
            content = f.read()
        self.assertIn("CRE UAV01", content)
        self.assertIn("ADDWPT UAV01", content)
        print(f"[BlueSky Export] Successfully created scenario file at {out_scn}")


def run_ablation_comparison():
    """Runs a direct ablation comparison between methods and prints a formatted summary table."""
    opt = StrategicTrajectoryOptimizer(
        separation_radius_m=20.0,
        max_speed_ms=15.0,
        max_accel_ms2=4.0,
        dt=0.2,
        horizon_steps=160,
        num_samples=64,
        num_diffuse_steps=15,
        max_iterations=4,
    )

    starts = np.array([
        [-100.0,    0.0, -50.0, 0.0, 0.0, 0.0],
        [ 100.0,    0.0, -50.0, 0.0, 0.0, 0.0],
        [   0.0, -100.0, -50.0, 0.0, 0.0, 0.0],
        [   0.0,  100.0, -50.0, 0.0, 0.0, 0.0],
    ])
    goals = np.array([
        [ 100.0,    0.0, -50.0, 0.0, 0.0, 0.0],
        [-100.0,    0.0, -50.0, 0.0, 0.0, 0.0],
        [   0.0,  100.0, -50.0, 0.0, 0.0, 0.0],
        [   0.0, -100.0, -50.0, 0.0, 0.0, 0.0],
    ])

    methods = ["straight", "sipp", "cem", "mppi", "d4orm"]
    print("\n" + "=" * 80)
    print("STRATEGIC DECONFLICTION ABLATION STUDY (4-UAV Intersection Benchmark)")
    print("=" * 80)
    print(f"{'Method':<12} | {'Min Sep (m)':<12} | {'Conflicts':<10} | {'Mean Speed':<12} | {'Compute Time':<12}")
    print("-" * 80)

    for m in methods:
        res = opt.plan(starts, goals, method=m, seed=42)
        print(
            f"{res.method:<12} | {res.min_separation_m:<12.2f} | {res.conflict_count:<10d} | "
            f"{res.mean_speed_ms:<10.2f} m/s | {res.compute_time_s:<10.3f} s"
        )
    print("=" * 80 + "\n")


if __name__ == "__main__":
    unittest.main(exit=False)
    run_ablation_comparison()
