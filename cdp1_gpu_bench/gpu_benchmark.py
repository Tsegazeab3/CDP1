#!/usr/bin/env python3
"""CDP1 strategic deconfliction benchmark for GPU (or CPU) machines.

Runs the strategic planners on the same scenarios, measures them with the
shared metrics (airspace.compute_fleet_metrics) and writes a CSV.

Examples
--------
Quick check (small budget, like the laptop runs):
    python gpu_benchmark.py --drones 10 --methods sipp d4orm d4orm-d

Paper-like budget for the sampling planners (Zhang et al. used 1024 samples
and ~100 denoising steps per iteration):
    python gpu_benchmark.py --drones 10 20 40 --samples 1024 --steps 100 --iters 10 \\
        --methods sipp sipp-3d fcfs d4orm d4orm-d mppi cem --seeds 1 2 3

Random destinations instead of the antipodal swap:
    python gpu_benchmark.py --scenario random --drones 20 --methods sipp-3d d4orm-d
"""

from __future__ import annotations

import argparse
import csv
import math
import platform
import time

import numpy as np

import strategic_optimizer as so

CLASSES = ["SCOUT", "COURIER", "HEAVY_LIFT"]
JAX_METHODS = {"d4orm", "d4orm-d", "mppi", "cem"}


def make_scenario(n: int, radius: float, kind: str, seed: int):
    """Drones on a circle at 90/105 m; antipodal swap or random destinations."""
    starts, goals, classes = [], [], []
    rng = np.random.RandomState(seed)
    for i in range(n):
        ang = i * 2 * math.pi / n
        z = -(90.0 if i % 2 == 0 else 105.0)
        sx, sy = radius * math.cos(ang), radius * math.sin(ang)
        if kind == "swap":
            gx, gy = -sx, -sy
        else:
            j = (i + rng.randint(1, n)) % n
            ga = j * 2 * math.pi / n
            gx, gy = radius * math.cos(ga), radius * math.sin(ga)
        starts.append([sx, sy, z, 0, 0, 0])
        goals.append([gx, gy, z, 0, 0, 0])
        classes.append(CLASSES[i % len(CLASSES)])
    return np.array(starts), np.array(goals), classes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensors", nargs="+", default=["RTK_GPS"], choices=list(so.SENSOR_PROFILES))
    ap.add_argument("--drones", nargs="+", type=int, default=[10])
    ap.add_argument("--methods", nargs="+", default=["sipp", "sipp-3d", "fcfs", "d4orm", "d4orm-d", "mppi", "cem"],
                    help="any of: d4orm d4orm-d mppi cem sipp sipp-3d fcfs corridor straight")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--scenario", choices=["swap", "random"], default="swap")
    ap.add_argument("--radius", type=float, default=160.0, help="circle radius in m")
    ap.add_argument("--samples", type=int, default=64, help="samples per step (paper: 1024)")
    ap.add_argument("--steps", type=int, default=20, help="denoising / sampling steps per iteration (paper: ~100)")
    ap.add_argument("--iters", type=int, default=5, help="iterations (paper: until feasible, refined up to ~40)")
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--horizon", type=float, default=55.0, help="planning horizon in seconds")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    try:
        import jax
        devices = ", ".join(str(d) for d in jax.devices())
    except Exception as exc:  # pragma: no cover
        devices = f"unavailable ({exc})"
    print(f"JAX devices: {devices}")
    print(f"Budget: {args.samples} samples x {args.steps} steps x {args.iters} iterations | "
          f"dt {args.dt} s, horizon {args.horizon} s, scenario {args.scenario}\n")

    steps = int(round(args.horizon / args.dt))
    header = (f"{'sensor':8} {'N':>4} {'method':8} {'seed':>4} {'viol':>5} {'reached':>8} {'fail':>4} "
              f"{'delay/dr':>8} {'maxD':>6} {'Wh/dr':>6} {'trans':>5} {'plan s':>7} {'jit s':>6}")
    print(header)
    rows = []
    for sensor in args.sensors:
        for n in args.drones:
            opt = so.StrategicTrajectoryOptimizer(
                sensor_profile_id=sensor, dt=args.dt, horizon_steps=steps,
                num_samples=args.samples, num_diffuse_steps=args.steps, max_iterations=args.iters,
                warm_timing=True,
            )
            for method in args.methods:
                for seed in args.seeds:
                    st, gl, cl = make_scenario(n, args.radius, args.scenario, seed)
                    t0 = time.perf_counter()
                    try:
                        r = opt.plan(st, gl, method=method, agent_classes=cl, seed=seed)
                    except ValueError as exc:
                        print(f"{sensor:8} {n:4d} {method:8} {seed:4d}  skipped: {exc}")
                        break
                    wall = time.perf_counter() - t0
                    s = r.metrics.summary()
                    reached = s["reached_goal"]
                    row = {
                        "sensor": sensor, "drones": n, "method": method, "seed": seed, "scenario": args.scenario,
                        "samples": args.samples, "steps": args.steps, "iters": args.iters,
                        "violations": s["separation_violations"], "min_sep_ratio": s["min_separation_norm"],
                        "reached": reached, "failed": len(r.failed_agents),
                        "delay_per_arrived_s": s["total_delay_s"] / reached if reached else float("nan"),
                        "max_delay_s": s["max_delay_s"], "ground_delay_s": s["ground_delay_s"],
                        "hover_s": s["hover_time_s"], "extra_flight_s": s["extra_flight_time_s"],
                        "energy_wh_per_arrived": s["energy_wh"] / reached if reached else float("nan"),
                        "battery_failures": s["battery_failures"], "layer_transitions": s["layer_transitions"],
                        "accel_breach_s": s["accel_limit_exceeded_s"], "bands": s["num_bands"],
                        "plan_time_s": r.compute_time_s, "compile_time_s": r.compile_time_s or 0.0,
                        "wall_time_s": wall, "devices": devices, "host": platform.node(),
                    }
                    rows.append(row)
                    print(f"{sensor:8} {n:4d} {method:8} {seed:4d} {row['violations']:5d} {reached:4d}/{n:<3d} "
                          f"{row['failed']:4d} {row['delay_per_arrived_s']:8.1f} {row['max_delay_s']:6.1f} "
                          f"{row['energy_wh_per_arrived']:6.1f} {row['layer_transitions']:5d} "
                          f"{row['plan_time_s']:7.2f} {row['compile_time_s']:6.2f}", flush=True)
                    if method not in JAX_METHODS:
                        break  # search planners are deterministic: one seed is enough

    if rows:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
