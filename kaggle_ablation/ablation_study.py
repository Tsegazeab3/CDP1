#!/usr/bin/env python3
"""CDP1 strategic-deconfliction ablation study (designed to run on Kaggle).

Four stages, all using the shared metrics engine (airspace.compute_fleet_metrics)
and warm planning time (JAX compile time reported separately, DECISION_LOG D12):

  A  Situation map    traffic pattern x sensor x fleet size x planner, 256 samples
  B  Sample budget    64 / 256 / 1024 samples for the sampling planners on key cells
  C  D4ORM components default vs. energy/hover off, no iterative deformation,
                      vertical control 1.0, 100 denoising steps
  D  Equal time       every JAX planner given the same wall-clock budget

Rows are appended to the CSV as soon as each run finishes, and runs already in
the CSV are skipped (--resume is always on), so a killed session loses nothing.

    python ablation_study.py --stages A B C D --group jax    --out results_jax.csv
    python ablation_study.py --stages A       --group search --out results_search.csv
    python ablation_study.py --smoke   # 2-minute sanity check
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "uav_deconfliction"))

import strategic_optimizer as so  # noqa: E402

CLASSES = ["SCOUT", "COURIER", "HEAVY_LIFT"]
JAX_METHODS = ["d4orm", "d4orm-d", "mppi", "cem"]
SEARCH_METHODS = ["straight", "sipp", "sipp-3d", "fcfs"]  # corridor excluded (swap + even N only)
SCENARIOS = ["swap", "circle_random", "urban"]
SENSORS = ["UWB", "RTK_GPS", "STD_GPS"]
DENSITIES = [10, 20, 30, 40]
SEEDS = [1, 2, 3, 4, 5]

RADIUS_M = 160.0
DT = 0.25
HORIZON_S = 55.0
BASE = dict(samples=256, steps=20, iters=5, energy_weight=None, hover_weight=None,
            until_valid=True, vcs=None, time_budget_s=None, variant="default")

# Default per-run timeout. It is checked with SIGALRM, so a run stuck inside
# one long XLA call is only stopped when that call returns.
RUN_TIMEOUT_S = 600


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def make_scenario(n: int, kind: str, seed: int, sensor: str):
    """Returns starts, goals (N, 6) in NED (z negative up) and drone classes."""
    rng = np.random.RandomState(seed)
    classes = [CLASSES[i % len(CLASSES)] for i in range(n)]
    r_safe = so.SENSOR_PROFILES[sensor].safe_separation_radius_m
    # Strategic optimizers use stop_distance / arrival_tolerance_m = max(5, 1.5*r_safe).
    # Keep every trip strictly longer so no drone starts already inside its goal zone.
    min_trip_m = max(5.0, r_safe * 1.5) + 1.0
    if kind in ("swap", "circle_random"):
        # circle_random: a random derangement of the circle points, so every
        # drone gets a different destination that is not its own start and
        # exceeds the arrival-tolerance radius.
        # (gpu_benchmark.py --scenario random could give two drones the same
        # goal, which forces violations no planner can avoid.)
        ang = np.arange(n) * (2 * math.pi / n)
        pts_xy = np.column_stack([RADIUS_M * np.cos(ang), RADIUS_M * np.sin(ang)])
        perm = np.arange(n)
        while kind == "circle_random":
            dists = np.linalg.norm(pts_xy[perm] - pts_xy, axis=-1)
            if np.all(dists > min_trip_m):
                break
            perm = rng.permutation(n)
        starts, goals = [], []
        for i in range(n):
            z = -(90.0 if i % 2 == 0 else 105.0)
            sx, sy = float(pts_xy[i, 0]), float(pts_xy[i, 1])
            if kind == "swap":
                gx, gy = -sx, -sy
            else:
                j = int(perm[i])  # drone keeps its start altitude
                gx, gy = float(pts_xy[j, 0]), float(pts_xy[j, 1])
            starts.append([sx, sy, z, 0, 0, 0])
            goals.append([gx, gy, z, 0, 0, 0])
        return np.array(starts, float), np.array(goals, float), classes

    if kind == "urban":
        # Origins/destinations spread over a 2R x 2R area, and every drone must
        # change altitude band (start and goal altitude differ), which exercises
        # the layer-transition rules (D2, D3). Points keep a minimum spacing so
        # nobody starts or ends inside another drone's separation volume.
        alts = np.array([45.0, 60.0, 75.0, 90.0, 105.0])
        half = RADIUS_M

        def spread(count, min_gap):
            pts = []
            tries = 0
            while len(pts) < count:
                p = rng.uniform(-half, half, size=2)
                if all(np.hypot(*(p - q)) >= min_gap for q in pts):
                    pts.append(p)
                tries += 1
                if tries > 20000:  # area too small for this gap: relax it
                    min_gap *= 0.8
                    tries = 0
            return np.array(pts)

        gap = 2.0 * r_safe + 5.0
        o = spread(n, gap)
        d = spread(n, gap)
        # Random origin-destination pairing.
        perm = rng.permutation(n)
        d = d[perm]
        za = rng.choice(alts, size=n)
        zb = np.array([rng.choice(alts[alts != a]) for a in za])
        starts = np.column_stack([o, -za, np.zeros((n, 3))])
        goals = np.column_stack([d, -zb, np.zeros((n, 3))])
        # Repair any short trip (<= min_trip_m) by swapping horizontal destinations.
        for i in range(n):
            if np.linalg.norm(goals[i, :3] - starts[i, :3]) > min_trip_m:
                continue
            for j in range(n):
                if j == i:
                    continue
                gi = np.array([goals[j, 0], goals[j, 1], goals[i, 2]])
                gj = np.array([goals[i, 0], goals[i, 1], goals[j, 2]])
                if (np.linalg.norm(gi - starts[i, :3]) > min_trip_m
                        and np.linalg.norm(gj - starts[j, :3]) > min_trip_m):
                    goals[i, :2], goals[j, :2] = goals[j, :2].copy(), goals[i, :2].copy()
                    break
        return starts, goals, classes

    raise ValueError(f"unknown scenario {kind}")


# ---------------------------------------------------------------------------
# Run grid
# ---------------------------------------------------------------------------

def run_specs(stages, group):
    """Yields dicts describing every run. Deterministic search planners get one
    seed on the swap scenario (identical start/goal for every seed)."""
    want_jax = group in ("jax", "all")
    want_search = group in ("search", "all")

    def seeds_for(method, scenario, seeds):
        if method in SEARCH_METHODS and scenario == "swap":
            return seeds[:1]
        return seeds

    if "A" in stages:
        methods = (JAX_METHODS if want_jax else []) + (SEARCH_METHODS if want_search else [])
        for scenario in SCENARIOS:
            for sensor in SENSORS:
                for n in DENSITIES:
                    for method in methods:
                        for seed in seeds_for(method, scenario, SEEDS):
                            yield dict(BASE, stage="A", scenario=scenario, sensor=sensor,
                                       drones=n, method=method, seed=seed)

    if "B" in stages and want_jax:
        for scenario in ["swap", "urban"]:
            for n in [20, 40]:
                for samples in [64, 256, 1024]:
                    for method in JAX_METHODS:
                        for seed in SEEDS[:3]:
                            yield dict(BASE, stage="B", scenario=scenario, sensor="RTK_GPS",
                                       drones=n, method=method, seed=seed, samples=samples,
                                       variant=f"samples={samples}")

    if "C" in stages and want_jax:
        variants = {
            "default": {},
            "no_energy_hover": dict(energy_weight=0.0, hover_weight=0.0),
            "no_iterative_deformation": dict(iters=1, until_valid=False),
            "vertical_control_1.0": dict(vcs=1.0),
            "denoise_steps_100": dict(steps=100),
        }
        for scenario in ["swap", "urban"]:
            for method in ["d4orm", "d4orm-d"]:
                for name, over in variants.items():
                    for seed in SEEDS:
                        yield dict(BASE, stage="C", scenario=scenario, sensor="RTK_GPS",
                                   drones=20, method=method, seed=seed, variant=name, **over)

    if "D" in stages and want_jax:
        for scenario in ["swap", "urban"]:
            for budget in [2.0, 5.0, 10.0]:
                for method in JAX_METHODS:
                    for seed in SEEDS[:3]:
                        yield dict(BASE, stage="D", scenario=scenario, sensor="RTK_GPS",
                                   drones=30, method=method, seed=seed, iters=200,
                                   time_budget_s=budget, variant=f"budget={budget:g}s")


KEY = ("stage", "scenario", "sensor", "drones", "method", "seed", "variant")


def key_of(d):
    return tuple(str(d[k]) for k in KEY)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

class RunTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise RunTimeout()


def run_one(spec, devices):
    st, gl, cl = make_scenario(spec["drones"], spec["scenario"], spec["seed"], spec["sensor"])
    opt = so.StrategicTrajectoryOptimizer(
        sensor_profile_id=spec["sensor"], dt=DT, horizon_steps=int(round(HORIZON_S / DT)),
        num_samples=spec["samples"], num_diffuse_steps=spec["steps"], max_iterations=spec["iters"],
        energy_weight=spec["energy_weight"], hover_weight=spec["hover_weight"],
        until_valid=spec["until_valid"], time_budget_s=spec["time_budget_s"],
        vertical_control_scale=spec["vcs"], warm_timing=True,
    )
    t0 = time.perf_counter()
    r = opt.plan(st, gl, method=spec["method"], agent_classes=cl, seed=spec["seed"])
    wall = time.perf_counter() - t0
    s = r.metrics.summary()
    reached = s["reached_goal"]
    n = spec["drones"]
    return {
        **{k: spec[k] for k in KEY},
        "samples": spec["samples"], "steps": spec["steps"], "iters": spec["iters"],
        "time_budget_s": spec["time_budget_s"] if spec["time_budget_s"] is not None else "",
        "status": "ok",
        "violations": s["separation_violations"], "min_sep_ratio": s["min_separation_norm"],
        "min_sep_m": s["min_euclidean_separation_m"],
        "reached": reached, "reached_frac": reached / n, "failed": len(r.failed_agents),
        "delay_per_arrived_s": s["total_delay_s"] / reached if reached else float("nan"),
        "max_delay_s": s["max_delay_s"], "ground_delay_s": s["ground_delay_s"],
        "hover_s": s["hover_time_s"], "extra_flight_s": s["extra_flight_time_s"],
        "energy_wh_per_arrived": s["energy_wh"] / reached if reached else float("nan"),
        "battery_failures": s["battery_failures"], "layer_transitions": s["layer_transitions"],
        "accel_breach_s": s["accel_limit_exceeded_s"], "bands": s["num_bands"],
        "plan_time_s": r.compute_time_s, "compile_time_s": r.compile_time_s or 0.0,
        "wall_time_s": wall,
        "valid": opt.last_valid if opt.last_valid is not None else "",
        "iterations_used": opt.last_iterations if opt.last_iterations is not None else "",
        "stop_reason": opt.last_stop_reason or "",
        "devices": devices, "host": platform.node(),
    }


def failure_row(spec, status, devices, wall):
    row = {k: spec[k] for k in KEY}
    row.update(samples=spec["samples"], steps=spec["steps"], iters=spec["iters"],
               time_budget_s=spec["time_budget_s"] or "", status=status,
               wall_time_s=wall, devices=devices, host=platform.node())
    return row


FIELDS = list(KEY) + [
    "samples", "steps", "iters", "time_budget_s", "status", "violations", "min_sep_ratio", "min_sep_m",
    "reached", "reached_frac", "failed", "delay_per_arrived_s", "max_delay_s", "ground_delay_s",
    "hover_s", "extra_flight_s", "energy_wh_per_arrived", "battery_failures", "layer_transitions",
    "accel_breach_s", "bands", "plan_time_s", "compile_time_s", "wall_time_s", "valid",
    "iterations_used", "stop_reason", "devices", "host",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["A", "B", "C", "D"], choices=list("ABCD"))
    ap.add_argument("--group", choices=["jax", "search", "all"], default="all")
    ap.add_argument("--out", default="ablation_results.csv")
    ap.add_argument("--timeout", type=float, default=RUN_TIMEOUT_S)
    ap.add_argument("--smoke", action="store_true", help="tiny grid to check the setup")
    args = ap.parse_args()

    try:
        import jax
        devices = ", ".join(str(d) for d in jax.devices())
    except Exception as exc:  # pragma: no cover
        devices = f"unavailable ({exc})"
    print(f"[{args.group}] JAX devices: {devices}", flush=True)

    if args.smoke:
        specs = []
        for method in JAX_METHODS + SEARCH_METHODS:
            for scenario in SCENARIOS:
                specs.append(dict(BASE, stage="smoke", scenario=scenario, sensor="RTK_GPS",
                                  drones=6, method=method, seed=1, samples=64))
    else:
        specs = list(run_specs(args.stages, args.group))

    out = Path(args.out)
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            for row in csv.DictReader(f):
                done.add(tuple(row[k] for k in KEY))
    todo = [s for s in specs if key_of(s) not in done]
    print(f"[{args.group}] {len(specs)} runs in grid, {len(specs) - len(todo)} already done, "
          f"{len(todo)} to run", flush=True)

    new_file = not out.exists()
    signal.signal(signal.SIGALRM, _alarm)
    t_start = time.perf_counter()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for i, spec in enumerate(todo, 1):
            t0 = time.perf_counter()
            signal.alarm(int(args.timeout))
            try:
                row = run_one(spec, devices)
            except RunTimeout:
                row = failure_row(spec, "timeout", devices, time.perf_counter() - t0)
            except Exception as exc:
                traceback.print_exc()
                row = failure_row(spec, f"error: {type(exc).__name__}: {exc}"[:200], devices,
                                  time.perf_counter() - t0)
            finally:
                signal.alarm(0)
            w.writerow(row)
            f.flush()
            el = time.perf_counter() - t_start
            eta = el / i * (len(todo) - i)
            print(f"[{args.group}] {i}/{len(todo)} {spec['stage']} {spec['scenario']:13} {spec['sensor']:7} "
                  f"N={spec['drones']:<3} {spec['method']:8} s{spec['seed']} {spec['variant']:24} "
                  f"{row['status']:7} viol={row.get('violations', '-')} reached={row.get('reached', '-')} "
                  f"plan={row.get('plan_time_s', float('nan')):.2f}s | elapsed {el/60:.1f} min, "
                  f"eta {eta/60:.1f} min", flush=True)
    print(f"[{args.group}] finished, results in {out}", flush=True)


if __name__ == "__main__":
    main()
