#!/usr/bin/env python3
"""Re-run the Stage A runs that stopped at the iteration budget, letting the planner keep going until its plan is valid.

Stage A used iters=5 (one round of ROUND_ITERATIONS) for every JAX planner, so 36 of 180 D4ORM-D runs ended with
stop_reason "iteration budget" and an invalid plan. Here the same runs (same scenario, sensor, drones, seed, 256 samples,
20 denoising steps) get --max-iters iterations (default 1000) and --timeout seconds each; everything else is unchanged.

    ~/CDP1/.venv/bin/python rerun_until_valid.py                          # D4ORM-D, all 36 runs
    ~/CDP1/.venv/bin/python rerun_until_valid.py --methods d4orm-d d4orm --limit 1

Rows are appended to output/rerun_until_valid.csv as each run ends; runs already there are skipped.
"""
import argparse
import csv
import os
import signal
import sys
import time

import pandas as pd

import ablation_study as ab

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["d4orm-d"])
    ap.add_argument("--max-iters", type=int, default=1000)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--horizon", type=float, default=ab.HORIZON_S, help="planning horizon, s (Stage A: 55)")
    ap.add_argument("--out", default=os.path.join(HERE, "output", "rerun_until_valid.csv"))
    a = ap.parse_args()
    ab.HORIZON_S = a.horizon

    runs = pd.read_csv(os.path.join(HERE, "output", "report", "all_runs.csv"))
    todo = runs[(runs.stage == "A") & runs.method.isin(a.methods) & (runs.stop_reason == "iteration budget")]
    todo = todo.sort_values(["drones", "method", "scenario", "sensor", "seed"])
    done = set()
    if os.path.isfile(a.out):
        for r in csv.DictReader(open(a.out)):
            done.add((r["method"], r["scenario"], r["sensor"], int(r["drones"]), int(r["seed"])))
    fields = list(ab.FIELDS) + ["horizon_s", "orig_iters", "orig_violations", "orig_reached_frac"]
    new = not os.path.isfile(a.out)
    signal.signal(signal.SIGALRM, ab._alarm)
    n = 0
    for r in todo.itertuples():
        key = (r.method, r.scenario, r.sensor, int(r.drones), int(r.seed))
        if key in done:
            continue
        if a.limit and n >= a.limit:
            break
        n += 1
        spec = dict(ab.BASE, stage="A-rerun", scenario=r.scenario, sensor=r.sensor, drones=int(r.drones),
                    method=r.method, seed=int(r.seed), iters=a.max_iters, variant=f"until_valid_max{a.max_iters}_h{a.horizon:g}")
        print(f"[{n}/{len(todo) - len(done)}] {key} ...", flush=True)
        t0 = time.time()
        signal.alarm(int(a.timeout))
        try:
            row = ab.run_one(spec, "cpu")
        except ab.RunTimeout:
            row = ab.failure_row(spec, "timeout", "cpu", time.time() - t0)
        except Exception as e:  # noqa: BLE001
            row = ab.failure_row(spec, f"error: {e}", "cpu", time.time() - t0)
        finally:
            signal.alarm(0)
        row.update(horizon_s=a.horizon, orig_iters=r.iterations_used, orig_violations=r.violations, orig_reached_frac=r.reached_frac)
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader(); new = False
            w.writerow(row)
        print(f"    {row.get('status')}: stop={row.get('stop_reason')} iters={row.get('iterations_used')} "
              f"viol {r.violations}->{row.get('violations')} reached {r.reached_frac:.2f}->{row.get('reached_frac')} "
              f"delay {row.get('delay_per_arrived_s')} plan {row.get('plan_time_s')} s  ({time.time() - t0:.0f} s)",
              flush=True)


if __name__ == "__main__":
    main()
