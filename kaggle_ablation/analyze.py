#!/usr/bin/env python3
"""Turns ablation CSVs into Pareto fronts, tables and plots.

Pareto criteria per situation (scenario x sensor x fleet size), seed-averaged:
  minimise separation violations, maximise goals reached,
  minimise delay per arrived drone, minimise warm plan time.
A planner is on the front if no other planner is at least as good on all four
and strictly better on one. No weights, no single winner (agreed design).

    python analyze.py results_jax.csv results_search.csv --out report/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CRITERIA = [("violations", "min"), ("reached_frac", "max"), ("delay_per_arrived_s", "min"), ("plan_time_s", "min")]
METRICS = ["violations", "reached_frac", "delay_per_arrived_s", "energy_wh_per_arrived",
           "layer_transitions", "plan_time_s", "compile_time_s", "min_sep_ratio"]
MARKERS = {"straight": "x", "sipp": "s", "sipp-3d": "D", "fcfs": "P",
           "d4orm": "o", "d4orm-d": "*", "mppi": "^", "cem": "v"}


def pareto_mask(df: pd.DataFrame) -> np.ndarray:
    vals = np.column_stack([df[c].to_numpy(float) * (1 if d == "min" else -1) for c, d in CRITERIA])
    vals = np.nan_to_num(vals, nan=np.inf)  # nothing arrived -> worst possible
    keep = np.ones(len(df), bool)
    for i in range(len(df)):
        dominated_by = np.all(vals <= vals[i], axis=1) & np.any(vals < vals[i], axis=1)
        keep[i] = not dominated_by.any()
    return keep


def agg(df, by):
    g = df.groupby(by, dropna=False)
    out = g[METRICS].mean()
    out["violations_sd"] = g["violations"].std()
    out["reached_frac_sd"] = g["reached_frac"].std()
    out["safe_runs"] = g.apply(lambda x: int(((x.violations == 0) & (x.reached_frac == 1)).sum()))
    out["runs"] = g.size()
    return out.reset_index()


def md(df: pd.DataFrame, floatfmt=".2f") -> str:
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:  # tabulate missing
        return "```\n" + df.to_string(index=False) + "\n```"


def stage_a(df, out: Path, lines):
    a = df[df.stage == "A"]
    if a.empty:
        return
    cell = ["scenario", "sensor", "drones"]
    s = agg(a, cell + ["method"])
    fronts = []
    for _, grp in s.groupby(cell):
        grp = grp.copy()
        grp["pareto"] = pareto_mask(grp)
        fronts.append(grp)
    s = pd.concat(fronts)
    s.to_csv(out / "stageA_situation_map.csv", index=False)

    lines.append("## Stage A — situation map (Pareto-optimal planners per situation)\n")
    lines.append("Seed-averaged. A planner is listed if nothing beats it on all of: violations, goals reached, "
                 "delay, warm plan time. `safe` = runs with 0 violations and 100 % goals.\n")
    rows = []
    for key, grp in s.groupby(cell):
        front = grp[grp.pareto].sort_values(["violations", "reached_frac"], ascending=[True, False])
        rows.append({
            "scenario": key[0], "sensor": key[1], "N": key[2],
            "pareto front (viol / reached / delay s / plan s)": "; ".join(
                f"**{r.method}** ({r.violations:.1f}/{r.reached_frac:.0%}/{r.delay_per_arrived_s:.1f}/"
                f"{r.plan_time_s:.2f}, safe {r.safe_runs}/{r.runs})" for r in front.itertuples()),
        })
    lines.append(md(pd.DataFrame(rows)) + "\n")

    # Counting how often each planner is on the front, split by factor.
    for factor in ["scenario", "sensor", "drones"]:
        t = s.pivot_table(index="method", columns=factor, values="pareto", aggfunc="mean")
        lines.append(f"\nShare of situations where a planner is Pareto-optimal, by **{factor}**:\n")
        lines.append(md((t * 100).round(0).reset_index(), floatfmt=".0f") + "\n")

    # Plots: delay vs plan time per (scenario, sensor), point size = density
    for (scen, sensor), grp in s.groupby(["scenario", "sensor"]):
        fig, axes = plt.subplots(1, len(grp.drones.unique()), figsize=(4.2 * len(grp.drones.unique()), 3.8),
                                 sharey=False, squeeze=False)
        for ax, (n, g) in zip(axes[0], grp.groupby("drones")):
            for r in g.itertuples():
                safe = r.violations == 0 and r.reached_frac == 1
                ax.scatter(r.plan_time_s, r.delay_per_arrived_s, marker=MARKERS.get(r.method, "o"),
                           s=90, facecolors="none" if not safe else None,
                           edgecolors="black" if r.pareto else "grey", linewidths=1.6 if r.pareto else 0.8,
                           label=r.method)
                ax.annotate(f"{r.method}\n{r.violations:.0f}v {r.reached_frac:.0%}", (r.plan_time_s, r.delay_per_arrived_s),
                            fontsize=6.5, xytext=(4, 2), textcoords="offset points")
            ax.set_xscale("log")
            ax.set_title(f"N={n}")
            ax.set_xlabel("warm plan time (s, log)")
            ax.set_ylabel("delay per arrived drone (s)")
            ax.grid(alpha=0.3)
        fig.suptitle(f"{scen} · {sensor}  (filled = safe, bold edge = Pareto)")
        fig.tight_layout()
        fig.savefig(out / f"pareto_{scen}_{sensor}.png", dpi=130)
        plt.close(fig)


def stage_simple(df, stage, by, title, out: Path, lines):
    d = df[df.stage == stage]
    if d.empty:
        return
    s = agg(d, by)
    s.to_csv(out / f"stage{stage}.csv", index=False)
    lines.append(f"\n## Stage {stage} — {title}\n")
    cols = by + ["violations", "reached_frac", "delay_per_arrived_s", "plan_time_s", "safe_runs", "runs"]
    lines.append(md(s[cols]) + "\n")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_csv(p) for p in args.csvs if Path(p).exists() and Path(p).stat().st_size > 0]
    if not frames:
        raise SystemExit("no result CSVs found")
    df = pd.concat(frames, ignore_index=True)
    bad = df[df.status != "ok"]
    df = df[df.status == "ok"].copy()
    df.to_csv(out / "all_runs.csv", index=False)

    lines = ["# CDP1 strategic deconfliction — ablation results\n",
             f"{len(df)} successful runs, {len(bad)} timed out / errored. Device(s): "
             f"{', '.join(sorted(df.devices.dropna().unique()))}\n"]
    if len(bad):
        lines.append("Failed runs by method and status:\n")
        lines.append(md(bad.groupby(["stage", "method", "status"]).size().reset_index(name="count")) + "\n")

    stage_a(df, out, lines)
    sb = stage_simple(df, "B", ["scenario", "drones", "method", "samples"], "sample budget (RTK-GPS)", out, lines)
    stage_simple(df, "C", ["scenario", "method", "variant"], "D4ORM component ablation (RTK-GPS, N=20)", out, lines)
    sd = stage_simple(df, "D", ["scenario", "method", "time_budget_s"], "equal wall-clock budget (RTK-GPS, N=30)",
                      out, lines)

    for s, x, name in [(sb, "samples", "stageB_samples.png"), (sd, "time_budget_s", "stageD_budget.png")]:
        if s is None:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for (scen, method), g in s.groupby(["scenario", "method"]):
            g = g.groupby(x)[["violations", "reached_frac"]].mean().reset_index()
            axes[0].plot(g[x], g.violations, marker="o", label=f"{method} · {scen}")
            axes[1].plot(g[x], g.reached_frac, marker="o", label=f"{method} · {scen}")
        axes[0].set_ylabel("separation violations")
        axes[1].set_ylabel("goals reached (fraction)")
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlabel(x)
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / name, dpi=130)
        plt.close(fig)

    (out / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
