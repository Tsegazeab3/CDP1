#!/usr/bin/python3 -s
"""
SkyMind run analysis: comparison report + plots from RunLogger directories.

    python3 -s tools/analyze_runs.py RUN_DIR [RUN_DIR ...] --out REPORT_DIR

(`-s` ignores ~/.local, whose NumPy 2.x breaks the system matplotlib on this machine.)

Every number in the report is read from the runs' telemetry.csv / events.csv / summary.json, i.e. it is
MEASURED by the controller from PX4 telemetry. Each run's data source (Gazebo/PX4 or the offline kinematic
SIL model) is taken from run_meta.json and printed next to it; SIL runs are never flight evidence.
Runs without a valid summary are reported as "INCOMPLETE — NO VALID SUMMARY" (tools/run_status.py): they stay in
every table, get no final metrics, and only their partial telemetry facts are shown.
"""
import argparse
import math
import os

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_status import INCOMPLETE, final_metric, load  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette, slots 1-2 (dataviz skill references/palette.md, light surface).
C_D1, C_D2 = "#257de0", "#f47230"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CRIT = "#dc3c3d"
def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hold_spans(run):
    spans, start = [], None
    for e in run["ev"]:
        if e["kind"] == "CPA_HOLD":
            start = (float(e["t_s"]), e["drone"])
        elif e["kind"] == "CPA_RELEASE" and start:
            spans.append((start[0], float(e["t_s"]), start[1]))
            start = None
    if start:
        spans.append((start[0], None, start[1]))
    return spans


def plot_separation(run, path):
    if not run["tel"]:
        return False
    t = [fnum(r["t_s"]) for r in run["tel"]]
    sep = [fnum(r["sep_3d"]) for r in run["tel"]]
    air = [r for r in run["tel"] if r["state"] in ("ROUTE",)]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    style(ax)
    for (a, b, d) in hold_spans(run):
        ax.axvspan(a, b if b is not None else t[-1], color=C_D2 if d == "UAV 2" else C_D1, alpha=0.10, lw=0)
        ax.text(a, 0.3, f" {d} CPA hold", color=INK2, fontsize=8, va="bottom")
    ax.plot(t, sep, color=INK, lw=2)
    for y, txt, col in ((3.5, "CPA conflict threshold 3.5 m", INK2), (1.0, "critical abort 1.0 m", CRIT)):
        ax.axhline(y, color=col, lw=1, ls=(0, (4, 3)))
        ax.text(t[-1], y, f"{txt} ", color=col, fontsize=8, ha="right", va="bottom")
    if air:
        ax.set_xlim(fnum(air[0]["t_s"]) - 5, fnum(air[-1]["t_s"]) + 5)
    ms = final_metric(run, "min_sep_airborne_m")
    if ms is not None:
        tm = run["summary"]["min_sep_airborne_at_s"]
        ax.plot([tm], [ms], "o", ms=7, color=INK, mec="white", mew=2)
        ax.annotate(f"min {ms:.2f} m", (tm, ms), textcoords="offset points", xytext=(6, 6), fontsize=9, color=INK)
    finite = [v for v in sep if v is not None]
    ax.set_ylim(0, (max(finite) if finite else 10.0) * 1.08)
    ax.set_xlabel("time since controller start (s)", color=INK2, fontsize=9)
    ax.set_ylabel("3-D separation (m)", color=INK2, fontsize=9)
    head = f"{run['label']} - measured separation" if run["summary_valid"] else \
        f"{run['label']} - {INCOMPLETE}: partial telemetry only, no final minimum"
    ax.set_title(f"{head}\n{run['source']}", fontsize=10, color=CRIT if not run["summary_valid"] else INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_tracks(run, path):
    if not run["tel"] or "config" not in run["meta"]:
        return False
    fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=150)
    style(ax)
    cfg = run["meta"]["config"]
    for uid, col in ((1, C_D1), (2, C_D2)):
        rows = [r for r in run["tel"] if r["state"] in ("TAKEOFF", "ROUTE", "LANDING", "ABORT")]
        e = [fnum(r[f"uav{uid}_e"]) for r in rows]
        n = [fnum(r[f"uav{uid}_n"]) for r in rows]
        ax.plot(e, n, color=col, lw=2)
        route = cfg["ROUTES_NE"][str(uid)] if str(uid) in cfg["ROUTES_NE"] else cfg["ROUTES_NE"][uid]
        ax.plot([p[1] for p in route], [p[0] for p in route], color=col, lw=1, ls=(0, (2, 3)), alpha=0.7)
        ax.plot([e[0]], [n[0]], "o", ms=8, color=col, mec="white", mew=2)
        ax.annotate(f"Drone {uid} start", (e[0], n[0]), textcoords="offset points", xytext=(6, -12), fontsize=8,
                    color=INK)
        held = [r for r in rows if r[f"uav{uid}_cpa_holding"] == "1"]
        if held:
            ax.plot([fnum(held[-1][f"uav{uid}_e"])], [fnum(held[-1][f"uav{uid}_n"])], "s", ms=8, color=col,
                    mec="white", mew=2)
            ax.annotate("hold", (fnum(held[-1][f"uav{uid}_e"]), fnum(held[-1][f"uav{uid}_n"])),
                        textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK)
    x = cfg["INTERSECTION_NE"]
    ax.plot([x[1]], [x[0]], "x", ms=9, color=INK, mew=2)
    ax.annotate("crossing", (x[1], x[0]), textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK)
    ax.set_aspect("equal")
    ax.set_xlabel("East (m, shared frame)", color=INK2, fontsize=9)
    ax.set_ylabel("North (m, shared frame)", color=INK2, fontsize=9)
    ax.set_title(f"{run['label']} - flown tracks (solid) vs planned (dashed)" +
                 ("" if run["summary_valid"] else f"\n{INCOMPLETE}"), fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_comparison(runs, path):
    groups, other = {}, {}
    for r in runs:
        v = final_metric(r, "min_sep_airborne_m")
        if v is not None:
            groups.setdefault(r["label"], []).append(v)
        if r["status"] != "COMPLETED":
            other.setdefault(r["label"], []).append(r["status"].split(" ")[0])
    labels = sorted(set(groups) | set(other))[::-1]   # A at the top; conditions with no valid run still shown
    if not labels:
        return False
    sources = sorted({"SIL model (offline, not flight evidence)" if r["sil"] else r["source"] for r in runs})
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.55 * len(labels)), dpi=150)
    style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    worst = [min(groups[k]) if k in groups else 0.0 for k in labels]
    ax.barh(range(len(labels)), worst, height=0.5, color=C_D1)
    xmax = (max(max(v) for v in groups.values()) if groups else 5.0) * 1.35
    for i, k in enumerate(labels):
        vals = groups.get(k, [])
        if vals:
            ax.plot(vals, [i] * len(vals), "o", ms=6, color=INK, mec="white", mew=1.5)
        note = f"worst {min(vals):.2f} m  (n={len(vals)} with summary)" if vals else "no valid summary"
        if other.get(k):
            counts = {x: other[k].count(x) for x in sorted(set(other[k]))}
            note += "  | not completed: " + ", ".join(f"{n}x {x}" for x, n in counts.items())
        ax.text(xmax * 0.99, i, note, va="center", ha="right", fontsize=8, color=CRIT if other.get(k) else INK)
    top = len(labels) - 0.5
    for x, txt, col in ((3.5, "3.5 m CPA threshold", INK2), (1.0, "1.0 m abort", CRIT)):
        ax.axvline(x, color=col, lw=1, ls=(0, (4, 3)))
        ax.text(x, top, f" {txt}", color=col, fontsize=8, va="bottom")
    ax.set_ylim(-0.5, top + 0.45)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("minimum airborne 3-D separation (m) - bar: worst run, dots: each run", color=INK2, fontsize=9)
    ax.set_title("Minimum separation by condition\nsource: " + "; ".join(sources), fontsize=10, color=INK,
                 loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def fmt(v, nd=2, unit=""):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}{unit}"
    return str(v)


def report(runs, out):
    lines = ["# SkyMind comparison report", "",
             "All values are **measured** from the listed run logs. The *source* column states where the data came "
             "from; runs from the offline kinematic SIL model are NOT flight evidence. Runs whose status is not "
             "COMPLETED are kept in every table. A run marked **" + INCOMPLETE + "** has no final metrics: only its "
             "partial telemetry facts are shown and nothing is computed from them.", "",
             "## Run status", "", "| run | condition | source | status | problems | partial telemetry (rows / last state "
             "/ last t) | exceptions.log |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        p = r["partial"]
        lines.append(f"| {r['name']} | {r['label']} | {'SIL model' if r['sil'] else r['source']} | **{r['status']}** | "
                     f"{'; '.join(r['problems']) or '-'} | {p['rows']} / {p['last_state'] or '-'} / "
                     f"{p['last_t_s'] or '-'} s | {'yes' if p['exceptions_logged'] else 'no'} |")
    by_cond = {}
    for r in runs:
        by_cond.setdefault(r["label"], []).append(r["status"])
    lines += ["", "| condition | runs | completed | failed | incomplete / inconsistent |", "|---|---|---|---|---|"]
    for k in sorted(by_cond):
        st = by_cond[k]
        lines.append(f"| {k} | {len(st)} | {st.count('COMPLETED')} | {sum(x.startswith('FAILED') for x in st)} | "
                     f"{sum(x.startswith('INCOMPLETE') or x.startswith('INCONSISTENT') for x in st)} |")
    lines += ["", "## Measured results (final metrics only from valid summaries)", "",
              "| run | status | completed | landed | min sep (m) | at (s) | first conflict prediction "
              "(t, sep, d_cpa, v_close) | prediction lead before min sep (s)* | CPA holds (start-end, duration s) | "
              "guard trips | controller faults | route phase (s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        if not r["summary_valid"]:
            lines.append(f"| {r['name']} | **{r['status']}** | - | - | - | - | - | - | - | - | - | - |")
            continue
        s = r["summary"]
        fc = s.get("first_conflict_prediction")
        fcs = "-" if not fc else (f"{fc['t_s']:.1f}s, {fc['sep_m']:.2f}m, {fc['d_cpa_m']:.2f}m, "
                                  f"{fc['v_close_ms']:+.2f}m/s" + (" (shadow)" if fc.get("shadow") else ""))
        holds = "; ".join(f"{h['drone']} {h['start_s']}-{h['end_s']} ({h['duration_s']})"
                          for h in s.get("cpa_holds", [])) or "-"
        g = s.get("guard_trips", 0)
        gw = s.get("guard_would_trip_baseline", 0)
        lines.append(
            f"| {r['name']} | {r['status']} | {fmt(s.get('mission_completed'))} | "
            f"{fmt(all(s.get('landed_confirmed', [False])))} | "
            f"{fmt(s.get('min_sep_airborne_m'))} | {fmt(s.get('min_sep_airborne_at_s'), 1)} | {fcs} | "
            f"{fmt(s.get('detection_lead_time_to_min_sep_s'), 1)} | {holds} | {g}" + (f" (would: {gw})" if gw else "")
            + f" | {s.get('controller_faults', '-')} | {fmt(s.get('route_phase_s'), 1)} |")
    lines += ["", "\\* For the uncoordinated baseline this is the warning time the CPA predictor (shadow) would have given "
              "before the closest approach. For coordinated runs the minimum occurs after the conflict was resolved, so "
              "compare their first-prediction time with the baseline's closest-approach time instead.",
              "", "## Anomalies / safety events", ""]
    for r in runs:
        bad = [e for e in r["ev"] if e.get("kind") in ("ABORT", "PX4_FAILSAFE", "GUARD_TRIP", "CPA_CLEAR_RESET",
                                                        "EXCEPTION", "EMERGENCY", "LAST_RESORT")
               and not (e.get("kind") == "PX4_FAILSAFE" and e.get("detail") == "False")]
        if r["status"] != "COMPLETED" or bad:
            lines.append(f"- **{r['name']}** status: **{r['status']}**"
                         + (f" ({'; '.join(r['problems'])})" if r["problems"] else "") + ": " +
                         ("; ".join(f"{e.get('t_s')}s {e.get('kind')} {e.get('drone')} {e.get('detail')}" for e in bad)
                          or "no anomaly events logged"))
    if lines[-1] == "":
        lines.append("- none recorded (all runs COMPLETED with no anomaly events)")
    lines += ["", "## Figures", "", "- `comparison_min_separation.png`"]
    for r in runs:
        lines.append(f"- `{r['name']}_separation.png`, `{r['name']}_tracks.png`" if r["tel"] else
                     f"- {r['name']}: no telemetry - no figures")
    with open(os.path.join(out, "COMPARISON_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [load(d) for d in a.runs]
    for r in runs:
        for fn, suffix in ((plot_separation, "separation"), (plot_tracks, "tracks")):
            try:
                fn(r, os.path.join(a.out, f"{r['name']}_{suffix}.png"))
            except Exception as e:      # a damaged partial log must not hide the other runs
                r["problems"].append(f"{suffix} plot failed ({type(e).__name__})")
    plot_comparison(runs, os.path.join(a.out, "comparison_min_separation.png"))
    report(runs, a.out)
    print(f"report: {os.path.join(a.out, 'COMPARISON_REPORT.md')}")


if __name__ == "__main__":
    main()
