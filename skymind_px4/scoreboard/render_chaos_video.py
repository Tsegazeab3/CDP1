#!/usr/bin/env python3
"""
Render the city-in-chaos replay (chaos_city_replay.json) as a side-by-side MP4 for log books / presentations.
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python scoreboard/render_chaos_video.py REPLAY.json SCOREBOARD.json OUT.mp4
"""
import json
import sys

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.patches import Circle                                # noqa: E402

COL = {0: "#2b6cb0", 1: "#b7791f", 2: "#0e9384", 3: "#9aa6b2", 4: "#c53030"}
ROLE = {0: ("#d6336c", "MEDICAL"), 1: ("#6b46c1", "LOST SIGNAL"), 2: ("#dd6b20", "LOW BATTERY")}


def main():
    d = json.load(open(sys.argv[1]))
    agg = {a["key"]: a for a in json.load(open(sys.argv[2]))}
    top = max(agg.values(), key=lambda a: (a["zero_collision_runs"], -a["collisions"], a["delivered"]))
    best = {k for k, a in agg.items() if (a["zero_collision_runs"], a["collisions"], a["delivered"]) ==
            (top["zero_collision_runs"], top["collisions"], top["delivered"])}
    out = sys.argv[3]
    meta, sets = d["meta"], d["setups"]
    order = [k for k in ("none", "cpa_hold", "orca", "skymind", "full", "full_corridor", "full_v2") if k in sets]
    half, n = meta["half"], len(meta["starts"])
    nfr = max(len(sets[k]["frames"]) for k in order)
    ncol = 3 if len(order) > 4 else len(order)
    nrow = (len(order) + ncol - 1) // ncol
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.9 * nrow + 0.4), dpi=100, squeeze=False)
    axes = [a for row in axs for a in row][:len(order)]
    for a in [a for row in axs for a in row][len(order):]:
        a.axis("off")
    w = imageio.get_writer(out, fps=10, codec="libx264", quality=7, macro_block_size=8)
    lost, lowbat = meta["chaos"]["lost"], meta["chaos"]["lowbat"]
    for i in range(0, nfr):
        t = (i + 1) * meta["frame_dt"]
        for ax, k in zip(axes, order):
            ax.clear()
            fr = sets[k]["frames"][min(i, len(sets[k]["frames"]) - 1)]
            ax.set_xlim(-half - 2, half + 2)
            ax.set_ylim(-half - 2, half + 2)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for a in range(int(-half), int(half), 6):
                for b in range(int(-half), int(half), 6):
                    ax.add_patch(plt.Rectangle((a + 1, b + 1), 4, 4, color="#e8ecf0", zorder=0))
            ax.text(meta["starts"][0][1], meta["starts"][0][0] - 1.6, "H", color="#d6336c", ha="center", va="top",
                    fontsize=10, weight="bold")
            evs = [e for e in sets[k]["events"] if e["t"] <= t]
            ncol = sum(1 for e in evs if e["kind"] == "collision")
            cr = sum(1 for q in fr[1:n + 1] if q[2] == 4)
            dl = sum(1 for q in fr[1:n + 1] if q[2] == 3)
            for j in range(n):
                x, y, st = fr[j + 1]
                if st == 4:
                    ax.plot(y, x, marker="x", color=COL[4], ms=11, mew=3)
                    continue
                ax.add_patch(Circle((y, x), 1.0, color=COL[st], alpha=0.15, lw=0))
                ax.add_patch(Circle((y, x), 0.55, color=COL[st], lw=0))
                if j in ROLE and not (j == 1 and not (lost[1] <= t < lost[1] + lost[2])) and not (j == 2 and t < lowbat[1]):
                    c, lab = ROLE[j]
                    ax.add_patch(Circle((y, x), 1.4, fill=False, ec=c, lw=2, ls="--" if j == 1 else "-"))
                    ax.text(y + 1.6, x + 1.2, lab, color=c, fontsize=7, weight="bold")
            if len(fr) > n + 1:
                gx, gy = fr[n + 1]
                ax.add_patch(Circle((gy, gx), 1.0, fill=False, ec="#6b46c1", lw=1.5, ls=":"))
            for e in evs:
                if e["kind"] == "collision" and t - e["t"] < 1.5:
                    ax.add_patch(Circle((e["y"], e["x"]), 1.5 + 4 * (t - e["t"]), fill=False, ec="#c53030", lw=3,
                                 alpha=max(0.0, 1 - (t - e["t"]) / 1.5)))
            a = agg.get(k, {})
            ax.set_title(f"{sets[k]['label']}\ncollisions {ncol}   crashed {cr}   delivered {dl}/{n}", fontsize=10,
                         color="#0e9384" if k in best else "#16202a", weight="bold" if k in best else "normal")
            ax.text(-half - 1.5, -half - 1.6, f"5 cities: {a.get('zero_collision_runs', '?')}/5 with 0 collisions",
                    fontsize=8, color="#5b6977", va="top")
        fig.suptitle(f"SkyMind - city in chaos: 12 drones, medical emergency, lost signal (6-10 s), low battery (7 s)"
                     f"      t = {t:5.1f} s      (simulation, CDP1 group physics model, not PX4)", fontsize=11)
        fig.canvas.draw()
        import numpy as np
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        w.append_data(img)
    w.close()
    print("wrote", out, nfr, "frames")


if __name__ == "__main__":
    main()
