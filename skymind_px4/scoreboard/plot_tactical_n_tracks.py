import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/home/skyminduser/skymind_recovery/reports/tactical_n_px4like_v2/"
COL = ["#2a6fdb", "#e07b00", "#2e9e5b", "#8a4fd0"]
fig, axs = plt.subplots(2, 2, figsize=(9, 8.6), dpi=140)
res = {(r["case"], r["tactical"]): r for r in json.load(open(D + "results.json")) if r["tactical"] in (False, True)}
for row, g in enumerate(("x4_diagonals", "plus4_headon")):
    for col, tag in enumerate(("none", "tac")):
        ax = axs[row][col]; j = json.load(open(f"{D}{g}_{tag}_track.json")); rows = j["rows"]; n = len(j["legs"])
        for i in range(n):
            ax.plot([r[2 + 2 * i] for r in rows], [r[1 + 2 * i] for r in rows], color=COL[i], lw=2, label=f"Drone {i + 1}")
            ax.plot(rows[0][2 + 2 * i], rows[0][1 + 2 * i], "o", color=COL[i], ms=7)
        r = res[(g, tag == "tac")]
        ax.set_title(f"{'x4: diagonals' if g.startswith('x4') else 'plus4: head-on pairs'} · {'NO avoidance' if tag == 'none' else 'SkyMind tactical'}\nclosest pair {r['min_sep_m']} m",
                     fontsize=10.5, loc="left", color="#1f2328")
        ax.set_aspect("equal"); ax.grid(color="#e3e8ee"); ax.set_xlabel("East (m)", color="#5d6b7a"); ax.set_ylabel("North (m)", color="#5d6b7a")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0][0].legend(fontsize=8.5, frameon=False, loc="lower left")
fig.suptitle("Four PX4-like x500 drones, right-hand rule (corrected harness): top-down tracks", x=0.02, ha="left", fontsize=12.5, color="#1f2328")
fig.text(0.02, 0.005, "dot = start · same receipt timing, every route reaches the centre together · PX4-like simulator, not PX4 SITL", fontsize=8.5, color="#5d6b7a")
fig.tight_layout(rect=(0, 0.02, 1, 0.97)); fig.savefig(D + "tracks_4drones.png"); print("ok")
