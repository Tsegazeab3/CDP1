import json, statistics
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rs = json.load(open("/home/skyminduser/skymind_recovery/order_platform/chaos_v1/chaos_results.json"))
OUT = "/home/skyminduser/skymind_recovery/reports/chaos_v1/"
INK, MUTE, GRID, SURF = "#1f2328", "#5d6b7a", "#e3e8ee", "#ffffff"
GOOD, BAD = "#2e7d32", "#c62828"
LABEL = {"baseline": "Normal operation", "spoof_jump_nocheck": "GNSS jump, no check", "spoof_jump_check": "GNSS jump, check ON",
         "spoof_drift_nocheck": "GNSS drift, no check", "spoof_drift_check": "GNSS drift, check ON", "land_all": "Land all now",
         "central_down_none": "SkyMind down, no fallback", "central_down_hold": "SkyMind down, hold fallback",
         "central_down_v2v": "SkyMind down, V2V fallback"}
conds = list(LABEL)
worst = [min(r["min_sep_event_window_m"] for r in rs if r["condition"] == c and r["min_sep_event_window_m"] is not None) for c in conds]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150); fig.patch.set_facecolor(SURF)
y = range(len(conds))[::-1]
cols = [GOOD if w >= 2.0 else BAD for w in worst]
ax.barh(list(y), worst, height=0.55, color=cols, edgecolor=SURF, linewidth=2)
ax.axvline(2.0, color=INK, lw=1.2, ls=(0, (4, 3)))
ax.text(2.05, -0.75, "near-miss line 2 m", color=INK, fontsize=8.5, va="center")
for yi, w in zip(y, worst):
    ax.text(max(w, 2.0) + 0.08, yi, f"{w:.2f} m", va="center", color=INK, fontsize=9.5)
ax.set_yticks(list(y)); ax.set_yticklabels([LABEL[c] for c in conds])
ax.set_xlabel("Worst true 3-D separation during the event window (5 seeds, 16 drones)")
ax.set_xlim(0, max(worst) + 0.9); ax.set_ylim(-1.1, len(conds) - 0.4); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.set_title("Chaos tests on the SkyMind Order city: who stays apart?", loc="left", color=INK, fontsize=12.5, pad=12)
fig.text(0.01, 0.01, "green = no near miss in any run · red = at least one run below 2 m · group physics model + ORCA (Python-RVO2)",
         color=MUTE, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT + "chaos_worst_separation.png", facecolor=SURF)
# second chart: spoofing consequences, check off vs on (two measures -> two small multiples, same categories)
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=150); fig.patch.set_facecolor(SURF)
cases = [("spoof_jump_nocheck", "spoof_jump_check", "GNSS jump"), ("spoof_drift_nocheck", "spoof_drift_check", "GNSS drift")]
for ax, (key, title) in zip(axs, (("near_miss_with_target", "Near misses involving the spoofed drone"),
                                  ("delivered_off_pad", "Deliveries landed > 2 m from the pad"))):
    xs, vals, cs = [], [], []
    for off, on, nm in cases:
        for c, tag, col in ((off, "check off", BAD), (on, "check ON", GOOD)):
            xs.append(f"{nm}\n{tag}"); vals.append(sum(r[key] or 0 for r in rs if r["condition"] == c)); cs.append(col)
    ax.bar(range(4), vals, color=cs, width=0.6, edgecolor=SURF, linewidth=2)
    for i, v in enumerate(vals): ax.text(i, v + 0.3, str(v), ha="center", color=INK, fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(xs, fontsize=8.6); ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.set_ylim(0, max(vals) + 3)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.text(0.01, 0.01, "totals over 5 seeds · baseline (no spoofing) has some off-pad landings too: landing drones are pushed sideways by ORCA",
         color=MUTE, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT + "chaos_spoofing_effect.png", facecolor=SURF)
print("ok")
