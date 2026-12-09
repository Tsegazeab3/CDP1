#!/usr/bin/env python3
"""Side-by-side video of one seeded emergency: today's SkyMind (medical priority) vs ambulance mode (emergency dispatch
+ pad priority). Same city, same background orders, same emergency; frames from ambulance_experiment.run().
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python order/ambulance_video.py OUTDIR [seed]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imageio_ffmpeg
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import ambulance_experiment as ae
import skymind_order as so

out = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 16
os.makedirs(out, exist_ok=True)
runs = {}
for c in ("priority", "dispatch"):
    fr = []; r = ae.run(c, seed, out, "grid", frames=fr, frame_dt=0.5); runs[c] = (r, fr)
    print(c, json.dumps(r))
T = max(len(runs[c][1]) for c in runs)
hubs = so.CITY_HUBS
fig, axs = plt.subplots(1, 2, figsize=(16, 9), dpi=100); fig.patch.set_facecolor("#0b121b")
TITLE = {"priority": "TODAY'S SKYMIND\nmedical priority (others keep a wider berth)",
         "dispatch": "AMBULANCE MODE\nemergency dispatch + pad priority"}
trails = {c: [] for c in runs}


def draw(i):
    for ax, c in zip(axs, runs):
        r, fr = runs[c]
        f = fr[min(i, len(fr) - 1)]
        ax.clear(); ax.set_facecolor("#0f1a26"); ax.set_xlim(-75, 75); ax.set_ylim(-92, 80); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color("#2a3a50")
        for h, (n, e) in hubs.items():                       # plot east -> x, north -> y
            col = "#ff5f56" if h in ("Hospital", "Clinic") else "#5b6b7e"
            ax.add_patch(plt.Rectangle((e - 3, n - 3), 6, 6, color=col, alpha=0.35))
            ax.text(e, n - 7.5, h + (" (defibrillator)" if h == "Hospital" else " (patient)" if h == "Clinic" else ""),
                    color="#c9d6e3" if col != "#ff5f56" else "#ff8a80", ha="center", fontsize=9)
        for (did, x, y, alt, med, yld, avd, st, hold) in f["drones"]:
            if med:
                trails[c].append((y, x)) if i < len(fr) else None
            col = "#ff5f56" if med else ("#5b6b7e" if st in ("idle", "grounded") else "#4c9aff")
            ax.scatter([y], [x], s=150 if med else 60, c=col, zorder=3, edgecolors="white" if med else "none")
            if hold:
                ax.scatter([y], [x], s=330, facecolors="none", edgecolors="#f0b429", linewidths=2, zorder=2)
        if trails[c]:
            ax.plot([p[0] for p in trails[c]], [p[1] for p in trails[c]], color="#ff5f56", lw=2, alpha=0.6)
        done = f["status"] == "delivered"
        tt = r["response_s"] if done else max(0.0, f["t"])
        ax.set_title(TITLE[c], color="white", fontsize=14, fontweight="bold", pad=10)
        ax.text(-72, 74, f"emergency + {tt:5.1f} s", color="#ffd166" if not done else "#7ee787", fontsize=17, family="monospace",
                fontweight="bold")
        md = next((d for d in f["drones"] if d[0] == f["med"]), None)
        grounded = md is not None and md[3] < 0.5
        assigned = ("drone waiting ON ITS PAD: Hospital pad booked for later\n(first come, first served)" if grounded
                    else "drone flying to the Hospital") if c == "priority" else \
                   ("nearest drone with no parcel taken (its order re-queued);\nHospital pad given to it, others wait")
        stat = {"queued": "waiting for a free drone", "assigned": assigned,
                "flying": "DEFIBRILLATOR IN FLIGHT", "landing": "landing at the patient", "delivered": "DELIVERED"}.get(f["status"], f["status"])
        ax.text(-72, 66, stat, color="#c9d6e3", fontsize=11)
        if done:
            ax.text(0, -80, f"DEFIBRILLATOR DELIVERED\n{r['response_s']:.1f} s after the call", color="#7ee787", ha="center",
                    fontsize=18, fontweight="bold", bbox=dict(facecolor="#0b121b", edgecolor="#7ee787", boxstyle="round"))
    a, b = runs["priority"][0]["response_s"], runs["dispatch"][0]["response_s"]
    fig.suptitle(f"SkyMind - medical emergency in a busy city (16 drones, simulated)   "
                 + (f"ambulance mode: {a - b:.0f} s sooner" if i >= T - 1 or all(runs[c][1][min(i, len(runs[c][1]) - 1)]["status"] == "delivered" for c in runs) else ""),
                 color="white", fontsize=15, y=0.985)
    fig.text(0.5, 0.015, "red = medical drone (+ path)  ·  blue = deliveries  ·  amber ring = waiting because its pad was given to the "
             "medical drone  ·  same seed, same orders in both", color="#8a9bb0", ha="center", fontsize=10)


w = FFMpegWriter(fps=10, bitrate=4000)
with w.saving(fig, os.path.join(out, f"ambulance_side_by_side_s{seed}.mp4"), dpi=100):
    for i in range(T + 30):                                   # hold the last frame 3 s
        for t_ in fig.texts[:]:
            t_.remove()
        draw(i); w.grab_frame()
        if i in (10, T // 3, T - 1):
            fig.savefig(os.path.join(out, f"still_s{seed}_{i:03d}.png"), facecolor=fig.get_facecolor())
json.dump({c: runs[c][0] for c in runs}, open(os.path.join(out, f"video_runs_s{seed}.json"), "w"), indent=1)
print("frames", T)
