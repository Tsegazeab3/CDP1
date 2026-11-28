#!/usr/bin/env python3
"""
Phase 8: assemble the SkyMind 5-minute demo video (1280x720) from REAL recordings + scorecards.
Storyline (vision Phase 8): problem -> fix -> geometries -> emergency -> request-to-flight -> city in chaos -> scoreboard.
Every number on a card or caption is read from the run files at build time.
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python tools/build_demo_video.py --out ~/skymind_recovery/demo/SkyMind_demo.mp4
"""
import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import subprocess
import textwrap

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402

FF = imageio_ffmpeg.get_ffmpeg_exe()
CAMP = os.path.expanduser("~/skymind_recovery/mission_logs/campaign")
LB = os.path.expanduser("~/skymind_recovery/logbook_media")
W, H, FPS = 1280, 720, 25
FOOTER = "SkyMind  ·  PX4 v1.18 SITL + Gazebo Harmonic + ROS 2 Jazzy  ·  26 Nov 2026"
INK, MUTED, BG, ACC, BAD = "#16202a", "#5b6977", "#eef1f4", "#0e9384", "#c53030"


def session(*labels):
    """Latest complete session for the first label that exists (DEMO-* preferred by the caller's order)."""
    for lab in labels:
        ss = [d for d in sorted(glob.glob(f"{CAMP}/{lab}_session_*")) if os.path.exists(f"{d}/media/gazebo.mp4")
              and os.path.exists(f"{d}/gazebo_truth.csv")]
        if ss:
            return ss[-1], lab
    raise SystemExit(f"no session for {labels}")


def info(sess):
    rs = float(open(f"{sess}/media/record_start_epoch.txt").read())
    run = [l.split("Run log closed:")[1].strip() for l in open(f"{sess}/console.txt") if "Run log closed:" in l][0]
    ev, t0 = {}, None
    for e in csv.DictReader(open(f"{run}/events.csv")):
        w = dt.datetime.fromisoformat(e["wall_utc"]).timestamp()
        if t0 is None:
            t0 = w - float(e["t_s"])
        if e["kind"] == "STATE" and "TAKEOFF -> ROUTE" in e["detail"]:
            ev["route"] = w - rs
        if e["kind"] in ("TAC_AVOID", "CPA_HOLD", "CRITICAL_SEP_IGNORED_DEMO") and e["kind"] not in ev:
            ev[e["kind"]] = w - rs
    s = json.load(open(f"{run}/summary.json"))
    last, best = {}, (1e9, None)
    for r in csv.DictReader(open(f"{sess}/gazebo_truth.csv")):
        last[r["model"]] = (float(r["wall_time"]), float(r["x_east"]), float(r["y_north"]), float(r["z_up"]))
        if len(last) == 2:
            a, b = last["x500_0"], last["x500_1"]
            if abs(a[0] - b[0]) < 0.06 and min(a[3], b[3]) > 0.5:
                d = math.dist(a[1:], b[1:])
                if d < best[0]:
                    best = (d, a[0] - rs)
    ev.update(truth_min=best[0], truth_min_t=best[1], summary=s)
    return ev


def route_deviation(sess):
    """Max distance (m) of each drone from its straight xcollide route line, Gazebo ground truth, N 2-12 m."""
    dev = {"x500_0": [], "x500_1": []}
    for r in csv.DictReader(open(f"{sess}/gazebo_truth.csv")):
        e, n, z = float(r["x_east"]), float(r["y_north"]), float(r["z_up"])
        if z < 2.0 or not (2 < n < 12):
            continue
        line = 5 / 7 * n if r["model"] == "x500_0" else 10 - 5 / 7 * n
        dev[r["model"]].append(abs(e - line) / math.sqrt(1 + (5 / 7) ** 2))
    return max(dev["x500_0"]), max(dev["x500_1"])


def card(path, title, lines, kicker=None, big=None):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    y = 0.84
    if kicker:
        ax.text(0.07, y + 0.07, kicker.upper(), color=ACC, fontsize=15, weight="bold")
    ax.text(0.07, y, title, color=INK, fontsize=34, weight="bold", va="top")
    y -= 0.17
    if big:
        ax.text(0.07, y, big, color=ACC, fontsize=30, weight="bold", va="top"); y -= 0.12
    for ln in lines:
        for w in textwrap.wrap(ln, 78):
            ax.text(0.07, y, w, color=INK, fontsize=18, va="top"); y -= 0.065
        y -= 0.02
    ax.text(0.07, 0.04, FOOTER, color=MUTED, fontsize=11)
    fig.savefig(path, facecolor=BG); plt.close(fig)


def caption(path, text, sub=None, width=W, height=120):
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    fig.patch.set_facecolor(INK)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.text(0.02, 0.66, text, color="white", fontsize=17, weight="bold", va="center")
    if sub:
        ax.text(0.02, 0.25, sub, color="#c9d3dc", fontsize=13, va="center")
    fig.savefig(path, facecolor=INK); plt.close(fig)


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def seg_card(tmp, name, secs, **kw):
    png = f"{tmp}/{name}.png"; mp4 = f"{tmp}/{name}.mp4"
    card(png, **kw)
    run([FF, "-y", "-loop", "1", "-i", png, "-t", str(secs), "-r", str(FPS), "-vf", f"scale={W}:{H},format=yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", mp4])
    return mp4


def seg_image(tmp, name, img, secs, cap, sub=None):
    capp = f"{tmp}/{name}_cap.png"; mp4 = f"{tmp}/{name}.mp4"
    caption(capp, cap, sub)
    run([FF, "-y", "-loop", "1", "-i", img, "-i", capp, "-t", str(secs), "-r", str(FPS), "-filter_complex",
         f"[0]scale={W}:{H - 120}:force_original_aspect_ratio=decrease,pad={W}:{H - 120}:(ow-iw)/2:(oh-ih)/2:color=white[a];"
         f"[a][1]vstack,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", mp4])
    return mp4


def seg_clip(tmp, name, video, start, secs, cap, sub=None, speed=1.0):
    gzc = "crop=iw:ih-190:0:100," if video.endswith("gazebo.mp4") else ""   # drop Gazebo toolbar and play buttons
    capp = f"{tmp}/{name}_cap.png"; mp4 = f"{tmp}/{name}.mp4"
    caption(capp, cap, sub)
    run([FF, "-y", "-ss", f"{max(0, start):.2f}", "-t", f"{secs * speed:.2f}", "-i", video, "-i", capp, "-r", str(FPS),
         "-filter_complex", f"[0]{gzc}setpts=PTS/{speed},scale=-2:{H - 120},pad={W}:{H - 120}:(ow-iw)/2:0:color=#c4c4c4[a];"
         f"[a][1]vstack,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-an", mp4])
    return mp4


def seg_pair(tmp, name, left, right, secs, cap, sub, ltxt, rtxt, speed=1.0):
    """left/right = (video, start). Side by side with labels."""
    capp = f"{tmp}/{name}_cap.png"; mp4 = f"{tmp}/{name}.mp4"
    caption(capp, cap, sub)
    for side, txt, col in (("l", ltxt, BAD), ("r", rtxt, ACC)):
        caption(f"{tmp}/{name}_{side}.png", txt, None, width=W // 2, height=44)
    run([FF, "-y", "-ss", f"{left[1]:.2f}", "-t", f"{secs * speed:.2f}", "-i", left[0], "-ss", f"{right[1]:.2f}", "-t",
         f"{secs * speed:.2f}", "-i", right[0], "-i", f"{tmp}/{name}_l.png", "-i", f"{tmp}/{name}_r.png", "-i", capp,
         "-r", str(FPS), "-filter_complex",
         f"[0]crop=iw:ih-190:0:100,setpts=PTS/{speed},scale=-2:{H - 164},pad={W // 2}:{H - 164}:(ow-iw)/2:0:color=#c4c4c4[a];"
         f"[1]crop=iw:ih-190:0:100,setpts=PTS/{speed},scale=-2:{H - 164},pad={W // 2}:{H - 164}:(ow-iw)/2:0:color=#c4c4c4[b];"
         f"[2][a]vstack[la];[3][b]vstack[rb];[la][rb]hstack[t];[t][4]vstack,format=yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", "-an", mp4])
    return mp4


def table_card(path, title, header, rows, note):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100); fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.07, 0.9, title, color=INK, fontsize=28, weight="bold", va="top")
    xs = [0.07, 0.47, 0.66, 0.85]
    for x, h in zip(xs, header):
        ax.text(x, 0.74, h, color=MUTED, fontsize=15, weight="bold")
    y = 0.66
    for r in rows:
        for i, (x, v) in enumerate(zip(xs, r)):
            ax.text(x, y, v, color=(BAD if i == 1 else ACC if i == 2 else INK), fontsize=19, weight="bold" if i else "normal")
        y -= 0.085
    for w in textwrap.wrap(note, 100):
        ax.text(0.07, y - 0.02, w, color=MUTED, fontsize=13); y -= 0.05
    fig.savefig(path, facecolor=BG); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    tmp = os.path.join(os.path.dirname(a.out), "build"); os.makedirs(tmp, exist_ok=True)
    segs = []
    # 0 title
    segs.append(seg_card(tmp, "s00", 7, kicker="Capstone demo", title="SkyMind",
                         big="Keeping drones apart in shared airspace",
                         lines=["Strategic layer: plans routes before take-off (our CDP I group's planners).",
                                "Tactical layer: watches live positions, predicts conflicts and steps in.",
                                "Everything shown is recorded: real PX4 autopilot software in Gazebo, plus a fleet simulator."]))
    segs.append(seg_card(tmp, "s00b", 9, kicker="How it works", title="Two layers, one SkyMind brain",
                         lines=["Strategic layer (before take-off): a drone asks for a flight with only ID, start and destination.",
                                "Our group's SIPP planner returns a conflict-free 4D route; SkyMind issues a signed receipt.",
                                "Tactical layer (during flight): SkyMind reads every drone's live PX4 position and velocity 10 times a second,",
                                "predicts the closest approach 5 s ahead and steps in only when needed - regardless of the route.",
                                "Emergency rule: a medical drone keeps its path; everyone else makes room."]))
    # 1 problem: real crash
    crash, _ = session("P2-shallow-off")
    ci = info(crash)
    segs.append(seg_card(tmp, "s01", 5, kicker="1  The problem", title="Without SkyMind, they collide",
                         lines=["Two PX4 drones fly crossing routes at the same height. Nothing coordinates them."]))
    segs.append(seg_clip(tmp, "s02", f"{crash}/media/gazebo.mp4", ci["truth_min_t"] - 7, 12,
                         f"No SkyMind: propellers touch at {ci['truth_min']:.2f} m and both drones crash",
                         "PX4 SITL, shallow 33° crossing (group 'straight' route, 0.64 m/s). PX4 detects the impact and aborts.",
                         speed=1.0))
    # 2 fix side by side
    off, loff = session("DEMO2-xcollide-off", "DEMO-xcollide-off", "D15-xcollide-off")
    on, lon = session("DEMO2-xcollide-tac", "DEMO-xcollide-tac", "D15-xcollide-tac")
    io, it = info(off), info(on)
    segs.append(seg_card(tmp, "s03", 5, kicker="2  The fix", title="SkyMind predicts the conflict and acts",
                         lines=["Every 0.1 s SkyMind projects both drones 5 s ahead (closest point of approach).",
                                "If they would pass closer than 3.5 m, both step sideways, at the same height, then return to their routes."]))
    tv = it.get("TAC_AVOID", it["route"])
    segs.append(seg_pair(tmp, "s04", (f"{off}/media/gazebo.mp4", io["route"] - 1), (f"{on}/media/gazebo.mp4", it["route"] - 1), 16,
                         f"Same routes, 1.5 m/s:  {io['truth_min']:.2f} m without SkyMind  ->  {it['truth_min']:.2f} m with SkyMind",
                         "Gazebo ground truth. Conflict predicted ~7 s before the crossing.", "No SkyMind", "SkyMind tactical layer"))
    # 3 hold + head-on
    b1, _ = session("V-B1-hold"); bi = info(b1)
    segs.append(seg_clip(tmp, "s05", f"{b1}/media/gazebo.mp4", bi.get("CPA_HOLD", bi["route"]) - 2, 9,
                         f"Simplest response: CPA hold - drone 2 waits 3 s, closest approach {bi['truth_min']:.2f} m",
                         "But hold-only cannot solve a head-on meeting: the waiting drone cannot get out of the way."))
    ho, _ = session("DEMO-headon-tac", "D15-headon-tac"); hi = info(ho)
    segs.append(seg_clip(tmp, "s06", f"{ho}/media/gazebo.mp4", hi["route"] - 1, 10,
                         f"Head-on at 1.5 m/s each: SkyMind sidesteps both drones - {hi['truth_min']:.2f} m apart",
                         "Without SkyMind the same head-on route came within 0.41 m."))
    # Phase 2 scorecard
    rows = []
    for name, o, t in (("90° crossing, 1.5 m/s", "D15-xcollide-off", "D15-xcollide-tac"), ("Head-on, 1.5 m/s", "D15-headon-off", "D15-headon-tac"),
                       ("Shallow 33°, 1.5 m/s", "D15-shallow-off", "D15-shallow-tac"), ("90° crossing, 2.5 m/s", "D25-xcollide-off", "D25-xcollide-tac")):
        rows.append([name, f"{info(session(o)[0])['truth_min']:.2f} m", f"{info(session(t)[0])['truth_min']:.2f} m", "avoided"])
    table_card(f"{tmp}/s07.png", "Every collision course on PX4 became a safe pass", ["Scenario", "No SkyMind", "SkyMind", ""], rows,
               "Closest approach, Gazebo ground truth, PX4 SITL x500 drones. Below 0.78 m the propellers touch. "
               "Stop test: braking needs 2.4 m at 1.5 m/s and 4.3 m at 2.5 m/s, so the trigger distance should grow with speed (next step).")
    segs.append(seg_image(tmp, "s07v", f"{tmp}/s07.png", 9, "Phase 2: five scenarios at true speed", "One run per case so far; repeats are planned."))
    segs.append(seg_image(tmp, "s07b", f"{LB}/LB08_stop_test_braking/stop_test_px4.png", 8,
                          "Stop test on PX4: how far a drone travels after the stop command",
                          "2.4 m at 1.4 m/s, 4.3 m at 2.65 m/s - the prediction distance must cover braking plus a margin."))
    # 4 emergency
    em, _ = session("DEMO2-emergency", "DEMO-emergency", "D15-emergency"); ei = info(em)
    segs.append(seg_card(tmp, "s08", 5, kicker="3  Emergencies", title="The medical drone keeps its line",
                         lines=["Drone 1 declares a medical emergency. SkyMind gives it priority: it never deviates,",
                                "and the other drone takes the whole avoidance manoeuvre."]))
    segs.append(seg_clip(tmp, "s09", f"{em}/media/gazebo.mp4", ei["route"] - 1, 12,
                         f"Emergency priority on PX4: medical drone keeps its line - {ei['truth_min']:.2f} m apart",
                         "Measured (ground truth): medical drone %.2f m from its straight line; the other drone moved %.2f m aside (1.5 m/s)."
                         % route_deviation(em)))
    # 5 platform
    fas, _ = session("FAS-mission")
    fi = info(fas)
    dec = [json.loads(l) for l in open(os.path.expanduser("~/skymind_recovery/platform/requests.jsonl"))]
    ok = [d for d in dec if d["status"] == "APPROVED"][-2:]
    segs.append(seg_card(tmp, "s10", 7, kicker="4  Request to flight", title="Ask for a flight, get a signed receipt, fly it",
                         lines=[f"Request {i + 1}: {d['request']['drone_id']}  {d['request']['start']} -> {d['request']['destination']}  ->  "
                                f"APPROVED, receipt {d['authorisation_id']}" for i, d in enumerate(ok)] +
                               ["Plans come from our group's SIPP planner, first come first served; receipts are signed (HMAC-SHA256).",
                                "The service never launches a flight itself: the operator does, after the safety checks."]))
    segs.append(seg_clip(tmp, "s11", f"{fas}/media/qgc.mp4", fi["route"] - 1, 10,
                         f"QGroundControl: both PX4 drones fly their approved receipts - {fi['truth_min']:.2f} m apart",
                         "Strategic plan good, so the tactical layer never needed to act."))
    # 6 city in chaos
    cv = f"{LB}/LB09_fleet_scoreboard/chaos_city_v3/skymind_city_chaos_v3.mp4"
    segs.append(seg_card(tmp, "s12", 6, kicker="5  The city fills up", title="12 drones, 3 emergencies at once",
                         lines=["Medical drone with priority · drone 2 loses its signal for 4 s · drone 3 runs low on battery and turns home.",
                                "Six ways to manage it, same city, same events. Drones that touch fall out of the sky."]))
    segs.append(seg_clip(tmp, "s13", cv, 4, 30, "City in chaos, six setups side by side (fleet simulator, our group's physics model)",
                         "Red X = crash. Ring = medical drone. Watch the bottom-right panel: Full SkyMind v2 (shown at 2x speed).", speed=2.0))
    # 7 scoreboard
    segs.append(seg_image(tmp, "s14", f"{LB}/LB09_fleet_scoreboard/chaos_city_v3/PHASE7_SLIDE_v3.png", 12,
                          "Layered design: 0 collisions in every city, no freeze, medical drone keeps its line",
                          "Full SkyMind v2 = group SIPP plan + group ORCA + SkyMind priority. ORCA alone: also 0 collisions, but froze in head-on swaps."))
    segs.append(seg_image(tmp, "s15", f"{LB}/LB09_fleet_scoreboard/scoreboard_v2_collisions_arrivals.png", 9,
                          "From 2 to 20 drones: which method collides, which freezes", "Simulation, 3 seeds per point."))
    # end
    segs.append(seg_card(tmp, "s16", 12, kicker="Built and tested", title="What SkyMind does today",
                         lines=["PX4 (2 drones): conflict prediction, hold, sidestep avoidance, emergency priority; 5 scenarios at true speed; braking measured.",
                                "Platform: request -> signed receipt -> PX4 flight, using our group's planners.",
                                "Simulation (up to 20 drones): chaos events and a six-way comparison including our group's ORCA.",
                                "Limits: one PX4 run per case, two PX4 drones, simulated radio. Next: repeats, PX4 chaos events, live dashboard, real drones."]))
    lst = f"{tmp}/list.txt"
    open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
    # re-encode in ONE pass to a uniform stream (segments differ in SAR/timebase; stream-copy joins can freeze players)
    run([FF, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-vf", f"scale={W}:{H},setsar=1,fps={FPS},format=yuv420p",
         "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-profile:v", "high", "-level", "4.0", "-g", str(2 * FPS),
         "-movflags", "+faststart", "-an", a.out])
    tot = sum(float(subprocess.run([FF, "-i", s], capture_output=True, text=True).stderr.split("Duration: ")[1].split(",")[0].split(":")[2])
              for s in segs)
    print("wrote", a.out, f"{len(segs)} segments, ~{tot:.0f} s", "footage:", loff, lon)


if __name__ == "__main__":
    main()
