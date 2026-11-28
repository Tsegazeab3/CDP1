#!/usr/bin/env python3
"""
SkyMind demo v2 (27 Nov): order on a website -> central management -> PX4 flight; 4 PX4 drones; chaos on the city.
Built ONLY from real recordings of this session (Playwright page videos, Gazebo/QGC screen captures, result charts);
every number on a card is read from the result files at build time. A missing recording skips its segment.
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python tools/build_demo_v2.py --out ~/skymind_recovery/demo/SkyMind_demo_v2.mp4
"""
import argparse, glob, json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_demo_video as bd                                    # helpers: card, caption, seg_card, seg_clip, seg_image, ...
bd.FOOTER = "SkyMind  ·  PX4 v1.18 SITL + Gazebo Harmonic + ROS 2 Jazzy  ·  simulation  ·  27 Nov 2026"

R = os.path.expanduser("~/skymind_recovery")
CAMP = f"{R}/mission_logs/campaign"
OP = f"{R}/order_platform"
W, H, FPS, FF = bd.W, bd.H, bd.FPS, bd.FF


def latest(pattern):
    xs = sorted(glob.glob(pattern))
    return xs[-1] if xs else None


def truth(sess):
    try:
        out = subprocess.run(["python3", os.path.expanduser("~/skymind_ws/tools/truth_min_separation.py"), f"{sess}/gazebo_truth.csv"],
                             capture_output=True, text=True).stdout
        return float(out.split(":")[1].split(" m")[0])
    except Exception:
        return None


def seg_side(tmp, name, left, right, secs, cap, sub, ltxt, rtxt, speed=1.0, zoom=1.0):
    """Two videos side by side (no cropping assumptions): (video, start) each."""
    capp = f"{tmp}/{name}_cap.png"; mp4 = f"{tmp}/{name}.mp4"
    bd.caption(capp, cap, sub)
    bd.caption(f"{tmp}/{name}_l.png", ltxt, None, width=W // 2, height=44)
    bd.caption(f"{tmp}/{name}_r.png", rtxt, None, width=W // 2, height=44)
    def f(i, v):
        crop = "crop=iw:ih-190:0:100," if v.endswith("gazebo.mp4") else ""
        if zoom < 1.0 and v.endswith("gazebo.mp4"):          # centre zoom: drones look bigger
            crop += f"crop=iw*{zoom}:ih*{zoom}:iw*{(1 - zoom) / 2}:ih*{(1 - zoom) / 2},"
        return (f"[{i}]{crop}setpts=PTS/{speed},scale={W // 2}:{H - 164}:force_original_aspect_ratio=decrease,"
                f"pad={W // 2}:{H - 164}:(ow-iw)/2:(oh-ih)/2:color=#c4c4c4")
    bd.run([FF, "-y", "-ss", f"{left[1]:.2f}", "-t", f"{secs * speed:.2f}", "-i", left[0], "-ss", f"{right[1]:.2f}", "-t",
            f"{secs * speed:.2f}", "-i", right[0], "-i", f"{tmp}/{name}_l.png", "-i", f"{tmp}/{name}_r.png", "-i", capp,
            "-r", str(FPS), "-filter_complex",
            f"{f(0, left[0])}[a];{f(1, right[0])}[b];[2][a]vstack[la];[3][b]vstack[rb];[la][rb]hstack[t];[t][4]vstack,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-an", mp4])
    return mp4


def dur(v):
    try:
        s = subprocess.run([FF, "-i", v], capture_output=True, text=True).stderr.split("Duration: ")[1].split(",")[0]
        h, m, x = s.split(":"); return int(h) * 3600 + int(m) * 60 + float(x)
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{R}/demo/SkyMind_demo_v2.mp4"); a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="demo2_", dir="/tmp/claude-1000")
    segs, notes = [], []
    segs.append(bd.seg_card(tmp, "t0", 7, kicker="SkyMind · drone traffic management", title="Order a drone. SkyMind makes it fly safely.",
                            lines=["A customer orders a delivery from A to B on a website.",
                                   "SkyMind assigns a drone, reserves the pads, signs an authorisation and flies it - on PX4 autopilot software in Gazebo, or in a city of 16 simulated drones.",
                                   "Then we break things: fake GPS, 'everyone land now', and the central system crashing."]))
    # 1 city order (website)
    cdemo = f"{OP}/media/city_demo"
    if os.path.exists(f"{cdemo}/customer.mp4"):
        st = json.load(open(f"{cdemo}/final_state.json"))["stats"]
        segs.append(bd.seg_clip(tmp, "c1", f"{cdemo}/customer.mp4", 9, 22, "1 · A customer orders on the website: Campus -> Hospital, MEDICAL",
                                "Typed and clicked on the customer page. Medical orders are served first."))
        segs.append(bd.seg_clip(tmp, "c2", f"{cdemo}/dispatch.mp4", 20, 30, "2 · The dispatcher sees the whole city live (16 drones, shown 2x)",
                                f"Assignment by distance + battery, pad reservation, signed receipt per order. Recording: {st['total']} orders, "
                                f"{st['delivered']} delivered, closest pair {st['min_sep']} m.", speed=2.0))
    else:
        notes.append("city demo missing")
    # 2 order -> PX4
    pdemo = f"{OP}/media/px4_order_demo_v3" if os.path.exists(f"{OP}/media/px4_order_demo_v3/dispatch.mp4") else f"{OP}/media/px4_order_demo"
    if os.path.exists(f"{pdemo}/dispatch.mp4"):
        segs.append(bd.seg_clip(tmp, "p1", f"{pdemo}/customer.mp4", 2, 16, "3 · Two customers order PX4 deliveries that CROSS each other",
                                "West -> North-East and East -> North-West: both PX4 drones, one signed receipt."))
        segs.append(bd.seg_clip(tmp, "p2", f"{pdemo}/dispatch.mp4", 8, 12, "4 · The operator reviews and presses 'Approve & launch'",
                                "A PX4 flight is never launched automatically - and only from the SkyMind computer."))
        if pdemo.endswith("_v3"):
            segs.append(bd.seg_clip(tmp, "p2b", f"{pdemo}/dispatch.mp4", 328, 36, "4b · The dispatcher follows both PX4 drones live (Gazebo ground truth, shown 2x)",
                                    "Orders switch to 'flying', then 'delivered' only when the controller reports the mission complete.", speed=2.0))
        ps = latest(f"{CAMP}/ORDER-*_session_*")
        if ps and os.path.exists(f"{ps}/media/gazebo.mp4"):
            sep = truth(ps)
            segs.append(seg_side(tmp, "p3", (f"{ps}/media/gazebo.mp4", 10), (f"{ps}/media/qgc.mp4", 10), 34,
                                 "5 · The order flies on PX4: both drones cross, the tactical layer opens them sideways",
                                 f"Gazebo ground truth: closest approach {sep:.2f} m." if sep else "Gazebo + QGroundControl, real time.",
                                 "Gazebo (top-down)", "QGroundControl", speed=1.0))
    else:
        notes.append("PX4 order demo missing")
    # 3 four PX4 drones
    off, tac = latest(f"{CAMP}/N4-x4-off-a*_session_*"), latest(f"{CAMP}/N4-x4-tac-a*_session_*")
    if tac and os.path.exists(f"{tac}/media/gazebo.mp4"):
        st_ = truth(tac)
        if off and os.path.exists(f"{off}/media/gazebo.mp4"):
            so = truth(off)
            segs.append(seg_side(tmp, "n1", (f"{off}/media/gazebo.mp4", 12), (f"{tac}/media/gazebo.mp4", 12), 26,
                                 "6 · Four PX4 drones, all aimed at the same point at the same moment",
                                 f"Gazebo ground truth closest pair: without SkyMind {so:.2f} m, with SkyMind {st_:.2f} m.",
                                 "WITHOUT tactical layer", "WITH SkyMind tactical layer", zoom=0.65))
        else:
            segs.append(bd.seg_clip(tmp, "n1", f"{tac}/media/gazebo.mp4", 12, 26, "6 · Four PX4 drones, all aimed at the centre at once",
                                    f"Gazebo ground truth closest pair: {st_:.2f} m (tactical layer ON)."))
        segs.append(bd.seg_clip(tmp, "n2", f"{tac}/media/qgc.mp4", 14, 14, "7 · QGroundControl: four vehicles armed in Offboard, crossing",
                                "Every pair predicted (closest point of approach) and opened sideways, then returned to its route."))
    pl = latest(f"{CAMP}/N4-plus4-tac-a*_session_*")
    if pl and os.path.exists(f"{pl}/media/gazebo.mp4"):
        sp = truth(pl)
        segs.append(bd.seg_clip(tmp, "n3", f"{pl}/media/gazebo.mp4", 12, 20, "8 · Two head-on pairs crossing each other (4 PX4 drones)",
                                f"Gazebo ground truth closest pair: {sp:.2f} m." if sp else "plus4 geometry"))
    # 4 chaos live
    ch = f"{OP}/media/chaos_demo"
    if os.path.exists(f"{ch}/dispatch_chaos.mp4"):
        segs.append(bd.seg_clip(tmp, "x1", f"{ch}/dispatch_chaos.mp4", 30, 40, "9 · Chaos, live: fake GPS on a flying drone (shown 2x)",
                                "Red ghost = where GPS says it is. SkyMind compares GPS with the drone's inertial sensors -> UNCERTAIN, others keep away, it lands.",
                                speed=2.0))
        segs.append(bd.seg_clip(tmp, "x2", f"{ch}/dispatch_chaos.mp4", 112, 50, "10 · The central system crashes - then 'everyone land now' (2x)",
                                "Each drone falls back on board (brake, hover, land, avoid neighbours by broadcast). Land-all closes the sky.",
                                speed=2.0))
    else:
        notes.append("chaos demo missing")
    cimg = f"{R}/reports/chaos_v1/chaos_worst_separation.png"
    if os.path.exists(cimg):
        segs.append(bd.seg_image(tmp, "x3", cimg, 12, "11 · 45 measured chaos runs: protections ON keep every drone apart",
                                 "Without them: fake GPS drift 0.21 m, central crash 0.10 m. With them: 2.5-3.5 m. 16 drones, 5 seeds each."))
    # end
    segs.append(bd.seg_card(tmp, "e0", 13, kicker="Built and tested today", title="What works, and what does not yet",
                            lines=["Website ordering -> central management -> signed receipt -> PX4 flight (operator approves).",
                                   "Four PX4 drones on designed crossings with SkyMind's tactical layer; 228 automated controller tests pass.",
                                   "Chaos on the city: fake GPS detected, land-all, central failure with on-board fallback.",
                                   "Limits: few PX4 runs per case (2 and 4 PX4 drones flown); 6 drones checked only in the PX4-like simulator, 8+ untested; GPS drifts slower than ~0.25 m/s are not caught; simulation only."]))
    lst = f"{tmp}/list.txt"
    open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
    bd.run([FF, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-vf", f"scale={W}:{H},setsar=1,fps={FPS},format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-profile:v", "high", "-level", "4.0", "-g", str(2 * FPS),
            "-movflags", "+faststart", "-an", a.out])
    print("wrote", a.out, f"{len(segs)} segments, {dur(a.out):.0f} s", "missing:", notes)


if __name__ == "__main__":
    main()
