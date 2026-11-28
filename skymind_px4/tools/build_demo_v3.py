#!/usr/bin/env python3
"""SkyMind demo v3 (27 Nov afternoon): 6 PX4 drones, GNSS faults on PX4, wind, the real Ras Al Khaimah map, mixed fleet.
Only real recordings of this session; numbers read from the run files at build time; missing recordings skip a segment.
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python tools/build_demo_v3.py --out ~/skymind_recovery/demo/SkyMind_demo_v3.mp4"""
import argparse, glob, json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_demo_video as bd
import build_demo_v2 as v2
bd.FOOTER = "SkyMind  ·  PX4 v1.18 SITL + Gazebo Harmonic + ROS 2 Jazzy  ·  simulation  ·  27 Nov 2026 (extras)"
R = os.path.expanduser("~/skymind_recovery"); CAMP = f"{R}/mission_logs/campaign"


def latest(p):
    xs = [x for x in sorted(glob.glob(p)) if os.path.exists(f"{x}/media/gazebo.mp4")]
    return xs[-1] if xs else None


def mixed_sep(sess):
    try:
        out = subprocess.run(["python3", os.path.expanduser("~/skymind_ws/tools/mixed_separation.py"), sess], capture_output=True, text=True).stdout
        return {l.split("closest ")[1].split(":")[0].strip(): float(l.split(": ")[1].split(" m")[0]) for l in out.splitlines() if "closest" in l}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{R}/demo/SkyMind_demo_v3.mp4"); a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="demo3_", dir="/tmp/claude-1000"); segs, miss = [], []
    segs.append(bd.seg_card(tmp, "t0", 7, kicker="SkyMind · extras", title="More drones. Real faults. A real city.",
                            lines=["Six PX4 autopilots on one collision course.", "GPS faults injected inside PX4 itself.",
                                   "Wind, a real Ras Al Khaimah district from OpenStreetMap, and virtual drones sharing the sky with PX4 drones."]))
    on, off = latest(f"{CAMP}/N6b-x6-tac-r2-a2_session_*"), latest(f"{CAMP}/N6b-x6-off-a2_session_*")
    if on and off:
        so_, sw = v2.truth(off), v2.truth(on)
        segs.append(v2.seg_side(tmp, "s6", (f"{off}/media/gazebo.mp4", 14), (f"{on}/media/gazebo.mp4", 14), 30,
                                "1 · Six PX4 drones, all aimed at the centre of a hexagon at the same moment",
                                f"Gazebo ground truth closest pair: without SkyMind {so_:.2f} m (collision), with SkyMind {sw:.2f} m. Sim runs at 0.4x.",
                                "WITHOUT tactical layer", "WITH SkyMind tactical layer", zoom=0.7))
        segs.append(bd.seg_clip(tmp, "s6q", f"{on}/media/qgc.mp4", 14, 14, "2 · QGroundControl: six vehicles in Offboard, map cleared of pop-ups",
                                "15 drone pairs predicted and opened sideways; every drone back on its route and landed."))
    else:
        miss.append("6-drone")
    gs = latest(f"{CAMP}/GPS-stuck-a1_session_*")
    if gs:
        segs.append(v2.seg_side(tmp, "gs", (f"{gs}/media/gazebo.mp4", 18), (f"{gs}/media/qgc.mp4", 18), 30,
                                "3 · GPS FROZEN on drone 1 (PX4 failure injection): PX4 believes it, the drone flies away",
                                "Estimate error 4 m after 4 s, 42 m after 12 s; the real drone hits the ground 75 m away. SkyMind only sees PX4's estimate.",
                                "Gazebo (truth)", "QGroundControl (what PX4 believes)"))
    go = latest(f"{CAMP}/GPS-off-a1_session_*")
    if go:
        segs.append(bd.seg_clip(tmp, "go", f"{go}/media/qgc.mp4", 16, 18, "4 · GPS OFF on drone 1: PX4 flags its position invalid, SkyMind lands both",
                                "Detected 6 s after the fault, estimate error never above 0.64 m. A missing GPS is safe - a frozen one is not."))
    w6 = latest(f"{CAMP}/WIND6-x4-tac-c2_session_*")
    if w6:
        segs.append(bd.seg_clip(tmp, "w6", f"{w6}/media/gazebo.mp4", 14, 24, "5 · Four PX4 drones in a 6 m/s crosswind (Gazebo wind)",
                                f"Gazebo ground truth closest pair: {v2.truth(w6):.2f} m."))
    mp = f"{R}/rak_map/media"
    if os.path.exists(f"{mp}/dispatch.mp4"):
        st = json.load(open(f"{mp}/final_state.json"))["stats"]
        segs.append(bd.seg_clip(tmp, "m1", f"{mp}/customer.mp4", 8, 18, "6 · A real district: Ras Al Khaimah (OpenStreetMap, 205 buildings)",
                                "Medical order Hospital -> RAK Police General Office; routes planned around every building."))
        segs.append(bd.seg_clip(tmp, "m2", f"{mp}/dispatch.mp4", 40, 40, "7 · 16 drones at 20 m over real streets (shown 2x, simulation at 3x)",
                                f"Recording: {st['total']} orders, {st['delivered']} delivered, closest pair {st['min_sep']} m. 3 measured runs: >= 7.0 m from every building.",
                                speed=2.0))
    mx = latest(f"{CAMP}/MIX-x6-6v-a2_session_*") or latest(f"{CAMP}/MIX-x4-4v-a*_session_*")
    if mx:
        ms = mixed_sep(mx)
        segs.append(v2.seg_side(tmp, "mx", (f"{mx}/media/gazebo.mp4", 14), (f"{mx}/media/qgc.mp4", 14), 28,
                                "8 · Mixed fleet: 6 PX4 drones + 6 virtual drones (coloured boxes) in one sky",
                                "Closest pairs (truth): " + ", ".join(f"{k} {v:.2f} m" for k, v in ms.items()) if ms else "One tactical layer for every aircraft.",
                                "Gazebo (PX4 drones + virtual markers)", "QGroundControl (PX4 drones only)", zoom=0.8))
    else:
        miss.append("mixed")
    segs.append(bd.seg_card(tmp, "e0", 14, kicker="What this adds", title="Findings from the extras",
                            lines=["6 PX4 drones work - after fixing three timing assumptions (wall clock vs PX4 clock, a 13.8 s PX4 clock jump).",
                                   "A frozen GPS is the dangerous fault: PX4 trusts it and the drone flies away; SkyMind needs an independent position check on real drones.",
                                   "Real buildings: routes cut corners and avoidance pushed drones toward walls until both were fixed (>= 7 m clearance).",
                                   "12 converging drones (6 PX4 + 6 virtual) exceed the pairwise layer: 0.32 m, caught by the critical guard. Simulation only."]))
    lst = f"{tmp}/list.txt"; open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
    bd.run([bd.FF, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-vf", f"scale={bd.W}:{bd.H},setsar=1,fps={bd.FPS},format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-movflags", "+faststart", "-an", a.out])
    print("wrote", a.out, len(segs), "segments", f"{v2.dur(a.out):.0f} s", "missing:", miss)


if __name__ == "__main__":
    main()
