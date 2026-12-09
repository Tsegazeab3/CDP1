#!/usr/bin/env python3
"""
Draw a visual overlay in the Gazebo window for a SkyMind scenario:
  - ground grid (1 m lines, darker every 5 m) with N / E labels
  - each drone's planned route at cruise height, start pad and goal marker
  - the shared intersection point
  - a live trail and a label (name + height) following each drone

Visual only: markers have no collision and do not affect the simulation.
Needs the Gazebo window to be open (markers are drawn by the GUI).

Usage:  python3 sim_overlay.py --scenario xcross
"""
import argparse
import math
import os
import sys
import threading
import time

from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.gui_camera_pb2 import GUICamera
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "skymind_px4")

# one colour per drone (r, g, b)
COLOURS = [(0.12, 0.47, 0.95), (0.95, 0.45, 0.10), (0.15, 0.70, 0.30),
           (0.75, 0.20, 0.75), (0.90, 0.80, 0.10), (0.10, 0.75, 0.80)]
CRUISE_Z = 3.0          # controller takes off to 3.0 m (see the FLY prompt)


def load_scenario(name):
    src = open(os.path.join(SIM, "skymind_controller.py")).read()
    s = src.index("SCENARIOS = {")
    e = src.index("SCENARIO = ", s)
    ns = {}
    exec(src[s:e], {"dict": dict}, ns)
    if name not in ns["SCENARIOS"]:
        sys.exit(f"unknown scenario {name!r}; choose from {', '.join(ns['SCENARIOS'])}")
    return ns["SCENARIOS"][name]


ORIGIN = (0.0, 0.0, 0.0)   # Gazebo position of drone 1's pad (scenario "gz_origin"); all markers are drawn relative to it
SIZE = 1.0                 # marker size factor: > 1 on large (real-world) scenarios so routes stay visible


def ne_to_gz(n, e):
    """Shared frame (North, East) -> Gazebo (x = East, y = North)."""
    return e, n


class Overlay:
    def __init__(self, world):
        self.node = Node()
        self.world = world
        self.next_id = 1
        self.batch = None        # list while batching: markers are collected and sent in one /marker_array call

    def _material(self, m, rgb, alpha=1.0):
        for c in (m.material.ambient, m.material.diffuse, m.material.emissive):
            c.r, c.g, c.b, c.a = rgb[0], rgb[1], rgb[2], alpha

    def send(self, m):
        if self.batch is not None:
            self.batch.append(m)
            return True
        ok, _ = self.node.request("/marker", m, Marker, Boolean, 2000)
        return ok

    def begin(self):
        self.batch = []

    def flush(self, timeout_ms=10000):
        """Send every collected marker in ONE request (a busy Gazebo window answers one call much faster than 70)."""
        batch, self.batch = self.batch or [], None
        if not batch:
            return True
        mv = Marker_V()
        mv.marker.extend(batch)
        ok, _ = self.node.request("/marker_array", mv, Marker_V, Boolean, timeout_ms)
        return ok

    def marker(self, mtype, ns, rgb, alpha=1.0, mid=None, pose=(0, 0, 0), scale=(1, 1, 1), points=(), text=None):
        m = Marker()
        m.action = Marker.ADD_MODIFY
        m.ns = ns
        if mid is None:
            mid, self.next_id = self.next_id, self.next_id + 1
        m.id = mid
        m.type = mtype
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (pose[0] + ORIGIN[0], pose[1] + ORIGIN[1],
                                                                   pose[2] + ORIGIN[2])
        m.scale.x, m.scale.y, m.scale.z = scale
        for p in points:
            q = m.point.add()
            q.x, q.y, q.z = p[0] + ORIGIN[0], p[1] + ORIGIN[1], p[2] + ORIGIN[2]
        if text is not None:
            m.text = text
        self._material(m, rgb, alpha)
        self.send(m)
        return mid

    def wait_for_gui(self, timeout_s=180):
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            if "/marker" in self.node.service_list():
                return True
            time.sleep(1)
        return False

    def cylinder_between(self, ns, a, b, radius, rgb, alpha=1.0):
        """A thin cylinder from point a to point b (lines are only 1 px, cylinders are easier to see)."""
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-6:
            return
        m = Marker()
        m.action = Marker.ADD_MODIFY
        m.ns = ns
        m.id, self.next_id = self.next_id, self.next_id + 1
        m.type = Marker.CYLINDER
        m.pose.position.x = (a[0] + b[0]) / 2 + ORIGIN[0]
        m.pose.position.y = (a[1] + b[1]) / 2 + ORIGIN[1]
        m.pose.position.z = (a[2] + b[2]) / 2 + ORIGIN[2]
        # rotate the cylinder's z axis onto (dx, dy, dz)
        ux, uy, uz = dx / length, dy / length, dz / length
        ax, ay, az = -uy, ux, 0.0                      # z x u
        s = math.sqrt(ax * ax + ay * ay)
        angle = math.acos(max(-1.0, min(1.0, uz)))
        if s > 1e-9:
            ax, ay = ax / s, ay / s
        else:
            ax, ay = 1.0, 0.0
        h = math.sin(angle / 2)
        m.pose.orientation.w = math.cos(angle / 2)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z = ax * h, ay * h, az * h
        m.scale.x = m.scale.y = 2 * radius
        m.scale.z = length
        self._material(m, rgb, alpha)
        self.send(m)


def plan_routes(path):
    """Planned paths from a strategic receipt (tools/group_plan_export.py): rows [t, n, e, d, vn, ve, vd]."""
    import json
    d = json.load(open(path))
    routes, heights = {}, {}
    for k, dr in d["drones"].items():
        pts, last = [], None
        for row in dr["trajectory"]:
            ne = (row[1], row[2])
            if last is None or math.dist(ne, last) >= 0.3:      # thin the 0.25 s samples
                pts.append(ne); last = ne
        pts.append((dr["trajectory"][-1][1], dr["trajectory"][-1][2]))
        routes[int(k)] = pts
        heights[int(k)] = -dr["trajectory"][0][3]          # planned flight level (down is negative up)
    return routes, d.get("planner", "plan"), heights


def draw_static(ov, sc, plan=None):
    global ORIGIN, SIZE
    if sc.get("gz_origin"):
        ORIGIN = tuple(float(v) for v in (sc["gz_origin"].split(",") + ["0"])[:3])
    routes = {int(k): v for k, v in sc["routes_ne"].items()}
    label = "goal"
    heights = {}
    if plan:
        routes, planner, heights = plan_routes(plan)
        label = f"goal ({planner})"
    pts = [p for r in routes.values() for p in r]
    xs = [ne_to_gz(*p)[0] for p in pts]
    ys = [ne_to_gz(*p)[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 10.0)
    SIZE = max(1.0, span / 40.0)
    S = SIZE
    if not sc.get("gz_world"):        # metre grid only on the flat built-in worlds (a real map shows its own ground)
        draw_grid(ov, xs, ys)

    # routes, start pads, goals
    for k in sorted(routes):
        rgb = COLOURS[(k - 1) % len(COLOURS)]
        z = heights.get(k, CRUISE_Z)
        r = [ne_to_gz(n, e) for n, e in routes[k]]
        for a, b in zip(r, r[1:]):
            ov.cylinder_between(f"route{k}", (*a, z), (*b, z), 0.05 * S, rgb, 0.8)
        sx, sy = r[0]
        gx, gy = r[-1]
        ov.marker(Marker.CYLINDER, f"route{k}", rgb, 0.5, pose=(sx, sy, 0.03), scale=(1.4, 1.4, 0.04))
        ov.cylinder_between(f"route{k}", (gx, gy, -15.0 if sc.get("gz_world") else 0.0), (gx, gy, z), 0.03 * S, rgb, 0.6)
        ov.marker(Marker.SPHERE, f"route{k}", rgb, 0.9, pose=(gx, gy, z), scale=(0.6 * S, 0.6 * S, 0.6 * S))
        ov.marker(Marker.TEXT, f"route{k}", rgb, pose=(gx, gy, z + 0.8 * S), scale=(0.5 * S,) * 3, text=f"UAV {k} {label}")

    if "intersection_ne" in sc and not plan and not sc.get("gz_world"):
        ix, iy = ne_to_gz(*sc["intersection_ne"])
        ov.marker(Marker.CYLINDER, "intersection", (0.9, 0.1, 0.1), 0.25, pose=(ix, iy, CRUISE_Z), scale=(2.0, 2.0, 0.05))
        ov.marker(Marker.TEXT, "intersection", (0.9, 0.1, 0.1), pose=(ix, iy, CRUISE_Z + 1.4), scale=(0.45, 0.45, 0.45),
                  text="intersection")
    overview_camera(ov, xs, ys)
    return sorted(routes)


def draw_grid(ov, xs, ys):
    x0, x1 = math.floor(min(xs)) - 8, math.ceil(max(xs)) + 8
    y0, y1 = math.floor(min(ys)) - 8, math.ceil(max(ys)) + 8

    # grid: light lines every 1 m, darker every 5 m
    minor, major = [], []
    for x in range(x0, x1 + 1):
        (major if x % 5 == 0 else minor).extend([(x, y0, 0.02), (x, y1, 0.02)])
    for y in range(y0, y1 + 1):
        (major if y % 5 == 0 else minor).extend([(x0, y, 0.02), (x1, y, 0.02)])
    ov.marker(Marker.LINE_LIST, "grid", (0.55, 0.55, 0.55), points=minor)
    ov.marker(Marker.LINE_LIST, "grid", (0.15, 0.15, 0.15), points=major)
    # axis arrows + labels (Gazebo x = East, y = North)
    ov.cylinder_between("grid", (0, 0, 0.03), (3, 0, 0.03), 0.04, (0.8, 0.1, 0.1))
    ov.cylinder_between("grid", (0, 0, 0.03), (0, 3, 0.03), 0.04, (0.1, 0.6, 0.1))
    ov.marker(Marker.TEXT, "grid", (0.8, 0.1, 0.1), pose=(3.6, 0, 0.3), scale=(0.6, 0.6, 0.6), text="E")
    ov.marker(Marker.TEXT, "grid", (0.1, 0.6, 0.1), pose=(0, 3.6, 0.3), scale=(0.6, 0.6, 0.6), text="N")
    for x in range(x0, x1 + 1, 5):
        ov.marker(Marker.TEXT, "grid", (0.2, 0.2, 0.2), pose=(x, y0 - 0.8, 0.05), scale=(0.4, 0.4, 0.4), text=f"{x} m")
    for y in range(y0, y1 + 1, 5):
        ov.marker(Marker.TEXT, "grid", (0.2, 0.2, 0.2), pose=(x0 - 1.2, y, 0.05), scale=(0.4, 0.4, 0.4), text=f"{y} m")


def overview_camera(ov, xs, ys):
    """Point the Gazebo camera at the whole scenario: south of the centre, raised, looking north and down."""
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys), 10.0)
    back, up = 1.1 * span, 0.9 * span
    yaw, pitch = math.pi / 2, math.atan2(up, back)          # face +y (North), tilt down towards the centre
    m = GUICamera()
    m.pose.position.x, m.pose.position.y, m.pose.position.z = cx + ORIGIN[0], cy - back + ORIGIN[1], up + ORIGIN[2]
    cy_, sy_, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    m.pose.orientation.w, m.pose.orientation.x = cy_ * cp, -sy_ * sp
    m.pose.orientation.y, m.pose.orientation.z = cy_ * sp, sy_ * cp
    ok, _ = ov.node.request("/gui/move_to/pose", m, GUICamera, Boolean, 3000)
    print(f"[overlay] camera moved to an overview of the scenario: {ok}")


MAX_TRAIL_POINTS = 150   # per drone, sent to the window; big marker updates crashed the WSL (d3d12) Gazebo window


def run_trails(ov, uavs, period=2.0, min_step=0.15):
    models = {f"x500_{k - 1}": k for k in uavs}
    trails = {name: [] for name in models}
    lock = threading.Lock()

    def on_pose(msg):
        with lock:
            for p in msg.pose:
                if p.name in models:
                    pt = (p.position.x - ORIGIN[0], p.position.y - ORIGIN[1], p.position.z - ORIGIN[2])
                    tr = trails[p.name]
                    if not tr or math.dist(tr[-1], pt) >= min_step * SIZE:
                        tr.append(pt)
                        del tr[:-2000]           # keep the last 2000 points

    if not ov.node.subscribe(Pose_V, f"/world/{ov.world}/pose/info", on_pose):
        print("[overlay] could not subscribe to drone poses - no trails")
        return
    print("[overlay] drawing live trails (Ctrl+C to stop)")
    trail_id = {name: 100000 + i * 2 for i, name in enumerate(models)}
    while True:
        time.sleep(period)
        with lock:
            snap = {n: list(t) for n, t in trails.items()}
        ov.begin()
        for name, pts in snap.items():
            if not pts:
                continue
            k = models[name]
            rgb = COLOURS[(k - 1) % len(COLOURS)]
            if len(pts) > MAX_TRAIL_POINTS:          # keep the shape, send fewer points (always include the newest)
                step = math.ceil(len(pts) / MAX_TRAIL_POINTS)
                pts = pts[::-1][::step][::-1]
            if len(pts) >= 2:
                ov.marker(Marker.LINE_STRIP, f"trail{k}", rgb, mid=trail_id[name], points=pts)
            x, y, z = pts[-1]
            ov.marker(Marker.TEXT, f"trail{k}", rgb, mid=trail_id[name] + 1, pose=(x, y, z + 0.9 * SIZE),
                      scale=(0.45 * SIZE,) * 3, text=f"UAV {k}  {max(z, 0):.1f} m")
        ov.flush(timeout_ms=2000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="xcross")
    ap.add_argument("--world", default="default", help="Gazebo world NAME (as in /world/<name>/...)")
    ap.add_argument("--plan", default=None, help="strategic receipt JSON: draw its planned paths instead of the scenario routes")
    ap.add_argument("--no-trails", action="store_true", help="draw the static overlay and exit")
    a = ap.parse_args()

    sc = load_scenario(a.scenario)
    ov = Overlay(a.world)
    print("[overlay] waiting for the Gazebo window...")
    if not ov.wait_for_gui():
        sys.exit("[overlay] Gazebo window not found (headless?) - nothing drawn")
    ov.begin()
    uavs = draw_static(ov, sc, a.plan)
    if not ov.flush():
        print("[overlay] Gazebo did not confirm the markers (it may still draw them)")
    print(f"[overlay] grid, routes and goals drawn for '{a.scenario}' ({len(uavs)} drones)")
    if not a.no_trails:
        try:
            run_trails(ov, uavs)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
