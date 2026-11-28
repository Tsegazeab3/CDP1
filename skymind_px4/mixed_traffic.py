#!/usr/bin/env python3
"""
SkyMind MIXED FLEET: virtual x500 drones flying in the same airspace as the PX4 SITL drones.
  * physics: scoreboard/px4like_sim.py (Gazebo x500 parameters + PX4-style cascade), stepped on GAZEBO's clock
    (/world/default/clock) so virtual and PX4 drones age at the same rate (real-time factor < 1 is fine)
  * cooperation: publishes its drones on /skymind/virtual_traffic (std_msgs/String, JSON, shared NED frame = Drone 1
    local frame = Gazebo origin, N = gz y, E = gz x) and applies the sidesteps SkyMind publishes on
    /skymind/virtual_offsets - SkyMind's tactical layer treats PX4 and virtual drones the same way
  * visual: one visual-only marker model per virtual drone in Gazebo, moved with /world/default/set_pose_vector
  * truth: CSV of every virtual drone's position (wall time) for separation analysis against Gazebo truth
Routes start after SkyMind reports ROUTE (via /skymind/virtual_go or a delay). No PX4 is involved for these drones.
    python3 mixed_traffic.py --scenario x4mix --out DIR
"""
import argparse, csv, json, math, os, sys, threading, time

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scoreboard"))
import px4like_sim as ps                                                     # noqa: E402

ALT, SPEED = 3.0, 1.5
# virtual drones: (start N,E) -> (goal N,E); they reach the centre of x4 (N7, E5) about when the PX4 drones do
def _ring(centre, r0, headings_deg, beyond=12.0):
    """Virtual drones approaching `centre` along the given headings (deg, 0 = North), each starting r0 m before it - the
    same distance as the PX4 drones, so everyone reaches the centre together - and ending `beyond` m past it."""
    out = []
    for h in headings_deg:
        c, s_ = math.cos(math.radians(h)), math.sin(math.radians(h))
        out.append(((centre[0] - r0 * c, centre[1] - r0 * s_), (centre[0] + beyond * c, centre[1] + beyond * s_)))
    return out


# x4: PX4 drones approach at +-35.5 / +-144.5 deg; virtual drones come from the gaps between them (N, E, S, W)
SCEN = {"x4mix": _ring((7.0, 5.0), 8.60, [0, 90, 180, 270]),
        "x6mix": _ring((8.0, 0.0), 8.0, [30, 90, 150, 210, 270, 330])}
COLORS = [(1, 0.55, 0), (0.1, 0.8, 0.9), (0.9, 0.2, 0.7), (0.6, 0.9, 0.1), (1, 1, 0.2), (0.5, 0.4, 1)]


class Traffic(Node):
    def __init__(self, a):
        super().__init__("skymind_virtual_traffic")
        self.legs = SCEN[a.scenario]
        self.n = len(self.legs)
        st = np.array([[s[0], s[1], -ALT] for s, _ in self.legs]); gl = np.array([[g[0], g[1], -ALT] for _, g in self.legs])
        self.start, self.goal = st, gl
        self.L = np.linalg.norm(gl - st, axis=1); self.u = (gl - st) / self.L[:, None]
        self.fleet = ps.X500Fleet(st.tolist())
        self.carrot = st.copy()
        self.offsets = np.zeros((self.n, 3))
        self.t_route = None                     # sim time when the routes start
        self.pub = self.create_publisher(String, "/skymind/virtual_traffic", 10)
        self.create_subscription(String, "/skymind/virtual_offsets", self.on_off, 10)
        self.create_subscription(String, "/skymind/virtual_go", self.on_go, 10)
        self.lead_s = a.lead_s
        self.out = a.out; os.makedirs(a.out, exist_ok=True)
        self.csv = csv.writer(open(f"{a.out}/virtual_truth.csv", "w", newline=""))
        self.csv.writerow(["wall_time", "sim_time", "id", "n", "e", "d", "off_n", "off_e"])
        self.sim_t, self.last_sim = None, None
        self.lock = threading.Lock()
        self.go_at = time.time() + a.start_after if a.start_after > 0 else None
        from gz.transport13 import Node as GzNode
        from gz.msgs10.clock_pb2 import Clock
        self.gz = GzNode()
        self.gz.subscribe(Clock, "/world/default/clock", self.on_clock)
        self.spawned = self.spawn_markers()

    # ---------------------------------------------------------------- gazebo
    def spawn_markers(self):
        """Visual-only markers via the gz CLI (the same method as tools/flight_media.py markers, known to work here)."""
        import subprocess
        ok = 0
        for i in range(self.n):
            c = COLORS[i % len(COLORS)]
            sdf = (f"<sdf version='1.9'><model name='virtual_{i + 1}'><static>true</static><link name='l'>"
                   f"<visual name='body'><geometry><box><size>0.6 0.6 0.14</size></box></geometry>"
                   f"<material><ambient>{c[0]} {c[1]} {c[2]} 1</ambient><diffuse>{c[0]} {c[1]} {c[2]} 1</diffuse></material></visual>"
                   f"<visual name='mast'><pose>0 0 0.3 0 0 0</pose><geometry><cylinder><radius>0.06</radius><length>0.6</length></cylinder></geometry>"
                   f"<material><ambient>{c[0]} {c[1]} {c[2]} 1</ambient><diffuse>{c[0]} {c[1]} {c[2]} 1</diffuse></material></visual>"
                   f"</link></model></sdf>")
            path = f"{self.out}/virtual_{i + 1}.sdf"; open(path, "w").write(sdf)
            req = (f'sdf_filename: "{path}", name: "virtual_{i + 1}", pose: {{position: {{x: {self.start[i, 1]:.3f}, '
                   f'y: {self.start[i, 0]:.3f}, z: {ALT:.2f}}}}}')
            r = subprocess.run(["gz", "service", "-s", "/world/default/create", "--reqtype", "gz.msgs.EntityFactory",
                                "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req", req], capture_output=True, text=True, timeout=20)
            ok += "true" in r.stdout
        self.get_logger().info(f"spawned {ok}/{self.n} virtual drone markers in Gazebo")
        self._mover = threading.Thread(target=self._move_loop, daemon=True); self._mover.start()
        return ok

    def _move_loop(self):
        import subprocess
        while True:
            p = self.fleet.p.copy()
            poses = ", ".join(f'{{name: "virtual_{i + 1}", position: {{x: {p[i, 1]:.3f}, y: {p[i, 0]:.3f}, z: {max(0.06, -p[i, 2]):.3f}}}}}'
                              for i in range(self.n))
            try:
                subprocess.run(["gz", "service", "-s", "/world/default/set_pose_vector", "--reqtype", "gz.msgs.Pose_V",
                                "--reptype", "gz.msgs.Boolean", "--timeout", "1000", "--req", f"pose: [{poses}]"],
                               capture_output=True, timeout=5)
            except Exception:
                pass
            time.sleep(0.25)

    def move_markers(self):
        pass                                     # done by the background CLI thread (_move_loop)

    # ---------------------------------------------------------------- ros
    def on_clock(self, msg):
        with self.lock:
            self.sim_t = msg.sim.sec + msg.sim.nsec * 1e-9

    def on_off(self, msg):
        try:
            d = json.loads(msg.data)
            with self.lock:
                for k, v in d.items():
                    i = int(k) - 101
                    if 0 <= i < self.n:
                        self.offsets[i, 0], self.offsets[i, 1] = float(v[0]), float(v[1])
        except Exception as exc:
            self.get_logger().warn(f"bad offsets message: {exc}")

    def on_go(self, msg):
        if self.t_route is None and self.go_at is None:
            self.go_at = time.time() + self.lead_s
            self.get_logger().info(f"SkyMind ROUTE started - virtual routes start in {self.lead_s:.1f} s (wall)")

    def step(self):
        with self.lock:
            st = self.sim_t
            if st is None:
                return
            if self.last_sim is None:
                self.last_sim = st
                return
            dt_total = st - self.last_sim
            self.last_sim = st
            off = self.offsets.copy()
        if dt_total <= 0 or dt_total > 0.5:
            return
        if self.go_at and time.time() >= self.go_at and self.t_route is None:
            self.t_route = st; self.get_logger().info("virtual drones: routes started")
        # climb to ALT first (they start in the air at ALT; markers show them), then fly the route at SPEED in sim time
        s = np.zeros(self.n) if self.t_route is None else np.minimum(SPEED * (st - self.t_route), self.L)
        plan = self.start + self.u * s[:, None]
        k = max(1, int(dt_total / 0.004))
        h = dt_total / k
        for _ in range(k):
            self.carrot = ps.carrot_setpoints(plan, None, self.fleet.p - off, self.carrot, h)
            v_ff = np.where((s < self.L)[:, None] & (self.t_route is not None), self.u * SPEED, 0.0); v_ff[:, 2] = np.nan
            self.fleet.step(h, self.carrot + off, v_ff)
        msg = [dict(id=101 + i, n=float(self.fleet.p[i, 0]), e=float(self.fleet.p[i, 1]), d=float(self.fleet.p[i, 2]),
                    vn=float(self.fleet.v[i, 0]), ve=float(self.fleet.v[i, 1]), vd=float(self.fleet.v[i, 2]),
                    off_n=float(off[i, 0]), off_e=float(off[i, 1])) for i in range(self.n)]
        self.pub.publish(String(data=json.dumps(dict(sim_time=st, drones=msg))))
        w = time.time()
        for m in msg:
            self.csv.writerow([round(w, 3), round(st, 3), m["id"], round(m["n"], 3), round(m["e"], 3), round(m["d"], 3),
                               round(m["off_n"], 3), round(m["off_e"], 3)])
        self.move_markers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="x4mix", choices=sorted(SCEN))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lead-s", type=float, default=0.0, help="wall seconds after SkyMind ROUTE before virtual routes start")
    ap.add_argument("--start-after", type=float, default=0.0, help="start routes this many wall seconds after launch (no go signal)")
    ap.add_argument("--seconds", type=float, default=600.0)
    a = ap.parse_args()
    rclpy.init()
    node = Traffic(a)
    t_end = time.time() + a.seconds
    try:
        while rclpy.ok() and time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.0)
            node.step()
            time.sleep(0.05)
    finally:
        print("virtual traffic: done", flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
