#!/usr/bin/env python3
"""
LiteWing software-in-the-loop simulation.

The flight code (route following, PID controllers, motor mixing) is the
LiteWing firmware itself, compiled for the PC by build.sh. This script adds
what the chip gets from the real world:

  1. motor model        PWM -> thrust, with lag and the hardware's 8-bit PWM
  2. rigid-body model   forces and torques -> position and attitude (6-DOF)
  3. sensor model       gyro and accelerometer readings for the firmware

Stage 1: the firmware gets the true state as its position estimate.
The Kalman filter with UWB TDoA is the next stage.

Every physical number below is an estimate until it is measured on the real
LiteWing (see PARAMS and README.md).
"""
from __future__ import annotations

import argparse
import ctypes
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB_PATH = HERE / "build" / "liblitewing_sil.so"
G = 9.81
DT = 0.001                 # firmware main loop: RATE_MAIN_LOOP = 1000 Hz


# --------------------------------------------------------------------------
# Physical parameters (estimates; replace with measurements)
# --------------------------------------------------------------------------
@dataclass
class Params:
    mass: float = 0.060            # kg. Circuit Digest wiki: "~45 g (without
                                   # battery)"; + ~15 g for a 1S 500-650 mAh
                                   # battery (ESTIMATE). Weigh it. Add ~8 g
                                   # with the positioning module.
    arm: float = 0.044             # m, centre to motor. From the v2.7 KiCad
                                   # board (motor footprints ~62 mm apart);
                                   # frame 100 x 100 mm per the wiki.
    ixx: float = 2.5e-5            # kg m^2. ESTIMATE: Crazyflie 2.0 values
    iyy: float = 2.5e-5            # scaled by mass * arm^2.
    izz: float = 4.5e-5
    t_max: float = 0.34            # N per motor at full PWM. ESTIMATE for a
                                   # 720 coreless motor + 55 mm prop; no
                                   # published test. The wiki's "~25 g payload"
                                   # suggests ~0.25-0.34 N. Measure on a scale.
    tau_motor: float = 0.03        # s, motor spin-up lag. ESTIMATE.
    k_yaw: float = 0.006           # m, yaw torque per newton of thrust. ESTIMATE.
    drag: float = 0.01             # kg/s, linear drag per axis. ESTIMATE.
    pwm_bits: int = 8              # motors.h: MOTORS_PWM_BITS = LEDC_TIMER_8_BIT

    def hover_pwm(self) -> float:
        """PWM (0..65535) each motor needs to hover with this thrust curve."""
        per_motor = self.mass * G / 4
        return 65535 * math.sqrt(per_motor / self.t_max)


# --------------------------------------------------------------------------
# Firmware library
# --------------------------------------------------------------------------
class Firmware:
    def __init__(self, path: Path = LIB_PATH):
        if not path.exists():
            raise SystemExit(f"{path} not found: run ./build.sh first")
        lib = ctypes.CDLL(str(path))
        f = ctypes.c_float
        lib.sil_init.restype = None
        lib.sil_takeoff.argtypes = [f, f, f]
        lib.sil_go_to.argtypes = [f, f, f, f, f, f]
        lib.sil_land.argtypes = [f, f, f]
        lib.sil_is_finished.argtypes = [f]
        lib.sil_step.argtypes = [ctypes.POINTER(f), f,
                                 ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(f)]
        lib.sil_step.restype = None
        self.lib = lib
        self._in = (f * 15)()
        self._motor = (ctypes.c_uint16 * 4)()
        self._goal = (f * 4)()
        lib.sil_init()

    def step(self, inputs: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        for i, v in enumerate(inputs):
            self._in[i] = float(v)
        self.lib.sil_step(self._in, t, self._motor, self._goal)
        return np.array(self._motor[:], dtype=float), np.array(self._goal[:], dtype=float)

    def takeoff(self, height, duration, t):
        return self.lib.sil_takeoff(height, duration, t)

    def go_to(self, x, y, z, yaw, duration, t):
        return self.lib.sil_go_to(x, y, z, yaw, duration, t)

    def land(self, height, duration, t):
        return self.lib.sil_land(height, duration, t)


# --------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------
def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_to_legacy_euler_deg(q: np.ndarray) -> tuple[float, float, float]:
    """Same formulas as kalmanCoreExternalizeState(): roll, -pitch, yaw in degrees."""
    q0, q1, q2, q3 = q
    yaw = math.atan2(2 * (q1 * q2 + q0 * q3), q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3)
    pitch = math.asin(max(-1.0, min(1.0, -2 * (q1 * q3 - q0 * q2))))
    roll = math.atan2(2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3)
    return math.degrees(roll), -math.degrees(pitch), math.degrees(yaw)


class LiteWingBody:
    """6-DOF rigid body with four motors in X layout (x forward, y left, z up).

    Motor order and spin follow the firmware mixer (power_distribution_stock.c,
    QUAD_FORMATION_X): M1 front-right, M2 back-right, M3 back-left, M4 front-left;
    M2 and M4 give positive yaw torque.
    """

    def __init__(self, p: Params, rng: np.random.Generator, gyro_noise_dps=0.0, acc_noise_g=0.0):
        self.p = p
        self.rng = rng
        self.gyro_noise = gyro_noise_dps
        self.acc_noise = acc_noise_g
        self.pos = np.zeros(3)
        self.vel = np.zeros(3)
        self.q = np.array([1.0, 0, 0, 0])
        self.omega = np.zeros(3)              # body rates, rad/s
        self.thrust = np.zeros(4)             # actual motor thrusts, N
        self.J = np.diag([p.ixx, p.iyy, p.izz])
        self.J_inv = np.linalg.inv(self.J)
        self.specific_force = np.array([0.0, 0.0, G])
        a = p.arm / math.sqrt(2)
        # torque = M @ thrust  (roll, pitch, yaw)
        self.M = np.array([
            [-a, -a, a, a],                    # tau_x = sum(y_i * T_i)
            [-a, a, a, -a],                    # tau_y = -sum(x_i * T_i)
            [-p.k_yaw, p.k_yaw, -p.k_yaw, p.k_yaw],
        ])

    def motor_thrust_target(self, pwm16: np.ndarray) -> np.ndarray:
        bits = self.p.pwm_bits
        duty = np.floor(pwm16 / 65536 * (1 << bits)) / ((1 << bits) - 1)   # 8-bit hardware PWM
        return self.p.t_max * np.clip(duty, 0, 1) ** 2

    def step(self, pwm16: np.ndarray, dt: float):
        p = self.p
        target = self.motor_thrust_target(pwm16)
        self.thrust += (target - self.thrust) * (dt / p.tau_motor)

        R = quat_to_rot(self.q)
        f_body = np.array([0.0, 0.0, self.thrust.sum()])
        f_world = R @ f_body - p.drag * self.vel
        acc = f_world / p.mass + np.array([0.0, 0.0, -G])

        torque = self.M @ self.thrust
        omega_dot = self.J_inv @ (torque - np.cross(self.omega, self.J @ self.omega))

        # semi-implicit Euler
        self.vel += acc * dt
        self.pos += self.vel * dt
        self.omega += omega_dot * dt
        wx, wy, wz = self.omega
        Omega = 0.5 * np.array([[0, -wx, -wy, -wz],
                                [wx, 0, wz, -wy],
                                [wy, -wz, 0, wx],
                                [wz, wy, -wx, 0]])
        self.q = self.q + Omega @ self.q * dt
        self.q /= np.linalg.norm(self.q)

        # floor: the drone rests on the ground until thrust lifts it
        if self.pos[2] <= 0.0:
            self.pos[2] = 0.0
            if self.vel[2] < 0:
                self.vel[:] = 0.0
                self.omega[:] = 0.0
                yaw = math.atan2(2 * (self.q[0] * self.q[3] + self.q[1] * self.q[2]),
                                 1 - 2 * (self.q[2] ** 2 + self.q[3] ** 2))
                self.q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
                acc = np.zeros(3)

        # accelerometer measures specific force (acceleration minus gravity) in body axes
        self.specific_force = R.T @ (acc + np.array([0.0, 0.0, G]))

    def firmware_inputs(self) -> np.ndarray:
        roll, pitch_legacy, yaw = quat_to_legacy_euler_deg(self.q)
        gyro = np.degrees(self.omega) + self.rng.normal(0, self.gyro_noise, 3) if self.gyro_noise else np.degrees(self.omega)
        acc = self.specific_force / G + (self.rng.normal(0, self.acc_noise, 3) if self.acc_noise else 0)
        return np.concatenate([self.pos, self.vel, [roll, pitch_legacy, yaw], gyro, acc])


# --------------------------------------------------------------------------
# Mission: the commands a ground station would send over Wi-Fi
# --------------------------------------------------------------------------
def square_mission(size=1.0, height=1.0, leg_time=3.0):
    """(time, command, args) list: take off, fly a square, land."""
    cmds = [(0.5, "takeoff", (height, 2.0))]
    corners = [(size, 0), (size, size), (0, size), (0, 0)]
    t = 3.5
    for x, y in corners:
        cmds.append((t, "go_to", (x, y, height, 0.0, leg_time)))
        t += leg_time + 0.5
    cmds.append((t, "land", (0.0, 2.5)))
    return cmds, t + 3.5


def ab_mission(a=(0.0, 0.0), b=(2.5, 1.5), height=1.0, speed=0.5):
    """Take off at A, fly to B at about `speed` m/s, hover, land at B."""
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    leg = max(2.0, dist / speed)
    cmds = [(0.5, "takeoff", (height, 2.0)),
            (3.5, "go_to", (b[0], b[1], height, 0.0, leg))]
    t_land = 3.5 + leg + 1.5
    cmds.append((t_land, "land", (0.0, 2.5)))
    return cmds, t_land + 3.5


def run(params: Params, mission, t_end, gyro_noise=0.0, acc_noise=0.0, seed=0, start=(0.0, 0.0)):
    fw = Firmware()
    body = LiteWingBody(params, np.random.default_rng(seed), gyro_noise, acc_noise)
    body.pos[:2] = start
    n = int(t_end / DT)
    log = {k: np.zeros((n, w)) for k, w in
           [("pos", 3), ("goal", 4), ("motor", 4), ("att", 3), ("thrust", 4), ("q", 4)]}
    log["t"] = np.arange(n) * DT
    pending = list(mission)
    for k in range(n):
        t = k * DT
        while pending and pending[0][0] <= t:
            _, cmd, args = pending.pop(0)
            getattr(fw, cmd)(*args, t)
        motor, goal = fw.step(body.firmware_inputs(), t)
        body.step(motor, DT)
        log["pos"][k] = body.pos
        log["goal"][k] = goal
        log["motor"][k] = motor
        log["att"][k] = quat_to_legacy_euler_deg(body.q)
        log["thrust"][k] = body.thrust
        log["q"][k] = body.q
    return log


def summarise(log, params: Params):
    t, pos, goal, motor = log["t"], log["pos"], log["goal"], log["motor"]
    airborne = (goal[:, 2] > 0.3) & (pos[:, 2] > 0.1)
    err = np.linalg.norm(pos - goal[:, :3], axis=1)
    hover = (t > 2.6) & (t < 3.4)
    print(f"Hover PWM, thrust model : {params.hover_pwm():8.0f}  (firmware thrustBase = 24000)")
    if hover.any():
        print(f"Hover PWM, simulated    : {motor[hover].mean():8.0f}")
    if airborne.any():
        print(f"Route error in flight   : mean {100 * err[airborne].mean():.1f} cm, "
              f"max {100 * err[airborne].max():.1f} cm")
    print(f"Max height              : {pos[:, 2].max():.2f} m")
    print(f"Final position          : ({pos[-1, 0]:.2f}, {pos[-1, 1]:.2f}, {pos[-1, 2]:.2f}) m")
    print(f"Max tilt                : {np.abs(log['att'][:, :2]).max():.1f} deg")


def plot(log, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, pos, goal, motor = log["t"], log["pos"], log["goal"], log["motor"]
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(2, 2, 1)
    ax.plot(goal[:, 0], goal[:, 1], "--", label="planner goal")
    ax.plot(pos[:, 0], pos[:, 1], label="simulated LiteWing")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("Top view")
    ax.axis("equal"); ax.legend()

    ax = fig.add_subplot(2, 2, 2)
    for i, c in enumerate("xyz"):
        ax.plot(t, goal[:, i], "--", label=f"{c} goal")
        ax.plot(t, pos[:, i], label=f"{c}")
    ax.set_xlabel("time (s)"); ax.set_ylabel("m"); ax.set_title("Position vs planner goal"); ax.legend(ncol=3, fontsize=8)

    ax = fig.add_subplot(2, 2, 3)
    ax.plot(t, 100 * np.linalg.norm(pos - goal[:, :3], axis=1))
    ax.set_xlabel("time (s)"); ax.set_ylabel("cm"); ax.set_title("Route-following error")

    ax = fig.add_subplot(2, 2, 4)
    for i in range(4):
        ax.plot(t, motor[:, i], label=f"M{i + 1}", lw=0.8)
    ax.set_xlabel("time (s)"); ax.set_ylabel("PWM (0-65535)"); ax.set_title("Motor commands from the firmware")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"Plot saved              : {out}")


def _three_frame(R: np.ndarray) -> list[float]:
    """Rotation in sim axes (x fwd, y left, z up) -> quaternion (x, y, z, w) in three.js axes (y up)."""
    C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    M = C @ R @ C.T
    tr = M.trace()
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2
        w, x, y, z = (M[2, 1] - M[1, 2]) / s, 0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2
        w, x, y, z = (M[0, 2] - M[2, 0]) / s, (M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2
        w, x, y, z = (M[1, 0] - M[0, 1]) / s, (M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s
    return [round(v, 5) for v in (x, y, z, w)]


def export_viewer(log, params: Params, mission, out: Path, title: str, points: dict, fps: int = 50):
    """Write one self-contained HTML file that replays the flight in 3D."""
    import json

    step = max(1, int(round(1 / (DT * fps))))
    t, pos, goal, motor, q = log["t"], log["pos"], log["goal"], log["motor"], log["q"]
    airborne = (goal[:, 2] > 0.3) & (pos[:, 2] > 0.1)
    err = np.linalg.norm(pos - goal[:, :3], axis=1)
    to3 = lambda p: [round(float(p[0]), 4), round(float(p[2]), 4), round(float(-p[1]), 4)]
    frames = []
    for k in range(0, len(t), step):
        frames.append({
            "t": round(float(t[k]), 3),
            "p": to3(pos[k]),
            "q": _three_frame(quat_to_rot(q[k])),
            "g": to3(goal[k]),
            "m": [int(v) for v in motor[k]],
            "e": round(float(err[k]), 4),
        })
    phase_names = {"takeoff": "Taking off", "go_to": "Flying to target", "land": "Landing"}
    data = {
        "title": title,
        "frames": frames,
        "phases": [{"t": c[0], "name": phase_names.get(c[1], c[1])} for c in mission],
        "points": {k: to3((v[0], v[1], 0.0)) for k, v in points.items()},
        "arm": params.arm,
        "summary": {
            "mean_err_cm": round(100 * float(err[airborne].mean()), 1) if airborne.any() else None,
            "max_err_cm": round(100 * float(err[airborne].max()), 1) if airborne.any() else None,
            "duration_s": round(float(t[-1]), 1),
            "mass_g": round(params.mass * 1000),
            "t_max_N": params.t_max,
        },
    }
    js_dir = HERE.parent / "uav_deconfliction" / "web3d" / "static" / "js"
    html = (HERE / "viewer_template.html").read_text()
    html = html.replace("/*__THREE__*/", (js_dir / "three.min.js").read_text())
    html = html.replace("/*__ORBIT__*/", (js_dir / "OrbitControls.js").read_text())
    html = html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"3D replay saved         : {out}")


def _xy(s: str) -> tuple[float, float]:
    x, y = (float(v) for v in s.split(","))
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission", choices=["ab", "square"], default="ab",
                    help="ab: take off at A, fly to B, land (default); square: fly a square")
    ap.add_argument("--a", type=_xy, default=(0.0, 0.0), help="point A as x,y in metres (default 0,0)")
    ap.add_argument("--b", type=_xy, default=(2.5, 1.5), help="point B as x,y in metres (default 2.5,1.5)")
    ap.add_argument("--speed", type=float, default=0.5, help="cruise speed A->B (m/s)")
    ap.add_argument("--size", type=float, default=1.0, help="side of the square route (m)")
    ap.add_argument("--height", type=float, default=1.0, help="flight height (m)")
    ap.add_argument("--leg-time", type=float, default=3.0, help="seconds per side")
    ap.add_argument("--gyro-noise", type=float, default=0.0, help="gyro noise (deg/s, 1 sigma)")
    ap.add_argument("--acc-noise", type=float, default=0.0, help="accelerometer noise (g, 1 sigma)")
    ap.add_argument("--mass", type=float, default=Params.mass)
    ap.add_argument("--t-max", type=float, default=Params.t_max, help="max thrust per motor (N)")
    ap.add_argument("--out", type=Path, default=None, help="plot file (default output/<mission>.png)")
    a = ap.parse_args()
    params = Params(mass=a.mass, t_max=a.t_max)
    if a.mission == "ab":
        mission, t_end = ab_mission(a.a, a.b, a.height, a.speed)
        start, points = a.a, {"A": a.a, "B": a.b}
        title = f"LiteWing: A ({a.a[0]:g}, {a.a[1]:g}) to B ({a.b[0]:g}, {a.b[1]:g})"
    else:
        mission, t_end = square_mission(a.size, a.height, a.leg_time)
        start, points = (0.0, 0.0), {"Start": (0.0, 0.0)}
        title = f"LiteWing: {a.size:g} m square"
    log = run(params, mission, t_end, a.gyro_noise, a.acc_noise, start=start)
    summarise(log, params)
    out = a.out or HERE / "output" / f"{a.mission}.png"
    plot(log, out)
    export_viewer(log, params, mission, out.with_suffix(".html"), title, points)


if __name__ == "__main__":
    main()
