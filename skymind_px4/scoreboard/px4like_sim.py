#!/usr/bin/env python3
"""
PX4-like x500 fleet simulator: Gazebo's x500 physics + a PX4-style control cascade, vectorised over N drones.
No PX4, no Gazebo at run time - parameters are COPIED from them:

  Airframe (PX4-Autopilot/Tools/simulation/gz/models/x500_base/model.sdf, x500/model.sdf):
    mass 2.0 kg, inertia diag(0.0217, 0.0217, 0.040) kg m^2
    4 rotors at (+-0.174, +-0.174) m; thrust f = k_f w^2, k_f = 8.54858e-6; yaw torque = +-k_m f, k_m = 0.016 m
    motor lag tau_up 0.0125 s / tau_down 0.025 s; rotor speed 150..1000 rad/s (SIM_GZ_EC_MIN/MAX)
    rotor drag F = -w * 8.06428e-5 * v_perp (per rotor, MulticopterMotorModel)
  Controller (PX4 v1.18 defaults, airframe 4001_gz_x500):
    position P: MPC_XY_P 0.95, MPC_Z_P 1.0; velocity PID: MPC_XY_VEL_P/I/D_ACC 1.8/0.4/0.2, MPC_Z_VEL_P/I_ACC 4.0/2.0
    MPC_TILTMAX_AIR 45 deg, MPC_XY_VEL_MAX 12 m/s, MPC_Z_VEL_MAX_UP/DN 3/1.5 m/s; attitude P MC_ROLL/PITCH_P 6.5, MC_YAW_P 2.8
    The rate loop is implemented in physical units (body-rate tracking time constant ~0.05 s) - PX4's normalised rate
    gains do not transfer directly; the outer loops dominate the trajectory-level behaviour validated below.
NED frame (x = North, y = East, z = Down). Setpoints like PX4 TrajectorySetpoint: position (NaN = unused) + velocity
feed-forward. Validate with:  python3 scoreboard/px4like_sim.py --validate
"""
import math

import numpy as np

G = 9.80665
MASS = 2.0
J = np.array([0.0216667, 0.0216667, 0.04])
KF, KM, KD = 8.54858e-6, 0.016, 8.06428e-5
W_MIN, W_MAX = 150.0, 1000.0
TAU_UP, TAU_DN = 0.0125, 0.025
ROT = np.array([[0.174, 0.174, 1.0], [-0.174, -0.174, 1.0], [0.174, -0.174, -1.0], [-0.174, 0.174, -1.0]])  # x, y, spin
XY_P, Z_P = 0.95, 1.0
XY_VP, XY_VI, XY_VD = 1.8, 0.4, 0.2
Z_VP, Z_VI = 4.0, 2.0
TILT_MAX = math.radians(45.0)
VXY_MAX, VZ_UP, VZ_DN = 12.0, 3.0, 1.5
ATT_P = np.array([6.5, 6.5, 2.8])
RATE_K = 20.0            # 1/s, physical rate loop
EST_DELAY_S = 0.10       # state-estimate delay seen by the controller (PX4 EKF2 output + sensor latency, approx.)
VEL_FF = True            # PX4 uses velocity feed-forward only if OffboardControlMode.velocity is set (SkyMind: False)
# allocation: [T, tau_x, tau_y, tau_z] = B f   (thrust along -z_body; tau = r x F)
B = np.vstack([np.ones(4), -ROT[:, 1], ROT[:, 0], ROT[:, 2] * KM])
B_INV = np.linalg.inv(B)


def quat_to_R(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


class X500Fleet:
    def __init__(self, positions_ned, rng=None):
        n = len(positions_ned)
        self.n = n
        self.p = np.array(positions_ned, float)
        self.v = np.zeros((n, 3))
        self.q = np.tile([1.0, 0, 0, 0], (n, 1))
        self.w = np.zeros((n, 3))
        hover_w = math.sqrt(MASS * G / 4 / KF)
        self.wm = np.full((n, 4), hover_w if True else W_MIN)
        self.vi = np.zeros((n, 3))          # velocity integrator
        self.prev_v = np.zeros((n, 3))
        self.alive = np.ones(n, bool)
        self.rng = rng or np.random.default_rng(0)
        self.hist = []                       # (p, v) history for the estimator delay

    def step(self, dt, p_sp, v_ff, wind=None):
        """p_sp, v_ff: (n, 3); NaN entries in p_sp mean 'velocity setpoint only' on that axis."""
        n = self.n
        wind = np.zeros((n, 3)) if wind is None else wind
        self.hist.append((self.p.copy(), self.v.copy()))
        lag = int(round(EST_DELAY_S / dt))
        if len(self.hist) > lag + 1:
            self.hist.pop(0)
        p_est, v_est = self.hist[0]
        if not VEL_FF:
            v_ff = np.where(np.isnan(p_sp), v_ff, 0.0)
        # --- position loop -> velocity setpoint
        e = np.nan_to_num(p_sp - p_est)
        v_sp = np.nan_to_num(v_ff) + np.array([XY_P, XY_P, Z_P]) * e * ~np.isnan(p_sp)
        h = np.linalg.norm(v_sp[:, :2], axis=1, keepdims=True)
        v_sp[:, :2] *= np.minimum(1.0, VXY_MAX / np.maximum(h, 1e-9))
        v_sp[:, 2] = np.clip(v_sp[:, 2], -VZ_UP, VZ_DN)
        # --- velocity PID -> acceleration setpoint (NED)
        ev = v_sp - v_est
        acc_meas = (v_est - self.prev_v) / dt
        self.prev_v = v_est.copy()
        kp = np.array([XY_VP, XY_VP, Z_VP]); ki = np.array([XY_VI, XY_VI, Z_VI]); kd = np.array([XY_VD, XY_VD, 0.0])
        self.vi = np.clip(self.vi + ev * dt, -3, 3)
        a_sp = kp * ev + ki * self.vi - kd * acc_meas
        # --- thrust vector with tilt limit (body z axis points DOWN; thrust along -z_b)
        thr = MASS * (a_sp - np.array([0, 0, G]))          # desired force from thrust (NED), mostly negative z
        up = -thr[:, 2]
        hxy = np.linalg.norm(thr[:, :2], axis=1)
        max_h = np.maximum(up, 0.1) * math.tan(TILT_MAX)
        s = np.minimum(1.0, max_h / np.maximum(hxy, 1e-9))
        thr[:, 0] *= s; thr[:, 1] *= s
        zb_des = -thr / np.linalg.norm(thr, axis=1, keepdims=True)
        R = quat_to_R(self.q)
        zb = R[:, :, 2]
        T_cmd = np.clip(np.einsum("ij,ij->i", thr, -zb), 0.0, 4 * KF * W_MAX ** 2)    # desired force projected on thrust axis (-z_b)
        # --- attitude: error between current and desired body z (roll/pitch) + yaw hold at 0
        err_world = np.cross(zb, zb_des)
        err_body = np.einsum("nji,nj->ni", R, err_world)
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        err_body[:, 2] = -yaw
        w_sp = ATT_P * err_body
        Jw = J * self.w
        tau = J * RATE_K * (w_sp - self.w) + np.cross(self.w, Jw)
        # --- allocation, motor limits, motor lag
        f = (B_INV @ np.vstack([T_cmd, tau.T])).T
        f = np.clip(f, KF * W_MIN ** 2, KF * W_MAX ** 2)
        w_cmd = np.sqrt(f / KF)
        tau_m = np.where(w_cmd > self.wm, TAU_UP, TAU_DN)
        self.wm += (w_cmd - self.wm) * np.minimum(1.0, dt / tau_m)
        fm = KF * self.wm ** 2
        # --- forces and torques
        T = fm.sum(axis=1)
        F = -zb * T[:, None] + np.array([0, 0, MASS * G])
        air = self.v - wind
        air_b = np.einsum("nji,nj->ni", R, air)
        drag_b = -KD * self.wm.sum(axis=1, keepdims=True) * air_b * np.array([1, 1, 0])
        F += np.einsum("nij,nj->ni", R, drag_b)
        tq = (B[1:] @ fm.T).T
        # --- integrate
        alive = self.alive[:, None]
        self.v += np.where(alive, F / MASS * dt, 0.0)
        self.p += self.v * dt
        wdot = (tq - np.cross(self.w, J * self.w)) / J
        self.w += np.where(alive, wdot * dt, 0.0)
        wq = np.hstack([np.zeros((n, 1)), self.w])
        qw, qv = self.q[:, :1], self.q[:, 1:]
        dq = 0.5 * np.hstack([-np.sum(qv * self.w, axis=1, keepdims=True), qw * self.w + np.cross(qv, self.w)])
        self.q += dq * dt
        self.q /= np.linalg.norm(self.q, axis=1, keepdims=True)
        ground = self.p[:, 2] > 0.0                   # NED: z > 0 is below the ground
        self.p[ground, 2] = 0.0
        self.v[ground, 2] = np.minimum(self.v[ground, 2], 0.0)
        del wq
        return T


# ------------------------------------------------------------------ validation against the recorded PX4 stop test
def carrot_setpoints(plan_pos, plan_vel, p_now, carrot, dt, max_speed=4.0, max_lead=2.0):
    """SkyMind controller setpoint logic (skymind_controller.py update_carrot): the published setpoint moves toward the
    plan point at <= 4 m/s but never leads the vehicle by more than 2 m."""
    d = plan_pos - carrot
    L = np.linalg.norm(d, axis=1, keepdims=True)
    step = np.minimum(L, max_speed * dt)
    carrot = carrot + np.where(L > 1e-9, d / np.maximum(L, 1e-9) * step, 0.0)
    lead = carrot - p_now
    Ll = np.linalg.norm(lead, axis=1, keepdims=True)
    carrot = np.where(Ll > max_lead, p_now + lead / np.maximum(Ll, 1e-9) * max_lead, carrot)
    return carrot


def validate(rtf=0.85, vel_ff=False):
    """Stop test as flown on PX4: cruise north at 1.5 / 2.5 m/s (receipt), setpoint stops at N = 12 m."""
    global VEL_FF
    VEL_FF = vel_ff
    dt = 0.004                     # WALL-clock controller step; physics advances rtf * dt
    speeds = np.array([1.5, 2.5])
    fleet = X500Fleet([[0, 0, -3.0], [0, 10, -3.0]])
    carrot = fleet.p.copy()
    t_stop = 12.0 / speeds
    log = []
    t = 0.0
    while t < 25:
        plan_n = np.minimum(speeds * t, 12.0)
        plan_v = np.where(t < t_stop, speeds, 0.0)
        plan_pos = np.stack([plan_n, [0.0, 10.0], [-3.0, -3.0]], axis=1)
        carrot = carrot_setpoints(plan_pos, None, fleet.p, carrot, dt)
        v_ff = np.stack([plan_v, [0, 0], [np.nan, np.nan]], axis=1)
        fleet.step(dt * rtf, carrot, v_ff)
        log.append((t, fleet.p[:, 0].copy(), fleet.v[:, 0].copy() * rtf))     # speeds per WALL second, like the truth monitor
        t += dt
    out = {}
    for i, v in enumerate(speeds):
        ts = t_stop[i]
        k = min(range(len(log)), key=lambda j: abs(log[j][0] - ts))
        n0, v0 = log[k][1][i], log[k][2][i]
        after = [r for r in log if ts <= r[0] <= ts + 15]
        nmax = max(r[1][i] for r in after)
        rest = next((r[0] - ts for r in after if abs(r[2][i]) < 0.1 and r[1][i] >= nmax - 0.05), None)
        out[float(v)] = dict(speed_at_stop=round(float(v0), 2), lag_at_stop=round(12 - float(n0), 2),
                             distance_after_stop=round(float(nmax - n0), 2), overshoot=round(float(nmax - 12), 2),
                             time_to_rest=None if rest is None else round(rest, 2))
    px4 = {1.5: dict(speed_at_stop=1.4, lag_at_stop=1.84, distance_after_stop=2.36, overshoot=0.52, time_to_rest=1.9),
           2.5: dict(speed_at_stop=2.65, lag_at_stop=2.99, distance_after_stop=4.28, overshoot=1.29, time_to_rest=2.18)}
    print(f"{'metric':22s} {'PX4 1.5':>9s} {'sim 1.5':>9s} {'PX4 2.5':>9s} {'sim 2.5':>9s}")
    for m in ("speed_at_stop", "lag_at_stop", "distance_after_stop", "overshoot", "time_to_rest"):
        print(f"{m:22s} {px4[1.5][m]:9} {out[1.5][m]:9} {px4[2.5][m]:9} {out[2.5][m]:9}")
    return out


if __name__ == "__main__":
    import sys
    if "--validate" in sys.argv:
        print("== as flown (SkyMind sends velocity, but declares position-only control, so PX4 drops the feed-forward)")
        validate(rtf=0.85, vel_ff=False)
        print("== proposed fix (declare velocity too, so PX4 uses the feed-forward)")
        validate(rtf=0.85, vel_ff=True)
