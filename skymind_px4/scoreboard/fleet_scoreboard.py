#!/usr/bin/env python3
"""
SkyMind fleet scoreboard (Phase 5 + 7): the same scenarios, seeds and physics for every tactical method, at 2..N drones.

Reuses UNMODIFIED code from the CDP1 group repository (~/cdp1_group/uav_deconfliction):
  strategic_optimizer.py (strategic plans: straight / sipp / fcfs), plan_tracker.py (plan following),
  quadcopter_dynamics.py (motor lag, tilt/accel limits, drag, wind gusts), Python-RVO2 (their ORCA layer).
Reuses SkyMind's cpa_math.py (the same CPA maths that flies on PX4 in skymind_controller.py).

Tactical methods compared on top of each plan:
  none      - plan following only
  cpa_hold  - SkyMind CPA hold: the higher-numbered drone of a predicted-conflict pair stops (its plan clock pauses)
  orca      - the group's ORCA layer (RVO2, radius = half the separation, gated like their twin)
  skymind   - SkyMind horizontal tactical layer, N-drone version: every predicted-conflict pair gets a latched
              perpendicular offset (both drones, opposite directions, same altitude), removed when the offset-free
              positions are clear and the pair diverges - the PX4 algorithm applied pairwise.
Simulation only (kinematic/dynamic model) - NOT PX4 evidence.

    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python scoreboard/fleet_scoreboard.py --sizes 2,4,8,12,16,20 --seeds 3 \
        --out ~/skymind_recovery/reports/scoreboard
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUP = os.path.expanduser("~/cdp1_group/uav_deconfliction")
sys.path[:0] = [GROUP, WS]

import numpy as np                                            # noqa: E402
import airspace                                               # noqa: E402  group
import plan_tracker                                           # noqa: E402  group
from quadcopter_dynamics import DynamicUAVState, QuadcopterPhysicsSimulator   # noqa: E402  group
from strategic_optimizer import StrategicTrajectoryOptimizer  # noqa: E402  group
from cpa_math import compute_cpa                              # noqa: E402  SkyMind

try:
    import rvo2                                               # group's ORCA dependency
except ImportError:
    rvo2 = None

ALT = 3.0
SPEED = 1.5               # cruise speed as on PX4 (m/s)
ACCEL = 1.5
DT = 0.05
COLLISION_M = 0.78        # x500 propeller discs overlap below this centre distance
NEAR_MISS_M = 2.0
# SkyMind thresholds - identical to skymind_controller.py
CPA_HORIZON_S, CPA_TRIGGER_M, CPA_VCLOSE_MIN = 5.0, 3.5, 0.30
TAC_OFFSET_M, TAC_RATE, TAC_RETURN_RATE, TAC_RELEASE_M, TAC_RELEASE_S, TAC_MISS_MIN = 2.5, 1.2, 0.6, 5.0, 1.0, 0.5
HOLD_RELEASE_M, HOLD_RELEASE_S = 4.5, 2.0
CORRIDOR_CLEAR_M = 3.5    # emergency corridor: yielding drones pull over to at least this far from the emergency line
ORCA_RADIUS = 1.25        # 2.5 m pairwise separation (group UWB profile R_safe = 2.5 m)


def scenario(kind, n, seed):
    rng = random.Random(seed)
    if kind == "swap":                         # the group's antipodal swap: everyone crosses the centre
        r = max(8.0, 1.6 * n)
        ang = [2 * math.pi * k / n + rng.uniform(-0.05, 0.05) for k in range(n)]
        starts = [(r * math.cos(a), r * math.sin(a)) for a in ang]
        goals = [(-x, -y) for x, y in starts]
    else:                                      # random destinations in a square, >= 4 m apart
        side = max(16.0, 4.5 * math.sqrt(n) * 2)

        def pick(existing):
            while True:
                p = (rng.uniform(-side / 2, side / 2), rng.uniform(-side / 2, side / 2))
                if all(math.dist(p, q) >= 4.0 for q in existing):
                    return p
        starts, goals = [], []
        for _ in range(n):
            starts.append(pick(starts))
        for i in range(n):
            while True:
                g = pick(goals)
                if math.dist(g, starts[i]) > side * 0.5:
                    goals.append(g)
                    break
    return starts, goals


def direct_plan(starts, goals, horizon_s, speed=None, dt=0.25):
    """SkyMind constant-speed direct route: straight line at cruise speed, then hold at the goal (no coordination).
    (The group 'straight' planner spreads the line over the whole horizon, i.e. flies slower than cruise.)"""
    v = speed or SPEED
    wps = []
    for (sx, sy), (gx, gy) in zip(starts, goals):
        L = math.dist((sx, sy), (gx, gy))
        T = L / v
        ux, uy = (gx - sx) / L, (gy - sy) / L
        rows = []
        for k in range(int(horizon_s / dt) + 1):
            t = k * dt
            if t < T:
                rows.append((t, sx + ux * v * t, sy + uy * v * t, -ALT, ux * v, uy * v, 0.0))
            else:
                rows.append((t, gx, gy, -ALT, 0.0, 0.0, 0.0))
        wps.append(rows)
    return wps, dt, 0.0


def make_plan(method, starts, goals, horizon_s):
    if method == "direct":
        return direct_plan(starts, goals, horizon_s)
    opt = StrategicTrajectoryOptimizer(sensor_profile_id="UWB", dt=0.25, horizon_steps=int(horizon_s / 0.25),
                                       max_speed_ms=SPEED, max_accel_ms2=ACCEL,
                                       airspace_config=airspace.AirspaceConfig(floor_m=1.0, ceiling_m=10.0),
                                       lock_altitude=True, time_budget_s=120)
    s = np.array([[x, y, -ALT, 0, 0, 0] for x, y in starts], float)
    g = np.array([[x, y, -ALT, 0, 0, 0] for x, y in goals], float)
    r = opt.plan(s, g, method=method, agent_classes=["dji_mini_4_pro"] * len(starts), seed=1)
    wps = [[(k * r.dt, *map(float, r.trajectories[k, i])) for k in range(r.trajectories.shape[0])]
           for i in range(len(starts))]
    return wps, r.dt, float(r.compute_time_s)


class PairState:
    __slots__ = ("active", "returning", "dir", "mag", "clear_since", "trips")

    def __init__(self):
        self.active, self.returning, self.dir, self.mag, self.clear_since, self.trips = False, False, (0.0, 0.0), 0.0, None, 0


def run(method, plan, dt_plan, goals, seed, wind=True, chaos=None, record=None, crash=False):
    """chaos: dict(emergency=set of drone indices, lost=(k, t0, dur), lowbat=(k, t))"""
    chaos = chaos or {}
    emerg = set(chaos.get("emergency", ()))
    lost = chaos.get("lost")
    lowbat = chaos.get("lowbat")
    corridor = chaos.get("emergency_mode") == "corridor"   # others STOP and PULL OVER while the emergency drone passes
    yielding = {}                                # drone -> dict(dir=(n, e), mag, clear_since, releasing)
    seen = {}                                   # lost-signal: last state SkyMind received for the lost drone
    path_em = 0.0
    crashed = set()                             # crash mode: drones whose propellers touched fall and stop
    wait_s = [0.0] * len(plan)
    events_out = []
    orca_adj = set()
    n = len(plan)
    rng = random.Random(1000 + seed)
    random.seed(1000 + seed)                   # their gust model uses the global RNG
    phys = QuadcopterPhysicsSimulator(tau=0.35, max_accel=ACCEL * 2, max_climb_rate=1.0, enable_wind=wind,
                                      steady_wind=(0.3, -0.2, 0.0), gust_intensity=0.3)
    uav = [DynamicUAVState(id=str(i), x=plan[i][0][1], y=plan[i][0][2], z=-ALT) for i in range(n)]
    clock = [0.0] * n                          # per-drone plan clock (CPA hold pauses it)
    offset = [[0.0, 0.0] for _ in range(n)]
    pairs = {}
    hold = {}                                  # drone -> (hold point, clear_since)
    t_end = max(p[-1][0] for p in plan) + 60.0
    arrived = [None] * n
    min_sep, collided, near = 1e9, set(), set()
    t, steps, interventions = 0.0, 0, 0
    orca_sim = None
    while t < t_end and not all(a is not None for a in arrived):
        wind_v = phys.update_gust(DT)
        pos = [(u.x, u.y, u.z) for u in uav]
        vel = [(u.vx, u.vy, u.vz) for u in uav]
        true_pos = list(pos)
        signal_lost = lost is not None and lost[1] <= t < lost[1] + lost[2]
        if lost is not None:
            k = lost[0]
            if signal_lost:
                p0, v0, ts = seen[k]
                pos[k] = (p0[0] + v0[0] * (t - ts), p0[1] + v0[1] * (t - ts), p0[2])   # dead reckoning
                vel[k] = v0
            else:
                seen[k] = (pos[k], vel[k], t)
        if lowbat is not None and abs(t - lowbat[1]) < DT / 2:
            k = lowbat[0]                      # low battery: abandon mission, fly straight back to the start
            home = (plan[k][0][1], plan[k][0][2])
            here = true_pos[k]
            dist = math.dist(here[:2], home)
            steps = max(2, int(dist / SPEED / dt_plan) + 2)
            new = []
            for q in range(steps + 40):
                f = min(1.0, q / steps)
                vx = (home[0] - here[0]) / (steps * dt_plan) if q < steps else 0.0
                vy = (home[1] - here[1]) / (steps * dt_plan) if q < steps else 0.0
                new.append((q * dt_plan, here[0] + (home[0] - here[0]) * f, here[1] + (home[1] - here[1]) * f, -ALT,
                            vx, vy, 0.0))
            plan[k] = new
            clock[k] = 0.0
            goals[k] = home
        # ---- tactical decisions ----
        if method == "cpa_hold":
            for i in range(n):
                for j in range(i + 1, n):
                    if math.dist(pos[i][:2], pos[j][:2]) > 20:
                        continue
                    r = compute_cpa(pos[i], pos[j], vel[i], vel[j], CPA_HORIZON_S, CPA_TRIGGER_M, CPA_VCLOSE_MIN)
                    yielder = i if j in emerg else j
                    if r.conflict_predicted and yielder not in hold and arrived[yielder] is None:
                        hold[yielder] = [pos[yielder], None]
                        interventions += 1
            for j in list(hold):
                clear = True
                for i in range(n):
                    if i == j:
                        continue
                    d = math.dist(pos[i][:2], pos[j][:2])
                    if d < HOLD_RELEASE_M:
                        clear = False
                        break
                    if d < 20:
                        r = compute_cpa(pos[i], pos[j], vel[i], vel[j], CPA_HORIZON_S, CPA_TRIGGER_M, CPA_VCLOSE_MIN)
                        if r.closing_speed > 0.05:
                            clear = False
                            break
                if not clear:
                    hold[j][1] = None
                elif hold[j][1] is None:
                    hold[j][1] = t
                elif t - hold[j][1] >= HOLD_RELEASE_S:
                    del hold[j]
        elif method.startswith("skymind"):
            prio_mode = method in ("skymind_p", "skymind_ps")
            for i in range(n):
                for j in range(i + 1, n):
                    if math.dist(pos[i][:2], pos[j][:2]) > 20 and (i, j) not in pairs:
                        continue
                    ps = pairs.setdefault((i, j), PairState())
                    r = compute_cpa(pos[i], pos[j], vel[i], vel[j], CPA_HORIZON_S, CPA_TRIGGER_M, CPA_VCLOSE_MIN)
                    if corridor and ((i in emerg) != (j in emerg)) and arrived[i if i in emerg else j] is None:
                        e_, o_ = (i, j) if i in emerg else (j, i)
                        d_ = math.dist(pos[e_][:2], pos[o_][:2])
                        if (r.conflict_predicted or (d_ < 6.0 and r.closing_speed > 0.1)) and o_ not in yielding \
                                and arrived[o_] is None:
                            ve = vel[e_]
                            sp = math.hypot(ve[0], ve[1]) or 1e-6
                            pn, pe = -ve[1] / sp, ve[0] / sp          # perpendicular to the emergency drone's motion
                            rel = (pos[o_][0] - pos[e_][0], pos[o_][1] - pos[e_][1])
                            if pn * rel[0] + pe * rel[1] < 0:
                                pn, pe = -pn, -pe                     # pull over to the side it is already on
                            yielding[o_] = dict(dir=(pn, pe), mag=0.0, clear_since=None, releasing=False, by=e_)
                            interventions += 1
                            events_out.append(dict(t=round(t, 2), kind="yield", drones=[o_, e_]))
                        continue
                    if r.conflict_predicted and (not ps.active or ps.returning):
                        if not ps.active:
                            rn, re_ = vel[j][0] - vel[i][0], vel[j][1] - vel[i][1]
                            rr = math.hypot(rn, re_)
                            if rr < 1e-6:
                                mn, me = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
                                rr = max(math.hypot(mn, me), 1e-6)
                            else:
                                mn, me = -re_, rn
                                tc = max(r.t_cpa, 0.0)
                                xn = (pos[j][0] + vel[j][0] * tc) - (pos[i][0] + vel[i][0] * tc)
                                xe = (pos[j][1] + vel[j][1] * tc) - (pos[i][1] + vel[i][1] * tc)
                                if math.hypot(xn, xe) >= TAC_MISS_MIN and xn * mn + xe * me < 0:
                                    mn, me = -mn, -me
                            ps.dir = (mn / rr, me / rr)
                            ps.trips += 1
                            interventions += 1
                        ps.active, ps.returning, ps.clear_since = True, False, None
                    if not ps.active:
                        continue
                    if not ps.returning:
                        ni = (pos[i][0] - offset[i][0], pos[i][1] - offset[i][1])
                        nj = (pos[j][0] - offset[j][0], pos[j][1] - offset[j][1])
                        clear = (math.dist(pos[i][:2], pos[j][:2]) >= TAC_RELEASE_M and math.dist(ni, nj) >= TAC_RELEASE_M
                                 and r.closing_speed < 0)
                        if not clear:
                            ps.clear_since = None
                        elif ps.clear_since is None:
                            ps.clear_since = t
                        elif t - ps.clear_since >= TAC_RELEASE_S:
                            ps.returning = True
                    goal = 0.0 if ps.returning else TAC_OFFSET_M
                    rate = TAC_RETURN_RATE if ps.returning else TAC_RATE
                    ps.mag = min(goal, ps.mag + rate * DT) if ps.mag < goal else max(goal, ps.mag - rate * DT)
                    if ps.returning and ps.mag <= 0.0:
                        ps.active = ps.returning = False
            for o_, y in list(yielding.items()):           # emergency corridor: pull over, wait, return
                e_ = y["by"]
                d_ = math.dist(pos[e_][:2], pos[o_][:2])
                r = compute_cpa(pos[e_], pos[o_], vel[e_], vel[o_], CPA_HORIZON_S, CPA_TRIGGER_M, CPA_VCLOSE_MIN)
                if not y["releasing"]:
                    passed = (d_ >= HOLD_RELEASE_M and r.closing_speed < 0) or arrived[e_] is not None
                    y["clear_since"] = (y["clear_since"] or t) if passed else None
                    if passed and t - y["clear_since"] >= 1.0:
                        y["releasing"] = True
                if y["releasing"]:
                    y["mag"] = max(0.0, y["mag"] - TAC_RETURN_RATE * DT)
                else:                                   # pull over until >= 3.5 m from the emergency drone's line
                    nom = (pos[o_][0] - offset[o_][0], pos[o_][1] - offset[o_][1])
                    lat = (nom[0] - pos[e_][0]) * y["dir"][0] + (nom[1] - pos[e_][1]) * y["dir"][1]
                    goal = min(2 * TAC_OFFSET_M, max(0.0, CORRIDOR_CLEAR_M - lat))
                    y["mag"] = min(goal, y["mag"] + TAC_RATE * DT) if y["mag"] < goal else max(goal, y["mag"] - TAC_RATE * DT)
                if y["releasing"] and y["mag"] <= 0.0:
                    del yielding[o_]
            frozen = {lost[0]: list(offset[lost[0]])} if signal_lost else {}
            for k in range(n):
                offset[k] = [0.0, 0.0]
            for (i, j), ps in pairs.items():
                if ps.mag > 0:
                    wi, wj = 1.0, 1.0
                    if prio_mode and not (i in emerg or j in emerg):
                        wi, wj = 0.0, 2.0          # priority: the lower-priority (higher index) drone takes the full sidestep
                    if i in emerg and j not in emerg:
                        wi, wj = 0.0, 2.0          # emergency drone keeps its path; the other takes the full effort
                    elif j in emerg and i not in emerg:
                        wi, wj = 2.0, 0.0
                    offset[j][0] += wj * ps.dir[0] * ps.mag
                    offset[j][1] += wj * ps.dir[1] * ps.mag
                    offset[i][0] -= wi * ps.dir[0] * ps.mag
                    offset[i][1] -= wi * ps.dir[1] * ps.mag
            for o_, y in yielding.items():
                offset[o_][0] += y["dir"][0] * y["mag"]
                offset[o_][1] += y["dir"][1] * y["mag"]
            for k, o in frozen.items():
                offset[k] = o                      # lost drone cannot receive new avoidance commands
            for k in range(n):                 # cap the combined displacement per drone
                m = math.hypot(*offset[k])
                if m > 2 * TAC_OFFSET_M:
                    offset[k] = [offset[k][0] * 2 * TAC_OFFSET_M / m, offset[k][1] * 2 * TAC_OFFSET_M / m]
        # ---- plan tracking (group plan_tracker) -> preferred velocity ----
        vpref = []
        for k in range(n):
            if method == "cpa_hold" and k in hold:
                hp = hold[k][0]
                tp = true_pos[k]
                vpref.append((1.2 * (hp[0] - tp[0]), 1.2 * (hp[1] - tp[1]), 1.5 * (-ALT - tp[2])))
                continue
            slowing = (method == "skymind_ps" and any(ps.mag > 0.05 for (a_, b_), ps in pairs.items() if b_ == k and a_ not in ()) )
            if k in yielding and not yielding[k]["releasing"]:
                pass                                             # emergency corridor: stopped, route clock paused
            else:
                clock[k] += DT * (0.5 if slowing else 1.0)       # sidestep + slow down for the yielding drone
            target, v = plan_tracker.track(plan[k], dt_plan, clock[k], true_pos[k], SPEED * 1.6, 1.0, phys.tau)
            if method.startswith("skymind") and (offset[k][0] or offset[k][1]):
                ex = target[0] + offset[k][0] - true_pos[k][0]
                ey = target[1] + offset[k][1] - true_pos[k][1]
                (_, _, _), (vff_x, vff_y, vz) = plan_tracker.interpolate(plan[k], dt_plan, clock[k] + phys.tau)
                vx, vy = vff_x + 1.2 * ex, vff_y + 1.2 * ey
                sp = math.hypot(vx, vy)
                if sp > SPEED * 2.0:
                    vx, vy = vx * SPEED * 2.0 / sp, vy * SPEED * 2.0 / sp
                v = (vx, vy, v[2])
            vpref.append(v)
        # ---- ORCA (group approach: RVO2 on the drones, gated by proximity) ----
        if method in ("orca", "orca_prio") and rvo2 is not None:
            near_any = [any(math.dist(pos[i][:2], pos[j][:2]) < max(8.0, 2.5 * 1.5) for j in range(n) if j != i)
                        for i in range(n)]
            if any(near_any):
                interventions += 1
                sim = rvo2.PyRVOSimulator(DT, 15.0, 10, 3.5, 2.0, ORCA_RADIUS, SPEED * 2.0, (0.0, 0.0))
                for k in range(n):
                    rad = ORCA_RADIUS * (2.0 if (method == "orca_prio" and k in emerg and arrived[k] is None) else 1.0)
                    sim.addAgent((pos[k][0], pos[k][1]), 15.0, 10, 3.5, 2.0, rad, SPEED * 2.0,
                                 (vel[k][0], vel[k][1]))
                    sim.setAgentPrefVelocity(k, (vpref[k][0], vpref[k][1]))
                sim.doStep()
                new = [(*sim.getAgentVelocity(k), vpref[k][2]) for k in range(n)]
                if method == "orca_prio":           # SkyMind priority: the emergency drone keeps its preferred velocity
                    for k in emerg:
                        if arrived[k] is None:
                            new[k] = vpref[k]
                orca_adj = {k for k in range(n) if math.hypot(new[k][0] - vpref[k][0], new[k][1] - vpref[k][1]) > 0.15}
                vpref = new
        # ---- physics (group model) ----
        for k in range(n):
            if k in crashed:
                uav[k].vx = uav[k].vy = uav[k].vz = 0.0
                uav[k].z = min(0.0, uav[k].z + 0.4)      # falls to the ground
                continue
            phys.step_uav(uav[k], vpref[k], DT, wind_v)
        if emerg:
            k = sorted(emerg)[0]
            path_em += math.dist(true_pos[k][:2], (uav[k].x, uav[k].y))
        t += DT
        steps += 1
        # ---- metrics ----
        for i in range(n):
            pi = (uav[i].x, uav[i].y, uav[i].z)
            if i in crashed:
                continue
            if arrived[i] is None and clock[i] >= plan[i][-1][0] and math.dist(pi[:2], goals[i]) < 1.0:
                arrived[i] = t
            if arrived[i] is None and math.hypot(uav[i].vx, uav[i].vy) < 0.3 and t > 1.0:
                wait_s[i] += DT
            for j in range(i + 1, n):
                if j in crashed:
                    continue
                d = math.dist(pi, (uav[j].x, uav[j].y, uav[j].z))
                min_sep = min(min_sep, d)
                if d < COLLISION_M and (i, j) not in collided:
                    collided.add((i, j))
                    events_out.append(dict(t=round(t, 2), kind="collision", drones=[i, j], x=pi[0], y=pi[1]))
                    if crash:
                        crashed.update((i, j))
                if d < NEAR_MISS_M and (i, j) not in near:
                    near.add((i, j))
                    events_out.append(dict(t=round(t, 2), kind="near_miss", drones=[i, j]))
        if record is not None and steps % 4 == 0:
            fr = [round(t, 2)]
            for k in range(n):
                st = 0
                if k in crashed:
                    st = 4
                elif arrived[k] is not None:
                    st = 3
                elif (method == "cpa_hold" and k in hold) or (k in yielding and not yielding[k]["releasing"]):
                    st = 1
                elif method.startswith("skymind") and math.hypot(*offset[k]) > 0.05:
                    st = 2
                elif method in ("orca", "orca_prio") and k in orca_adj:
                    st = 2
                fr.append([round(uav[k].x, 2), round(uav[k].y, 2), st])
            if lost is not None and signal_lost:
                fr.append([round(pos[lost[0]][0], 2), round(pos[lost[0]][1], 2)])
            record.append(fr)
    plan_end = [p[-1][0] for p in plan]
    em = sorted(emerg)[0] if emerg else None
    delays = [a - e for a, e in zip(arrived, plan_end) if a is not None]
    return dict(min_sep_m=round(min_sep, 3), collision_pairs=len(collided), near_miss_pairs=len(near),
                arrived=sum(a is not None for a in arrived), drones=n,
                mean_delay_s=round(sum(delays) / len(delays), 2) if delays else None,
                max_delay_s=round(max(delays), 2) if delays else None, interventions=interventions,
                emergency_path_m=round(path_em, 2) if emerg else None,
                emergency_delay_s=(round(arrived[em] - plan_end[em], 2) if em is not None and arrived[em] else None),
                sim_time_s=round(t, 1), crashed=len(crashed),
                mean_wait_s=round(sum(wait_s) / len(wait_s), 2), events=events_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="2,4,8,12,16,20")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--scenarios", default="swap,random")
    ap.add_argument("--plans", default="straight,sipp")
    ap.add_argument("--methods", default="none,cpa_hold,orca,skymind")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    path = os.path.join(a.out, "scoreboard.csv")
    for kind in a.scenarios.split(","):
        for n in [int(x) for x in a.sizes.split(",")]:
            for seed in range(1, a.seeds + 1):
                starts, goals = scenario(kind, n, seed)
                longest = max(math.dist(s, g) for s, g in zip(starts, goals))
                for pm in a.plans.split(","):
                    t0 = time.time()
                    plan, dtp, ct = make_plan(pm, starts, goals, horizon_s=longest / SPEED * 2.5 + 10)
                    for m in a.methods.split(","):
                        if m == "orca" and rvo2 is None:
                            continue
                        r = run(m, plan, dtp, goals, seed)
                        r.pop("events", None)
                        r.update(scenario=kind, seed=seed, plan=pm, method=m, plan_compute_s=round(ct, 3))
                        rows.append(r)
                        print(f"{kind:6s} N={n:2d} seed {seed} plan={pm:8s} {m:8s} min sep {r['min_sep_m']:5.2f} m  "
                              f"collisions {r['collision_pairs']:3d}  near {r['near_miss_pairs']:3d}  arrived "
                              f"{r['arrived']}/{n}  delay {r['mean_delay_s']}", flush=True)
                    with open(path, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                        w.writeheader()
                        w.writerows(rows)
    json.dump(dict(note="simulation only (group physics model, not PX4)", collision_m=COLLISION_M,
                   near_miss_m=NEAR_MISS_M, rows=rows), open(os.path.join(a.out, "scoreboard.json"), "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
